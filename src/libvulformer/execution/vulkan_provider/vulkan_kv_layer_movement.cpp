#include "core/source_location.hpp"
#include "execution/vulkan_provider/vulkan_kv_layer_movement.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/vulkan_provider/prepared_vulkan_transfer.hpp"
#include "model_utils.hpp"
#include "tensor_handle.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

struct VulkanKvCpuDestinationBudget::Core {
  explicit Core(std::size_t capacity) : capacity_bytes(capacity) {}
  std::mutex mutex;
  std::size_t capacity_bytes = 0;
  std::size_t reserved_bytes = 0;
};

struct VulkanKvCpuDestinationBudget::Lease::Credit {
  std::shared_ptr<Core> core;
  std::shared_ptr<Credit> parent_credit;
  std::size_t bytes = 0;
  bool armed = false;
  ~Credit() {
    if (!armed)
      return;
    std::lock_guard lock(core->mutex);
    if (bytes > core->reserved_bytes)
      ::vulformer::process_fatal_invariant("CPU KV destination reservation underflow");
    core->reserved_bytes -= bytes;
  }
};

VulkanKvCpuDestinationBudget::VulkanKvCpuDestinationBudget(
    std::size_t capacity_bytes)
    : core_(std::make_shared<Core>(capacity_bytes)) {}

VulkanKvCpuDestinationBudget::VulkanKvCpuDestinationBudget(
    std::size_t capacity_bytes,
    std::shared_ptr<VulkanKvCpuDestinationBudget> parent)
    : core_(std::make_shared<Core>(capacity_bytes)),
      parent_(std::move(parent)) {
  if (!parent_)
    throw std::invalid_argument("CPU destination sub-budget needs parent");
}

std::size_t VulkanKvCpuDestinationBudget::Lease::bytes() const noexcept {
  return credit_ ? credit_->bytes : 0;
}

std::optional<std::vector<VulkanKvCpuDestinationBudget::Lease>>
VulkanKvCpuDestinationBudget::try_reserve_many(
    std::span<const std::size_t> unit_bytes) {
  auto parent_leases = parent_ ? parent_->try_reserve_many(unit_bytes)
                               : std::optional<std::vector<Lease>>{};
  if (parent_ && !parent_leases)
    return std::nullopt;
  std::size_t total = 0;
  std::vector<Lease> leases;
  leases.reserve(unit_bytes.size());
  for (const auto bytes : unit_bytes) {
    const auto next = checked::try_add(total, bytes);
    if (!next)
      return std::nullopt;
    total = next.value();
    auto credit = std::make_shared<Lease::Credit>();
    credit->core = core_;
    credit->bytes = bytes;
    if (parent_leases)
      credit->parent_credit = (*parent_leases)[leases.size()].credit_;
    leases.emplace_back(Lease(std::move(credit)));
  }
  {
    std::lock_guard lock(core_->mutex);
    if (total > core_->capacity_bytes - core_->reserved_bytes)
      return std::nullopt;
    core_->reserved_bytes += total;
    for (auto &lease : leases)
      lease.credit_->armed = true;
  }
  return leases;
}

VulkanKvCpuDestinationBudget::Snapshot
VulkanKvCpuDestinationBudget::snapshot() const noexcept {
  std::lock_guard lock(core_->mutex);
  return {core_->capacity_bytes, core_->reserved_bytes};
}

namespace {

std::shared_ptr<TensorStorage> make_cpu_destination_storage(
    std::size_t bytes, VulkanKvCpuDestinationBudget::Lease budget) {
  if (!budget)
    return TensorStorage::make_host_for_overwrite(Place::local_cpu(),
                                    TensorMemoryKind::HostPageable, bytes);
  struct BudgetedHostStorage {
    VulkanKvCpuDestinationBudget::Lease credit;
    std::shared_ptr<TensorStorage> payload;
  };
  auto owner = std::make_shared<BudgetedHostStorage>();
  owner->credit = std::move(budget);
  owner->payload = TensorStorage::make_host_for_overwrite(
      Place::local_cpu(), TensorMemoryKind::HostPageable, bytes);
  return std::shared_ptr<TensorStorage>(owner, owner->payload.get());
}

enum class MovementDirection { GpuToCpu, CpuToGpu };

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *message) {
  const auto value = checked::try_add(left, right);
  if (!value)
    throw std::overflow_error(message);
  return value.value();
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *message) {
  const auto value = checked::try_multiply(left, right);
  if (!value)
    throw std::overflow_error(message);
  return value.value();
}

RequestPagedKvConfig gpu_candidate_config(RequestPagedKvConfig config,
                                          int physical_layer) {
  if (!config.physical_layer_residency.empty())
    config.physical_layer_residency.at(
        static_cast<std::size_t>(physical_layer)) = KvPageResidencyTier::Gpu;
  return config;
}

void reserve_fixed_promotion_horizon(VulkanKvPageStorage &destination,
                                     int physical_layer, int pages,
                                     bool preserve_predecessor_growth) {
  // A resumed request in an otherwise empty pool can need packing from the
  // beginning: a speculative gap between its own layers must not prevent an
  // exact-fit claim. Both ordinary and destination-first preparation use this
  // same allocator policy and RAII owner.
  VulkanKvPageStorage::PreparedGrowth horizon;
  try {
    horizon = destination.prepare_fixed_horizon(
        physical_layer, pages, preserve_predecessor_growth);
  } catch (const VulkanKvFixedCapacityExceeded &) {
    horizon = destination.prepare_fixed_horizon(physical_layer, pages, false);
  }
  destination.retain_fixed_horizon(std::move(horizon));
}

bool same_identity(const KvPhysicalPlacementIdentity &left,
                   const KvPhysicalPlacementIdentity &right) noexcept {
  return left == right;
}

[[noreturn]] void movement_fault(const vulformer::SourceLocation location =
                                     vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("Vulkan KV layer movement", location);
}

} // namespace

static std::size_t movement_window_backing_bytes(std::size_t payload, std::size_t maximum_requests) {
  const auto stride = checked::try_align_up(payload, VulkanKvMovementStagingPool::window_alignment_bytes);
  if (!stride)
    throw std::overflow_error("KV movement window stride overflows");
  // One admitted request owns one window for its complete lifetime. A
  // maintenance request may own another. Never advertise more request slots
  // than the initialized backing can actually serve.
  return checked_multiply(stride.value(), maximum_requests,
                                      "KV movement backing extent overflows");
}

VulkanKvMovementStagingPool::Plan VulkanKvMovementStagingPool::plan(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const RequestPagedKvConfig &config, int window_tokens,
    std::size_t maximum_requests, std::size_t minimum_window_bytes,
    std::span<const std::uint8_t> owned_physical_layers) {
  if (!runtime || window_tokens <= 0 || !maximum_requests ||
      (!owned_physical_layers.empty() &&
       owned_physical_layers.size() !=
           static_cast<std::size_t>(config.physical_layer_count())))
    throw std::invalid_argument("invalid initialized KV movement window");
  const auto tokens = std::max(window_tokens, config.tokens_per_page);
  std::size_t payload = 0;
  for (int layer = 0; layer < config.layer_count; ++layer)
    if (config.storage_layer(layer) == layer &&
        (owned_physical_layers.empty() ||
         owned_physical_layers[static_cast<std::size_t>(layer)]))
      payload = std::max(payload,
                         config.token_layout(layer).prefix(tokens).total_bytes());
  if (!payload)
    throw std::invalid_argument("KV movement window has no physical layer");
  payload = std::max(payload, minimum_window_bytes);
  const auto total = movement_window_backing_bytes(payload, maximum_requests);
  const auto allocation =
      runtime->buffer_allocation_requirement(total, backing_usage, backing_properties);
  if (allocation.bytes > runtime->available_device_heap_bytes().at(
                              allocation.heap_index))
    throw std::length_error(
        "initialized KV movement cannot retain all admitted windows");
  return {payload, total, allocation, runtime};
}

std::shared_ptr<VulkanKvMovementStagingPool>
VulkanKvMovementStagingPool::create(
    std::shared_ptr<VulkanRuntime> runtime, const RequestPagedKvConfig &config,
    int window_tokens, std::size_t maximum_requests,
    std::size_t minimum_window_bytes,
    std::span<const std::uint8_t> owned_physical_layers) {
  return create(plan(runtime, config, window_tokens, maximum_requests,
                     minimum_window_bytes, owned_physical_layers));
}

std::shared_ptr<VulkanKvMovementStagingPool>
VulkanKvMovementStagingPool::create(const Plan &planned) {
  if (!planned.runtime)
    throw std::invalid_argument("KV movement plan has no runtime");
  const VulkanInitializedBufferPool::BackingSpec backing[] = {
      {planned.backing_bytes, backing_usage, backing_properties}};
  auto pool = VulkanInitializedBufferPool::create(planned.runtime, backing);
  return std::shared_ptr<VulkanKvMovementStagingPool>(
      new VulkanKvMovementStagingPool(std::move(pool), planned.window_bytes));
}

std::pair<std::shared_ptr<VulkanKvMovementStagingPool>,
          std::shared_ptr<VulkanKvMovementStagingPool>>
VulkanKvMovementStagingPool::create_shared(const Plan &first, const Plan &second) {
  if (!first.runtime || first.runtime != second.runtime)
    throw std::invalid_argument("shared KV movement plans require one runtime");
  const std::array backings{
      VulkanInitializedBufferPool::BackingSpec{first.backing_bytes, backing_usage,
                                               backing_properties},
      VulkanInitializedBufferPool::BackingSpec{second.backing_bytes, backing_usage,
                                               backing_properties}};
  auto arena = VulkanInitializedBufferPool::create(first.runtime, backings);
  return {std::shared_ptr<VulkanKvMovementStagingPool>(
              new VulkanKvMovementStagingPool(arena, first.window_bytes, 0)),
          std::shared_ptr<VulkanKvMovementStagingPool>(
              new VulkanKvMovementStagingPool(std::move(arena), second.window_bytes, 1))};
}

VulkanKvMovementStagingPool::AddedWindows
VulkanKvMovementStagingPool::prepare_windows(std::size_t count) const {
  const VulkanInitializedBufferPool::BackingSpec spec{
      movement_window_backing_bytes(window_bytes_, count), backing_usage, backing_properties};
  return {VulkanInitializedBufferPool::create(backing().runtime(), {&spec, 1})};
}

void VulkanKvMovementStagingPool::publish_windows(AddedWindows windows) noexcept {
  // O(1) publication; the list node and backing were prepared outside the lock.
  std::lock_guard lock(groups_mutex_);
  added_windows_.splice(added_windows_.end(), windows);
}

VulkanInitializedBufferPool::Snapshot VulkanKvMovementStagingPool::snapshot() const {
  auto total = pool_->snapshot();
  // O(groups) accounting. Each lower pool copies counters under its own lock.
  std::lock_guard lock(groups_mutex_);
  for (const auto &pool : added_windows_) {
    const auto value = pool->snapshot();
    total.physical_bytes += value.physical_bytes;
    total.used_bytes += value.used_bytes;
    total.reserved_bytes += value.reserved_bytes;
    total.free_bytes += value.free_bytes;
    total.physical_allocations += value.physical_allocations;
    total.live_ranges += value.live_ranges;
  }
  return total;
}

std::optional<VulkanInitializedBufferPool::Lease>
VulkanKvMovementStagingPool::try_acquire() {
  constexpr auto reserved = VulkanInitializedBufferPool::RangeKind::Reserved;
  if (auto lease = pool_->try_acquire(
          preferred_backing_, window_bytes_, window_alignment_bytes, reserved))
    return lease;
  // Prefer the sized startup extent and the published extra windows. A
  // different startup span is still eligible when its bytes are free.
  // groups_mutex_ protects the G published window groups. Take one pool
  // lock at a time in group-to-pool order. Up to G free-map scans of R
  // ranges each, plus O(log R) edits and host allocation on a hit.
  // Release the group lock before searching the shared transfer arena.
  {
    std::lock_guard lock(groups_mutex_);
    for (const auto &pool : added_windows_)
      if (auto lease = pool->try_acquire(0, window_bytes_, window_alignment_bytes, reserved))
        return lease;
  }
  if (pool_->backing_count() > 1)
    return pool_->try_acquire_compatible(window_bytes_, window_alignment_bytes,
                                        backing_usage, backing_properties,
                                        VulkanBufferMappingMode::Unmapped, reserved);
  return std::nullopt;
}

VulkanKvMovementStaging::VulkanKvMovementStaging(
    std::shared_ptr<VulkanRuntime> runtime, const RequestPagedKvConfig &config,
    int maximum_tokens, std::shared_ptr<VulkanKvMovementStagingPool> pool)
    : runtime_(std::move(runtime)), pool_(std::move(pool)) {
  if (!runtime_ || maximum_tokens <= 0)
    throw std::invalid_argument("invalid KV movement staging plan");
  if (pool_) {
    maximum_payload_bytes_ = pool_->window_bytes();
    return;
  }
  for (int layer = 0; layer < config.layer_count; ++layer)
    if (config.storage_layer(layer) == layer)
      maximum_payload_bytes_ =
          std::max(maximum_payload_bytes_,
                   config.token_layout(layer).prefix(maximum_tokens).total_bytes());
  initialize_buffer_plan();
}

VulkanKvMovementStaging::VulkanKvMovementStaging(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t maximum_payload_bytes)
    : runtime_(std::move(runtime)),
      maximum_payload_bytes_(maximum_payload_bytes) {
  if (!runtime_ || !maximum_payload_bytes_)
    throw std::invalid_argument("invalid bulk KV movement staging plan");
  initialize_buffer_plan();
}

VulkanKvMovementStaging::VulkanKvMovementStaging(std::shared_ptr<TensorStorage> backing)
    : runtime_(backing->vulkan_buffer().runtime()),
      maximum_payload_bytes_(backing->capacity_bytes()) {
  const std::array ranges{VulkanInitializedBufferPool::RetainedBackingSpec{
      backing->vulkan_buffer(), backing->vulkan_base_offset_bytes(),
      maximum_payload_bytes_, std::move(backing)}};
  borrowed_bulk_ = VulkanInitializedBufferPool::create_from_ranges(runtime_, ranges);
}

std::shared_ptr<VulkanKvMovementStaging>
VulkanKvMovementStaging::borrow_stopped_backing(std::shared_ptr<TensorStorage> backing) {
  constexpr auto usage = VulkanKvMovementStagingPool::backing_usage;
  constexpr auto properties = VulkanKvMovementStagingPool::backing_properties;
  if (!backing || backing->memory_kind() != TensorMemoryKind::GpuStaging ||
      !backing->is_vulkan_storage() || !backing->capacity_bytes() ||
      backing->vulkan_buffer().usage() != usage ||
      (backing->vulkan_buffer().memory_properties() & properties) != properties)
    throw std::invalid_argument("stopped KV movement needs coherent transfer staging");
  return std::shared_ptr<VulkanKvMovementStaging>(
      new VulkanKvMovementStaging(std::move(backing)));
}

void VulkanKvMovementStaging::initialize_buffer_plan() {
  buffer_ = std::make_unique<VulkanReusableBufferReservation>(
      runtime_, maximum_payload_bytes_,
      VulkanKvMovementStagingPool::backing_usage,
      VulkanKvMovementStagingPool::backing_properties, true,
      vulformer::SourceLocation::current());
}

std::shared_ptr<VulkanKvMovementStaging>
VulkanKvMovementStaging::try_prepare_bulk(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t maximum_payload_bytes) {
  auto prepared = plan_bulk(std::move(runtime), maximum_payload_bytes);
  if (!prepared->try_reserve())
    return {};
  prepared->materialize_bulk();
  return prepared;
}

std::shared_ptr<VulkanKvMovementStaging>
VulkanKvMovementStaging::plan_bulk(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t maximum_payload_bytes) {
  return std::shared_ptr<VulkanKvMovementStaging>(
      new VulkanKvMovementStaging(std::move(runtime), maximum_payload_bytes));
}

void VulkanKvMovementStaging::materialize_bulk() {
  if (pool_ || borrowed_bulk_ || prepared_bulk_buffer_.is_valid())
    throw std::logic_error("bulk KV staging backing was already materialized");
  prepared_bulk_buffer_ = buffer_->allocate();
  runtime_->instrumentation()
      .kv_movement_temporary_staging_allocations.fetch_add(
          1, std::memory_order_relaxed);
}

bool VulkanKvMovementStaging::try_reserve() {
  if (pool_) {
    if (protected_window_)
      throw std::logic_error("KV movement window is already reserved");
    protected_window_ = pool_->try_acquire();
    return protected_window_.has_value();
  }
  return !buffer_ || buffer_->try_reserve();
}

// Forecast the actual backing used by a whole-layer transfer. The small
// admitted span remains useful, but must not force a large layer into batches.
VulkanBufferAllocationRequirement
VulkanKvMovementStaging::allocation_requirement(
    std::size_t payload_bytes) const {
  if (!payload_bytes)
    return {};
  if (buffer_)
    return buffer_->allocation_requirement();
  if (payload_bytes <= maximum_payload_bytes_)
    return initialized_requirement_;
  return runtime_->buffer_allocation_requirement(
      payload_bytes, VulkanKvMovementStagingPool::backing_usage,
      VulkanKvMovementStagingPool::backing_properties);
}

std::shared_ptr<TensorStorage>
VulkanKvMovementStaging::allocate(const std::shared_ptr<VulkanRuntime> &runtime,
                                  std::size_t payload_bytes) {
  if (runtime != runtime_ || !payload_bytes ||
      (!pool_ && payload_bytes > maximum_payload_bytes_))
    throw std::invalid_argument(
        "KV movement exceeds its admitted staging plan");
  if (pool_ || borrowed_bulk_ || prepared_bulk_buffer_.is_valid()) {
    if (pool_ && !protected_window_)
      throw std::logic_error("KV movement window was not admitted");
    {
      // O(1) ownership check; no driver allocation under this mutex.
      std::lock_guard lock(active_mutex_);
      if (!active_staging_.expired())
        throw std::length_error("KV movement staging has a live reader");
    }
    std::shared_ptr<TensorStorage> storage;
    if (borrowed_bulk_) {
      auto range = borrowed_bulk_->try_acquire_compatible(
          payload_bytes, VulkanKvMovementStagingPool::window_alignment_bytes,
          VulkanKvMovementStagingPool::backing_usage,
          VulkanKvMovementStagingPool::backing_properties);
      if (!range)
        throw std::length_error("borrowed KV movement staging range is occupied");
      storage = TensorStorage::make_vulkan(runtime_->place(),
                                           TensorMemoryKind::GpuStaging, std::move(*range));
    } else if (prepared_bulk_buffer_.is_valid()) {
      storage = TensorStorage::make_vulkan(runtime_->place(),
                                           TensorMemoryKind::GpuStaging,
                                           prepared_bulk_buffer_);
    } else if (payload_bytes <= maximum_payload_bytes_) {
      storage = TensorStorage::make_vulkan(
          runtime_->place(), TensorMemoryKind::GpuStaging, *protected_window_);
    } else {
      auto buffer = runtime_->create_buffer(
          payload_bytes, VulkanKvMovementStagingPool::backing_usage,
          VulkanKvMovementStagingPool::backing_properties, true);
      runtime_->instrumentation()
          .kv_movement_temporary_staging_allocations.fetch_add(
              1, std::memory_order_relaxed);
      if (buffer.allocation_size() !=
          allocation_requirement(payload_bytes).bytes)
        throw std::runtime_error(
            "KV temporary staging differs from its projection");
      storage = TensorStorage::make_vulkan(
          runtime_->place(), TensorMemoryKind::GpuStaging, std::move(buffer));
    }
    {
      // O(1) publication. A competing preparer cannot borrow the same span;
      // its provisional allocation is released after this lock unwinds.
      std::lock_guard lock(active_mutex_);
      if (!active_staging_.expired())
        throw std::length_error("KV movement staging has a live reader");
      active_staging_ = storage;
    }
    return storage;
  }
  return TensorStorage::make_vulkan(
      runtime_->place(), TensorMemoryKind::GpuStaging, buffer_->allocate());
}

struct CpuKvLayerProvider::State {
  KvPhysicalPlacementIdentity identity;
  std::vector<int> semantic_layers;
  std::shared_ptr<TensorStorage> storage;
  std::size_t plane_capacity_pages = 0;
  HostKvTokenRangeView origin{};
  std::size_t reference_count = 0;
  std::atomic<int> committed_tokens{0};
  std::size_t allocation_bytes = 0;
};

namespace {

// Movement preserves the stored representation. CPU pages published here must
// expose the same per-token byte stride as their GPU source, including block
// scales and tails; a float pointer is meaningful only for F32 pages.
KvTensorLayout movement_host_layout(const RequestPagedKvConfig &config,
                                    const RequestPagedKvLayerConfig &geometry,
                                    bool key) {
  const auto dimension = key ? geometry.key_head_dim : geometry.value_head_dim;
  const auto format = key ? config.block_format : config.value_block_format();
  return format ? make_block_kv_tensor_layout(*format, config.tokens_per_page,
                                              geometry.kv_head_count, dimension)
                : make_f32_kv_tensor_layout(config.tokens_per_page,
                                            key ? geometry.key_row_width()
                                                : geometry.value_row_width());
}

HostKvTokenRangeView movement_host_plane_origin(
    const RequestPagedKvConfig &config, int physical_layer, const std::byte *key,
    const std::byte *value) {
  const auto &geometry = config.layer(physical_layer);
  HostKvTokenRangeView view{};
  view.key_layout = movement_host_layout(config, geometry, true);
  view.value_layout = movement_host_layout(config, geometry, false);
  view.key_bytes = key;
  view.value_bytes = value;
  view.key_entry_stride_bytes = view.key_layout.entry_stride_bytes;
  view.value_entry_stride_bytes = view.value_layout.entry_stride_bytes;
  if (!config.block_format) {
    view.keys = reinterpret_cast<const float *>(key);
    view.key_row_stride = geometry.key_row_width();
  }
  if (!config.value_block_format()) {
    view.values = reinterpret_cast<const float *>(value);
    view.value_row_stride = geometry.value_row_width();
  }
  return view;
}

} // namespace

const KvPhysicalPlacementIdentity &
CpuKvLayerProvider::identity() const noexcept {
  return state_->identity;
}
std::span<const int> CpuKvLayerProvider::semantic_layers() const noexcept {
  return state_->semantic_layers;
}
std::size_t CpuKvLayerProvider::page_count() const noexcept {
  return state_->reference_count;
}

std::size_t CpuKvLayerProvider::committed_bytes() const {
  const auto &origin = state_->origin;
  const KvOwnerTokenLayout layout{{origin.key_entry_stride_bytes},
                                  {origin.value_entry_stride_bytes}};
  return layout.prefix(state_->committed_tokens.load(std::memory_order_relaxed)).total_bytes();
}

HostKvTokenRangeView CpuKvLayerProvider::page_view(std::size_t index) const {
  auto view = state_->origin;
  if (index >= state_->reference_count)
    throw std::out_of_range("CPU KV reference exceeds the published range");
  const int width = view.key_layout.entry_capacity;
  const auto begin = checked_multiply(index, width, "CPU KV token offset overflows");
  if (begin > std::numeric_limits<int>::max())
    throw std::overflow_error("CPU KV token offset exceeds request coordinates");
  view.logical_token_begin = static_cast<int>(begin);
  view.token_count = std::clamp(state_->committed_tokens.load(std::memory_order_relaxed) -
                                view.logical_token_begin, 0, width);
  const KvOwnerTokenLayout layout{{view.key_entry_stride_bytes}, {view.value_entry_stride_bytes}};
  const auto offset = layout.prefix(begin);
  view.key_bytes += offset.keys;
  view.value_bytes += offset.values;
  if (view.keys)
    view.keys = reinterpret_cast<const float *>(view.key_bytes);
  if (view.values)
    view.values = reinterpret_cast<const float *>(view.value_bytes);
  return view;
}

std::size_t CpuKvLayerProvider::allocation_bytes() const noexcept {
  return state_->allocation_bytes;
}
CpuKvLayerProvider::CpuKvLayerProvider(std::shared_ptr<State> state) noexcept
    : state_(std::move(state)) {}

RequestPagedKvHostRange
CpuKvLayerProvider::host_token_range(int begin, int count) const {
  const auto &view = state_->origin;
  const auto capacity = checked_multiply(state_->reference_count,
      view.key_layout.entry_capacity, "CPU KV token capacity overflows");
  if (begin < 0 || count <= 0 || static_cast<std::size_t>(begin) > capacity ||
      static_cast<std::size_t>(count) > capacity - static_cast<std::size_t>(begin))
    throw std::out_of_range("CPU KV token interval exceeds the provider range");
  const KvOwnerTokenLayout layout{{view.key_entry_stride_bytes},
                                  {view.value_entry_stride_bytes}};
  const auto offset = layout.prefix(static_cast<std::size_t>(begin));
  RequestPagedKvHostRange host{};
  host.backing = state_->storage;
  host.key_row_stride = view.key_row_stride;
  host.value_row_stride = view.value_row_stride;
  host.key_layout = view.key_layout;
  host.value_layout = view.value_layout;
  host.key_bytes = const_cast<std::byte *>(view.key_bytes) + offset.keys;
  host.value_bytes = const_cast<std::byte *>(view.value_bytes) + offset.values;
  if (view.keys)
    host.keys = reinterpret_cast<float *>(host.key_bytes);
  if (view.values)
    host.values = reinterpret_cast<float *>(host.value_bytes);
  host.key_entry_stride_bytes = view.key_entry_stride_bytes;
  host.value_entry_stride_bytes = view.value_entry_stride_bytes;
  return host;
}

namespace {

// Retains one physical unit's still-unused horizon credit. The claim is
// separate from live destination credit so later promotions can reuse it
// without borrowing from another unit or collapsing physical heaps.
struct VulkanKvPromotionHeadroomClaim {
  VulkanKvGrowthAllocationPlan charge;
  int committed_tokens = 0;
  int projected_tokens = 0;
  int projected_page_count = 0;
  std::uint64_t revision = 0;
  std::vector<VulkanFutureDeviceAllocationReservation> futures;
};

} // namespace

struct VulkanKvLayerMovementAuthorityState {
  std::mutex mutex;
  std::shared_ptr<VulkanKvPageStorage> source;
  std::shared_ptr<VulkanRuntime> runtime;
  RequestPagedKvConfig config;
  KvPhysicalPlacementUnitSpec unit;
  VulkanKvPageStorage::PublishedExtent published_extent;
  std::shared_ptr<const CpuKvLayerProvider> provider;
  std::shared_ptr<VulkanKvPromotionHeadroomClaim> headroom_claim;
  int committed_tokens = 0;
  // Known admitted work is projected even before its payload commits.
  int growth_token_base = 0;
  std::size_t active_readers = 0;
  bool moving = false;
  bool gpu_resident = true;
};

namespace {
void clear_projected_growth(KvPhysicalPlacementUnitSpec &unit) {
  for (auto &charge : unit.charge.resources)
    charge.projected_growth_charge_bytes = 0;
  std::erase_if(unit.charge.resources, [](const auto &charge) {
    return !charge.actual_allocator_charge_bytes;
  });
}
void release_movement_headroom(VulkanKvLayerMovementAuthorityState &state) {
  const bool owned_promotion_claim = static_cast<bool>(state.headroom_claim);
  state.headroom_claim.reset();
  // Initial decode and compaction runways are physical page leases, not a
  // placement projection. Keep them through progress so later decode consumes
  // the same contiguous slots. Only an expiring promotion claim owns cleanup.
  if (owned_promotion_claim && state.gpu_resident &&
      state.source->fixed_buffers())
    state.source->clear_fixed_horizon(state.unit.identity.storage_layer);
}
} // namespace

VulkanKvLayerMovementAuthority::SourceRead::SourceRead(
    std::shared_ptr<State> state) noexcept
    : state_(std::move(state)) {}
VulkanKvLayerMovementAuthority::SourceRead::SourceRead(
    SourceRead &&other) noexcept = default;
VulkanKvLayerMovementAuthority::SourceRead &
VulkanKvLayerMovementAuthority::SourceRead::operator=(
    SourceRead &&other) noexcept {
  if (this != &other) {
    if (state_) {
      std::lock_guard lock(state_->mutex);
      if (!state_->active_readers)
        movement_fault();
      --state_->active_readers;
    }
    state_ = std::move(other.state_);
  }
  return *this;
}
VulkanKvLayerMovementAuthority::SourceRead::~SourceRead() {
  if (!state_)
    return;
  std::lock_guard lock(state_->mutex);
  if (!state_->active_readers)
    movement_fault();
  --state_->active_readers;
}
VulkanKvLayerMovementAuthority::SourceRead::operator bool() const noexcept {
  return static_cast<bool>(state_);
}

namespace {

std::vector<int> storage_aliases(const RequestPagedKvConfig &config,
                                 int storage_layer) {
  std::vector<int> result;
  for (int layer = 0; layer < config.layer_count; ++layer)
    if (config.storage_layer(layer) == storage_layer)
      result.push_back(layer);
  return result;
}

void validate_unit_binding(const VulkanKvPageStorage &source,
                           const KvPhysicalPlacementUnitSpec &unit) {
  // The canonical plan has validated the representation. Both admitted
  // forms retain two exact physical planes; compact MLA means latent/rotary
  // here, never reconstructed attention keys or values. Geometry owns bytes.
  const auto &config = source.config();
  if (unit.current_domain != KvPageResidencyTier::Gpu ||
      unit.identity.request != config.request ||
      unit.identity.storage_layer < 0 ||
      unit.identity.storage_layer >= config.layer_count ||
      config.storage_layer(unit.identity.storage_layer) !=
          unit.identity.storage_layer ||
      unit.consuming_semantic_layers !=
          storage_aliases(config, unit.identity.storage_layer) ||
      unit.charge.retained_page_count != source.page_count())
    throw std::invalid_argument(
        "physical KV movement unit does not bind source");
  const auto first = source.page(unit.identity.storage_layer, 0);
  if (!first || first->block->runtime_identity == 0 ||
      first->block->device_identity == 0)
    throw std::invalid_argument("physical KV movement source is invalid");
  for (const auto &charge : unit.charge.resources)
    if (charge.resource.target_runtime != first->block->runtime_identity ||
        charge.resource.target_device != first->block->device_identity)
      throw std::invalid_argument(
          "physical KV movement targets another device");
}

VulkanKvLayerDemotionRequirements
requirements_for(const VulkanKvLayerMovementAuthority::State &state,
                 int committed_tokens) {
  const auto &config = state.source->config();
  const auto page_count = state.source->page_count();
  if (committed_tokens != state.committed_tokens || committed_tokens < 0 ||
      page_count < 0 || committed_tokens > page_count * config.tokens_per_page)
    throw std::invalid_argument(
        "committed KV extent does not cover the retained pages");
  VulkanKvLayerDemotionRequirements result;
  result.cpu_destination_bytes =
      VulkanKvLayerMovementAuthority::cpu_destination_bytes_for(
          config, state.unit.identity.storage_layer,
          static_cast<std::size_t>(page_count));
  result.staging_payload_bytes =
      config.token_layout(state.unit.identity.storage_layer).prefix(committed_tokens).total_bytes();
  if (!result.staging_payload_bytes)
    return result;
  const auto first = state.source->page(state.unit.identity.storage_layer, 0);
  const auto runtime = first->block->keys.runtime();
  const auto usage = vk::BufferUsageFlagBits::eTransferDst;
  result.staging_allocation_bytes =
      runtime
          ->buffer_allocation_requirement(
              result.staging_payload_bytes, usage,
              vk::MemoryPropertyFlagBits::eHostVisible |
                  vk::MemoryPropertyFlagBits::eHostCoherent)
          .bytes;
  return result;
}

// Splits a desired per-unit projection into already retained credit and the
// additional reservation needed for this transaction.
void split_growth_plan(const VulkanKvGrowthAllocationPlan &desired,
                       const VulkanKvGrowthAllocationPlan *existing,
                       VulkanKvGrowthAllocationPlan &credit,
                       VulkanKvGrowthAllocationPlan &additional) {
  for (std::size_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    const auto retained = existing ? std::min(desired.bytes_by_heap[heap],
                                              existing->bytes_by_heap[heap])
                                   : 0;
    credit.bytes_by_heap[heap] = retained;
    additional.bytes_by_heap[heap] = desired.bytes_by_heap[heap] - retained;
    if (desired.capacity_by_heap[heap]) {
      credit.capacity_by_heap[heap] = desired.capacity_by_heap[heap];
      additional.capacity_by_heap[heap] = desired.capacity_by_heap[heap];
    }
    credit.total_bytes = checked_add(credit.total_bytes, retained,
                                     "Vulkan KV resident credit overflows");
    additional.total_bytes =
        checked_add(additional.total_bytes, additional.bytes_by_heap[heap],
                    "Vulkan KV resident reservation overflows");
  }
}

// Verifies that a resident claim still represents only unused future bytes
// for the authority/token snapshot that owns it.
void validate_headroom_claim(const VulkanKvPromotionHeadroomClaim &claim,
                             int committed_tokens) {
  if (claim.committed_tokens != committed_tokens || claim.revision == 0)
    throw std::logic_error("Vulkan KV resident headroom identity is stale");
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> retained{};
  std::uint64_t total = 0;
  for (const auto &future : claim.futures) {
    if (!future || future.heap_index() >= VK_MAX_MEMORY_HEAPS)
      throw std::logic_error("Vulkan KV resident headroom claim is invalid");
    const auto heap = future.heap_index();
    const auto heap_total = checked::try_add(retained[heap], future.bytes());
    const auto next_total = checked::try_add(total, future.bytes());
    if (!heap_total || !next_total)
      throw std::overflow_error("Vulkan KV resident headroom overflows");
    retained[heap] = heap_total.value();
    total = next_total.value();
  }
  if (retained != claim.charge.bytes_by_heap ||
      total != claim.charge.total_bytes)
    throw std::logic_error("Vulkan KV resident headroom charge changed");
}

// Locks the candidate and every resident authority in address order. This
// gives requirement calculation and publication one coherent identity/token/
// claim snapshot without creating a second resident-set authority.
std::vector<std::unique_lock<std::mutex>> lock_movement_states(
    const std::shared_ptr<VulkanKvLayerMovementAuthority::State> &candidate,
    std::span<const VulkanKvResidentGrowthInput> resident_units) {
  std::vector<VulkanKvLayerMovementAuthority::State *> states;
  states.reserve(resident_units.size() + 1);
  states.push_back(candidate.get());
  for (const auto &resident : resident_units) {
    if (!resident.authority)
      throw std::invalid_argument(
          "Vulkan KV resident growth is missing authority");
    states.push_back(resident.authority.get());
  }
  std::sort(states.begin(), states.end(), std::less<>{});
  if (std::adjacent_find(states.begin(), states.end()) != states.end())
    throw std::invalid_argument("duplicate Vulkan KV resident growth owner");
  std::vector<std::unique_lock<std::mutex>> locks;
  locks.reserve(states.size());
  for (auto *state : states)
    locks.emplace_back(state->mutex);
  return locks;
}

// Validate only the retained CPU extent. Geometric destination planning must
// not ask whether today's fragmented GPU free ranges already fit that extent.
std::size_t
cpu_promotion_page_count(const VulkanKvLayerMovementAuthority::State &state,
                         int committed_tokens) {
  if (!state.provider)
    throw std::logic_error("CPU KV promotion source is unavailable");
  const auto current_pages = state.provider->page_count();
  if (committed_tokens != state.committed_tokens || committed_tokens < 0 ||
      static_cast<std::size_t>(committed_tokens) >
          current_pages * state.config.tokens_per_page)
    throw std::invalid_argument(
        "committed KV extent does not cover the retained CPU pages");
  return current_pages;
}

VulkanKvLayerPromotionRequirements promotion_requirements_for(
    const VulkanKvLayerMovementAuthority::State &state, int committed_tokens,
    int promotion_horizon_tokens,
    std::span<const VulkanKvResidentGrowthInput> resident_units,
    const std::shared_ptr<VulkanKvPageStorage> &destination = {}) {
  const auto current_pages = cpu_promotion_page_count(state, committed_tokens);

  VulkanKvLayerPromotionRequirements result;
  const auto layer = state.unit.identity.storage_layer;
  VulkanKvPageStorage ordinary_candidate(
      state.runtime, gpu_candidate_config(state.config, layer), layer,
      state.source->fixed_buffers());
  if (destination &&
      (destination->runtime() != state.runtime ||
       !destination->fixed_buffers() ||
       destination->fixed_buffers() != state.source->fixed_buffers() ||
       destination->page_count() != 0 ||
       destination->config().request != state.config.request ||
       destination->config().tokens_per_page != state.config.tokens_per_page ||
       destination->config().layer(layer) != state.config.layer(layer) ||
       destination->config().storage_layer(layer) != layer ||
       destination->config().residency_for_layer(layer) !=
           KvPageResidencyTier::Gpu ||
       destination->config().block_format != state.config.block_format ||
       destination->config().encoded_key_only != state.config.encoded_key_only))
    throw std::invalid_argument(
        "preallocated KV promotion destination has another owner or geometry");
  const auto &candidate = destination ? *destination : ordinary_candidate;
  const auto destination_projection =
      candidate.project_token_horizon(committed_tokens, 0);
  const auto horizon_projection = candidate.project_token_horizon(
      state.growth_token_base, promotion_horizon_tokens);
  result.destination_page_count =
      std::max(destination_projection.required_page_count,
               static_cast<int>(current_pages));
  result.projected_page_count = std::max(
      result.destination_page_count, horizon_projection.required_page_count);
  if (destination &&
      destination->fixed_horizon_pages(layer) < result.projected_page_count)
    throw std::invalid_argument(
        "preallocated KV promotion destination omits its planned runway");
  result.destination =
      candidate.project_growth_allocation_plan(result.destination_page_count);
  result.candidate_growth =
      candidate.project_horizon_growth_allocation_plan_from(
          result.destination_page_count, result.projected_page_count);
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    const auto bytes =
        checked::try_add(result.destination.bytes_by_heap[heap],
                         result.candidate_growth.bytes_by_heap[heap]);
    if (!bytes)
      throw std::overflow_error("Vulkan KV candidate charge overflows");
    const auto found = std::find_if(
        state.unit.charge.resources.begin(), state.unit.charge.resources.end(),
        [&](const KvPlacementResourceCharge &charge) {
          return charge.resource.target_runtime ==
                     state.runtime->runtime_identity() &&
                 charge.resource.target_device ==
                     state.runtime->physical_device_identity() &&
                 charge.resource.physical_heap == heap;
        });
    if ((bytes.value() != 0) == (found == state.unit.charge.resources.end()))
      throw std::invalid_argument(
          "physical KV promotion charge does not bind its planned heaps");
  }

  for (const auto &resident : resident_units) {
    const auto &resident_state = *resident.authority;
    if (!resident_state.gpu_resident || resident_state.moving ||
        resident_state.provider || !resident_state.source ||
        resident_state.source->config().residency != KvPageResidencyTier::Gpu ||
        resident_state.source->config().backing != KvPageBackingKind::GpuMemory)
      throw std::invalid_argument(
          "Vulkan KV resident growth is not GPU backed");
    const auto storage_layer = resident_state.unit.identity.storage_layer;
    if (storage_layer < 0 ||
        storage_layer >= resident_state.source->config().layer_count ||
        resident_state.source->config().storage_layer(storage_layer) !=
            storage_layer)
      throw std::invalid_argument(
          "Vulkan KV resident growth has an invalid physical layer: layer=" +
          std::to_string(storage_layer));
    if (resident_state.source->page_count() <= 0)
      throw std::invalid_argument(
          "Vulkan KV resident growth has no physical pages: layer=" +
          std::to_string(storage_layer));
    if (resident_state.published_extent.references != resident_state.source->page_count())
      throw std::invalid_argument(
          "Vulkan KV resident growth extent is not synchronized: layer=" +
          std::to_string(storage_layer) + " tracked_pages=" +
          std::to_string(resident_state.published_extent.references) +
          " physical_pages=" +
          std::to_string(resident_state.source->page_count()));
    if (resident_state.source->runtime()->runtime_identity() !=
            state.runtime->runtime_identity() ||
        resident_state.source->runtime()->physical_device_identity() !=
            state.runtime->physical_device_identity())
      throw std::invalid_argument(
          "Vulkan KV resident growth targets another runtime/device: layer=" +
          std::to_string(storage_layer) + " resident_runtime=" +
          std::to_string(
              resident_state.source->runtime()->runtime_identity()) +
          " candidate_runtime=" +
          std::to_string(state.runtime->runtime_identity()) +
          " resident_device=" +
          std::to_string(
              resident_state.source->runtime()->physical_device_identity()) +
          " candidate_device=" +
          std::to_string(state.runtime->physical_device_identity()));
    if (resident_state.committed_tokens < 0 ||
        resident_state.committed_tokens >
            resident_state.source->page_count() *
                resident_state.source->config().tokens_per_page)
      throw std::logic_error("Vulkan KV resident committed extent is stale");
    if (resident_state.source->published_extent(storage_layer) !=
        resident_state.published_extent)
      throw std::logic_error("Vulkan KV resident identity is stale");
    const auto horizon = resident_state.source->token_horizon_page_count(
        resident_state.growth_token_base, promotion_horizon_tokens);
    VulkanKvPageStorage isolated_projection(
        resident_state.source->runtime(), resident_state.source->config(),
        storage_layer, resident_state.source->fixed_buffers());
    const auto desired =
        resident_state.source->fixed_buffers()
            ? VulkanKvGrowthAllocationPlan{}
            : isolated_projection.project_horizon_growth_allocation_plan_from(
                  resident_state.source->page_count(), horizon);
    if (resident_state.headroom_claim)
      validate_headroom_claim(*resident_state.headroom_claim,
                              resident_state.growth_token_base);
    VulkanKvGrowthAllocationPlan credit;
    VulkanKvGrowthAllocationPlan additional;
    split_growth_plan(desired,
                      resident_state.headroom_claim
                          ? &resident_state.headroom_claim->charge
                          : nullptr,
                      credit, additional);
    result.resident_growth.add(desired);
    result.resident_growth_credit.add(credit);
    result.resident_growth_reservation.add(additional);
  }

  result.staging_payload_bytes = state.provider->committed_bytes();
  if (!result.staging_payload_bytes)
    return result; // An admitted unwritten prefix changes provider without DMA.
  result.staging_allocation_bytes =
      state.runtime
          ->buffer_allocation_requirement(
              result.staging_payload_bytes,
              vk::BufferUsageFlagBits::eTransferSrc,
              vk::MemoryPropertyFlagBits::eHostVisible |
                  vk::MemoryPropertyFlagBits::eHostCoherent)
          .bytes;
  return result;
}

} // namespace

std::size_t VulkanKvLayerMovementAuthority::cpu_destination_bytes_for(
    const RequestPagedKvConfig &config, int physical_layer,
    std::size_t page_count) {
  if (physical_layer < 0 ||
      physical_layer >= config.layer_count ||
      config.storage_layer(physical_layer) != physical_layer)
    throw std::invalid_argument("CPU KV destination needs a physical layer");
  const auto tokens = checked_multiply(page_count, config.tokens_per_page,
                                       "CPU KV token capacity overflows");
  return config.token_layout(physical_layer).prefix(tokens).total_bytes();
}

VulkanKvLayerMovementAuthority::VulkanKvLayerMovementAuthority(
    std::shared_ptr<VulkanKvPageStorage> source,
    KvPhysicalPlacementUnitSpec unit, int token_capacity, int committed_tokens)
    : state_(std::make_shared<State>()) {
  if (!source)
    throw std::invalid_argument("physical KV movement requires a source");
  unit.charge.ordering_tokens_per_page = source->config().tokens_per_page;
  // Reuse the immutable plan constructor as the canonical identity validator.
  KvLayerPlacementPlan validated({unit});
  unit = validated.units().front();
  validate_unit_binding(*source, unit);
  if (token_capacity <= 0 ||
      token_capacity != static_cast<std::int64_t>(source->page_count()) *
                            source->config().tokens_per_page ||
      unit.charge.retained_page_count != source->page_count())
    throw std::invalid_argument("physical KV token capacity is invalid");
  state_->source = std::move(source);
  state_->runtime = state_->source->page(unit.identity.storage_layer, 0)
                        ->block->keys.runtime();
  state_->config = state_->source->config();
  state_->unit = std::move(unit);
  if (committed_tokens < 0 || committed_tokens > token_capacity)
    throw std::invalid_argument(
        "committed KV extent does not cover the retained pages");
  state_->committed_tokens = committed_tokens;
  state_->growth_token_base = committed_tokens;
  state_->published_extent =
      state_->source->published_extent(state_->unit.identity.storage_layer);
}

VulkanKvLayerMovementAuthority::VulkanKvLayerMovementAuthority(
    std::shared_ptr<VulkanKvPageStorage> source,
    std::shared_ptr<VulkanRuntime> runtime,
    KvPhysicalPlacementUnitSpec initial_unit)
    : state_(std::make_shared<State>()) {
  if (!source || !runtime ||
      (initial_unit.current_domain != KvPageResidencyTier::Cpu &&
       initial_unit.current_domain != KvPageResidencyTier::Gpu) ||
      initial_unit.identity.request.value == 0 ||
      initial_unit.identity.request_epoch == 0 ||
      initial_unit.identity.physical_owner == 0 ||
      initial_unit.identity.generation == 0 ||
      initial_unit.identity.storage_layer < 0 ||
      initial_unit.identity.storage_layer >=
          source->config().physical_layer_count() ||
      initial_unit.consuming_semantic_layers.empty() || source->page_count() != 0)
    throw std::invalid_argument("invalid initial unwritten KV placement");
  state_->source = std::move(source);
  state_->runtime = std::move(runtime);
  state_->config = state_->source->config();
  state_->unit = std::move(initial_unit);
  state_->unit.charge.ordering_tokens_per_page = state_->config.tokens_per_page;
  state_->gpu_resident = state_->unit.current_domain == KvPageResidencyTier::Gpu;
  if (state_->gpu_resident) {
    state_->published_extent =
        state_->source->published_extent(state_->unit.identity.storage_layer);
    return;
  }
  auto provider = std::make_shared<CpuKvLayerProvider::State>();
  provider->identity = state_->unit.identity;
  provider->semantic_layers = state_->unit.consuming_semantic_layers;
  state_->provider = std::shared_ptr<const CpuKvLayerProvider>(
      new CpuKvLayerProvider(std::move(provider)));
}

std::shared_ptr<const CpuKvLayerProvider>
VulkanKvLayerMovementAuthority::prepare_cpu_growth(
    int page_count, int committed_tokens, int maximum_pages,
    VulkanKvCpuDestinationBudget *budget) const {
  std::lock_guard lock(state_->mutex);
  if (state_->gpu_resident || state_->moving || state_->active_readers ||
      !state_->provider)
    throw std::logic_error("CPU KV growth source is unavailable");
  const auto &old = state_->provider->state_;
  if (page_count <= static_cast<int>(old->reference_count))
    return state_->provider;
  const auto tpp = state_->config.tokens_per_page;
  const auto layout = state_->config.token_layout(state_->unit.identity.storage_layer);
  const auto capacity = static_cast<std::size_t>(page_count);
  if (committed_tokens < 0 ||
      static_cast<std::size_t>(committed_tokens) > old->reference_count * tpp)
    throw std::logic_error("CPU KV growth prefix exceeds its source");
  auto replacement = std::make_shared<CpuKvLayerProvider::State>();
  replacement->identity = old->identity;
  replacement->semantic_layers = old->semantic_layers;
  replacement->reference_count = capacity;

  auto backing_pages = old->plane_capacity_pages;
  const bool relocate = capacity > backing_pages;
  if (relocate) {
    // Grow geometrically on repeated short appends. A jump beyond that
    // extent reserves just the requested horizon.
    const auto limit = static_cast<std::size_t>(maximum_pages);
    backing_pages = std::max(capacity, backing_pages +
        std::min(backing_pages / 2, limit - backing_pages));
    auto allocation = cpu_destination_bytes_for(
        state_->config, state_->unit.identity.storage_layer, backing_pages);
    VulkanKvCpuDestinationBudget::Lease credit;
    if (budget) {
      // The source is still charged. Optional headroom cannot reject a
      // request whose required replacement fits alongside its source.
      auto reserved = budget->try_reserve_many(std::array{allocation});
      if (!reserved && backing_pages > capacity) {
        backing_pages = capacity;
        allocation = cpu_destination_bytes_for(
            state_->config, state_->unit.identity.storage_layer, backing_pages);
        reserved = budget->try_reserve_many(std::array{allocation});
      }
      if (!reserved)
        throw std::length_error("CPU KV growth destination budget exhausted");
      credit = std::move(reserved->front());
    }
    replacement->storage = make_cpu_destination_storage(allocation, std::move(credit));
    replacement->allocation_bytes = allocation;
  } else {
    replacement->storage = old->storage;
    replacement->allocation_bytes = old->allocation_bytes;
  }
  replacement->plane_capacity_pages = backing_pages;
  auto* key_base = replacement->storage->host_ptr();
  const auto planes = layout.prefix(checked_multiply(backing_pages, tpp,
                                                     "CPU KV capacity overflows"));
  auto* values_base = key_base + planes.keys;
  if (relocate && committed_tokens) {
    const auto valid = layout.prefix(committed_tokens);
    const auto& first = old->origin;
    std::memcpy(key_base, first.key_bytes, valid.keys);
    std::memcpy(values_base, first.value_bytes, valid.values);
  }
  replacement->origin = movement_host_plane_origin(
      state_->config, state_->unit.identity.storage_layer, key_base, values_base);
  replacement->committed_tokens = committed_tokens;
  return std::shared_ptr<const CpuKvLayerProvider>(
      new CpuKvLayerProvider(std::move(replacement)));
}

void VulkanKvLayerMovementAuthority::commit_cpu_growth(
    std::shared_ptr<const CpuKvLayerProvider> provider,
    int token_capacity) noexcept {
  std::lock_guard lock(state_->mutex);
  const auto width = static_cast<std::size_t>(state_->config.tokens_per_page);
  if (!provider || state_->gpu_resident || state_->moving ||
      state_->active_readers || provider->identity() != state_->unit.identity ||
      token_capacity <= 0 || static_cast<std::size_t>(token_capacity) % width ||
      provider->page_count() != static_cast<std::size_t>(token_capacity) / width ||
      provider->page_count() <= state_->provider->page_count())
    movement_fault();
  state_->provider = std::move(provider);
  // The next safe planning boundary synchronizes the placement charge.
  // Host operations already bind the new provider's full token extent.
}

// The request planner owns the source extent while announcing the next unit.
// Advancing known work invalidates the previous horizon before any new claim.
void VulkanKvLayerMovementAuthority::note_planned_tokens(int token_end) {
  std::lock_guard lock(state_->mutex);
  const auto pages = state_->gpu_resident
                         ? state_->source->page_count()
                         : static_cast<int>(state_->provider->page_count());
  if (state_->moving || token_end < state_->committed_tokens ||
      token_end >
          static_cast<std::int64_t>(pages) * state_->config.tokens_per_page)
    throw std::invalid_argument(
        "KV planned progress exceeds its retained extent");
  if (token_end <= state_->growth_token_base)
    return;
  state_->growth_token_base = token_end;
  release_movement_headroom(*state_);
  clear_projected_growth(state_->unit);
  state_->unit.charge.projected_token_count = token_end;
  state_->unit.charge.projected_page_count = pages;
}

void VulkanKvLayerMovementAuthority::synchronize_extent(
    int token_capacity, int committed_tokens) {
  std::lock_guard lock(state_->mutex);
  const int width = state_->config.tokens_per_page;
  if (token_capacity < 0 || token_capacity % width || state_->moving ||
      state_->active_readers || committed_tokens < state_->committed_tokens ||
      committed_tokens > token_capacity)
    throw std::logic_error("KV movement extent is not quiescent or monotonic");
  const int references = token_capacity / width;
  if (references < state_->unit.charge.retained_page_count)
    throw std::logic_error("KV movement token capacity decreased");
  VulkanKvPageStorage::PublishedExtent extent;
  if (state_->gpu_resident) {
    extent = state_->source->published_extent(state_->unit.identity.storage_layer);
    if (extent.references != references)
      throw std::logic_error("GPU KV physical extent disagrees with request");
  } else {
    if (state_->provider->page_count() != static_cast<std::size_t>(references))
      throw std::logic_error("CPU KV physical extent disagrees with request");
    state_->provider->state_->committed_tokens = committed_tokens;
  }
  const bool extent_changed = state_->committed_tokens != committed_tokens ||
      state_->unit.charge.retained_page_count != references;
  if (state_->gpu_resident && state_->source->fixed_buffers()) {
    state_->unit.charge.resources = state_->source->retained_placement_charges(
        state_->unit.identity.storage_layer);
  } else if (state_->gpu_resident) {
    const auto actual = state_->source->layer_placement_charges(
        state_->unit.identity.storage_layer);
    for (auto &charge : state_->unit.charge.resources) {
      const auto found =
          std::find_if(actual.begin(), actual.end(), [&](const auto &entry) {
            return entry.resource == charge.resource;
          });
      charge.actual_allocator_charge_bytes =
          found == actual.end() ? 0 : found->actual_allocator_charge_bytes;
    }
  }
  if (extent_changed) {
    release_movement_headroom(*state_);
    clear_projected_growth(state_->unit);
  }
  state_->published_extent = extent;
  state_->committed_tokens = committed_tokens;
  state_->growth_token_base =
      std::max(state_->growth_token_base, committed_tokens);
  state_->unit.charge.retained_page_count = references;
  if (!state_->headroom_claim) {
    state_->unit.charge.projected_page_count = references;
    state_->unit.charge.projected_token_count = committed_tokens;
  }
}

bool VulkanKvLayerMovementAuthority::can_rewind_retained_prefix(
    int old_tokens, int prefix_tokens) const noexcept {
  std::lock_guard lock(state_->mutex);
  return prefix_tokens > 0 && prefix_tokens <= old_tokens &&
         state_->committed_tokens == old_tokens && !state_->moving &&
         !state_->active_readers &&
         (state_->gpu_resident || state_->provider);
}

// This exceptional extent reduction is only published after an entire child
// admission succeeds. The parent's physical pages stay reserved; new steps
// overwrite the divergent suffix, while placement accounting sees only the
// retained prefix. The ordinary extent synchronization remains monotonic.
void VulkanKvLayerMovementAuthority::publish_retained_prefix_rewind(
    int old_tokens, int prefix_tokens) noexcept {
  std::lock_guard lock(state_->mutex);
  if (prefix_tokens <= 0 || prefix_tokens > old_tokens ||
      state_->committed_tokens != old_tokens || state_->moving ||
      state_->active_readers || (!state_->gpu_resident && !state_->provider))
    process_fatal_invariant("retained KV movement prefix rewind");
  release_movement_headroom(*state_);
  clear_projected_growth(state_->unit);
  state_->committed_tokens = prefix_tokens;
  state_->growth_token_base = prefix_tokens;
  state_->unit.charge.projected_token_count = prefix_tokens;
  state_->unit.charge.projected_page_count = state_->unit.charge.retained_page_count;
  if (!state_->gpu_resident)
    state_->provider->state_->committed_tokens = prefix_tokens;
}

VulkanKvLayerMovementAuthority::PreparedCompaction
VulkanKvLayerMovementAuthority::prepare_compaction(
    const VulkanKvFixedBufferRegistry::CompactionLayer &layer) {
  std::lock_guard lock(state_->mutex);
  if (!state_->gpu_resident || state_->moving || state_->active_readers ||
      !state_->source || !state_->source->fixed_buffers() ||
      layer.storage != state_->source.get() ||
      layer.logical_request != state_->unit.identity.request ||
      layer.storage_layer != state_->unit.identity.storage_layer ||
      layer.published_pages != state_->unit.charge.retained_page_count ||
      state_->unit.identity.generation ==
          std::numeric_limits<std::uint64_t>::max())
    throw std::logic_error(
        "KV placement is not ready for compaction publication");
  PreparedCompaction result;
  result.state_ = state_;
  result.identity_ = state_->unit.identity;
  result.source_extent_ = state_->source->published_extent(result.identity_.storage_layer);
  result.charges_ = state_->source->fixed_buffers()->compaction_charges(layer);
  return result;
}

void VulkanKvLayerMovementAuthority::PreparedCompaction::validate() const {
  std::lock_guard lock(state_->mutex);
  if (state_->unit.identity != identity_ || !state_->gpu_resident ||
      state_->moving || state_->active_readers ||
      state_->source->published_extent(identity_.storage_layer) != source_extent_)
    throw std::logic_error("KV compaction placement publication became stale");
}

void VulkanKvLayerMovementAuthority::PreparedCompaction::publish() noexcept {
  std::lock_guard lock(state_->mutex);
  if (state_->unit.identity != identity_ || !state_->gpu_resident ||
      state_->moving || state_->active_readers)
    process_fatal_invariant("KV compaction placement publication");
  state_->published_extent = state_->source->published_extent(identity_.storage_layer);
  state_->unit.charge.resources.swap(charges_);
  // Preserve physical reserved pages. Only the old projection's identity is
  // invalidated; releasing movement headroom here would clear that horizon.
  state_->headroom_claim.reset();
  ++state_->unit.identity.generation;
  state_->unit.charge.projected_page_count = state_->unit.charge.retained_page_count;
  state_->unit.charge.projected_token_count = state_->committed_tokens;
}

VulkanKvLayerMovementAuthority::SourceRead
VulkanKvLayerMovementAuthority::acquire_source_read() {
  std::lock_guard lock(state_->mutex);
  if (state_->moving || (!state_->gpu_resident && !state_->provider))
    throw std::logic_error("physical KV source is not readable");
  ++state_->active_readers;
  return SourceRead(state_);
}

VulkanKvResidentGrowthInput
VulkanKvLayerMovementAuthority::resident_growth_input() const {
  std::lock_guard lock(state_->mutex);
  if (!state_->gpu_resident || state_->moving || !state_->source)
    throw std::logic_error("Vulkan KV resident source is not available");
  return {state_};
}

std::optional<VulkanKvResidentGrowthInput>
VulkanKvLayerMovementAuthority::try_current_resident_growth_input() const {
  std::lock_guard lock(state_->mutex);
  if (!state_->gpu_resident || state_->moving || !state_->source)
    return std::nullopt;
  const auto layer = state_->unit.identity.storage_layer;
  if (layer < 0 || layer >= state_->source->config().layer_count ||
      state_->source->config().storage_layer(layer) != layer)
    return std::nullopt;
  if (!state_->published_extent.references ||
      state_->source->published_extent(layer) != state_->published_extent)
    return std::nullopt;
  return VulkanKvResidentGrowthInput{state_};
}

void VulkanKvLayerMovementAuthority::advance_committed_tokens(
    int committed_tokens) {
  std::lock_guard lock(state_->mutex);
  if (!state_->gpu_resident || state_->moving || state_->active_readers ||
      !state_->source)
    throw std::logic_error("Vulkan KV committed extent is not mutable");
  if (committed_tokens < state_->committed_tokens ||
      committed_tokens >
          state_->source->page_count() * state_->config.tokens_per_page)
    throw std::invalid_argument("Vulkan KV committed extent is invalid");
  if (committed_tokens == state_->committed_tokens)
    return;
  state_->committed_tokens = committed_tokens;
  state_->growth_token_base =
      std::max(state_->growth_token_base, committed_tokens);
  release_movement_headroom(*state_);
  state_->unit.charge.projected_token_count = committed_tokens;
  state_->unit.charge.projected_page_count = state_->source->page_count();
  clear_projected_growth(state_->unit);
}

// Persistent idle KV retains actual allocator charges only. A later resume
// projects its own requested growth through the ordinary promotion owner.
void VulkanKvLayerMovementAuthority::release_growth_projection() {
  std::lock_guard lock(state_->mutex);
  if (state_->moving || state_->active_readers)
    throw std::logic_error("KV growth projection still has active users");
  release_movement_headroom(*state_);
  state_->growth_token_base = state_->committed_tokens;
  state_->unit.charge.projected_token_count = state_->committed_tokens;
  state_->unit.charge.projected_page_count =
      state_->unit.charge.retained_page_count;
  clear_projected_growth(state_->unit);
}

VulkanKvLayerDemotionRequirements
VulkanKvLayerMovementAuthority::requirements(int committed_tokens) const {
  std::lock_guard lock(state_->mutex);
  if (!state_->gpu_resident || state_->moving)
    throw std::logic_error("physical KV source is not available");
  return requirements_for(*state_, committed_tokens);
}

std::size_t VulkanKvLayerMovementAuthority::staging_payload_bytes(
    int committed_tokens) const {
  // O(P) CPU page-stride metadata, or the existing GPU requirement query.
  // No destination allocation/projection, transfer or completion wait here.
  std::lock_guard lock(state_->mutex);
  if (state_->moving || committed_tokens != state_->committed_tokens ||
      committed_tokens < 0)
    throw std::invalid_argument("KV staging source extent is unavailable");
  if (state_->gpu_resident)
    return requirements_for(*state_, committed_tokens).staging_payload_bytes;
  if (!state_->provider)
    throw std::logic_error("CPU KV staging source is unavailable");
  return state_->provider->committed_bytes();
}

PreallocatedVulkanKvCpuDestination
VulkanKvLayerMovementAuthority::prepare_cpu_destination(
    const KvPhysicalPlacementIdentity &identity, int committed_tokens,
    std::size_t cpu_capacity_bytes,
    VulkanKvCpuDestinationBudget::Lease budget) const {
  std::size_t bytes;
  {
    std::lock_guard lock(state_->mutex);
    if (!same_identity(identity, state_->unit.identity))
      throw std::invalid_argument("preallocated CPU KV identity is stale");
    if (!state_->gpu_resident || state_->moving)
      throw std::logic_error("physical KV source is not quiescent");
    if (state_->active_readers)
      throw std::runtime_error("physical KV source has active readers");
    bytes = requirements_for(*state_, committed_tokens).cpu_destination_bytes;
    if (bytes > cpu_capacity_bytes)
      throw std::length_error("CPU KV destination capacity is insufficient");
    if (budget && budget.bytes() != bytes)
      throw std::invalid_argument(
          "CPU KV budget credit differs from destination");
  }
  PreallocatedVulkanKvCpuDestination result;
  result.identity_ = identity;
  result.committed_tokens_ = committed_tokens;
  result.bytes_ = bytes;
  // The credit follows the shared backing through provider copies and
  // transfer references, including cancellation paths.
  result.storage_ = make_cpu_destination_storage(bytes, std::move(budget));
  return result;
}

VulkanKvLayerPromotionRequirements
VulkanKvLayerMovementAuthority::promotion_requirements(
    int committed_tokens, int promotion_horizon_tokens,
    std::span<const VulkanKvResidentGrowthInput> resident_units,
    const std::shared_ptr<VulkanKvPageStorage> &destination) const {
  // Lock candidate and R resident metadata in address order. Projection walks
  // each selected config's L layers, missing-page demands and retained-page
  // generations; it also takes the existing registry/runtime metadata locks.
  // The destination identity checks add constant work. No transfer or fence
  // wait occurs here; allocation/packing costs remain owned by those callees.
  auto locks = lock_movement_states(state_, resident_units);
  if (state_->gpu_resident || state_->moving)
    throw std::logic_error("CPU KV promotion source is not available");
  return promotion_requirements_for(*state_, committed_tokens,
                                    promotion_horizon_tokens, resident_units,
                                    destination);
}

VulkanKvLayerMovementAuthority::PromotionDestinationPlan
VulkanKvLayerMovementAuthority::project_fixed_promotion_destination(
    const KvPhysicalPlacementIdentity &identity, int committed_tokens,
    int promotion_horizon_tokens, int required_token_end) const {
  std::shared_ptr<VulkanRuntime> runtime;
  std::shared_ptr<VulkanKvFixedBufferRegistry> registry;
  RequestPagedKvConfig config;
  VulkanKvFixedBufferRegistry::AllocationAccountingHandle allocation_accounting;
  int pages = 0, growth_base = 0;
  {
    // O(config layers) geometry capture; CPU extent validation is O(1). The
    // exact request boundary excludes its readers; release this metadata lock
    // before the registry allocator claims any physical destination range.
    std::lock_guard lock(state_->mutex);
    if (!same_identity(identity, state_->unit.identity))
      throw std::invalid_argument(
          "physical KV promotion destination identity is stale or foreign");
    if (state_->gpu_resident || state_->moving || !state_->provider)
      throw std::logic_error("CPU KV promotion source is not available");
    if (state_->active_readers)
      throw std::runtime_error("physical KV movement source is not quiescent");
    registry = state_->source->fixed_buffers();
    allocation_accounting = state_->source->allocation_accounting();
    if (!registry)
      throw std::invalid_argument(
          "KV destination precharge requires an initialized fixed registry");
    const auto retained = cpu_promotion_page_count(*state_, committed_tokens);
    const auto narrowed = checked::try_narrow<int>(retained);
    if (!narrowed)
      throw std::overflow_error("CPU promotion extent exceeds int");
    pages = narrowed.value();
    growth_base = state_->growth_token_base;
    runtime = state_->runtime;
    config = gpu_candidate_config(state_->config, identity.storage_layer);
  }
  auto destination = std::make_shared<VulkanKvPageStorage>(
      std::move(runtime), std::move(config), identity.storage_layer,
      std::move(registry), std::move(allocation_accounting));
  pages = std::max(
      {pages, destination->token_horizon_page_count(committed_tokens, 0),
       destination->token_horizon_page_count(required_token_end, 0),
       destination->token_horizon_page_count(growth_base,
                                             promotion_horizon_tokens)});
  return {std::move(destination), identity.storage_layer, pages};
}

// Both ordinary claims and stopped packing consume this exact projected owner;
// the source geometry and retained-prefix horizon are never recomputed here.
VulkanKvCompactionDemand
VulkanKvLayerMovementAuthority::PromotionDestinationPlan::compaction_demand()
    const noexcept {
  return {storage_.get(), layer_, required_pages_,
          VulkanKvCompactionSparePages::ReleaseExcess};
}

void VulkanKvLayerMovementAuthority::PromotionDestinationPlan::reserve(
    bool preserve_predecessor_growth) const {
  reserve_fixed_promotion_horizon(*storage_, layer_, required_pages_,
                                  preserve_predecessor_growth);
}

// Preserve the existing direct-claim contract through the same geometric plan
// that a producer can now contribute to joint stopped placement.
std::shared_ptr<VulkanKvPageStorage>
VulkanKvLayerMovementAuthority::reserve_fixed_promotion_destination(
    const KvPhysicalPlacementIdentity &identity, int committed_tokens,
    int promotion_horizon_tokens, bool preserve_predecessor_growth) const {
  auto plan = project_fixed_promotion_destination(identity, committed_tokens,
                                                  promotion_horizon_tokens);
  plan.reserve(preserve_predecessor_growth);
  return plan.storage();
}

bool VulkanKvLayerMovementAuthority::gpu_resident() const noexcept {
  std::lock_guard lock(state_->mutex);
  return state_->gpu_resident;
}
std::uint64_t VulkanKvLayerMovementAuthority::generation() const noexcept {
  std::lock_guard lock(state_->mutex);
  return state_->unit.identity.generation;
}
int VulkanKvLayerMovementAuthority::growth_token_base() const noexcept {
  std::lock_guard lock(state_->mutex);
  return state_->growth_token_base;
}
KvPlacementChargeProjection
VulkanKvLayerMovementAuthority::placement_charge() const {
  std::lock_guard lock(state_->mutex);
  return state_->unit.charge;
}
KvPhysicalPlacementUnitSpec
VulkanKvLayerMovementAuthority::placement_unit() const {
  std::lock_guard lock(state_->mutex);
  return state_->unit;
}
KvPhysicalPlacementIdentity
VulkanKvLayerMovementAuthority::placement_identity() const {
  // O(1) identity copy under the existing authority mutex. No charge vectors,
  // provider owners, allocation or GPU work are acquired by an identity query.
  std::lock_guard lock(state_->mutex);
  return state_->unit.identity;
}
std::shared_ptr<const CpuKvLayerProvider>
VulkanKvLayerMovementAuthority::cpu_provider() const noexcept {
  std::lock_guard lock(state_->mutex);
  return state_->provider;
}
std::shared_ptr<VulkanKvPageStorage>
VulkanKvLayerMovementAuthority::gpu_provider() const noexcept {
  std::lock_guard lock(state_->mutex);
  return state_->gpu_resident ? state_->source : nullptr;
}

struct PreparedVulkanKvLayerMovement::State {
  struct ResidentSnapshot {
    std::shared_ptr<VulkanKvLayerMovementAuthority::State> authority;
    KvPhysicalPlacementIdentity identity;
    std::shared_ptr<VulkanKvPageStorage> storage;
    VulkanKvPageStorage::PublishedExtent published_extent;
    std::shared_ptr<VulkanKvPromotionHeadroomClaim> prior_headroom;
    std::uint64_t prior_headroom_revision = 0;
    std::shared_ptr<VulkanKvPromotionHeadroomClaim> added_headroom;
    VulkanKvGrowthAllocationPlan desired_growth;
    int committed_tokens = 0;
    int projected_tokens = 0;
    int projected_page_count = 0;
    std::optional<VulkanKvPageStorage::PreparedGrowth> fixed_horizon;
    std::vector<KvPlacementResourceCharge> fixed_charges;
  };

  std::shared_ptr<VulkanKvLayerMovementAuthority::State> authority;
  KvPhysicalPlacementIdentity identity;
  int committed_tokens = 0;
  MovementDirection direction = MovementDirection::GpuToCpu;
  std::shared_ptr<const CpuKvLayerProvider> destination_cpu;
  std::shared_ptr<VulkanKvPageStorage> destination_gpu;
  std::shared_ptr<const CpuKvLayerProvider> source_cpu;
  std::vector<VulkanFutureDeviceAllocationReservation> destination_futures;
  std::shared_ptr<VulkanKvPromotionHeadroomClaim> candidate_headroom;
  std::vector<VulkanKvResidentGrowthInput> resident_bindings;
  std::vector<ResidentSnapshot> resident_units;
  VulkanKvGrowthAllocationPlan destination_charge;
  VulkanKvGrowthAllocationPlan candidate_growth_charge;
  std::vector<KvPlacementResourceCharge> fixed_destination_charges;
  int projected_tokens = 0;
  int projected_page_count = 0;
  std::shared_ptr<TensorStorage> staging;
  VulkanKvPageStorage::RetiredLayer retired_source;
  std::vector<PreparedVulkanTransfer> transfers;
  std::vector<PreparedVulkanTransfer *> transfer_refs;
  std::vector<vk::CommandBuffer> command_scratch;
  // Store adjacent logical bytes together when both endpoints agree. Sort
  // the remaining runs by GPU address to combine compatible transfers.
  struct Slice {
    std::shared_ptr<TensorStorage> gpu;
    std::size_t gpu_offset;
    std::shared_ptr<TensorStorage> host;
    std::size_t host_offset;
    std::size_t bytes;
  };
  struct Run {
    std::shared_ptr<TensorStorage> host;
    std::size_t begin;
    std::size_t end;
  };
  std::vector<Slice> slices;
  enum class Plane { Key, Value };
  std::array<std::optional<std::size_t>, 2> previous_plane_slice;
  std::vector<Run> runs;
  VulkanKvMovementTransferStatistics transfer_statistics;
  std::uint64_t settlement_microseconds = 0;
  std::size_t staged_bytes = 0;
  bool submitted = false;
  bool cancellation_requested = false;
  bool settled = false;
  bool authority_released = false;

  void retain_plane_slice(Plane plane, const VulkanDeviceBuffer &gpu,
                          std::size_t gpu_offset, const std::shared_ptr<TensorStorage> &host,
                          std::size_t host_offset, std::size_t bytes) {
    if (!bytes)
      return;
    if (gpu_offset > gpu.size() || bytes > gpu.size() - gpu_offset ||
        host_offset > host->capacity_bytes() || bytes > host->capacity_bytes() - host_offset)
      throw std::invalid_argument("KV movement slice exceeds its storage");
    staged_bytes = checked_add(staged_bytes, bytes, "KV movement payload overflows");
    auto &index = previous_plane_slice[static_cast<std::size_t>(plane)];
    if (index) {
      auto &previous = slices[*index];
      if (previous.gpu->vulkan_buffer().storage_identity() == gpu.storage_identity() &&
          previous.host == host && previous.gpu_offset + previous.bytes == gpu_offset &&
          previous.host_offset + previous.bytes == host_offset) {
        previous.bytes += bytes;
        return;
      }
    }
    auto storage = TensorStorage::make_vulkan(
        authority->runtime->place(), TensorMemoryKind::GpuDeviceLocal, gpu);
    (void)storage->vulkan_descriptor_info(gpu_offset, bytes);
    index = slices.size();
    slices.push_back({std::move(storage), gpu_offset, host, host_offset, bytes});
  }

  void retain_published_planes(const VulkanKvPageStorage &gpu,
                               const std::shared_ptr<TensorStorage> &host,
                               std::size_t key_base, std::size_t value_base) {
    const int layer = identity.storage_layer;
    const int page_tokens = gpu.config().tokens_per_page;
    const auto layout = gpu.config().token_layout(layer);
    const auto full_page = layout.prefix(page_tokens);
    const int live = ceil_div_tokens_to_pages(committed_tokens, page_tokens);
    for (int index = 0; index < live;) {
      const auto run = gpu.published_run(layer, index);
      const auto &page = *run.first;
      const auto &block = *page.block;
      if (block.runtime_identity != authority->runtime->runtime_identity() ||
          block.device_identity != authority->runtime->physical_device_identity() ||
          page.key_size_bytes != full_page.keys || page.value_size_bytes != full_page.values)
        throw std::logic_error("KV movement run geometry changed");
      const bool dense = block.key_page_stride_bytes == full_page.keys &&
                         block.value_page_stride_bytes == full_page.values;
      const auto references = dense ? std::min(run.references, live - index) : 1;
      const auto begin = static_cast<std::size_t>(index) * page_tokens;
      const auto tokens = std::min(static_cast<std::size_t>(references) * page_tokens,
                                   static_cast<std::size_t>(committed_tokens) - begin);
      const auto bytes = layout.prefix(tokens);
      const auto offset = layout.prefix(begin);
      retain_plane_slice(Plane::Key, block.keys, page.key_offset_bytes, host,
                         key_base + offset.keys, bytes.keys);
      retain_plane_slice(Plane::Value, block.values, page.value_offset_bytes, host,
                         value_base + offset.values, bytes.values);
      index += references;
    }
  }

  template <class MakeTransfer>
  void prepare_contiguous_transfers(std::size_t expected_bytes,
                                    MakeTransfer make_transfer) {
    if (staged_bytes != expected_bytes ||
        (staged_bytes &&
         (!staging || staged_bytes > staging->capacity_bytes())))
      throw std::logic_error("KV movement staging lost payload bytes");
    // O(R log R) for R endpoint runs, before submission. Physical identity and
    // exact adjacency are essential: foreign holes must never enter a copy.
    std::sort(slices.begin(), slices.end(), [](const Slice &a, const Slice &b) {
      const auto ab = a.gpu->vulkan_buffer().buffer();
      const auto bb = b.gpu->vulkan_buffer().buffer();
      if (ab != bb)
        return std::less<vk::Buffer>{}(ab, bb);
      return a.gpu->vulkan_base_offset_bytes() + a.gpu_offset <
             b.gpu->vulkan_base_offset_bytes() + b.gpu_offset;
    });
    std::size_t stage_offset = 0;
    for (std::size_t begin = 0; begin < slices.size();) {
      const auto &first = slices[begin];
      auto bytes = first.bytes;
      auto end = begin + 1;
      const auto physical_begin =
          first.gpu->vulkan_base_offset_bytes() + first.gpu_offset;
      while (end < slices.size()) {
        const auto &next = slices[end];
        if (next.gpu->vulkan_buffer().buffer() !=
                first.gpu->vulkan_buffer().buffer() ||
            next.gpu->vulkan_base_offset_bytes() + next.gpu_offset !=
                physical_begin + bytes ||
            next.bytes > first.gpu->capacity_bytes() - first.gpu_offset - bytes)
          break;
        bytes = checked_add(bytes, next.bytes, "KV contiguous range overflows");
        ++end;
      }
      // Most histories already have matching contiguous host views. Borrow
      // them directly when host and device order agree.
      bool contiguous_host = true;
      std::size_t host_bytes = 0;
      for (auto index = begin; index < end; ++index) {
        const auto &slice = slices[index];
        if (slice.host != first.host ||
            slice.host_offset != first.host_offset + host_bytes) {
          contiguous_host = false;
          break;
        }
        host_bytes += slice.bytes;
      }
      auto host = contiguous_host ? first.host
                                  : TensorStorage::make_host_for_overwrite(
                                        Place::local_cpu(),
                                        TensorMemoryKind::HostPageable, bytes);
      const auto host_offset = contiguous_host ? first.host_offset : 0;
      const bool demotion = direction == MovementDirection::GpuToCpu;
      transfers.push_back(
          make_transfer(demotion ? first.gpu : host,
                        demotion ? first.gpu_offset : host_offset,
                        demotion ? host : first.gpu,
                        demotion ? host_offset : first.gpu_offset, bytes,
                        staging, stage_offset, identity.physical_owner,
                        static_cast<std::uint64_t>(transfers.size() + 1)));
      if (!contiguous_host)
        runs.push_back({std::move(host), begin, end});
      stage_offset =
          checked_add(stage_offset, bytes, "KV staging offset overflows");
      begin = end;
    }
    command_scratch.reserve(transfers.size());
    transfer_refs.reserve(transfers.size());
    // One fence follows all commands, and every endpoint is prepared before
    // the first copy. Cancellation still drains that complete submitted batch.
    if (!transfers.empty())
      transfers.back().reserve_batch_completion_fence();
  }

  // Host layout translation belongs to movement, while the canonical transfer
  // owner alone maps staging and manages GPU commands and completion. Gather
  // before submit; scatter only after the complete successful layer settles.
  void copy_host_runs(bool gather) {
    for (const auto &run : runs) {
      std::size_t offset = 0;
      for (auto index = run.begin; index < run.end; ++index) {
        const auto &slice = slices[index];
        auto *packed = run.host->host_ptr() + offset;
        auto *logical = slice.host->host_ptr() + slice.host_offset;
        std::memcpy(gather ? packed : logical, gather ? logical : packed,
                    slice.bytes);
        offset += slice.bytes;
        transfer_statistics.host_layout_copy_bytes += slice.bytes;
      }
    }
  }

  void record_staging_host_access(std::size_t count) noexcept {
    transfer_statistics.staging_host_accesses += count;
    if (!staging->vulkan_buffer().persistent_mapped_data())
      transfer_statistics.staging_maps += count;
  }

  void record_submitted_batch(std::span<PreparedVulkanTransfer *> batch) {
    // prepare_contiguous_transfers already checked the sum across every batch
    // before any submission; accounting after submit must not throw.
    std::size_t submitted = 0;
    for (const auto *transfer : batch)
      submitted += transfer->staging_size_bytes();
    transfer_statistics.copy_commands += batch.size();
    transfer_statistics.copy_regions += batch.size();
    transfer_statistics.transfer_bytes += submitted;
    ++transfer_statistics.queue_submissions;
    if (direction == MovementDirection::GpuToCpu)
      transfer_statistics.compute_to_transfer_barriers += batch.size();
    else
      record_staging_host_access(batch.size());
    auto &metrics = authority->runtime->instrumentation();
    auto &bytes = direction == MovementDirection::GpuToCpu
                      ? metrics.kv_demotion_bytes
                      : metrics.kv_promotion_bytes;
    bytes.fetch_add(submitted, std::memory_order_relaxed);
  }

  void release_authority() noexcept {
    if (authority_released || !authority)
      return;
    std::lock_guard lock(authority->mutex);
    if (!authority->moving)
      movement_fault();
    authority->moving = false;
    authority_released = true;
  }
};

namespace {

TensorHandle byte_handle(const std::shared_ptr<TensorStorage> &storage,
                         std::size_t offset, std::size_t bytes) {
  if (bytes % sizeof(float) != 0)
    throw std::invalid_argument("KV transfer is not Float32 aligned");
  return TensorHandle(
      TensorDesc::f32({static_cast<std::int64_t>(bytes / sizeof(float))}),
      storage, offset, bytes);
}

PreparedVulkanTransfer make_d2h_transfer(
    const std::shared_ptr<TensorStorage> &source, std::size_t source_offset,
    const std::shared_ptr<TensorStorage> &destination,
    std::size_t destination_offset, std::size_t bytes,
    const std::shared_ptr<TensorStorage> &staging, std::size_t staging_offset,
    std::uint64_t semantic_identity, std::uint64_t operation_identity) {
  const auto source_handle = byte_handle(source, source_offset, bytes);
  const auto destination_handle =
      byte_handle(destination, destination_offset, bytes);
  PhysicalBridgeContract contract{PhysicalBridgeKind::DeviceToHost,
                                  ServingExecutionDomain::Device,
                                  source->place(),
                                  PhysicalMemoryKind::DeviceLocal,
                                  ServingExecutionDomain::Cpu,
                                  Place::local_cpu(),
                                  PhysicalMemoryKind::HostPageable};
  PreparedVulkanTransferRequest request;
  request.bridge = {
      contract, make_exact_physical_storage_range(source_handle, 0, bytes),
      make_exact_physical_storage_range(destination_handle, 0, bytes)};
  request.source_storage = source;
  request.destination_storage = destination;
  request.semantic_identity = semantic_identity;
  request.operation_identity = operation_identity;
  request.staging_storage = staging;
  request.staging_offset_bytes = staging_offset;
  request.physical_binding =
      PreparedVulkanPhysicalBinding::BatchedCommandMember;
  request.committed_kv_page = true;
  return PreparedVulkanTransfer::prepare(std::move(request));
}

// Prepares one exact host-to-device slice while the shared staging and both
// provider lifetimes remain owned by the enclosing movement transaction.
PreparedVulkanTransfer make_h2d_transfer(
    const std::shared_ptr<TensorStorage> &source, std::size_t source_offset,
    const std::shared_ptr<TensorStorage> &destination,
    std::size_t destination_offset, std::size_t bytes,
    const std::shared_ptr<TensorStorage> &staging, std::size_t staging_offset,
    std::uint64_t semantic_identity, std::uint64_t operation_identity) {
  const auto source_handle = byte_handle(source, source_offset, bytes);
  const auto destination_handle =
      byte_handle(destination, destination_offset, bytes);
  PhysicalBridgeContract contract{PhysicalBridgeKind::HostToDevice,
                                  ServingExecutionDomain::Cpu,
                                  Place::local_cpu(),
                                  PhysicalMemoryKind::HostPageable,
                                  ServingExecutionDomain::Device,
                                  destination->place(),
                                  PhysicalMemoryKind::DeviceLocal};
  PreparedVulkanTransferRequest request;
  request.bridge = {
      contract, make_exact_physical_storage_range(source_handle, 0, bytes),
      make_exact_physical_storage_range(destination_handle, 0, bytes)};
  request.source_storage = source;
  request.destination_storage = destination;
  request.semantic_identity = semantic_identity;
  request.operation_identity = operation_identity;
  request.staging_storage = staging;
  request.staging_offset_bytes = staging_offset;
  request.physical_binding =
      PreparedVulkanPhysicalBinding::BatchedCommandMember;
  request.committed_kv_page = true;
  return PreparedVulkanTransfer::prepare(std::move(request));
}

// Reserves one plan without combining disjoint physical heaps. Keeping live
// destination credit separate from per-unit headroom lets later promotions
// account for already retained resident claims exactly once.
std::vector<VulkanFutureDeviceAllocationReservation>
reserve_growth_plan(const std::shared_ptr<VulkanRuntime> &runtime,
                    const VulkanKvGrowthAllocationPlan &plan) {
  std::vector<VulkanFutureDeviceAllocationReservation> futures;
  futures.reserve(VK_MAX_MEMORY_HEAPS);
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    const auto bytes = plan.bytes_by_heap[heap];
    if (!bytes)
      continue;
    auto future = runtime->try_reserve_device_local_future_bytes(bytes, heap);
    if (!future)
      throw VulkanAllocationCapacityExceeded(heap, bytes);
    futures.push_back(std::move(*future));
  }
  return futures;
}

// Commits a pre-reserved per-unit delta and releases any superseded excess.
// Preparation reserves vector capacity, so this publication step is
// allocation-free after every resident snapshot has been revalidated.
void publish_headroom_update(
    const std::shared_ptr<VulkanKvPromotionHeadroomClaim> &claim,
    VulkanKvPromotionHeadroomClaim &added,
    const VulkanKvGrowthAllocationPlan &desired, int committed_tokens,
    int projected_tokens, int projected_page_count) noexcept {
  for (auto &future : added.futures)
    claim->futures.push_back(std::move(future));
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    std::uint64_t retained = 0;
    for (const auto &future : claim->futures)
      if (future && future.heap_index() == heap) {
        const auto next = checked::try_add(retained, future.bytes());
        if (!next)
          movement_fault();
        retained = next.value();
      }
    if (retained < desired.bytes_by_heap[heap])
      movement_fault();
    auto excess = retained - desired.bytes_by_heap[heap];
    for (auto iterator = claim->futures.rbegin();
         iterator != claim->futures.rend() && excess; ++iterator) {
      if (!*iterator || iterator->heap_index() != heap)
        continue;
      const auto released = std::min(excess, iterator->bytes());
      iterator->shrink_to(iterator->bytes() - released);
      excess -= released;
    }
    if (excess)
      movement_fault();
  }
  claim->futures.erase(
      std::remove_if(claim->futures.begin(), claim->futures.end(),
                     [](const auto &future) { return !future; }),
      claim->futures.end());
  claim->charge = desired;
  claim->committed_tokens = committed_tokens;
  claim->projected_tokens = projected_tokens;
  claim->projected_page_count = projected_page_count;
  if (claim->revision == std::numeric_limits<std::uint64_t>::max())
    movement_fault();
  ++claim->revision;
}

// Publishes the KVR2.1 policy view that corresponds exactly to one resident's
// retained headroom. The caller holds every affected movement-authority mutex,
// so policy metadata and the capacity ledger become visible atomically.
void publish_resident_projection(VulkanKvLayerMovementAuthority::State &state,
                                 const VulkanKvGrowthAllocationPlan &desired,
                                 int projected_tokens,
                                 int projected_page_count) noexcept {
  state.unit.charge.projected_token_count = projected_tokens;
  state.unit.charge.projected_page_count = projected_page_count;
  for (auto &charge : state.unit.charge.resources) {
    const auto heap = charge.resource.physical_heap;
    if (heap >= VK_MAX_MEMORY_HEAPS)
      movement_fault();
    charge.projected_growth_charge_bytes = desired.bytes_by_heap[heap];
  }
}

} // namespace

PreparedVulkanKvLayerMovement
VulkanKvLayerMovementAuthority::prepare_gpu_to_cpu(
    const KvPhysicalPlacementIdentity &identity, int committed_tokens,
    std::size_t cpu_capacity_bytes, std::uint64_t staging_capacity_bytes,
    VulkanKvMovementStaging *staging,
    PreallocatedVulkanKvCpuDestination *destination) {
  std::unique_lock lock(state_->mutex);
  if (!same_identity(identity, state_->unit.identity))
    throw std::invalid_argument(
        "physical KV movement identity is stale or foreign");
  if (!state_->gpu_resident || state_->moving)
    throw std::logic_error(
        "physical KV movement is already active or complete");
  if (state_->active_readers)
    throw std::runtime_error("physical KV movement source is not quiescent");
  const auto required = requirements_for(*state_, committed_tokens);
  if (required.cpu_destination_bytes > cpu_capacity_bytes)
    throw std::length_error("CPU KV destination capacity is insufficient");
  if (destination && (!destination->storage_ ||
                      !same_identity(destination->identity_, identity) ||
                      destination->committed_tokens_ != committed_tokens ||
                      destination->bytes_ != required.cpu_destination_bytes))
    throw std::invalid_argument("preallocated CPU KV destination is stale");
  const auto staging_charge =
      staging ? staging->allocation_requirement(required.staging_payload_bytes)
                    .bytes
              : required.staging_allocation_bytes;
  if (staging_charge > staging_capacity_bytes)
    throw std::length_error("Vulkan KV staging capacity is insufficient");
  // Allocate the rollback owner after validation but before claiming the
  // authority. Once `moving` becomes true, every fallible step is guarded.
  auto prepared = std::make_unique<PreparedVulkanKvLayerMovement::State>();
  prepared->authority = state_;
  prepared->identity = identity;
  prepared->committed_tokens = committed_tokens;
  state_->moving = true;
  lock.unlock();

  try {
    const auto &config = state_->source->config();
    const auto layout = config.token_layout(identity.storage_layer);
    auto cpu = std::make_shared<CpuKvLayerProvider::State>();
    cpu->identity = identity;
    const auto generation =
        checked::try_add(identity.generation, std::uint64_t{1});
    if (!generation)
      throw std::overflow_error("KV provider generation overflows");
    cpu->identity.generation = generation.value();
    cpu->semantic_layers = state_->unit.consuming_semantic_layers;
    cpu->allocation_bytes = required.cpu_destination_bytes;
    cpu->storage =
        destination ? std::move(destination->storage_)
                    : make_cpu_destination_storage(required.cpu_destination_bytes, {});

    const auto &runtime = state_->runtime;
    if (!required.staging_payload_bytes) {
      // An allocated but unwritten prefix changes provider without a copy.
    } else if (staging) {
      prepared->staging =
          staging->allocate(runtime, required.staging_payload_bytes);
    } else {
      auto staging_buffer = runtime->create_buffer(
          required.staging_payload_bytes, vk::BufferUsageFlagBits::eTransferDst,
          vk::MemoryPropertyFlagBits::eHostVisible |
              vk::MemoryPropertyFlagBits::eHostCoherent,
          true);
      if (staging_buffer.allocation_size() != required.staging_allocation_bytes)
        throw std::runtime_error(
            "Vulkan KV staging allocation differs from its projection");
      prepared->staging = TensorStorage::make_vulkan(
          runtime->place(), TensorMemoryKind::GpuStaging,
          std::move(staging_buffer));
    }

    const auto page_count = state_->source->page_count();
    const auto planes = layout.prefix(checked_multiply(
        page_count, config.tokens_per_page, "CPU KV capacity overflows"));
    cpu->plane_capacity_pages = page_count;
    cpu->reference_count = static_cast<std::size_t>(page_count);
    cpu->committed_tokens = committed_tokens;
    if (page_count) {
      auto *base = cpu->storage->host_ptr();
      cpu->origin = movement_host_plane_origin(
          config, identity.storage_layer, base, base + planes.keys);
    }
    if (state_->source->published_extent(identity.storage_layer) != state_->published_extent)
      throw std::invalid_argument("physical KV source generation changed");
    prepared->retain_published_planes(*state_->source,
                                      cpu->storage, 0, planes.keys);
    prepared->destination_cpu = std::shared_ptr<const CpuKvLayerProvider>(
        new CpuKvLayerProvider(std::move(cpu)));
    prepared->prepare_contiguous_transfers(required.staging_payload_bytes,
                                           make_d2h_transfer);
    for (auto &transfer : prepared->transfers)
      prepared->transfer_refs.push_back(&transfer);
  } catch (...) {
    prepared->release_authority();
    throw;
  }
  return PreparedVulkanKvLayerMovement(std::move(prepared));
}

PreparedVulkanKvLayerMovement
VulkanKvLayerMovementAuthority::prepare_cpu_to_gpu(
    const KvPhysicalPlacementIdentity &identity, int committed_tokens,
    int promotion_horizon_tokens,
    std::span<const VulkanKvResidentGrowthInput> resident_units,
    std::uint64_t staging_capacity_bytes, VulkanKvMovementStaging *staging,
    bool preserve_predecessor_growth,
    std::shared_ptr<VulkanKvPageStorage> destination) {
  // Protect candidate and R resident frontiers through projection and claim
  // snapshot creation: per-config layer/demand scans plus O(P) retained-page
  // generation checks/copies, where P sums the resident pages. Existing nested
  // registry/runtime metadata locks may be acquired. Drop these state locks
  // before backing allocation, transfer construction, submission or settling.
  auto locks = lock_movement_states(state_, resident_units);
  if (!same_identity(identity, state_->unit.identity))
    throw std::invalid_argument(
        "physical KV movement identity is stale or foreign");
  if (state_->gpu_resident || state_->moving || !state_->provider)
    throw std::logic_error(
        "physical KV movement is already active or complete");
  if (state_->active_readers)
    throw std::runtime_error("physical KV movement source is not quiescent");
  const auto required = promotion_requirements_for(*state_, committed_tokens,
                                                   promotion_horizon_tokens,
                                                   resident_units, destination);
  const auto staging_charge =
      staging ? staging->allocation_requirement(required.staging_payload_bytes)
                    .bytes
              : required.staging_allocation_bytes;
  if (staging_charge > staging_capacity_bytes)
    throw std::length_error("Vulkan KV staging capacity is insufficient");
  auto prepared = std::make_unique<PreparedVulkanKvLayerMovement::State>();
  prepared->authority = state_;
  prepared->identity = identity;
  prepared->committed_tokens = committed_tokens;
  prepared->direction = MovementDirection::CpuToGpu;
  prepared->source_cpu = state_->provider;
  prepared->resident_bindings.assign(resident_units.begin(),
                                     resident_units.end());
  prepared->resident_units.reserve(resident_units.size());
  for (const auto &resident : resident_units) {
    auto &resident_state = *resident.authority;
    if (resident_state.headroom_claim &&
        resident_state.headroom_claim->revision ==
            std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("KV resident headroom revision overflows");
    const auto horizon = resident_state.source->token_horizon_page_count(
        resident_state.growth_token_base, promotion_horizon_tokens);
    VulkanKvPageStorage isolated_projection(
        resident_state.source->runtime(), resident_state.source->config(),
        resident_state.unit.identity.storage_layer,
        resident_state.source->fixed_buffers());
    auto desired =
        resident_state.source->fixed_buffers()
            ? VulkanKvGrowthAllocationPlan{}
            : isolated_projection.project_horizon_growth_allocation_plan_from(
                  resident_state.source->page_count(), horizon);
    auto added = std::make_shared<VulkanKvPromotionHeadroomClaim>();
    VulkanKvGrowthAllocationPlan credit;
    split_growth_plan(desired,
                      resident_state.headroom_claim
                          ? &resident_state.headroom_claim->charge
                          : nullptr,
                      credit, added->charge);
    if (resident_state.headroom_claim)
      resident_state.headroom_claim->futures.reserve(
          resident_state.headroom_claim->futures.size() + VK_MAX_MEMORY_HEAPS);
    const auto projected_tokens = checked::try_add(
        static_cast<std::size_t>(resident_state.growth_token_base),
        static_cast<std::size_t>(promotion_horizon_tokens));
    const auto narrowed_tokens =
        projected_tokens ? checked::try_narrow<int>(projected_tokens.value())
                         : checked::Result<int>::failure();
    if (!narrowed_tokens)
      throw std::overflow_error("Vulkan KV resident horizon exceeds int");
    added->committed_tokens = resident_state.growth_token_base;
    added->projected_tokens = narrowed_tokens.value();
    added->projected_page_count = horizon;
    prepared->resident_units.push_back(
        {resident.authority, resident_state.unit.identity,
         resident_state.source, resident_state.published_extent,
         resident_state.headroom_claim,
         resident_state.headroom_claim ? resident_state.headroom_claim->revision
                                       : 0,
         std::move(added), std::move(desired), resident_state.growth_token_base,
         narrowed_tokens.value(), horizon});
  }
  state_->moving = true;
  locks.clear();

  try {
    // The protected window was physically charged before publication. Direct
    // low-level users without a window retain their existing exact staging
    // allocation and capacity contract.
    if (!required.staging_payload_bytes) {
      // The existing publication transaction still owns the destination and
      // reserved horizon; an unwritten CPU prefix needs no transfer window.
    } else if (staging) {
      prepared->staging =
          staging->allocate(state_->runtime, required.staging_payload_bytes);
    } else {
      auto staging_buffer = state_->runtime->create_buffer(
          required.staging_payload_bytes, vk::BufferUsageFlagBits::eTransferSrc,
          vk::MemoryPropertyFlagBits::eHostVisible |
              vk::MemoryPropertyFlagBits::eHostCoherent,
          true);
      if (staging_buffer.allocation_size() != required.staging_allocation_bytes)
        throw std::runtime_error(
            "Vulkan KV staging allocation differs from its projection");
      prepared->staging = TensorStorage::make_vulkan(
          state_->runtime->place(), TensorMemoryKind::GpuStaging,
          std::move(staging_buffer));
    }

    prepared->destination_futures =
        reserve_growth_plan(state_->runtime, required.destination);
    prepared->candidate_headroom =
        std::make_shared<VulkanKvPromotionHeadroomClaim>();
    prepared->candidate_headroom->charge = required.candidate_growth;
    prepared->candidate_headroom->committed_tokens = state_->growth_token_base;
    prepared->candidate_headroom->projected_page_count =
        required.projected_page_count;
    prepared->candidate_headroom->revision = 1;
    prepared->candidate_headroom->futures =
        reserve_growth_plan(state_->runtime, required.candidate_growth);
    for (auto &resident : prepared->resident_units)
      resident.added_headroom->futures =
          reserve_growth_plan(state_->runtime, resident.added_headroom->charge);

    const bool preallocated = bool(destination);
    prepared->destination_gpu =
        destination
            ? std::move(destination)
            : std::make_shared<VulkanKvPageStorage>(
                  state_->runtime,
                  gpu_candidate_config(state_->config, identity.storage_layer),
                  identity.storage_layer, state_->source->fixed_buffers(),
                  state_->source->allocation_accounting());
    prepared->destination_charge = required.destination;
    prepared->candidate_growth_charge = required.candidate_growth;
    prepared->projected_page_count = required.projected_page_count;
    const auto projected_tokens =
        checked::try_add(static_cast<std::size_t>(state_->growth_token_base),
                         static_cast<std::size_t>(promotion_horizon_tokens));
    if (!projected_tokens)
      throw std::overflow_error("Vulkan KV promotion horizon overflows");
    const auto narrowed_tokens =
        checked::try_narrow<int>(projected_tokens.value());
    if (!narrowed_tokens)
      throw std::overflow_error("Vulkan KV promotion horizon exceeds int");
    prepared->projected_tokens = narrowed_tokens.value();
    prepared->candidate_headroom->projected_tokens = narrowed_tokens.value();
    // The compiled decode descriptor needs one contiguous physical prefix.
    // Claim the destination's complete bounded horizon before publishing its
    // current pages; allocating the current prefix first can fill scattered
    // holes and make the later reserved suffix unusable for that descriptor.
    if (prepared->destination_gpu->fixed_buffers() && !preallocated) {
      reserve_fixed_promotion_horizon(
          *prepared->destination_gpu, identity.storage_layer,
          required.projected_page_count, preserve_predecessor_growth);
    }
    // A CPU-first request may not have written or allocated a page yet.
    // Its GPU runway is reserved, but the logical extent stays empty until
    // the first ordinary request growth publishes pages.
    if (required.destination_page_count) {
      auto growth = prepared->destination_gpu->prepare_growth(
          required.destination_page_count, prepared->destination_futures);
      if (growth.added_allocation_bytes() != required.destination.total_bytes)
        throw std::runtime_error(
            "Vulkan KV destination allocation differs from its projection");
      prepared->destination_gpu->commit_growth(std::move(growth));
    }
    prepared->destination_futures.clear();
    if (prepared->destination_gpu->fixed_buffers()) {
      prepared->fixed_destination_charges =
          prepared->destination_gpu->retained_placement_charges(
              identity.storage_layer);
    }
    for (auto &resident : prepared->resident_units) {
      if (!resident.storage->fixed_buffers())
        continue;
      if (resident.projected_page_count > resident.storage->page_count())
        resident.fixed_horizon.emplace(resident.storage->prepare_fixed_horizon(
            resident.identity.storage_layer, resident.projected_page_count));
      resident.fixed_charges =
          resident.fixed_horizon
              ? resident.storage->retained_placement_charges(
                    resident.identity.storage_layer, &*resident.fixed_horizon)
              : resident.storage->layer_placement_charges(
                    resident.identity.storage_layer);
    }

    if (required.staging_payload_bytes) {
      const auto &source_state = *prepared->source_cpu->state_;
      const auto *host_base = source_state.storage->host_ptr();
      prepared->retain_published_planes(*prepared->destination_gpu,
          source_state.storage, source_state.origin.key_bytes - host_base,
          source_state.origin.value_bytes - host_base);
    }
    prepared->prepare_contiguous_transfers(required.staging_payload_bytes,
                                           make_h2d_transfer);
    for (auto &transfer : prepared->transfers)
      prepared->transfer_refs.push_back(&transfer);
  } catch (...) {
    prepared->release_authority();
    throw;
  }
  return PreparedVulkanKvLayerMovement(std::move(prepared));
}

PreparedVulkanKvLayerMovement::PreparedVulkanKvLayerMovement(
    std::unique_ptr<State> state) noexcept
    : state_(std::move(state)) {}
PreparedVulkanKvLayerMovement::PreparedVulkanKvLayerMovement() noexcept =
    default;
PreparedVulkanKvLayerMovement::PreparedVulkanKvLayerMovement(
    PreparedVulkanKvLayerMovement &&) noexcept = default;
PreparedVulkanKvLayerMovement &PreparedVulkanKvLayerMovement::operator=(
    PreparedVulkanKvLayerMovement &&other) noexcept {
  if (state_ && state_->submitted)
    movement_fault();
  if (state_)
    state_->release_authority();
  state_ = std::move(other.state_);
  return *this;
}
PreparedVulkanKvLayerMovement::~PreparedVulkanKvLayerMovement() {
  if (!state_)
    return;
  if (state_->submitted)
    movement_fault();
  state_->release_authority();
}
PreparedVulkanKvLayerMovement::operator bool() const noexcept {
  return static_cast<bool>(state_);
}
void PreparedVulkanKvLayerMovement::cancel() noexcept {
  if (!state_)
    return;
  for (auto &transfer : state_->transfers)
    transfer.request_cancel();
  state_->release_authority();
  state_.reset();
}
SubmittedVulkanKvLayerMovement PreparedVulkanKvLayerMovement::submit() {
  if (!state_ || state_->submitted)
    throw std::logic_error("KV movement preparation was already consumed");
  if (state_->direction == MovementDirection::CpuToGpu)
    state_->copy_host_runs(true);
  if (!state_->transfers.empty()) {
    if (PreparedVulkanTransfer::submit_batch(state_->transfer_refs,
                                             state_->command_scratch) !=
        PreparedVulkanTransferOutcome::Success)
      throw std::logic_error("KV movement was cancelled before submission");
    state_->record_submitted_batch(state_->transfer_refs);
  }
  state_->submitted = true;
  return SubmittedVulkanKvLayerMovement(std::move(state_));
}

SubmittedVulkanKvLayerMovement::SubmittedVulkanKvLayerMovement(
    std::unique_ptr<PreparedVulkanKvLayerMovement::State> state) noexcept
    : state_(std::move(state)) {}
SubmittedVulkanKvLayerMovement::SubmittedVulkanKvLayerMovement() noexcept =
    default;
SubmittedVulkanKvLayerMovement::SubmittedVulkanKvLayerMovement(
    SubmittedVulkanKvLayerMovement &&) noexcept = default;
SubmittedVulkanKvLayerMovement &SubmittedVulkanKvLayerMovement::operator=(
    SubmittedVulkanKvLayerMovement &&other) noexcept {
  if (state_ && !state_->settled)
    movement_fault();
  state_ = std::move(other.state_);
  return *this;
}
SubmittedVulkanKvLayerMovement::~SubmittedVulkanKvLayerMovement() {
  if (state_ && !state_->settled)
    movement_fault();
}
SubmittedVulkanKvLayerMovement::operator bool() const noexcept {
  return static_cast<bool>(state_);
}
void SubmittedVulkanKvLayerMovement::request_cancel() noexcept {
  if (!state_)
    return;
  state_->cancellation_requested = true;
  for (auto &transfer : state_->transfers)
    transfer.request_cancel();
}
SettledVulkanKvLayerMovement SubmittedVulkanKvLayerMovement::settle() {
  if (!state_ || state_->settled)
    throw std::logic_error("KV movement submission was already settled");
  const auto settlement_started = std::chrono::steady_clock::now();
  ExecutionDiagnosticTimingScope timing(
      state_->direction == MovementDirection::GpuToCpu
          ? ExecutionDiagnosticStage::KvDemotionSettlement
          : ExecutionDiagnosticStage::KvPromotionSettlement);
  bool cancelled = state_->cancellation_requested;
  if (!state_->transfers.empty()) {
    const auto outcome =
        PreparedVulkanTransfer::complete_submitted_batch(state_->transfer_refs);
    cancelled = cancelled || state_->cancellation_requested ||
                outcome == PreparedVulkanTransferOutcome::Cancelled;
    for (auto &transfer : state_->transfers) {
      if (transfer.state() == PreparedVulkanTransferState::Cancelled)
        continue;
      if (state_->direction == MovementDirection::GpuToCpu)
        state_->record_staging_host_access(1);
      auto completion = transfer.take_completion();
      if (!completion)
        movement_fault();
      completion.acknowledge();
    }
  }
  if (!cancelled && state_->direction == MovementDirection::GpuToCpu)
    state_->copy_host_runs(false);
  state_->settlement_microseconds =
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - settlement_started)
          .count();
  state_->settled = true;
  return SettledVulkanKvLayerMovement(std::move(state_), cancelled);
}

SettledVulkanKvLayerMovement::SettledVulkanKvLayerMovement(
    std::unique_ptr<PreparedVulkanKvLayerMovement::State> state,
    bool cancelled) noexcept
    : state_(std::move(state)), cancelled_(cancelled) {}
SettledVulkanKvLayerMovement::SettledVulkanKvLayerMovement() noexcept = default;
SettledVulkanKvLayerMovement::SettledVulkanKvLayerMovement(
    SettledVulkanKvLayerMovement &&) noexcept = default;
SettledVulkanKvLayerMovement &SettledVulkanKvLayerMovement::operator=(
    SettledVulkanKvLayerMovement &&other) noexcept {
  if (state_)
    state_->release_authority();
  state_ = std::move(other.state_);
  cancelled_ = other.cancelled_;
  return *this;
}
SettledVulkanKvLayerMovement::~SettledVulkanKvLayerMovement() {
  if (state_)
    state_->release_authority();
}
// Logical consumption and physical retirement are separate: a published
// worker-owned state has no remaining authority, even while it retains bytes.
SettledVulkanKvLayerMovement::operator bool() const noexcept {
  return state_ && !state_->authority_released;
}
bool SettledVulkanKvLayerMovement::cancelled() const {
  if (!*this)
    throw std::logic_error("KV movement settlement was already consumed");
  return cancelled_;
}
VulkanKvMovementTransferStatistics
SettledVulkanKvLayerMovement::transfer_statistics() const {
  if (!*this)
    throw std::logic_error("KV movement settlement was already consumed");
  return state_->transfer_statistics;
}
void SettledVulkanKvLayerMovement::release_transfer_backing() {
  if (!*this)
    throw std::logic_error("KV movement settlement was already consumed");
  state_->transfer_refs.clear();
  state_->transfers.clear();
  state_->runs.clear();
  state_->slices.clear();
  state_->staging.reset();
}

std::size_t SettledVulkanKvLayerMovement::transfer_batch_count() const {
  if (!*this)
    throw std::logic_error("KV movement settlement was already consumed");
  return state_->transfer_statistics.queue_submissions;
}
std::uint64_t SettledVulkanKvLayerMovement::settlement_microseconds() const {
  if (!*this)
    throw std::logic_error("KV movement settlement was already consumed");
  return state_->settlement_microseconds;
}
bool SettledVulkanKvLayerMovement::binds(
    const VulkanKvLayerMovementAuthority &authority) const noexcept {
  return static_cast<bool>(*this) && state_->authority == authority.state_;
}
std::shared_ptr<const CpuKvLayerProvider>
SettledVulkanKvLayerMovement::publish_cpu(bool retain_settled_resources) {
  if (!*this)
    throw std::logic_error("KV movement settlement was already published");
  if (cancelled_)
    throw std::logic_error("cancelled KV movement cannot publish");
  auto authority = state_->authority;
  std::lock_guard lock(authority->mutex);
  if (!authority->moving || !authority->gpu_resident ||
      !same_identity(authority->unit.identity, state_->identity) ||
      authority->provider)
    throw std::logic_error("KV demotion publication identity is stale");
  if (state_->direction != MovementDirection::GpuToCpu ||
      !state_->destination_cpu)
    throw std::logic_error("GPU promotion cannot publish a CPU provider");

  // The CPU provider and generation were realized before transfer.
  state_->retired_source = authority->source->retire_layer(
      state_->identity.storage_layer, authority->published_extent);
  authority->unit.identity = state_->destination_cpu->identity();
  authority->unit.current_domain = KvPageResidencyTier::Cpu;
  authority->provider = std::move(state_->destination_cpu);
  authority->gpu_resident = false;
  authority->moving = false;
  authority->headroom_claim.reset();
  state_->authority_released = true;
  auto provider = authority->provider;
  // The worker may retain source/transfer/staging owners across coordinator
  // acknowledgement. Logical publication has already been consumed above.
  if (!retain_settled_resources)
    state_.reset();
  return provider;
}

std::shared_ptr<VulkanKvPageStorage>
SettledVulkanKvLayerMovement::publish_gpu(bool retain_settled_resources) {
  if (!*this)
    throw std::logic_error("KV movement settlement was already published");
  if (cancelled_)
    throw std::logic_error("cancelled KV movement cannot publish");
  if (state_->direction != MovementDirection::CpuToGpu)
    throw std::logic_error("GPU demotion cannot publish a GPU provider");
  auto authority = state_->authority;
  auto locks = lock_movement_states(authority, state_->resident_bindings);
  if (!authority->moving || authority->gpu_resident ||
      !same_identity(authority->unit.identity, state_->identity) ||
      !authority->provider ||
      authority->provider.get() != state_->source_cpu.get())
    throw std::logic_error("KV promotion publication identity is stale");
  for (const auto &resident : state_->resident_units) {
    const auto &resident_state = *resident.authority;
    if (!resident_state.gpu_resident || resident_state.moving ||
        resident_state.provider ||
        !same_identity(resident_state.unit.identity, resident.identity) ||
        resident_state.source.get() != resident.storage.get() ||
        resident_state.growth_token_base != resident.committed_tokens ||
        resident_state.published_extent != resident.published_extent ||
        resident_state.headroom_claim.get() != resident.prior_headroom.get() ||
        (resident_state.headroom_claim &&
         resident_state.headroom_claim->revision !=
             resident.prior_headroom_revision) ||
        resident.storage->published_extent(resident.identity.storage_layer) != resident.published_extent)
      throw std::logic_error("KV promotion resident growth changed");
  }
  if (state_->identity.generation == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("KV provider generation overflows");

  auto replacement_identity = state_->identity;
  ++replacement_identity.generation;
  auto replacement = state_->destination_gpu;
  // Every resident snapshot and all fallible work are complete. Publish exact
  // per-unit headroom before the provider switch so no later promotion can
  // observe a GPU unit without its retained growth authority.
  for (auto &resident : state_->resident_units) {
    auto &resident_state = *resident.authority;
    if (resident.storage->fixed_buffers()) {
      if (resident.fixed_horizon)
        resident.storage->retain_fixed_horizon(
            std::move(*resident.fixed_horizon));
      else
        resident.storage->clear_fixed_horizon(resident.identity.storage_layer);
      resident.added_headroom->revision = resident.prior_headroom_revision + 1;
      resident_state.headroom_claim =
          resident.projected_page_count > resident.storage->page_count()
              ? resident.added_headroom
              : nullptr;
      resident_state.unit.charge.resources = std::move(resident.fixed_charges);
      resident_state.unit.charge.projected_token_count =
          resident.projected_tokens;
      resident_state.unit.charge.projected_page_count =
          resident.projected_page_count;
      continue;
    }
    if (resident.prior_headroom) {
      publish_headroom_update(
          resident.prior_headroom, *resident.added_headroom,
          resident.desired_growth, resident.committed_tokens,
          resident.projected_tokens, resident.projected_page_count);
      resident_state.headroom_claim = resident.desired_growth.total_bytes
                                          ? resident.prior_headroom
                                          : nullptr;
    } else {
      resident.added_headroom->charge = resident.desired_growth;
      resident.added_headroom->revision = 1;
      resident_state.headroom_claim = resident.desired_growth.total_bytes
                                          ? resident.added_headroom
                                          : nullptr;
    }
    publish_resident_projection(resident_state, resident.desired_growth,
                                resident.projected_tokens,
                                resident.projected_page_count);
  }
  authority->unit.identity = replacement_identity;
  authority->unit.current_domain = KvPageResidencyTier::Gpu;
  authority->unit.charge.retained_page_count = replacement->page_count();
  authority->unit.charge.projected_page_count = state_->projected_page_count;
  authority->unit.charge.projected_token_count = state_->projected_tokens;
  if (replacement->fixed_buffers())
    authority->unit.charge.resources =
        std::move(state_->fixed_destination_charges);
  else
    for (auto &charge : authority->unit.charge.resources) {
      const auto heap = charge.resource.physical_heap;
      if (heap >= VK_MAX_MEMORY_HEAPS)
        movement_fault();
      charge.actual_allocator_charge_bytes =
          state_->destination_charge.bytes_by_heap[heap];
      charge.projected_growth_charge_bytes =
          state_->candidate_growth_charge.bytes_by_heap[heap];
    }
  authority->source = replacement;
  authority->published_extent = replacement->published_extent(replacement_identity.storage_layer);
  authority->provider.reset();
  authority->headroom_claim =
      (state_->candidate_headroom->charge.total_bytes ||
       (replacement->fixed_buffers() &&
        state_->projected_page_count > replacement->page_count()))
          ? std::move(state_->candidate_headroom)
          : nullptr;
  authority->committed_tokens = state_->committed_tokens;
  authority->gpu_resident = true;
  authority->moving = false;
  state_->authority_released = true;
  // source_cpu and transfer owners can be large; leave their final destruction
  // to the original worker after metadata publication when requested.
  if (!retain_settled_resources)
    state_.reset();
  return replacement;
}

} // namespace vulformer

#endif
