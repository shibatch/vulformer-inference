#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/physical_attention_bridge.hpp"
#include "core/checked/checked.hpp"
#include "core/diagnostic_record.hpp"
#include "core/process_fatal.hpp"
#include "vulkan_runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {
constexpr auto kBridgeDeviceUsage = vk::BufferUsageFlagBits::eStorageBuffer |
                                    vk::BufferUsageFlagBits::eTransferSrc |
                                    vk::BufferUsageFlagBits::eTransferDst;

constexpr auto kBridgeStagingUsage = vk::BufferUsageFlagBits::eTransferSrc |
                                     vk::BufferUsageFlagBits::eTransferDst;
constexpr auto kBridgeStagingProperties =
    vk::MemoryPropertyFlagBits::eHostVisible |
    vk::MemoryPropertyFlagBits::eHostCoherent;

using physical_attention_bridge_detail::bank_compact_slice;
using physical_attention_bridge_detail::bridge_invariant_fault;
using physical_attention_bridge_detail::checked_add;
using physical_attention_bridge_detail::checked_multiply;
using physical_attention_bridge_detail::semantic_slice;

} // namespace

struct PhysicalAttentionBridgeCohortPool::Impl
    : PhysicalAttentionBridgeBankInventory {
  explicit Impl(PhysicalAttentionBridgeCohortPool *owner)
      : backing_owner(owner) {}
  PhysicalAttentionBridgeCohortPool *backing_owner;
  std::shared_ptr<VulkanRuntime> runtime;
  std::shared_ptr<TensorStorage> device;
  std::shared_ptr<TensorStorage> staging;
  std::shared_ptr<VulkanInitializedBufferPool> transfer_arena;
  // Recover the original owner on service close. Re-importing a lease on
  // every restart would retain every preceding service's entire arena.
  std::shared_ptr<TensorStorage> imported_staging;
  PhysicalAttentionBridgeH2DPath h2d_path =
      PhysicalAttentionBridgeH2DPath::Staging;
  std::size_t non_coherent_atom_size = 1;
  std::vector<std::unique_ptr<PhysicalAttentionBridgeCohortPool>>
      program_segments;
};

VulkanBufferAllocationRequirement
PhysicalAttentionBridgeCohortPool::staging_device_allocation_requirement(
    const PhysicalAttentionBridgePoolLimits &limits,
    const VulkanRuntime &runtime) {
  return runtime.buffer_allocation_requirement(
      limits.device_bytes, kBridgeDeviceUsage,
      vk::MemoryPropertyFlagBits::eDeviceLocal);
}

std::size_t
PhysicalAttentionBridgeCohortPool::selected_device_heap_device_bytes(
    const PhysicalAttentionBridgePoolLimits &limits,
    const VulkanRuntime &runtime, PhysicalAttentionBridgeH2DMode mode) {
  if (!limits.device_bytes)
    return 0;
  const auto required = staging_device_allocation_requirement(limits, runtime);
  if (mode == PhysicalAttentionBridgeH2DMode::Staging &&
      required.heap_index != runtime.selected_device_local_heap_index())
    return 0;
  // The buffer's Vulkan size/usage requirement is independent of the memory
  // type eventually tried by the mapped path. Charge this heap for any mapped
  // candidate until its chosen memory type is known after acquisition.
  const auto bytes = checked::try_narrow<std::size_t>(required.bytes);
  if (!bytes)
    throw std::overflow_error("Vulkan bridge device heap charge overflows");
  return bytes.value();
}

std::size_t
PhysicalAttentionBridgeCohortPool::actual_selected_device_heap_device_bytes()
    const {
  const auto &device = impl_->device->vulkan_buffer();
  if (device.allocation_heap_index() !=
      impl_->runtime->selected_device_local_heap_index())
    return 0;
  const auto bytes = checked::try_narrow<std::size_t>(device.allocation_size());
  if (!bytes)
    throw std::overflow_error(
        "Vulkan bridge actual device heap charge overflows");
  return bytes.value();
}

VulkanBufferAllocationRequirement
PhysicalAttentionBridgeCohortPool::staging_allocation_requirement(
    const PhysicalAttentionBridgePoolLimits &limits,
    const VulkanRuntime &runtime) {
  return runtime.buffer_allocation_requirement(
      limits.staging_bytes, kBridgeStagingUsage, kBridgeStagingProperties);
}

PhysicalAttentionBridgeCohortPool::PhysicalAttentionBridgeCohortPool(
    PhysicalAttentionBridgePoolGeometry geometry,
    PhysicalAttentionBridgePoolLimits limits,
    std::shared_ptr<VulkanRuntime> runtime,
    PhysicalAttentionBridgeH2DMode h2d_mode,
    std::shared_ptr<TensorStorage> device_backing,
    std::shared_ptr<TensorStorage> transfer_staging)
    : impl_(std::make_unique<Impl>(this)) {
  if (!runtime)
    throw std::invalid_argument("physical attention bridge runtime is absent");
  const auto required = impl_->configure(geometry, limits);
  impl_->runtime = std::move(runtime);
  const auto usage = kBridgeDeviceUsage;
  impl_->non_coherent_atom_size =
      static_cast<std::size_t>(std::max<std::uint64_t>(
          impl_->runtime->capability_snapshot().non_coherent_atom_size, 1));
  const auto direct_layout_compatible =
      geometry.semantic_alignment_bytes % impl_->non_coherent_atom_size == 0 &&
      geometry.row_stride_alignment_bytes % impl_->non_coherent_atom_size ==
          0 &&
      impl_->bank_stride % impl_->non_coherent_atom_size == 0;
  if (device_backing) {
    if (!device_backing->is_vulkan_storage() ||
        device_backing->place() != impl_->runtime->place() ||
        device_backing->vulkan_buffer().runtime() != impl_->runtime ||
        (device_backing->vulkan_buffer().usage() & usage) != usage ||
        device_backing->vulkan_base_offset_bytes() %
            geometry.semantic_alignment_bytes ||
        device_backing->capacity_bytes() < required.device_bytes)
      throw std::invalid_argument("invalid pooled attention bridge backing");
    const auto &buffer = device_backing->vulkan_buffer();
    if (h2d_mode != PhysicalAttentionBridgeH2DMode::Staging &&
        device_backing->memory_kind() == TensorMemoryKind::GpuHostVisible &&
        buffer.persistently_mapped() &&
        (buffer.memory_properties() & vk::MemoryPropertyFlagBits::eDeviceLocal) &&
        (direct_layout_compatible ||
         (buffer.memory_properties() & vk::MemoryPropertyFlagBits::eHostCoherent)))
      impl_->h2d_path = PhysicalAttentionBridgeH2DPath::MappedDeviceLocal;
    else if (h2d_mode == PhysicalAttentionBridgeH2DMode::DirectRequired)
      throw std::invalid_argument("direct bridge requires mapped local backing");
    impl_->device = std::move(device_backing);
  }
  if (!impl_->device && h2d_mode != PhysicalAttentionBridgeH2DMode::Staging &&
      !impl_->runtime->serving_pool(usage, vk::MemoryPropertyFlagBits::eDeviceLocal)) {
    try {
      const VulkanMemoryTypePreference coherent{
          vk::MemoryPropertyFlagBits::eDeviceLocal |
              vk::MemoryPropertyFlagBits::eHostVisible |
              vk::MemoryPropertyFlagBits::eHostCoherent,
          {}};
      const VulkanMemoryTypePreference non_coherent{
          vk::MemoryPropertyFlagBits::eDeviceLocal |
              vk::MemoryPropertyFlagBits::eHostVisible,
          vk::MemoryPropertyFlagBits::eHostCoherent};
      const std::array coherent_only{coherent};
      const std::array coherent_then_noncoherent{coherent, non_coherent};
      const std::span<const VulkanMemoryTypePreference> preferences =
          direct_layout_compatible
              ? std::span<const VulkanMemoryTypePreference>(
                    coherent_then_noncoherent)
              : std::span<const VulkanMemoryTypePreference>(coherent_only);
      auto buffer = impl_->runtime->create_buffer_with_memory_type_preferences(
          required.device_bytes, usage, preferences,
          VulkanBufferMappingMode::Persistent);
      if (!buffer.persistently_mapped())
        throw std::runtime_error(
            "mapped device-local attention bridge did not remain mapped");
      impl_->device = TensorStorage::make_vulkan(
          impl_->runtime->place(), TensorMemoryKind::GpuHostVisible,
          std::move(buffer));
      impl_->h2d_path = PhysicalAttentionBridgeH2DPath::MappedDeviceLocal;
    } catch (...) {
      if (h2d_mode == PhysicalAttentionBridgeH2DMode::DirectRequired)
        throw std::runtime_error(
            "mapped device-local attention bridge is unavailable after "
            "exhausting compatible memory types");
    }
  }
  if (!impl_->device) {
    if (h2d_mode == PhysicalAttentionBridgeH2DMode::DirectRequired)
      throw std::runtime_error(
          "mapped device-local attention bridge is unavailable after "
          "exhausting compatible memory types");
    try {
      impl_->device = TensorStorage::serving_storage(
          *impl_->runtime, TensorMemoryKind::GpuDeviceLocal, required.device_bytes, usage,
          vk::MemoryPropertyFlagBits::eDeviceLocal);
    } catch (const VulkanAllocationCapacityExceeded &) {
      emit_diagnostic_printf(
          "ATTENTION_BRIDGE_SETUP severity=warning runtime=%llu phase=device_capacity "
          "banks=%zu rows=%zu members=%zu required_bytes=%zu\n",
          static_cast<unsigned long long>(impl_->runtime->runtime_identity()),
          limits.banks, geometry.maximum_rows_per_cohort,
          geometry.maximum_members_per_cohort, required.device_bytes);
      throw;
    }
  }
  if (transfer_staging) {
    if (!transfer_staging->is_vulkan_storage() ||
        transfer_staging->vulkan_buffer().runtime() != impl_->runtime ||
        transfer_staging->capacity_bytes() < required.staging_bytes ||
        (transfer_staging->vulkan_buffer().usage() & kBridgeStagingUsage) != kBridgeStagingUsage ||
        (transfer_staging->vulkan_buffer().memory_properties() & kBridgeStagingProperties) !=
            kBridgeStagingProperties)
      throw std::invalid_argument("invalid attention bridge transfer backing");
    impl_->staging = std::move(transfer_staging);
  } else {
    impl_->staging = TensorStorage::serving_storage(
        *impl_->runtime, TensorMemoryKind::GpuStaging, required.staging_bytes,
        kBridgeStagingUsage, kBridgeStagingProperties);
  }
  impl_->allocate_metadata();
}

PhysicalAttentionBridgeCohortPool::~PhysicalAttentionBridgeCohortPool() {
  if (impl_ && impl_->live != 0)
    bridge_invariant_fault();
}

PhysicalAttentionBridgeCohortAuthority
PhysicalAttentionBridgeCohortPool::acquire(
    std::size_t query_width, std::size_t kv_width,
    std::span<const PhysicalAttentionBridgeMemberSpec> members, SourceLocation caller) {
  return acquire({query_width, kv_width, kv_width, query_width}, members, caller);
}

PhysicalAttentionBridgeCohortAuthority
PhysicalAttentionBridgeCohortPool::acquire(
    PhysicalAttentionBridgeWidths widths,
    std::span<const PhysicalAttentionBridgeMemberSpec> members, SourceLocation caller) {
  auto authority = try_acquire(widths, members);
  if (!authority) {
    std::size_t rows = 0;
    for (const auto &member : members)
      rows += member.positions.size();
    throw_bank_occupied(rows, caller);
  }
  return std::move(*authority);
}

std::optional<PhysicalAttentionBridgeCohortAuthority>
PhysicalAttentionBridgeCohortPool::try_acquire(
    PhysicalAttentionBridgeWidths widths,
    std::span<const PhysicalAttentionBridgeMemberSpec> members) {
  if (members.empty() ||
      members.size() > impl_->geometry.maximum_members_per_cohort)
    throw std::invalid_argument("invalid physical attention bridge cohort");
  std::size_t rows = 0;
  for (const auto &member : members) {
    if (!member.request || !member.request_epoch || member.positions.empty() ||
        member.positions.size() >
            impl_->geometry.maximum_rows_per_cohort - rows)
      throw std::invalid_argument("invalid physical attention bridge member");
    rows += member.positions.size();
  }
  const auto bank_token = impl_->try_acquire_bank(
      widths, rows, PhysicalAttentionBridgeBankState::PreProducing);
  if (!bank_token)
    return std::nullopt;
  auto *found = &impl_->bank(*bank_token);
  found->member_count = members.size();
  std::size_t row_begin = 0;
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &source = members[index];
    PhysicalAttentionBridgeMemberToken token{*bank_token,
                                             index,
                                             source.request,
                                             source.request_epoch,
                                             source.unit,
                                             source.layer,
                                             row_begin,
                                             source.positions.size(),
                                             source.positions.front()};
    found->members[index] = {token, false, false, false, false, false};
    found->public_members[index] = token;
    std::copy(source.positions.begin(), source.positions.end(),
              impl_->positions.begin() +
                  static_cast<std::ptrdiff_t>(found->row_base + row_begin));
    row_begin += source.positions.size();
  }
  return PhysicalAttentionBridgeCohortAuthority(this, *bank_token);
}

[[noreturn]] void
PhysicalAttentionBridgeCohortPool::throw_bank_occupied(
    std::size_t rows, SourceLocation caller) const {
  emit_diagnostic_printf(
      "physical attention bridge occupied: runtime=%llu banks=%zu "
      "live=%zu requested_rows=%zu\n",
      static_cast<unsigned long long>(impl_->runtime->runtime_identity()),
      impl_->banks.size(), impl_->live, rows);
  for (std::size_t index = 0; index < impl_->banks.size(); ++index) {
    const auto &bank = impl_->banks[index];
    const auto *member = bank.member_count ? &bank.members.front() : nullptr;
    emit_diagnostic_printf(
        "  bank=%zu state=%d generation=%llu members=%zu "
        "request=%llu epoch=%llu unit=%llu layer=%zu released=%d\n",
        index, static_cast<int>(bank.state),
        static_cast<unsigned long long>(bank.generation), bank.member_count,
        static_cast<unsigned long long>(member ? member->token.request : 0),
        static_cast<unsigned long long>(member ? member->token.request_epoch
                                               : 0),
        static_cast<unsigned long long>(member ? member->token.unit : 0),
        member ? member->token.layer : 0, member && member->released ? 1 : 0);
  }
  throw std::length_error("physical attention bridge banks are occupied at " +
                          std::string(caller.file_name()) + ":" + std::to_string(caller.line()) +
                          " in " + caller.function_name());
}

PhysicalAttentionBridgeProgramLease
PhysicalAttentionBridgeCohortPool::acquire_program(
    PhysicalAttentionBridgeWidths widths, std::size_t rows, SourceLocation caller) {
  auto lease = impl_->try_acquire_program(widths, rows);
  if (!lease)
    throw_bank_occupied(rows, caller);
  // Every native inventory is an Impl with its original backing owner.
  // Shared selection can choose a child without remapping its token or views.
  auto *owner = static_cast<const Impl *>(&lease->inventory())->backing_owner;
  return PhysicalAttentionBridgeProgramLease(owner, std::move(*lease));
}

// Called at the existing stopped slot-group boundary. The new owner already
// allocated its declared buffers; only schema checks and host publication
// occur here. A program's lease retains the child owner, not a remapped token.
void PhysicalAttentionBridgeCohortPool::prepare_program_segment_append(
    const PhysicalAttentionBridgeCohortPool &segment) {
  if (!segment.impl_->is_unused_program_segment())
    throw std::invalid_argument("bridge program segment is not unused");
  if (segment.impl_->runtime != impl_->runtime)
    throw std::invalid_argument("bridge program segment layout differs");
  impl_->prepare_program_segment_append(*segment.impl_);
  impl_->program_segments.reserve(
      checked_add(impl_->program_segments.size(), std::size_t{1},
                  "bridge program segment inventory overflows"));
}

// Only adoption exposes the new bank owner. Existing leases retain their
// original child and buffer identities; no bank state is copied or remapped.
void PhysicalAttentionBridgeCohortPool::append_program_segment(
    std::unique_ptr<PhysicalAttentionBridgeCohortPool> &&segment) {
  if (!segment)
    throw std::invalid_argument("bridge program segment is not unused");
  prepare_program_segment_append(*segment);
  impl_->append_program_segment(*segment->impl_);
  impl_->program_segments.push_back(std::move(segment));
}

bool PhysicalAttentionBridgeCohortPool::can_remove_last_program_segment()
    const noexcept {
  return impl_->can_remove_last_program_segment();
}

// The caller releases returned GPU/staging storage outside its metadata lock.
std::unique_ptr<PhysicalAttentionBridgeCohortPool>
PhysicalAttentionBridgeCohortPool::remove_last_program_segment() {
  if (!can_remove_last_program_segment())
    throw std::logic_error("bridge program tail still owns readers");
  auto &inventory = impl_->remove_last_program_segment();
  auto segment = std::move(impl_->program_segments.back());
  if (&inventory != segment->impl_.get())
    process_fatal_invariant(
        "bridge program tail backing differs from its inventory");
  impl_->program_segments.pop_back();
  return segment;
}

std::size_t
PhysicalAttentionBridgeCohortPool::program_capacity() const noexcept {
  return impl_->program_capacity();
}

std::size_t
PhysicalAttentionBridgeCohortPool::program_capacity_in_use() const noexcept {
  return impl_->program_capacity_in_use();
}

bool PhysicalAttentionBridgeCohortPool::can_reserve_evaluation(
    bool publication, bool program) const noexcept {
  // Only the root pool supplies indexed publication banks. Program banks can
  // come from any appended segment or the remaining root banks.
  // Under the caller's backend mutex the two totals walk the appended segments
  // in O(segments), reading counters without allocating or waiting on the GPU.
  return (!publication || live_banks() < capacity()) &&
         program_capacity() - program_capacity_in_use() >=
             static_cast<std::size_t>(publication) + static_cast<std::size_t>(program);
}

std::size_t
PhysicalAttentionBridgeCohortPool::program_high_water_banks() const noexcept {
  return impl_->program_high_water_banks();
}

std::size_t PhysicalAttentionBridgeCohortPool::capacity() const noexcept {
  return impl_->capacity();
}

std::size_t PhysicalAttentionBridgeCohortPool::live_banks() const noexcept {
  return impl_->live_banks();
}

std::size_t
PhysicalAttentionBridgeCohortPool::high_water_banks() const noexcept {
  return impl_->high_water_banks();
}

std::size_t PhysicalAttentionBridgeCohortPool::capacity_waits() const noexcept {
  return impl_->capacity_waits();
}

std::size_t PhysicalAttentionBridgeCohortPool::state_count(
    PhysicalAttentionBridgeBankState state) const noexcept {
  return impl_->state_count(state);
}

std::uint64_t
PhysicalAttentionBridgeCohortPool::device_storage_identity() const noexcept {
  return impl_->device->vulkan_buffer().storage_identity();
}

const VulkanDeviceBuffer &
PhysicalAttentionBridgeCohortPool::device_buffer() const noexcept {
  return impl_->device->vulkan_buffer();
}

const std::shared_ptr<TensorStorage> &
PhysicalAttentionBridgeCohortPool::device_backing() const noexcept {
  return impl_->device;
}

std::uint64_t
PhysicalAttentionBridgeCohortPool::staging_storage_identity() const noexcept {
  return impl_->staging->vulkan_buffer().storage_identity();
}

std::shared_ptr<TensorStorage> PhysicalAttentionBridgeCohortPool::idle_staging_backing() const {
  if (program_capacity_in_use())
    return {};
  return impl_->staging;
}

void PhysicalAttentionBridgeCohortPool::bind_startup_transfer_arena(
    std::shared_ptr<VulkanInitializedBufferPool> arena) {
  if (!arena || impl_->transfer_arena || program_capacity_in_use())
    throw std::logic_error("attention transfer arena must bind at startup");
  auto &backing = impl_->staging;
  const auto bytes = backing->capacity_bytes();
  const auto index = arena->import_startup_backing({
      backing->vulkan_buffer(), backing->vulkan_base_offset_bytes(), bytes, backing});
  auto range = arena->try_acquire(index, bytes, impl_->geometry.semantic_alignment_bytes);
  if (!range)
    bridge_invariant_fault();
  impl_->imported_staging = backing;
  backing = TensorStorage::make_vulkan(impl_->runtime->place(), TensorMemoryKind::GpuStaging,
                                       std::move(*range));
  impl_->transfer_arena = std::move(arena);
}

void PhysicalAttentionBridgeCohortPool::release_transfer_arena() noexcept {
  if (!impl_->transfer_arena)
    return;
  if (program_capacity_in_use())
    bridge_invariant_fault();
  if (impl_->imported_staging)
    impl_->staging = std::move(impl_->imported_staging);
  impl_->transfer_arena.reset();
}

bool PhysicalAttentionBridgeCohortPool::uses_shared_transfer_arena() const noexcept {
  return bool(impl_->transfer_arena);
}

std::shared_ptr<TensorStorage>
PhysicalAttentionBridgeCohortPool::try_plan_transfer_staging(
    std::size_t bytes, const std::shared_ptr<VulkanInitializedBufferPool> &arena) const {
  if (bytes <= impl_->staging->capacity_bytes())
    return impl_->staging;
  const auto &source = impl_->transfer_arena ? impl_->transfer_arena : arena;
  if (source)
    if (auto range = source->try_acquire_compatible(
            bytes, impl_->geometry.semantic_alignment_bytes, kBridgeStagingUsage,
            kBridgeStagingProperties)) {
      if (range->buffer().runtime() != impl_->runtime)
        throw std::invalid_argument("attention transfer plan belongs to another runtime");
      return TensorStorage::make_vulkan(impl_->runtime->place(),
                                         TensorMemoryKind::GpuStaging, std::move(*range));
    }
  return {};
}

std::unique_ptr<PhysicalAttentionBridgeCohortPool>
PhysicalAttentionBridgeCohortPool::prepare_replacement(
    PhysicalAttentionBridgePoolGeometry geometry,
    PhysicalAttentionBridgePoolLimits limits,
    PhysicalAttentionBridgeH2DMode h2d_mode,
    std::shared_ptr<TensorStorage> device_backing,
    std::shared_ptr<TensorStorage> staging) const {
  if (program_capacity_in_use())
    throw std::logic_error("attention bridge replacement still has live banks");
  // The old standalone range stays owned until all devices publish. A
  // covering staging-mode range can serve the replacement at this boundary
  // without allocating another device-local buffer on a constrained heap.
  if (!device_backing &&
      (h2d_mode == PhysicalAttentionBridgeH2DMode::Auto ||
       (h2d_mode == PhysicalAttentionBridgeH2DMode::Staging) ==
           (impl_->h2d_path == PhysicalAttentionBridgeH2DPath::Staging)) &&
      impl_->device->capacity_bytes() >= limits.device_bytes &&
      geometry.semantic_alignment_bytes &&
      impl_->device->vulkan_base_offset_bytes() % geometry.semantic_alignment_bytes == 0)
    device_backing = impl_->device;
  if (!staging)
    staging = try_plan_transfer_staging(limits.staging_bytes);
  if (!staging && impl_->transfer_arena)
    throw std::length_error("shared attention transfer arena cannot cover the requested rows");
  try {
    auto replacement = std::make_unique<PhysicalAttentionBridgeCohortPool>(
        geometry, limits, impl_->runtime, h2d_mode, std::move(device_backing),
        std::move(staging));
    replacement->impl_->transfer_arena = impl_->transfer_arena;
    if (replacement->impl_->staging == impl_->staging)
      replacement->impl_->imported_staging = impl_->imported_staging;
    return replacement;
  } catch (const VulkanAllocationCapacityExceeded &) {
    emit_diagnostic_printf(
        "ATTENTION_BRIDGE_SETUP severity=warning runtime=%llu phase=replacement_capacity "
        "old_bytes=%zu requested_bytes=%zu\n",
        static_cast<unsigned long long>(impl_->runtime->runtime_identity()),
        impl_->device->capacity_bytes(), limits.device_bytes);
    throw;
  }
}

const PhysicalAttentionBridgePoolLimits &
PhysicalAttentionBridgeCohortPool::limits() const noexcept {
  return impl_->limits;
}

PhysicalAttentionBridgeH2DPath
PhysicalAttentionBridgeCohortPool::h2d_path() const noexcept {
  return impl_->h2d_path;
}

std::uint32_t PhysicalAttentionBridgeCohortPool::device_memory_property_flags()
    const noexcept {
  return static_cast<std::uint32_t>(
      impl_->device->vulkan_buffer().memory_properties());
}

std::size_t
PhysicalAttentionBridgeCohortPool::mapped_device_bytes() const noexcept {
  return impl_->h2d_path == PhysicalAttentionBridgeH2DPath::MappedDeviceLocal
             ? impl_->limits.device_bytes
             : 0;
}

std::size_t
PhysicalAttentionBridgeCohortPool::non_coherent_atom_size() const noexcept {
  return impl_->non_coherent_atom_size;
}

// The bank starts at an atom-aligned offset when noncoherent mapping is
// selected. Each compact Context row must independently end on that boundary;
// ordinary padded rows remain available for a narrower unaligned width.
bool PhysicalAttentionBridgeCohortPool::supports_compact_context_rows(
    std::size_t width) const {
  if (impl_->h2d_path == PhysicalAttentionBridgeH2DPath::Staging ||
      (impl_->device->vulkan_buffer().memory_properties() &
       vk::MemoryPropertyFlagBits::eHostCoherent))
    return true;
  return checked_multiply(width, sizeof(float),
                          "compact context row bytes overflow") %
             impl_->non_coherent_atom_size ==
         0;
}

PhysicalAttentionBridgeCohortAuthority::PhysicalAttentionBridgeCohortAuthority(
    PhysicalAttentionBridgeCohortPool *pool,
    PhysicalAttentionBridgeBankToken token) noexcept
    : pool_(pool), token_(token) {}

PhysicalAttentionBridgeCohortAuthority::PhysicalAttentionBridgeCohortAuthority(
    PhysicalAttentionBridgeCohortAuthority &&other) noexcept
    : pool_(std::exchange(other.pool_, nullptr)), token_(other.token_) {
  other.token_ = {};
}

PhysicalAttentionBridgeCohortAuthority &
PhysicalAttentionBridgeCohortAuthority::operator=(
    PhysicalAttentionBridgeCohortAuthority &&other) noexcept {
  if (this != &other) {
    if (pool_)
      bridge_invariant_fault();
    pool_ = std::exchange(other.pool_, nullptr);
    token_ = other.token_;
    other.token_ = {};
  }
  return *this;
}

PhysicalAttentionBridgeCohortAuthority::
    ~PhysicalAttentionBridgeCohortAuthority() {
  if (pool_)
    bridge_invariant_fault();
}

PhysicalAttentionBridgeCohortAuthority::operator bool() const noexcept {
  return pool_ != nullptr;
}

PhysicalAttentionBridgeBankToken
PhysicalAttentionBridgeCohortAuthority::token() const noexcept {
  return token_;
}

PhysicalAttentionBridgeBankSnapshot
PhysicalAttentionBridgeCohortAuthority::snapshot() const noexcept {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return {token_,
          bank.state,
          bank.layout,
          bank.member_count,
          bank.cpu_settled_members,
          bank.surviving_members,
          bank.released_members,
          pool_->impl_->device->vulkan_buffer().storage_identity(),
          pool_->impl_->staging->vulkan_buffer().storage_identity()};
}

std::span<const PhysicalAttentionBridgeMemberToken>
PhysicalAttentionBridgeCohortAuthority::members() const noexcept {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return {bank.public_members.data(), bank.member_count};
}

std::span<const int>
PhysicalAttentionBridgeCohortAuthority::positions() const noexcept {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return {pool_->impl_->positions.data() + bank.row_base, bank.row_count};
}

namespace {

TensorHandle bank_slice(const PhysicalAttentionBridgeLayout &layout,
                        const std::shared_ptr<TensorStorage> &storage,
                        PhysicalAttentionBridgeSemantic semantic,
                        std::size_t row_begin, std::size_t row_count) {
  const auto &slice = semantic_slice(layout, semantic);
  if (!row_count || row_begin > layout.rows ||
      row_count > layout.rows - row_begin)
    throw std::invalid_argument(
        "invalid physical attention bridge row slice: begin=" +
        std::to_string(row_begin) + " count=" + std::to_string(row_count) +
        " rows=" + std::to_string(layout.rows) +
        " semantic=" + std::to_string(static_cast<unsigned>(semantic)));
  const auto row_bytes = checked_multiply(
      slice.row_width, tensor_dtype_size(slice.dtype),
      "physical attention bridge row bytes overflow");
  const auto offset = checked_add(
      slice.offset_bytes,
      checked_multiply(row_begin, row_bytes,
                       "physical attention bridge row offset overflows"),
      "physical attention bridge row offset overflows");
  const auto bytes = checked_multiply(
      row_count, row_bytes, "physical attention bridge row size overflows");
  return TensorHandle(
      TensorDesc(slice.dtype, {static_cast<std::int64_t>(row_count),
                               static_cast<std::int64_t>(slice.row_width)}),
      storage, offset, bytes);
}

// Resolves the exact shared-storage range owned by one physical copy command.
TensorHandle bank_transfer_block(const PhysicalAttentionBridgeLayout &layout,
                                 const std::shared_ptr<TensorStorage> &storage,
                                 PhysicalAttentionBridgeTransferBlock block) {
  std::size_t offset = 0;
  std::size_t bytes = 0;
  TensorDType dtype = TensorDType::Float32;
  switch (block) {
  case PhysicalAttentionBridgeTransferBlock::Query:
    offset = layout.query.offset_bytes;
    bytes = layout.query.size_bytes;
    dtype = layout.query.dtype;
    break;
  case PhysicalAttentionBridgeTransferBlock::QueryKeyValue: {
    offset = layout.query.offset_bytes;
    const auto end = checked_add(layout.value.offset_bytes,
                                 layout.value.size_bytes,
                                 "physical attention transfer end overflows");
    if (end < offset)
      throw std::overflow_error("physical attention transfer range underflows");
    bytes = end - offset;
    dtype = layout.query.dtype;
    if (layout.key.dtype != dtype || layout.value.dtype != dtype)
      bridge_invariant_fault();
    break;
  }
  case PhysicalAttentionBridgeTransferBlock::Context:
    offset = layout.context.offset_bytes;
    bytes = layout.context.size_bytes;
    dtype = layout.context.dtype;
    break;
  }
  const auto element_bytes = tensor_dtype_size(dtype);
  if (!bytes || bytes % element_bytes != 0)
    throw std::invalid_argument("invalid physical attention transfer block");
  return TensorHandle(
      TensorDesc(dtype,
                 {static_cast<std::int64_t>(bytes / element_bytes)}),
      storage, offset, bytes);
}

} // namespace

TensorHandle PhysicalAttentionBridgeCohortAuthority::device_slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t row_begin,
    std::size_t row_count) const {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return bank_slice(bank.layout, pool_->impl_->device, semantic, row_begin,
                    row_count);
}

TensorHandle PhysicalAttentionBridgeCohortAuthority::device_compact_slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t row_width,
    std::size_t row_begin, std::size_t row_count) const {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return bank_compact_slice(bank.layout, pool_->impl_->device, semantic,
                            row_width, row_begin, row_count);
}

TensorHandle PhysicalAttentionBridgeCohortAuthority::staging_slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t row_begin,
    std::size_t row_count) const {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return bank_slice(bank.staging_layout, pool_->impl_->staging, semantic,
                    row_begin, row_count);
}

TensorHandle PhysicalAttentionBridgeCohortAuthority::device_transfer_block(
    PhysicalAttentionBridgeTransferBlock block) const {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return bank_transfer_block(bank.layout, pool_->impl_->device, block);
}

TensorHandle PhysicalAttentionBridgeCohortAuthority::staging_transfer_block(
    PhysicalAttentionBridgeTransferBlock block) const {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return bank_transfer_block(bank.staging_layout, pool_->impl_->staging, block);
}

void PhysicalAttentionBridgeCohortAuthority::mark_d2h_pending() noexcept {
  if (!pool_)
    bridge_invariant_fault();
  auto &bank = pool_->impl_->bank(token_);
  if (bank.state != PhysicalAttentionBridgeBankState::PreProducing)
    bridge_invariant_fault();
  bank.state = PhysicalAttentionBridgeBankState::D2HPending;
}

void PhysicalAttentionBridgeCohortAuthority::mark_cpu_attention() noexcept {
  if (!pool_)
    bridge_invariant_fault();
  auto &bank = pool_->impl_->bank(token_);
  if (bank.state != PhysicalAttentionBridgeBankState::D2HPending)
    bridge_invariant_fault();
  bank.state = PhysicalAttentionBridgeBankState::CpuAttention;
}

void PhysicalAttentionBridgeCohortAuthority::mark_member_cpu_settled(
    const PhysicalAttentionBridgeMemberToken &member,
    bool survives_attention) noexcept {
  if (!pool_)
    bridge_invariant_fault();
  auto &bank = pool_->impl_->bank(token_);
  if (bank.state != PhysicalAttentionBridgeBankState::CpuAttention)
    bridge_invariant_fault();
  auto &retained = pool_->impl_->member(member);
  if (retained.cpu_settled || retained.released)
    bridge_invariant_fault();
  retained.cpu_settled = true;
  retained.survives_attention = survives_attention;
  ++bank.cpu_settled_members;
  if (survives_attention)
    ++bank.surviving_members;
}

bool PhysicalAttentionBridgeCohortAuthority::cpu_settled() const noexcept {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return bank.cpu_settled_members == bank.member_count;
}

void PhysicalAttentionBridgeCohortAuthority::mark_member_h2d_pending(
    const PhysicalAttentionBridgeMemberToken &member) noexcept {
  if (!pool_)
    bridge_invariant_fault();
  auto &bank = pool_->impl_->bank(token_);
  if (bank.state != PhysicalAttentionBridgeBankState::CpuAttention)
    bridge_invariant_fault();
  auto &retained = pool_->impl_->member(member);
  if (!retained.cpu_settled || !retained.survives_attention ||
      retained.h2d_pending || retained.post_consuming || retained.released)
    bridge_invariant_fault();
  retained.h2d_pending = true;
}

void PhysicalAttentionBridgeCohortAuthority::mark_member_post_consuming(
    const PhysicalAttentionBridgeMemberToken &member) noexcept {
  if (!pool_)
    bridge_invariant_fault();
  auto &bank = pool_->impl_->bank(token_);
  if (bank.state != PhysicalAttentionBridgeBankState::CpuAttention)
    bridge_invariant_fault();
  auto &retained = pool_->impl_->member(member);
  if (!retained.cpu_settled || !retained.survives_attention ||
      !retained.h2d_pending || retained.post_consuming || retained.released)
    bridge_invariant_fault();
  retained.post_consuming = true;
}

void PhysicalAttentionBridgeCohortAuthority::mark_h2d_pending() noexcept {
  if (!pool_)
    bridge_invariant_fault();
  auto &bank = pool_->impl_->bank(token_);
  if (bank.state != PhysicalAttentionBridgeBankState::CpuAttention ||
      bank.cpu_settled_members != bank.member_count ||
      bank.surviving_members == 0)
    bridge_invariant_fault();
  for (std::size_t index = 0; index < bank.member_count; ++index) {
    auto &member = bank.members[index];
    if (member.survives_attention) {
      if (member.h2d_pending || member.post_consuming || member.released)
        bridge_invariant_fault();
      member.h2d_pending = true;
    }
  }
  bank.state = PhysicalAttentionBridgeBankState::H2DPending;
}

void PhysicalAttentionBridgeCohortAuthority::mark_post_consuming() noexcept {
  if (!pool_)
    bridge_invariant_fault();
  auto &bank = pool_->impl_->bank(token_);
  if (bank.state != PhysicalAttentionBridgeBankState::H2DPending)
    bridge_invariant_fault();
  for (std::size_t index = 0; index < bank.member_count; ++index) {
    auto &member = bank.members[index];
    if (member.survives_attention) {
      if (!member.h2d_pending || member.post_consuming || member.released)
        bridge_invariant_fault();
      member.post_consuming = true;
    }
  }
  bank.state = PhysicalAttentionBridgeBankState::PostConsuming;
}

void PhysicalAttentionBridgeCohortAuthority::relinquish_member(
    const PhysicalAttentionBridgeMemberToken &member) noexcept {
  if (!pool_)
    bridge_invariant_fault();
  auto &bank = pool_->impl_->bank(token_);
  if ((bank.state != PhysicalAttentionBridgeBankState::CpuAttention &&
       bank.state != PhysicalAttentionBridgeBankState::PostConsuming) ||
      member.bank.bank != token_.bank ||
      member.bank.generation != token_.generation ||
      member.member >= bank.member_count)
    bridge_invariant_fault();
  auto &retained = pool_->impl_->member(member);
  if (!retained.cpu_settled || retained.released ||
      (retained.survives_attention && !retained.post_consuming))
    bridge_invariant_fault();
  retained.released = true;
  ++bank.released_members;
  if (bank.released_members == bank.member_count)
    bank.state = PhysicalAttentionBridgeBankState::PostConsuming;
}

void PhysicalAttentionBridgeCohortAuthority::
    abandon_before_execution() noexcept {
  if (!pool_)
    bridge_invariant_fault();
  auto &bank = pool_->impl_->bank(token_);
  if (bank.state != PhysicalAttentionBridgeBankState::PreProducing)
    bridge_invariant_fault();
  for (std::size_t index = 0; index < bank.member_count; ++index)
    bank.members[index].released = true;
  bank.released_members = bank.member_count;
  bank.state = PhysicalAttentionBridgeBankState::PostConsuming;
  release();
}

bool PhysicalAttentionBridgeCohortAuthority::drained() const noexcept {
  if (!pool_)
    bridge_invariant_fault();
  const auto &bank = pool_->impl_->bank(token_);
  return bank.released_members == bank.member_count;
}

void PhysicalAttentionBridgeCohortAuthority::release() noexcept {
  if (!pool_)
    bridge_invariant_fault();
  if (!drained())
    bridge_invariant_fault();
  pool_->impl_->release_bank(token_,
                             PhysicalAttentionBridgeBankState::PostConsuming);
  pool_ = nullptr;
  token_ = {};
}

PhysicalAttentionBridgeProgramLease::PhysicalAttentionBridgeProgramLease(
    PhysicalAttentionBridgeCohortPool *pool,
    PhysicalAttentionBridgeBankInventory::ProgramLease lease) noexcept
    : pool_(pool), lease_(std::move(lease)) {}
PhysicalAttentionBridgeProgramLease::PhysicalAttentionBridgeProgramLease(
    PhysicalAttentionBridgeProgramLease &&other) noexcept
    : pool_(std::exchange(other.pool_, nullptr)),
      lease_(std::move(other.lease_)) {}
PhysicalAttentionBridgeProgramLease &
PhysicalAttentionBridgeProgramLease::operator=(
    PhysicalAttentionBridgeProgramLease &&other) noexcept {
  if (this != &other) {
    release();
    pool_ = std::exchange(other.pool_, nullptr);
    lease_ = std::move(other.lease_);
  }
  return *this;
}
PhysicalAttentionBridgeProgramLease::~PhysicalAttentionBridgeProgramLease() {
  release();
}
void PhysicalAttentionBridgeProgramLease::release() noexcept {
  if (!pool_)
    return;
  lease_.reset();
  pool_ = nullptr;
}
std::size_t PhysicalAttentionBridgeProgramLease::bank_index() const noexcept {
  if (!pool_)
    bridge_invariant_fault();
  return lease_.token().bank;
}

TensorHandle PhysicalAttentionBridgeProgramLease::device_slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t row_width,
    std::size_t row_begin, std::size_t row_count) const {
  if (!pool_)
    bridge_invariant_fault();
  return bank_compact_slice(pool_->impl_->bank(lease_.token()).layout,
                            pool_->impl_->device, semantic, row_width,
                            row_begin, row_count);
}
TensorHandle PhysicalAttentionBridgeProgramLease::staging_slice(
    PhysicalAttentionBridgeSemantic semantic, std::size_t row_width,
    std::size_t row_begin, std::size_t row_count) const {
  if (!pool_)
    bridge_invariant_fault();
  return bank_compact_slice(pool_->impl_->bank(lease_.token()).staging_layout,
                            pool_->impl_->staging, semantic, row_width,
                            row_begin, row_count);
}

} // namespace vulformer

#endif
