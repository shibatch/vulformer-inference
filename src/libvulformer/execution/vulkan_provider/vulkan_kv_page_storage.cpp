#include "core/diagnostic_record.hpp"
#include "execution/vulkan_provider/vulkan_kv_page_storage.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/checked/checked.hpp"
#include "core/bytes/byte_range.hpp"
#include "core/process_fatal.hpp"
#include "execution/vulkan_provider/vulkan_kv_range_inventory.hpp"
#include "kv/kv_contiguous_range_packing.hpp"
#include "execution/vulkan_provider/vulkan_kv_range_movement.hpp"
#include "execution/vulkan_provider/compressed_relocation.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "model_utils.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <unordered_map>
#include <unordered_set>

namespace vulformer {
namespace {
// Keep the registry's non-KV binding allowance for the query, rotary
// query, summary workspace and reduction output.
constexpr std::uint32_t kVulkanKvFixedAttentionOtherDescriptors = 4;

// Planning and creation use the same capabilities for the existing scratch:
// ordinary transfers and directly addressed shader boundary heads.
// Keep a staged source or restore from expanding into many small copies.
constexpr std::size_t kMaxKvDefragScratchRegions = 4;
constexpr vk::BufferUsageFlags compaction_scratch_usage =
    vk::BufferUsageFlagBits::eStorageBuffer |
    vk::BufferUsageFlagBits::eTransferSrc |
    vk::BufferUsageFlagBits::eTransferDst;

// Publication only appends precharged metadata. Grow its host vectors
// geometrically while preparation can still unwind an allocation failure.
template <class T>
void reserve_growth_metadata(std::vector<T> &values, std::size_t needed) {
  const auto current = values.capacity();
  if (needed > current) {
    const auto grown = current + std::min(current, values.max_size() - current);
    values.reserve(std::max(needed, grown));
  }
}
}

struct VulkanKvFixedBufferRegistry::Entry {
  VulkanDeviceBuffer buffer;
  std::shared_ptr<TensorStorage> storage;
  VulkanKvRegisteredBufferSpec spec;
  VulkanKvRegisteredBufferRole role = VulkanKvRegisteredBufferRole::Kv;
  std::uint64_t role_generation = 1;
  bool draining = false;
  bool key_preferred = true;
  bool value_preferred = true;
  std::size_t weight_readers = 0;
  VulkanKvRangeStateInventory states;
  // State and free intervals use bytes relative to page_area_origin_bytes.
  VulkanKvByteRanges free_ranges;
  std::uint64_t slot_generation_epoch = 1;
  std::uint32_t next_allocation_generation = 0;
  VulkanKvFixedBufferSnapshot snapshot() const noexcept;
  // The registry mutex owns state extents and their byte counts. Observation
  // scales with physical buffers/free extents, never backing byte capacity.
  std::array<std::size_t,
             static_cast<std::size_t>(
                 VulkanKvRegisteredPageState::SlotWorkspace) + 1>
      state_byte_counts{};
  void initialize_bytes(std::size_t bytes, VulkanKvRegisteredPageState state);
  void reset_page_states(VulkanKvRegisteredPageState state) noexcept;
  void set_byte_range(std::size_t begin, std::size_t bytes,
                      VulkanKvRegisteredPageState state) noexcept;
  std::size_t state_bytes(VulkanKvRegisteredPageState state) const noexcept {
    return state == VulkanKvRegisteredPageState::Free
               ? free_ranges.bytes()
               : state_byte_counts[static_cast<std::size_t>(state)];
  }
  // Transitional boundaries for fixed-stride placement and legacy snapshots.
  std::size_t state_count(VulkanKvRegisteredPageState state) const noexcept {
    return state_bytes(state) / spec.page_stride_bytes;
  }
  bool drained_for_role_change() const noexcept {
    return weight_readers == 0 &&
           state_bytes(VulkanKvRegisteredPageState::Free) +
                   state_bytes(VulkanKvRegisteredPageState::Unavailable) ==
               states.size();
  }
  std::size_t slot_capacity() const noexcept {
    return states.size() / spec.page_stride_bytes;
  }


};

VulkanKvFixedBufferRegistry::VulkanKvFixedBufferRegistry(
    std::shared_ptr<VulkanRuntime> runtime) : runtime_(std::move(runtime)) {}

VulkanKvFixedBufferRegistry::~VulkanKvFixedBufferRegistry() = default;

std::size_t VulkanKvFixedBufferRegistry::buffer_count() const noexcept {
  return buffers_.size();
}

struct VulkanKvFixedBufferRegistry::WorkspaceLease::Record {
  Record(std::shared_ptr<VulkanKvFixedBufferRegistry> registry,
         VulkanKvByteRangeGeometry shape) : owner(std::move(registry)), geometry(shape) {}
  std::shared_ptr<VulkanKvFixedBufferRegistry> owner;
  const VulkanKvByteRangeGeometry geometry;
  VulkanKvPageLocation first;
  std::size_t legacy_reference_slots() const noexcept {
    return checked::try_ceil_div(geometry.charged_bytes(),
                                 owner->spec(first.buffer_id).page_stride_bytes).value();
  }
  WorkspaceAddress address = WorkspaceAddress::Relocatable;
  VulkanKvWorkspaceIdentity identity;
  AllocationAccountingHandle allocation_accounting;
  bool notify_release = true;
  bool active = false;
  std::weak_ptr<TensorStorage> storage;
  // Allocate the map record before placement. Splice it into the visible
  // inventory only when the page state is published.
  std::list<VulkanKvRegistryLayoutSnapshot::SlotWorkspaceRange> unpublished_range;
  decltype(unpublished_range)::iterator published_range;
  void set_address(WorkspaceAddress mode) {
    address = mode;
    if (address == WorkspaceAddress::Stable)
      unpublished_range.emplace_back();
  }
  VulkanKvRegisteredPageState page_state() const noexcept {
    return address == WorkspaceAddress::Stable
               ? VulkanKvRegisteredPageState::SlotWorkspace
               : VulkanKvRegisteredPageState::Workspace;
  }
  ~Record() {
    if (active)
      owner->release_workspace(*this);
  }
};

bool VulkanKvFixedBufferRegistry::WorkspaceLease::belongs_to(
    const VulkanKvFixedBufferRegistry &owner) const noexcept {
  return record_ && record_->active && record_->owner.get() == &owner;
}
bool VulkanKvFixedBufferRegistry::WorkspaceLease::matches_attention_owner(
    const VulkanKvFixedBufferRegistry &owner, RequestId request) const noexcept {
  return record_ && record_->owner.get() == &owner &&
         record_->identity.request == request &&
         record_->identity.purpose == VulkanKvWorkspacePurpose::Attention &&
         record_->address == WorkspaceAddress::Relocatable;
}
std::size_t VulkanKvFixedBufferRegistry::WorkspaceLease::size() const noexcept {
  return record_ ? record_->geometry.payload_bytes() : 0;
}
std::size_t VulkanKvFixedBufferRegistry::WorkspaceLease::charged_bytes() const noexcept {
  return record_ ? record_->geometry.charged_bytes() : 0;
}
VulkanKvPageLocation
VulkanKvFixedBufferRegistry::WorkspaceLease::location() const noexcept {
  return record_ ? record_->first : VulkanKvPageLocation{};
}
std::size_t VulkanKvFixedBufferRegistry::WorkspaceLease::offset() const noexcept {
  if (!record_)
    return 0;
  return record_->owner->offset_bytes(record_->first);
}
const VulkanDeviceBuffer &
VulkanKvFixedBufferRegistry::WorkspaceLease::buffer() const {
  if (!record_)
    throw std::logic_error("empty fixed workspace lease");
  return record_->owner->buffer(record_->first.buffer_id);
}
std::shared_ptr<TensorStorage>
VulkanKvFixedBufferRegistry::WorkspaceLease::storage() const {
  if (!record_)
    throw std::logic_error("empty workspace has no tensor storage");
  return record_->owner->workspace_storage(record_);
}

VulkanInitializedBufferPool::RetainedBackingSpec
VulkanKvFixedBufferRegistry::WorkspaceLease::retained_backing() const {
  if (!record_ || !record_->active || record_->address != WorkspaceAddress::Stable)
    throw std::logic_error("workspace has no published stable backing");
  return {buffer(), offset(), size(), record_};
}

std::shared_ptr<TensorStorage> VulkanKvFixedBufferRegistry::workspace_storage(
    const std::shared_ptr<WorkspaceLease::Record> &record) {
  if (auto existing = record->storage.lock())
    return existing;
  const auto &entry = buffers_.at(record->first.buffer_id);
  auto result = TensorStorage::make_vulkan_relocatable(
      runtime_->place(), entry.buffer, record, record->geometry.payload_bytes(),
      offset_bytes(record->first));
  record->storage = result;
  return result;
}

std::vector<VulkanKvFixedBufferRegistry::WorkspaceLease>
VulkanKvFixedBufferRegistry::retain_workspace_sources(
    std::span<const std::shared_ptr<const void>> owners) {
  // Capture active ownership under the existing registry monitor. Resolve
  // tensor aliases after unlocking: releasing the last alias can reenter it.
  std::vector<std::shared_ptr<WorkspaceLease::Record>> records;
  {
    std::lock_guard lock(mutex_);
    records.reserve(workspaces_.size());
    for (const auto &weak : workspaces_)
      if (auto record = weak.lock(); record && record->active)
        records.push_back(std::move(record));
  }
  std::unordered_map<const void *, std::shared_ptr<WorkspaceLease::Record>> by_owner;
  for (const auto &record : records) {
    by_owner.emplace(record.get(), record);
    if (const auto storage = record->storage.lock())
      by_owner.emplace(storage.get(), record);
  }
  std::vector<WorkspaceLease> result;
  result.reserve(owners.size());
  for (const auto &owner : owners) {
    const auto found = by_owner.find(owner.get());
    if (!owner || found == by_owner.end())
      throw std::invalid_argument("replacement does not name a retained workspace root");
    WorkspaceLease lease;
    lease.record_ = found->second;
    result.push_back(std::move(lease));
  }
  return result;
}

void VulkanKvFixedBufferRegistry::WorkspaceLease::enable_release_notification() noexcept {
  if (record_)
    record_->notify_release = true;
}

bool VulkanKvFixedBufferRegistry::begin_workspace_cutoff(CutoffLayout &cutoff) {
  auto marker = std::make_shared<const CutoffLayout::SplitCutoff>();
  std::lock_guard lock(mutex_);
  if (split_publications_)
    return false;
  if (cutoff.split_cutoff_ || !split_cutoff_.expired())
    process_fatal_invariant("overlapping registry workspace cutoffs");
  cutoff.split_cutoff_ = std::move(marker);
  split_cutoff_ = cutoff.split_cutoff_;
  return true;
}

std::optional<VulkanKvFixedBufferRegistry::WorkspaceLease>
VulkanKvFixedBufferRegistry::try_acquire_workspace(
    std::size_t bytes, std::size_t alignment, bool notify_release,
    WorkspaceAddress address, VulkanKvWorkspaceIdentity identity,
    AllocationAccountingHandle allocation_accounting) {
  if (!bytes || !alignment)
    return std::nullopt;
  // A worker can request optional split scratch during its final layer.
  // Cover the private reservation through publication, so the coordinator
  // sees either the published source or a pending acquisition. No registry
  // lock spans allocation, publication, or GPU work.
  struct SplitPublication {
    VulkanKvFixedBufferRegistry *owner = nullptr;
    ~SplitPublication() {
      if (owner) {
        std::lock_guard lock(owner->mutex_);
        --owner->split_publications_;
      }
    }
  } publication;
  if (identity.purpose == VulkanKvWorkspacePurpose::SplitAttention) {
    std::lock_guard lock(mutex_);
    if (!split_cutoff_.expired())
      return std::nullopt;
    ++split_publications_;
    publication.owner = this;
  }
  const std::array requirements{WorkspaceRequirement{
      bytes, alignment, address, identity, std::move(allocation_accounting)}};
  auto grant = try_reserve_allocations({}, requirements);
  if (!grant)
    return std::nullopt;
  // A private workspace must stay quiet until its owner opts in. Set
  // notification policy while the record is exclusively held by the grant.
  grant->movement_->layout_.workspaces_.front().lease.record_->notify_release = notify_release;
  auto funded = std::move(*grant).publish();
  return std::move(funded.front());
}

bool VulkanKvFixedBufferRegistry::workspace_fits_empty(
    std::size_t bytes, std::size_t alignment, WorkspaceAddress address) const {
  const auto geometry = VulkanKvByteRangeGeometry::workspace(bytes, alignment,
      runtime_->capability_snapshot().min_storage_buffer_offset_alignment);
  if (!geometry)
    return false;
  // O(B+F+R*log(R+1)) for B buffers, F free and R state extents.
  // Private host metadata only; no driver work or completion wait.
  std::lock_guard lock(mutex_);
  return select_workspace_range_locked(*geometry, true, address).has_value();
}

// Both projection and acquisition resolve identical aligned byte extents.
std::optional<VulkanKvPageLocation>
VulkanKvFixedBufferRegistry::select_workspace_range_locked(
    const VulkanKvByteRangeGeometry &geometry, bool empty_inventory,
    WorkspaceAddress address) const {
  for (std::uint32_t id = 0; id < buffers_.size(); ++id) {
    const auto &entry = buffers_[id];
    if ((!empty_inventory && entry.draining) ||
        entry.role != VulkanKvRegisteredBufferRole::Kv ||
        (address == WorkspaceAddress::Stable &&
         entry.spec.initial_role != VulkanKvRegisteredBufferRole::Kv))
      continue;
    VulkanKvByteRanges projected;
    if (empty_inventory && !entry.states.empty())
      entry.states.visit_ranges(0, entry.states.size(),
          [&](std::size_t begin, std::size_t bytes, const auto &state) {
            if (state != VulkanKvRegisteredPageState::Unavailable)
              projected.insert(begin, bytes);
            return true;
          });
    const auto &free = empty_inventory ? projected : entry.free_ranges;
    if (auto first = free.find(geometry, entry.spec.page_area_origin_bytes))
      return VulkanKvPageLocation{id, *first};
  }
  return std::nullopt;
}

void VulkanKvFixedBufferRegistry::publish_workspace_range_locked(
    WorkspaceLease::Record &record) noexcept {
  const bool ordinary_workspace = record.address == WorkspaceAddress::Relocatable;
  if (ordinary_workspace || record.identity.purpose == VulkanKvWorkspacePurpose::ExecutionAttention) {
    add_legacy_workspace_slots_locked(record.legacy_reference_slots());
    const auto bytes = checked::try_add(workspace_usage_.current_bytes, record.geometry.charged_bytes());
    if (!bytes) process_fatal_invariant("attention workspace byte accounting overflow");
    workspace_usage_.current_bytes = bytes.value();
    workspace_usage_.peak_bytes = std::max(workspace_usage_.peak_bytes, bytes.value());
  }
  if (ordinary_workspace)
    return;
  record.published_range = record.unpublished_range.begin();
  *record.published_range = {record.first, record.geometry.charged_bytes()};
  slot_workspace_ranges_.splice(slot_workspace_ranges_.end(),
                                record.unpublished_range);
  if (record.identity.purpose == VulkanKvWorkspacePurpose::SharedExecution ||
      record.identity.purpose == VulkanKvWorkspacePurpose::ExecutionAttention) {
    const auto heap = buffers_[record.first.buffer_id].buffer.allocation_heap_index();
    auto &bytes = shared_execution_bytes_by_heap_[heap];
    const auto next = checked::try_add(
        bytes, static_cast<std::uint64_t>(record.geometry.charged_bytes()));
    if (!next)
      process_fatal_invariant("shared execution workspace charge overflows");
    bytes = next.value();
  }
}

void VulkanKvFixedBufferRegistry::add_legacy_workspace_slots_locked(
    std::size_t pages) noexcept {
  const auto total = checked::try_add(workspace_usage_.legacy_current_reference_slots, pages);
  if (!total)
    process_fatal_invariant("workspace page accounting overflow");
  workspace_usage_.legacy_current_reference_slots = total.value();
  workspace_usage_.legacy_peak_reference_slots = std::max(workspace_usage_.legacy_peak_reference_slots, total.value());
}

void VulkanKvFixedBufferRegistry::publish_execution_attention_workspace(
    const QuiescentServiceGate::Exclusive &exclusive,
    const std::shared_ptr<TensorStorage> &storage) noexcept {
  if (!exclusive.binds(*maintenance_gate_))
    process_fatal_invariant("execution attention workspace publication lacks authority");
  std::lock_guard lock(execution_attention_workspace_mutex_);
  execution_attention_workspace_ = storage;
}

std::shared_ptr<TensorStorage>
VulkanKvFixedBufferRegistry::execution_attention_workspace() const {
  std::lock_guard lock(execution_attention_workspace_mutex_);
  return execution_attention_workspace_.lock();
}

VulkanKvFixedBufferRegistry::WorkspaceUsage
VulkanKvFixedBufferRegistry::workspace_usage() const {
  // O(1) scalar metadata; no allocation, driver call or callback under lock.
  std::lock_guard lock(mutex_);
  return workspace_usage_;
}

VulkanKvFixedBufferRegistry::WorkspaceUsage
VulkanKvFixedBufferRegistry::take_workspace_usage() {
  // O(1). Reset atomically with the report snapshot, never at ordinary reads.
  std::lock_guard lock(mutex_);
  const auto result = workspace_usage_;
  workspace_usage_.legacy_peak_reference_slots = workspace_usage_.legacy_current_reference_slots;
  workspace_usage_.peak_bytes = workspace_usage_.current_bytes;
  return result;
}

void VulkanKvFixedBufferRegistry::release_workspace(
    const WorkspaceLease::Record &record) noexcept {
  {
    // Protect state/free-range return and workspace accounting. For S state
    // ranges covered, R live state ranges and F free ranges, work costs
    // O(S+log(R+1)+log(F+1)); no driver call or callback occurs here.
    std::lock_guard lock(mutex_);
    release_workspace_locked(record);
  }
  if (record.notify_release) {
    runtime_->notify_allocation_progress();
    // Exact free-range waiters include serving coordinators, not only
    // physical-budget worker predicates. Notify after releasing registry
    // metadata, through the same participant owner used by settled placement.
    maintenance_gate_->notify_participants();
  }
}

void VulkanKvFixedBufferRegistry::release_workspace_locked(
    const WorkspaceLease::Record &record) noexcept {
  const bool ordinary_workspace = record.address == WorkspaceAddress::Relocatable;
  if (ordinary_workspace || record.identity.purpose == VulkanKvWorkspacePurpose::ExecutionAttention) {
    if (workspace_usage_.legacy_current_reference_slots < record.legacy_reference_slots())
      process_fatal_invariant("workspace page accounting underflow");
    workspace_usage_.legacy_current_reference_slots -= record.legacy_reference_slots();
    if (workspace_usage_.current_bytes < record.geometry.charged_bytes())
      process_fatal_invariant("attention workspace byte accounting underflow");
    workspace_usage_.current_bytes -= record.geometry.charged_bytes();
  }
  if (!ordinary_workspace) {
    slot_workspace_ranges_.erase(record.published_range);
    if (record.identity.purpose == VulkanKvWorkspacePurpose::SharedExecution ||
        record.identity.purpose == VulkanKvWorkspacePurpose::ExecutionAttention) {
      const auto heap = buffers_[record.first.buffer_id].buffer.allocation_heap_index();
      auto &bytes = shared_execution_bytes_by_heap_[heap];
      if (bytes < record.geometry.charged_bytes())
        process_fatal_invariant("shared execution workspace charge underflows");
      bytes -= record.geometry.charged_bytes();
    }
  }
  auto &entry = buffers_[record.first.buffer_id];
  if (!entry.states.range_has_state(record.first.byte_offset,
                                    record.geometry.charged_bytes(), record.page_state()))
    process_fatal_invariant("fixed workspace release state");
  entry.set_byte_range(record.first.byte_offset, record.geometry.charged_bytes(),
                        VulkanKvRegisteredPageState::Free);
}

// Adds independently selected physical-heap projections without collapsing
// constrained heaps into one scalar capacity budget.
void VulkanKvGrowthAllocationPlan::add(
    const VulkanKvGrowthAllocationPlan &source) {
  auto &target = *this;
  for (std::size_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    const auto bytes = checked::try_add(target.bytes_by_heap[heap],
                                        source.bytes_by_heap[heap]);
    const auto total =
        checked::try_add(target.total_bytes, source.bytes_by_heap[heap]);
    if (!bytes || !total)
      throw std::overflow_error("Vulkan KV growth charge overflows");
    if (target.capacity_by_heap[heap] && source.capacity_by_heap[heap] &&
        target.capacity_by_heap[heap] != source.capacity_by_heap[heap])
      throw std::logic_error("Vulkan KV growth heap capacity changed");
    if (source.capacity_by_heap[heap])
      target.capacity_by_heap[heap] = source.capacity_by_heap[heap];
    target.bytes_by_heap[heap] = bytes.value();
    target.total_bytes = total.value();
  }
}

namespace {

std::atomic<std::uint64_t> next_page_generation{1};

// Never wrap an identity into a value that can name an earlier retained page.
std::uint64_t claim_page_generations(std::size_t count = 1) {
  auto next = next_page_generation.load(std::memory_order_relaxed);
  for (;;) {
    if (count > std::numeric_limits<std::uint64_t>::max() - next)
      throw std::overflow_error("Vulkan KV page generation overflows");
    if (next_page_generation.compare_exchange_weak(next, next + count,
                                                   std::memory_order_relaxed))
      return next;
  }
}

// One physical layer's aligned K/V extents, shared by the driver's allocation
// probe and the eventual independently retained growth block.
struct GrowthBlockExtent {
  std::size_t key_page_bytes = 0;
  std::size_t value_page_bytes = 0;
  std::size_t key_stride = 0;
  std::size_t value_stride = 0;
  vk::DeviceSize key_bytes = 0;
  vk::DeviceSize value_bytes = 0;
};

// Resolves the same aligned physical buffer extents for budget projection and
// allocation, so shared semantic aliases cannot be charged twice.
GrowthBlockExtent
growth_block_extent(const VulkanComputeCapabilitySnapshot &capability,
                    const RequestPagedKvConfig &config, int layer,
                    int page_count) {
  const auto &geometry = config.layer(layer);
  GrowthBlockExtent result;
  // All KV operands use word-addressed BDA and transfer commands. Workspace
  // descriptors are aligned independently when their subranges are placed.
  constexpr auto alignment = VulkanKvByteRangeGeometry::operand_alignment;
  const auto key = kv_page_byte_layout(config.tokens_per_page,
                                       geometry.kv_head_count,
                                       geometry.key_head_dim, 0,
                                       config.block_format, alignment);
  const auto value = kv_page_byte_layout(config.tokens_per_page,
                                         geometry.kv_head_count,
                                         geometry.value_head_dim, 0,
                                         config.value_block_format(),
                                         alignment);
  result.key_page_bytes = key.payload_bytes;
  result.value_page_bytes = value.payload_bytes;
  result.key_stride = key.page_stride_bytes;
  result.value_stride = value.page_stride_bytes;
  const auto key_bytes = key.allocation_bytes(static_cast<std::size_t>(page_count));
  const auto value_bytes = value.allocation_bytes(static_cast<std::size_t>(page_count));
  const auto key_device_bytes =
      checked::try_narrow<vk::DeviceSize>(key_bytes);
  const auto value_device_bytes =
      checked::try_narrow<vk::DeviceSize>(value_bytes);
  if (!key_device_bytes || !value_device_bytes)
    throw std::overflow_error("Vulkan KV growth block exceeds device size");
  if (result.key_page_bytes > capability.single_storage_buffer_limit() ||
      result.value_page_bytes > capability.single_storage_buffer_limit())
    throw std::length_error("Vulkan KV page exceeds storage-buffer limit");
  result.key_bytes = key_device_bytes.value();
  result.value_bytes = value_device_bytes.value();
  return result;
}

// Keep capacity selection and allocation on one physical stream inventory.
// Semantic aliases and CPU-only layers consume no GPU slots. Each K and V
// stream contributes its actual aligned charge to either backing layout.
struct FixedKvStreamLayouts {
  using Inventory = std::map<std::pair<std::size_t, std::size_t>, std::size_t>;
  Inventory layouts, key_layouts, value_layouts;

  FixedKvStreamLayouts(const VulkanComputeCapabilitySnapshot &capability,
                       RequestPagedKvConfig config,
                       int pages_per_physical_layer) {
    config.resolve_layer_geometry();
    for (int layer = 0; layer < config.layer_count; ++layer) {
      if (config.storage_layer(layer) != layer ||
          (!config.physical_layer_residency.empty() &&
           config.residency_for_layer(layer) == KvPageResidencyTier::Cpu))
        continue;
      const auto extent = growth_block_extent(capability, config, layer, 1);
      const auto add_stream = [&](auto &target, auto layout) {
        const auto count = checked::try_add(
            target[layout], static_cast<std::size_t>(pages_per_physical_layer));
        if (!count)
          throw std::overflow_error("fixed KV page inventory overflows");
        target[layout] = count.value();
      };
      add_stream(key_layouts,
                 std::pair{extent.key_stride, extent.key_page_bytes});
      add_stream(value_layouts,
                 std::pair{extent.value_stride, extent.value_page_bytes});
      for (const auto layout :
           {std::pair{extent.key_stride, extent.key_page_bytes},
            std::pair{extent.value_stride, extent.value_page_bytes}}) {
        const auto count = checked::try_add(
            layouts[layout],
            static_cast<std::size_t>(pages_per_physical_layer));
        if (!count)
          throw std::overflow_error("fixed KV page inventory overflows");
        layouts[layout] = count.value();
      }
    }
    if (layouts.empty())
      throw std::invalid_argument(
          "fixed KV pool has no physical layer geometry");
  }

  std::optional<std::size_t> backing_bytes(std::size_t multiplier) const {
    std::size_t total = 0;
    for (const auto &[layout, count] : layouts) {
      const auto bytes = checked::try_multiply(layout.first, count);
      const auto next = bytes ? checked::try_add(total, bytes.value())
                              : checked::Result<std::size_t>::failure();
      if (!next)
        return std::nullopt;
      total = next.value();
    }
    const auto result = checked::try_multiply(total, multiplier);
    return result ? std::optional(result.value()) : std::nullopt;
  }

  template <typename Append>
  void append_separate_buffers(const VulkanComputeCapabilitySnapshot &capability,
                               std::size_t used_descriptors, Append append) const {
    const auto descriptor_limit = std::min(capability.max_per_stage_storage_buffers,
                                           capability.max_descriptor_set_storage_buffers);
    const auto append_stream = [&](const auto &stream, bool key) {
      for (const auto &[layout, count] : stream) {
        const auto [stride, payload] = layout;
        const auto per_buffer = capability.single_storage_buffer_limit() / stride;
        if (!per_buffer)
          throw std::length_error("fixed KV slot exceeds buffer range");
        auto remaining = count;
        while (remaining) {
          if (used_descriptors >= descriptor_limit)
            throw std::length_error("fixed KV pool exceeds descriptor inventory");
          const auto slots = std::min<std::size_t>(remaining, per_buffer);
          const auto bytes = checked::try_multiply(stride, slots);
          if (!bytes)
            throw std::overflow_error("fixed KV buffer size overflows");
          append(bytes.value(), stride, payload, key);
          ++used_descriptors;
          remaining -= slots;
        }
      }
    };
    append_stream(key_layouts, true);
    append_stream(value_layouts, false);
  }

  static std::size_t shared_buffer_limit(
      const VulkanComputeCapabilitySnapshot &capability) noexcept {
    constexpr auto alignment = VulkanKvByteRangeGeometry::operand_alignment;
    const auto limit = std::min<std::uint64_t>(
        capability.single_storage_buffer_limit(),
        std::numeric_limits<std::size_t>::max());
    return static_cast<std::size_t>(limit - limit % alignment);
  }
};

// Builds one layer-local growth block so page count does not become Vulkan
// allocation count; K and V remain separate physical buffers.
std::shared_ptr<const VulkanKvPhysicalBlock>
make_block(const std::shared_ptr<VulkanRuntime> &runtime,
           const RequestPagedKvConfig &config, int layer, int first_page,
           int page_count,
           std::span<VulkanFutureDeviceAllocationReservation> futures) {
  const auto extent = growth_block_extent(runtime->capability_snapshot(),
                                          config, layer, page_count);
  const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                     vk::BufferUsageFlagBits::eTransferSrc |
                     vk::BufferUsageFlagBits::eTransferDst;
  auto block = std::make_shared<VulkanKvPhysicalBlock>();
  block->request = config.request;
  block->storage_layer = layer;
  block->first_page = first_page;
  block->page_count = page_count;
  block->key_page_stride_bytes = extent.key_stride;
  block->value_page_stride_bytes = extent.value_stride;
  block->runtime_identity = runtime->runtime_identity();
  block->device_identity = runtime->physical_device_identity();
  const auto future_for =
      [&](vk::DeviceSize bytes) -> VulkanFutureDeviceAllocationReservation * {
    if (futures.empty())
      return nullptr;
    const auto requirement =
        runtime->buffer_allocation_requirement(bytes, usage);
    for (auto &future : futures)
      if (future.heap_index() == requirement.heap_index)
        return &future;
    throw std::logic_error("Vulkan KV growth lacks its projected heap claim");
  };
  auto *key_future = future_for(extent.key_bytes);
  auto *value_future = future_for(extent.value_bytes);
  block->keys =
      key_future
          ? runtime->create_reserved_device_local_buffer(extent.key_bytes,
                                                         usage, *key_future)
          : runtime->create_buffer(extent.key_bytes, usage,
                                   vk::MemoryPropertyFlagBits::eDeviceLocal);
  block->values =
      value_future
          ? runtime->create_reserved_device_local_buffer(extent.value_bytes,
                                                         usage, *value_future)
          : runtime->create_buffer(extent.value_bytes, usage,
                                   vk::MemoryPropertyFlagBits::eDeviceLocal);
  return block;
}

} // namespace

namespace {

bool is_live_kv_state(VulkanKvRegisteredPageState state) noexcept {
  return state == VulkanKvRegisteredPageState::Reserved ||
         state == VulkanKvRegisteredPageState::Occupied ||
         state == VulkanKvRegisteredPageState::RetirementPending;
}

} // namespace

struct VulkanKvFixedBufferRegistry::AllocationAccounting {
  AllocationAccounting(const VulkanKvFixedBufferRegistry *owner, std::size_t buffers)
      : registry(owner), bytes_by_buffer(buffers), live_ranges(buffers) {}
  const VulkanKvFixedBufferRegistry *registry;
  // Protected with the registry's physical free inventory, including release.
  // The registry fixes its buffer IDs at initialization. Every physical
  // owner can publish credit using those indices without a metadata grant.
  std::vector<std::uint64_t> bytes_by_buffer;
  std::vector<VulkanKvByteRanges> live_ranges;
};

void VulkanKvFixedBufferRegistry::validate_accounting_owner(
    const AllocationAccountingHandle &owner) const {
  if (owner && owner->registry != this)
    throw std::invalid_argument("allocation accounting belongs to another registry");
}

// Initialize an unpublished buffer before any page lease can escape. Failed
// allocation leaves the registry unpublished, including its observation counts.
void VulkanKvFixedBufferRegistry::Entry::initialize_bytes(
    std::size_t bytes, VulkanKvRegisteredPageState state) {
  states.reset(bytes, state);
  free_ranges.clear();
  if (bytes && state == VulkanKvRegisteredPageState::Free)
    free_ranges.insert(0, states.size());
  state_byte_counts.fill(0);
  if (state != VulkanKvRegisteredPageState::Free)
    state_byte_counts[static_cast<std::size_t>(state)] = states.size();
}

// Stopped role changes have drained every lease. Reset slot state and counts
// together while the registry's existing mutex remains held.
void VulkanKvFixedBufferRegistry::Entry::reset_page_states(
    VulkanKvRegisteredPageState state) noexcept {
  // Clear materialized state records and replace the shared default.
  // Work scales with visited coordinates rather than backing capacity.
  states.reset(states.size(), state);
  free_ranges.clear();
  if (!states.empty() && state == VulkanKvRegisteredPageState::Free)
    free_ranges.insert(0, states.size());
  state_byte_counts.fill(0);
  if (state != VulkanKvRegisteredPageState::Free)
    state_byte_counts[static_cast<std::size_t>(state)] = states.size();
}

// State and free extent changes share the registry mutex. A transition
// touching S state records, R live state extents and F free extents costs
// O(S+log(R+1)+log(F+1)); no GPU call or completion wait occurs here.
void VulkanKvFixedBufferRegistry::Entry::set_byte_range(
    std::size_t begin, std::size_t bytes,
    VulkanKvRegisteredPageState state) noexcept try {
  auto slot = states.at(begin);
  const auto old = slot.state();
  if (!states.range_has_state(begin, bytes, old))
    process_fatal_invariant("registry state range contains mixed states");
  if (old == state)
    return;
  if (old == VulkanKvRegisteredPageState::Free &&
      !free_ranges.erase(begin, bytes))
    process_fatal_invariant("free interval index excludes a free state range");
  if (state == VulkanKvRegisteredPageState::Free &&
      !free_ranges.insert(begin, bytes))
    process_fatal_invariant("free interval index overlaps a released state range");
  if (old != VulkanKvRegisteredPageState::Free) {
    auto &old_count = state_byte_counts[static_cast<std::size_t>(old)];
    if (old_count < bytes)
      process_fatal_invariant("registered VRAM state byte count underflow");
    old_count -= bytes;
  }
  if (state != VulkanKvRegisteredPageState::Free)
    state_byte_counts[static_cast<std::size_t>(state)] += bytes;
  auto generation = slot.allocation_generation();
  if (old == VulkanKvRegisteredPageState::Free) {
    if (next_allocation_generation ==
        VulkanKvRegisteredPageSlot::diagnostic_generation_mask) {
      if (slot_generation_epoch - 1 == VulkanKvRegisteredPageSlot::maximum_epoch)
        process_fatal_invariant("fixed KV allocation generation overflow");
      ++slot_generation_epoch;
      next_allocation_generation = 0;
    }
    generation = ((slot_generation_epoch - 1) <<
                  VulkanKvRegisteredPageSlot::diagnostic_generation_bits) |
                 ++next_allocation_generation;
  }
  if (state == VulkanKvRegisteredPageState::Free)
    generation = 0;
  slot.bits_ = (generation << VulkanKvRegisteredPageSlot::state_bits) |
               static_cast<std::uint32_t>(state);
  states.set_range(begin, bytes, slot);

} catch (...) {
  const std::array context{
      ProcessFatalContextValue{"buffer", buffer.storage_identity()},
      ProcessFatalContextValue{"byte_begin", begin},
      ProcessFatalContextValue{"bytes", bytes},
      ProcessFatalContextValue{"state", static_cast<std::uint64_t>(state)}};
  process_fatal_current_exception("registered VRAM state range transition", context);
}

VulkanKvWeightReadLease::VulkanKvWeightReadLease(
    std::shared_ptr<VulkanKvFixedBufferRegistry> owner,
    std::vector<std::uint32_t> buffers)
    : owner_(std::move(owner)), buffers_(std::move(buffers)) {}
VulkanKvWeightReadLease::~VulkanKvWeightReadLease() {
  if (active_)
    owner_->release_weight_readers(buffers_);
}
std::shared_ptr<VulkanKvWeightReadLease>
VulkanKvFixedBufferRegistry::try_borrow_weights(
    std::span<const std::uint32_t> buffers) {
  if (buffers.empty())
    throw std::invalid_argument("weight reader has no physical root");
  std::vector<std::uint32_t> ids(buffers.begin(), buffers.end());
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  auto lease = std::shared_ptr<VulkanKvWeightReadLease>(
      new VulkanKvWeightReadLease(shared_from_this(), std::move(ids)));
  // One registry lock validates and increments all selected root reader
  // counts in O(B) for B distinct roots. Sorting and allocation are above.
  std::lock_guard lock(mutex_);
  for (const auto id : lease->buffers_) {
    const auto &entry = buffers_.at(id);
    if (entry.role != VulkanKvRegisteredBufferRole::Weight || entry.draining)
      return {};
    if (entry.weight_readers == std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("weight reader count overflows");
  }
  for (const auto id : lease->buffers_)
    ++buffers_[id].weight_readers;
  lease->active_ = true;
  return lease;
}
void VulkanKvFixedBufferRegistry::release_weight_readers(
    std::span<const std::uint32_t> buffers) noexcept {
  {
    std::lock_guard lock(mutex_);
    for (const auto id : buffers) {
      if (id >= buffers_.size() || !buffers_[id].weight_readers)
        process_fatal_invariant("fixed weight reader retirement");
      --buffers_[id].weight_readers;
    }
  }
  runtime_->notify_allocation_progress();
}

VulkanKvBufferRoleChange::VulkanKvBufferRoleChange(
    std::shared_ptr<VulkanKvFixedBufferRegistry> owner,
    std::vector<BufferAuthority> buffers)
    : owner_(std::move(owner)), buffers_(std::move(buffers)) {}
VulkanKvBufferRoleChange::~VulkanKvBufferRoleChange() { abandon(); }
VulkanKvBufferRoleChange::VulkanKvBufferRoleChange(
    VulkanKvBufferRoleChange &&other) noexcept = default;
VulkanKvBufferRoleChange &
VulkanKvBufferRoleChange::operator=(VulkanKvBufferRoleChange &&other) noexcept {
  if (this != &other) {
    abandon();
    owner_ = std::move(other.owner_);
    buffers_ = std::move(other.buffers_);
  }
  return *this;
}
void VulkanKvBufferRoleChange::abandon() noexcept {
  if (owner_) {
    owner_->finish_role_change(buffers_, false);
    owner_.reset();
  }
}
bool VulkanKvBufferRoleChange::ready() const {
  return owner_ && owner_->role_change_ready(buffers_);
}
void VulkanKvBufferRoleChange::publish() {
  if (!owner_)
    throw std::logic_error("fixed buffer role change is not active");
  owner_->finish_role_change(buffers_, true);
  owner_.reset();
}

std::uint32_t VulkanKvBufferRoleChange::buffer_id() const {
  if (buffers_.size() != 1)
    throw std::logic_error("fixed buffer role change has no single buffer");
  return buffers_.front().id;
}

VulkanKvBufferRoleChange VulkanKvFixedBufferRegistry::prepare_role_change(
    std::uint32_t buffer, VulkanKvRegisteredBufferRole destination) {
  auto change = try_prepare_role_change(buffer, destination);
  if (!change)
    throw std::logic_error("fixed buffer role is already selected or draining");
  return change;
}

VulkanKvBufferRoleChange VulkanKvFixedBufferRegistry::try_prepare_role_change(
    std::uint32_t buffer, VulkanKvRegisteredBufferRole destination) {
  return try_prepare_role_change(std::span(&buffer, 1), destination);
}

VulkanKvBufferRoleChange VulkanKvFixedBufferRegistry::try_prepare_role_change(
    std::span<const std::uint32_t> buffers,
    VulkanKvRegisteredBufferRole destination) {
  if (buffers.empty() ||
      std::adjacent_find(buffers.begin(), buffers.end(), std::greater_equal{}) !=
          buffers.end())
    throw std::invalid_argument("fixed role change requires ordered unique buffers");
  auto owner = shared_from_this();
  std::vector<VulkanKvBufferRoleChange::BufferAuthority> authorities;
  authorities.reserve(buffers.size());
  {
    std::lock_guard lock(mutex_);
    for (const auto id : buffers) {
      const auto &entry = buffers_.at(id);
      if (entry.draining || entry.role == destination)
        return {};
      if (entry.spec.initial_role != VulkanKvRegisteredBufferRole::Weight)
        throw std::invalid_argument("fixed buffer has no reloadable weight role");
      if (entry.role_generation == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("fixed buffer role generation overflows");
      authorities.push_back({id, entry.role_generation});
    }
    for (const auto id : buffers)
      buffers_[id].draining = true;
  }
  runtime_->notify_allocation_progress();
  return VulkanKvBufferRoleChange(std::move(owner), std::move(authorities));
}

bool VulkanKvFixedBufferRegistry::role_change_ready(
    std::span<const VulkanKvBufferRoleChange::BufferAuthority> buffers) const {
  std::lock_guard lock(mutex_);
  return std::all_of(buffers.begin(), buffers.end(), [&](const auto &authority) {
    const auto &entry = buffers_.at(authority.id);
    if (!entry.draining || entry.role_generation != authority.generation)
      throw std::logic_error("fixed buffer role change lost its source");
    return entry.drained_for_role_change();
  });
}

void VulkanKvFixedBufferRegistry::finish_role_change(
    std::span<const VulkanKvBufferRoleChange::BufferAuthority> buffers,
    bool publish) {
  {
    // Publish all selected roles together with their page-state reset. The
    // metadata work grows with the selected root count and state inventory.
    // GPU copies and runtime progress notification occur outside this lock.
    std::lock_guard lock(mutex_);
    for (const auto &authority : buffers) {
      const auto &entry = buffers_.at(authority.id);
      if (!entry.draining || entry.role_generation != authority.generation)
        throw std::logic_error("fixed buffer role change lost its source");
      if (publish && !entry.drained_for_role_change())
        throw std::logic_error(
            "fixed buffer role still has live readers/pages");
    }
    for (const auto &authority : buffers) {
      auto &entry = buffers_[authority.id];
      if (publish) {
        if (entry.role == VulkanKvRegisteredBufferRole::Weight)
          runtime_->instrumentation().weight_to_kv_transitions.fetch_add(
              1, std::memory_order_relaxed);
        entry.role = entry.role == VulkanKvRegisteredBufferRole::Weight
                         ? VulkanKvRegisteredBufferRole::Kv
                         : VulkanKvRegisteredBufferRole::Weight;
        entry.reset_page_states(
            entry.role == VulkanKvRegisteredBufferRole::Kv
                ? VulkanKvRegisteredPageState::Free
                : VulkanKvRegisteredPageState::Unavailable);
        ++entry.role_generation;
      }
      entry.draining = false;
    }
  }
  runtime_->notify_allocation_progress();
}

// Shrink only the automatically selected KV capacity. Reserve attention
// bindings first and count the same range-limited buffers creation will emit;
// this projection needs neither driver allocations nor a trial registry.
int VulkanKvFixedBufferRegistry::descriptor_limited_kv_pages(
    const VulkanComputeCapabilitySnapshot &capability,
    RequestPagedKvConfig config, int maximum_pages_per_physical_layer,
    std::span<const std::size_t> weight_root_bytes,
    KvBackingLayout backing_layout, std::size_t workspace_roots) {
  if (maximum_pages_per_physical_layer <= 0 || config.tokens_per_page <= 0)
    throw std::invalid_argument("invalid initialized KV page bound");
  const FixedKvStreamLayouts streams(capability, std::move(config), 1);
  const auto limit = std::min(capability.max_per_stage_storage_buffers,
                              capability.max_descriptor_set_storage_buffers);
  if (limit <= kVulkanKvFixedAttentionOtherDescriptors)
    return 0;
  const auto pool_descriptors = limit - kVulkanKvFixedAttentionOtherDescriptors;
  // Registry construction imports exactly the roots that fit a full stream
  // record. Those roots occupy descriptors even before they become KV.
  const auto minimum_stride = streams.layouts.begin()->first.first;
  const auto imported = static_cast<std::size_t>(std::count_if(
      weight_root_bytes.begin(), weight_root_bytes.end(),
      [&](std::size_t bytes) { return bytes >= minimum_stride; }));
  if (workspace_roots >= pool_descriptors ||
      imported >= pool_descriptors - workspace_roots)
    return 0;
  const auto fits = [&](std::size_t pages) {
    std::size_t remaining = pool_descriptors - imported - workspace_roots;
    if (backing_layout == KvBackingLayout::SharedByteRanges) {
      const auto bytes = streams.backing_bytes(pages);
      const auto limit = FixedKvStreamLayouts::shared_buffer_limit(capability);
      return bytes && streams.layouts.rbegin()->first.first <= limit &&
             1 + (*bytes - 1) / limit <= remaining;
    }
    for (const auto *stream : {&streams.key_layouts, &streams.value_layouts}) {
      for (const auto &[layout, layers] : *stream) {
        const auto per_buffer =
            capability.single_storage_buffer_limit() / layout.first;
        const auto count = checked::try_multiply(layers, pages);
        if (!per_buffer || !count)
          return false;
        const auto buffers = 1 + (count.value() - 1) / per_buffer;
        if (buffers > remaining)
          return false;
        remaining -= buffers;
      }
    }
    return true;
  };
  std::size_t low = 1, high = maximum_pages_per_physical_layer, selected = 0;
  while (low <= high) {
    const auto mid = low + (high - low) / 2;
    if (fits(mid)) {
      selected = mid;
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  return static_cast<int>(selected);
}

int VulkanKvFixedBufferRegistry::page_capacity_for_budget(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const RequestPagedKvConfig &geometry,
    const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &available,
    int maximum_pages_per_physical_layer,
    std::span<const std::size_t> weight_root_bytes,
    KvBackingLayout backing_layout, std::size_t workspace_roots) {
  if (maximum_pages_per_physical_layer <= 0)
    throw std::invalid_argument("KV page capacity maximum must be positive");
  VulkanKvPageStorage projection(runtime, geometry);
  const auto one_page = projection.project_growth_allocation_plan_from(0, 1);
  auto pages = static_cast<std::size_t>(maximum_pages_per_physical_layer);
  for (std::size_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap)
    if (one_page.bytes_by_heap[heap])
      pages = std::min<std::size_t>(pages, available[heap] /
                                               one_page.bytes_by_heap[heap]);
  if (!pages)
    return 0;
  return descriptor_limited_kv_pages(runtime->capability_snapshot(), geometry,
                                     static_cast<int>(pages), weight_root_bytes,
                                     backing_layout, workspace_roots);
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
VulkanKvFixedBufferRegistry::project_separate_kv_bytes_by_heap(
    const std::shared_ptr<VulkanRuntime> &runtime, const RequestPagedKvConfig &geometry,
    int pages_per_physical_layer) {
  const auto &capability = runtime->capability_snapshot();
  const FixedKvStreamLayouts streams(capability, geometry, pages_per_physical_layer);
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> result{};
  streams.append_separate_buffers(capability, 0,
      [&](std::size_t bytes, std::size_t, std::size_t, bool) {
        constexpr auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                               vk::BufferUsageFlagBits::eTransferSrc |
                               vk::BufferUsageFlagBits::eTransferDst;
        const auto requirement = runtime->buffer_allocation_requirement(bytes, usage);
        auto &heap = result.at(requirement.heap_index);
        heap = checked_add(heap, requirement.bytes);
      });
  return result;
}

void VulkanKvFixedBufferRegistry::bind_shared_maintenance_gate(
    std::shared_ptr<QuiescentServiceGate> gate) {
  std::lock_guard lock(mutex_);
  if (!gate || compactor_.lock())
    throw std::logic_error(
        "fixed KV maintenance gate must bind before service publication");
  maintenance_gate_ = std::move(gate);
}

std::size_t VulkanKvFixedBufferRegistry::bounded_shared_pages(
    const VulkanComputeCapabilitySnapshot &capability,
    RequestPagedKvConfig geometry, std::size_t kv_pages,
    std::size_t workspace_bytes) {
  if (!workspace_bytes)
    return kv_pages;
  const FixedKvStreamLayouts streams(capability, std::move(geometry), 1);
  std::size_t bytes_per_page = 0;
  for (const auto *inventory : {&streams.key_layouts, &streams.value_layouts})
    for (const auto &[layout, count] : *inventory) {
      const auto bytes = checked::try_multiply(layout.first, count);
      if (!bytes)
        throw std::length_error("shared startup stream size overflows");
      bytes_per_page = std::max(bytes_per_page, bytes.value());
    }
  const auto extra = checked::try_ceil_div(workspace_bytes, bytes_per_page);
  if (!extra)
    throw std::length_error("shared startup page count overflows");
  const auto total = checked::try_add(kv_pages, extra.value());
  if (!total)
    throw std::length_error("shared startup page count overflows");
  return total.value();
}

std::shared_ptr<VulkanKvFixedBufferRegistry>
VulkanKvFixedBufferRegistry::create_for_kv(
    std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
    int pages_per_physical_layer,
    std::span<const VulkanDeviceBuffer> weight_buffers,
    std::shared_ptr<VulkanKvCompactionScratch> scratch,
    std::optional<std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>>
        allocation_budget,
    KvBackingLayout backing_layout,
    std::span<const std::shared_ptr<TensorStorage>> workspace_roots,
    bool anv_copy_workaround) {
  if (!runtime || pages_per_physical_layer <= 0 || config.tokens_per_page <= 0)
    throw std::invalid_argument("invalid fixed KV pool capacity");
  const FixedKvStreamLayouts streams(runtime->capability_snapshot(), config,
                                     pages_per_physical_layer);
  if (!scratch)
    scratch = VulkanKvCompactionScratch::create(runtime, config);
  if (scratch->buffer().runtime() != runtime ||
      std::any_of(streams.layouts.begin(), streams.layouts.end(),
                  [&](const auto &layout) {
                    return layout.first.second > scratch->buffer().size();
                  }))
    throw std::invalid_argument("incompatible KV compaction scratch");
  const auto &layouts = streams.layouts;
  std::vector<VulkanKvRegisteredBufferSpec> specs;
  std::vector<VulkanDeviceBuffer> imports;
  std::vector<std::pair<bool, bool>> plane_preferences;
  // Every imported root stays in weight role. Only layouts that can supply at
  // least one complete page are useful role candidates; no padding allocation
  // or replacement copy is introduced merely to register a weight buffer.
  std::size_t layout_index = 0;
  for (const auto &buffer : weight_buffers) {
    if (!buffer.is_valid())
      throw std::invalid_argument("fixed weight root is absent");
    if (buffer.storage_identity() == scratch->buffer().storage_identity())
      throw std::invalid_argument("fixed weight root aliases KV compaction scratch");
    auto layout = layouts.begin();
    std::advance(layout, layout_index % layouts.size());
    bool found = false;
    for (std::size_t tried = 0; tried < layouts.size(); ++tried) {
      if (buffer.size() >= layout->first.first) {
        found = true;
        break;
      }
      if (++layout == layouts.end())
        layout = layouts.begin();
    }
    ++layout_index;
    if (!found)
      continue;
    const auto [stride, payload] = layout->first;
    specs.push_back({buffer.size(), 0, static_cast<std::size_t>(buffer.size()),
                     stride, payload, VulkanKvRegisteredBufferRole::Weight});
    imports.push_back(buffer);
    plane_preferences.emplace_back(true, true);
  }
  const auto first_workspace = specs.size();
  constexpr auto operand_alignment = VulkanKvByteRangeGeometry::operand_alignment;
  for (const auto &storage : workspace_roots) {
    if (!storage || !storage->can_retain_vulkan_workspace())
      throw std::invalid_argument("startup KV workspace needs an unleased Vulkan buffer");
    const auto &buffer = storage->vulkan_buffer();
    if (buffer.storage_identity() == scratch->buffer().storage_identity())
      throw std::invalid_argument("startup workspace aliases KV compaction scratch");
    const auto bytes = storage->capacity_bytes();
    specs.push_back({buffer.size(), 0, bytes, operand_alignment, operand_alignment});
    imports.push_back(buffer);
    plane_preferences.emplace_back(true, true);
  }
  const auto &capability = runtime->capability_snapshot();
  const auto descriptor_limit =
      std::min(capability.max_per_stage_storage_buffers,
               capability.max_descriptor_set_storage_buffers);
  if (backing_layout == KvBackingLayout::SharedByteRanges) {
    const auto total_bytes = streams.backing_bytes(1);
    const auto limit = FixedKvStreamLayouts::shared_buffer_limit(capability);
    if (!total_bytes || streams.layouts.rbegin()->first.first > limit)
      throw std::length_error("shared KV backing size is invalid");
    // These backings have no preferred stream or fixed stride. A reference
    // unit satisfies the raw registry's geometry contract. The actual KV
    // interval geometry comes from its consuming layer.
    constexpr auto unit = VulkanKvByteRangeGeometry::operand_alignment;
    for (auto remaining = *total_bytes; remaining;) {
      if (specs.size() >= descriptor_limit)
        throw std::length_error("fixed KV pool exceeds descriptor inventory");
      const auto bytes = std::min(remaining, limit);
      specs.push_back({bytes, 0, bytes, unit, unit});
      plane_preferences.emplace_back(true, true);
      remaining -= bytes;
    }
  } else {
    streams.append_separate_buffers(capability, specs.size(),
        [&](std::size_t bytes, std::size_t stride, std::size_t payload, bool key) {
          specs.push_back({bytes, 0, bytes, stride, payload});
          plane_preferences.emplace_back(key, !key);
        });
  }
  imports.resize(specs.size());
  auto result =
      create_registered_buffers(runtime, specs,
             allocation_budget.value_or(runtime->available_device_heap_bytes()),
             kVulkanKvFixedAttentionOtherDescriptors, imports,
             first_workspace, workspace_roots);
  result->split_anv_compaction_copies_ =
      anv_copy_workaround && runtime->uses_intel_mesa_driver();
  for (std::size_t index = 0; index < plane_preferences.size(); ++index) {
    result->buffers_[index].key_preferred = plane_preferences[index].first;
    result->buffers_[index].value_preferred = plane_preferences[index].second;
  }
  result->initialized_pages_per_physical_layer_ = pages_per_physical_layer;
  const auto &backing = scratch->buffer();
  const auto heap = backing.allocation_heap_index();
  const auto charge = checked::try_add(result->charge_by_heap_[heap],
                                       backing.allocation_size());
  if (!charge)
    throw std::overflow_error("KV compaction scratch charge overflows");
  result->charge_by_heap_[heap] = charge.value();
  result->compaction_scratch_ = std::move(scratch);
  return result;
}

VulkanKvCompactionScratch::Plan
VulkanKvCompactionScratch::plan(const std::shared_ptr<VulkanRuntime> &runtime,
                                RequestPagedKvConfig config,
                                std::size_t minimum_bytes) {
  if (!runtime || config.tokens_per_page <= 0)
    throw std::invalid_argument("invalid KV compaction scratch geometry");
  const FixedKvStreamLayouts streams(runtime->capability_snapshot(),
                                     std::move(config), 1);
  std::size_t bytes = minimum_bytes;
  for (const auto &[layout, count] : streams.layouts)
    bytes = std::max(bytes, layout.first);
  return {bytes, runtime->buffer_allocation_requirement(
                     bytes,
                     compaction_scratch_usage,
                     vk::MemoryPropertyFlagBits::eDeviceLocal), runtime};
}

std::shared_ptr<VulkanKvCompactionScratch>
VulkanKvCompactionScratch::create(const std::shared_ptr<VulkanRuntime> &runtime,
                                  RequestPagedKvConfig config) {
  return create(plan(runtime, std::move(config)));
}

std::shared_ptr<VulkanKvCompactionScratch>
VulkanKvCompactionScratch::create(const Plan &planned) {
  if (!planned.runtime)
    throw std::invalid_argument("KV compaction plan has no runtime");
  if (planned.mode && !planned.runtime->capability_snapshot().shader_int64)
    throw std::invalid_argument("compressed KV relocation requires Vulkan shaderInt64");
  return std::shared_ptr<VulkanKvCompactionScratch>(
      new VulkanKvCompactionScratch(
          planned.runtime->create_buffer(planned.payload_bytes,
                                 compaction_scratch_usage,
                                 vk::MemoryPropertyFlagBits::eDeviceLocal), planned));
}

// Planning changes only a private occupancy image. Even under exclusive service
// maintenance, omitted owners and final-reader retirement leases are obstacles.
std::optional<VulkanKvFixedBufferRegistry::CompactionLayout>
VulkanKvFixedBufferRegistry::plan_compaction(
    const QuiescentServiceGate::Exclusive &exclusive,
    std::span<const VulkanKvCompactionDemand> demands,
    std::span<const WorkspaceRequirement> workspaces,
    std::string *failure_diagnostic,
    std::span<const std::uint32_t> restoring_weight_roots) {
  return plan_compaction_after_retirement(exclusive, demands, {}, workspaces,
                                          failure_diagnostic,
                                          restoring_weight_roots);
}

// Pure projection metadata: O(W log W) requirements, no lock, GPU call or lease.
// Keep KV source families separate from scratch selected for replacement.
void VulkanKvFixedBufferRegistry::CompactionLayout::record_projected_workspace_replacements(
    std::span<const WorkspaceRequirement> requirements) {
  for (const auto &requirement : requirements)
    if (requirement.allocation_accounting) {
      projected_source_families_.push_back(requirement.allocation_accounting);
      projected_workspace_replacements_.push_back(requirement.allocation_accounting);
    }
  std::ranges::sort(projected_workspace_replacements_);
  projected_workspace_replacements_.erase(
      std::unique(projected_workspace_replacements_.begin(),
                  projected_workspace_replacements_.end()),
      projected_workspace_replacements_.end());
}

bool VulkanKvFixedBufferRegistry::append_workspace_requirements(
    CompactionLayout &layout,
    std::span<const WorkspaceRequirement> requirements) {
  for (const auto &requirement : requirements) {
    if (!requirement.bytes || !requirement.alignment)
      throw std::invalid_argument("invalid planned workspace requirement");
    validate_accounting_owner(requirement.allocation_accounting);
    const auto geometry = VulkanKvByteRangeGeometry::workspace(
        requirement.bytes, requirement.alignment,
        runtime_->capability_snapshot().min_storage_buffer_offset_alignment);
    if (!geometry)
      return false;
    CompactionLayout::WorkspaceMove move;
    move.lease.record_ = std::make_shared<WorkspaceLease::Record>(layout.owner_, *geometry);
    move.lease.record_->set_address(requirement.address);
    move.lease.record_->identity = requirement.identity;
    move.lease.record_->allocation_accounting = requirement.allocation_accounting;
    move.superseded_sources = requirement.superseded_sources;
    for (const auto &source : move.superseded_sources) {
      if (!source.record_ || source.record_->owner != layout.owner_)
        throw std::invalid_argument("replacement source belongs to another registry");
      layout.superseded_sources_.emplace(source.record_.get(), move.lease.record_.get());
    }
    layout.workspaces_.push_back(std::move(move));
  }
  layout.new_workspace_count_ = requirements.size();
  return true;
}

VulkanKvPlaneByteExtents VulkanKvFixedPagePairRequirement::byte_extents(
    std::size_t reference_pages) const {
  const auto keys = checked::try_multiply(key_stride, reference_pages);
  const auto values = checked::try_multiply(value_stride, reference_pages);
  if (!key_stride || !value_stride || !keys || !values)
    throw std::overflow_error("KV physical plane extent is invalid or overflows");
  return {keys.value(), values.value()};
}

std::size_t VulkanKvFixedPagePairRequirement::reference_pages(
    VulkanKvPlaneByteExtents extents) const {
  if (!key_stride || !value_stride || extents.key_bytes % key_stride ||
      extents.value_bytes % value_stride ||
      extents.key_bytes / key_stride != extents.value_bytes / value_stride)
    throw std::invalid_argument("KV physical extents have incompatible reference geometry");
  return extents.key_bytes / key_stride;
}

namespace {
void account_compaction_layer_retirements(
    std::span<VulkanKvFixedBufferRegistry::CompactionLayer> surviving,
    std::span<const VulkanKvFixedBufferRegistry::CompactionLayer> retiring) {
  // Each declared retirement advances the shared storage generation once.
  // Surviving siblings still own their original exact pages and revisions.
  for (auto &layer : surviving) {
    const auto count = std::ranges::count(
        retiring, layer.storage, &VulkanKvFixedBufferRegistry::CompactionLayer::storage);
    const auto generation = checked::try_add(layer.storage_generation,
                                             static_cast<std::uint64_t>(count));
    if (!generation || generation.value() == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("KV compaction target generation overflows");
    layer.storage_generation = generation.value();
  }
}
} // namespace

std::optional<VulkanKvFixedBufferRegistry::CompactionLayout>
VulkanKvFixedBufferRegistry::plan_compaction_after_retirement(
    const QuiescentServiceGate::Exclusive &exclusive,
    std::span<const VulkanKvCompactionDemand> surviving,
    std::span<const VulkanKvCompactionDemand> retiring,
    std::span<const WorkspaceRequirement> workspaces,
    std::string *failure_diagnostic,
    std::span<const std::uint32_t> restoring_weight_roots,
    std::span<const AllocationAccountingHandle> protected_workspaces) {
  if (!exclusive.binds(*maintenance_gate_))
    throw std::invalid_argument(
        "KV compaction preflight requires this registry's exclusive right");
  auto layout = select_compaction_layout(
      surviving, retiring, workspaces, failure_diagnostic,
      restoring_weight_roots, protected_workspaces);
  if (layout)
    layout->maintenance_generation_ = maintenance_gate_->drained_generation();
  return layout;
}

std::optional<VulkanKvFixedBufferRegistry::CompactionLayout>
VulkanKvFixedBufferRegistry::select_compaction_layout(
    std::span<const VulkanKvCompactionDemand> surviving,
    std::span<const VulkanKvCompactionDemand> retiring,
    std::span<const WorkspaceRequirement> workspaces,
    std::string *failure_diagnostic,
    std::span<const std::uint32_t> restoring_weight_roots,
    std::span<const AllocationAccountingHandle> protected_workspaces,
    CompactionMovement::ReservedDestinations *grant,
    ExistingWorkspaces existing_workspaces, CompactionSources sources,
    const CutoffLayout *binding) {
  if (failure_diagnostic)
    failure_diagnostic->clear();
  CompactionLayout layout;
  layout.owner_ = shared_from_this();
  layout.restoring_weight_roots_.assign(restoring_weight_roots.begin(),
                                        restoring_weight_roots.end());
  std::sort(layout.restoring_weight_roots_.begin(),
            layout.restoring_weight_roots_.end());
  if (std::adjacent_find(layout.restoring_weight_roots_.begin(),
                        layout.restoring_weight_roots_.end()) !=
      layout.restoring_weight_roots_.end())
    throw std::invalid_argument("KV compaction duplicates a restoring weight root");
  layout.layers_ = capture_compaction_layers(surviving);
  if (sources == CompactionSources::NewOnly &&
      (!retiring.empty() || !restoring_weight_roots.empty() ||
       std::ranges::any_of(layout.layers_, [](const auto &layer) {
         return layer.published_pages || !layer.source_ranges.empty();
       }) || std::ranges::any_of(workspaces, [](const auto &need) {
         return !need.superseded_sources.empty();
       })))
    throw std::invalid_argument("new allocation grant cannot retire or move existing sources");
  const auto surviving_layers = layout.layers_.size();
  auto released = capture_compaction_layers(retiring);
  for (auto &layer : released) {
    const auto duplicate = std::find_if(
        layout.layers_.begin(), layout.layers_.end(), [&](const auto &existing) {
          return existing.storage == layer.storage &&
                 existing.storage_layer == layer.storage_layer;
        });
    if (duplicate != layout.layers_.end())
      throw std::invalid_argument("KV compaction preflight duplicates a layer");
    layer.destination_extents = {};
    layout.layers_.push_back(std::move(layer));
  }
  if (!append_workspace_requirements(layout, workspaces)) {
    if (failure_diagnostic) *failure_diagnostic = "workspace_byte_geometry_overflows";
    return std::nullopt;
  }
  if (!pack_compaction(layout, true, false, failure_diagnostic, nullptr, nullptr,
                       protected_workspaces, grant, existing_workspaces, binding))
    return std::nullopt;
  auto layers = std::span(layout.layers_);
  account_compaction_layer_retirements(layers.first(surviving_layers),
                                        layers.subspan(surviving_layers));
  // Retiring sources contributed only to the private available image. Exact
  // surviving/new destinations stay unchanged; validation later requires the
  // retired extents to have actually returned to this registry.
  layout.layers_.resize(surviving_layers);
  track_planned_workspaces(layout);
  return layout;
}

void VulkanKvFixedBufferRegistry::track_planned_workspaces(
    const CompactionLayout &layout) {
  // O(W) tracked workspace records, metadata only. Planned records remain
  // inactive until joint publication; discard expired cancelled plans here.
  std::lock_guard lock(mutex_);
  std::erase_if(workspaces_, [](const auto &old) { return old.expired(); });
  for (std::size_t index = 0; index < layout.new_workspace_count_; ++index)
    workspaces_.emplace_back(layout.workspaces_[index].lease.record_);
}

std::vector<std::shared_ptr<TensorStorage>>
VulkanKvFixedBufferRegistry::CompactionLayout::
    prepare_replacement_workspace_storages(
        const QuiescentServiceGate::Exclusive &exclusive,
        std::span<WorkspaceLease> attention) const {
  if (!owner_ ||
      !exclusive.binds(owner_->maintenance_gate()) ||
      maintenance_generation_ != owner_->maintenance_gate().drained_generation() ||
      attention.size() > new_workspace_count_)
    throw std::logic_error("replacement workspace views lack their exclusive layout");
  return prepare_workspace_handoff(new_workspace_count_ - attention.size(), attention);
}

std::vector<std::shared_ptr<TensorStorage>>
VulkanKvFixedBufferRegistry::CompactionLayout::prepare_workspace_handoff(
    std::size_t stable_count, std::span<WorkspaceLease> attention) const {
  if (stable_count > new_workspace_count_ ||
      attention.size() > new_workspace_count_ - stable_count)
    throw std::logic_error("planned workspace handoff exceeds its grant");
  std::vector<std::shared_ptr<TensorStorage>> result;
  result.reserve(stable_count);
  for (std::size_t i = 0; i < stable_count + attention.size(); ++i) {
    const auto &workspace = workspaces_[i];
    auto &record = *workspace.lease.record_;
    const auto address = i < stable_count ? WorkspaceAddress::Stable
                                         : WorkspaceAddress::Relocatable;
    if (record.active || record.address != address ||
        (i >= stable_count && record.identity.purpose != VulkanKvWorkspacePurpose::Attention))
      throw std::logic_error("planned workspace handoff changed its owner or address kind");
    record.first = workspace.destination;
    if (i < stable_count)
      result.push_back(workspace.lease.storage());
    else
      attention[i - stable_count] = workspace.lease;
  }
  return result;
}

VulkanKvPageLocation VulkanKvFixedBufferRegistry::PlanePlacement::at(std::size_t index) const {
  if (index >= references)
    throw std::out_of_range("KV location exceeds its planned plane");
  // Packing validated the complete extent against this physical buffer.
  return {origin.buffer_id, origin.byte_offset + index * stride};
}

std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>
VulkanKvFixedBufferRegistry::capture_compaction_layers(
    std::span<const VulkanKvCompactionDemand> demands) const {
  std::vector<CompactionLayer> layers;
  for (const auto &demand : demands) {
    auto *storage = demand.storage;
    if (!storage || storage->fixed_buffers_.get() != this ||
        demand.semantic_layer < 0 ||
        demand.semantic_layer >= storage->config_.layer_count ||
        demand.required_pages < 0 ||
        (demand.spare_pages != VulkanKvCompactionSparePages::Preserve &&
         demand.spare_pages != VulkanKvCompactionSparePages::ReleaseExcess))
      throw std::invalid_argument("invalid KV compaction demand");
    const auto layer = storage->config_.storage_layer(demand.semantic_layer);
    if (storage->transferred_layers_[layer])
      throw std::invalid_argument(
          "KV compaction demand names transferred layer");
    auto found =
        std::find_if(layers.begin(), layers.end(), [&](const auto &entry) {
          return entry.storage == storage && entry.storage_layer == layer;
        });
    if (found == layers.end()) {
      CompactionLayer entry;
      entry.storage = storage;
      entry.storage_layer = layer;
      entry.storage_generation = storage->transfer_generation_;
      entry.logical_request = storage->config_.request;
      entry.spare_pages = demand.spare_pages;
      entry.geometry = storage->fixed_page_geometry(layer);
      entry.published_pages = static_cast<int>(storage->published_fixed_reference_count(layer));
      capture_compaction_source_ranges(entry, *storage);
      layers.push_back(std::move(entry));
      found = std::prev(layers.end());
    } else if (found->spare_pages != demand.spare_pages) {
      throw std::invalid_argument(
          "KV compaction aliases disagree about unused reserved pages");
    }
    const auto preserved =
        demand.spare_pages == VulkanKvCompactionSparePages::Preserve
            ? found->source_reference_count()
            : static_cast<std::size_t>(found->published_pages);
    const auto previous = found->geometry.reference_pages(found->destination_extents);
    const auto count = std::max(
        {preserved, previous, static_cast<std::size_t>(demand.required_pages)});
    found->destination_extents = found->geometry.byte_extents(count);
  }
  return layers;
}

void VulkanKvFixedBufferRegistry::capture_compaction_source_ranges(
    CompactionLayer &layer, const VulkanKvPageStorage &storage) const {
  const auto published = storage.published_fixed_reference_count(layer.storage_layer);
  const auto &reserved = storage.fixed_horizons_[layer.storage_layer];
  layer.source_owner = storage.allocation_accounting();
  layer.source_references = published + reserved.size();
  layer.source_address_revision = storage.address_revisions_[layer.storage_layer];
  layer.source_horizon_revision = storage.horizon_revisions_[layer.storage_layer];
  const bool dense = storage.fixed_horizon_is_dense(layer.storage_layer);
  // The caller holds the request placement lease. For R source runs and S
  // registry state intervals, this monitor does O(R log(S + 1) + V) state
  // work for V visited intervals. A fragmented horizon can additionally need
  // O(log P) view lookups per run to locate a replaced tail in P references.
  // Each reserved view lookup is O(log(H + 1)) for H retained horizon runs.
  // This block reads addresses and generations and performs no Vulkan work.
  std::lock_guard lock(mutex_);
  const auto capture = [&](std::size_t references, const auto &at, auto state) {
    for (bool value : {false, true}) {
      const auto stride = value ? layer.geometry.value_stride : layer.geometry.key_stride;
      for (std::size_t start = 0; start < references;) {
        const auto &origin = at(start);
        const auto first = (value ? origin.value_location : origin.key_location).value();
        std::size_t count = references - start;
        if (!dense) {
          const auto &block = *origin.block;
          const auto used = origin.page_index - block.first_page;
          if (used < 0 || used >= block.page_count)
            throw std::logic_error("observed fixed KV slice is outside its run");
          count = std::min(count, static_cast<std::size_t>(block.page_count - used));
          if (count > 1 && at(start + count - 1).block != origin.block) {
            std::size_t present = 1;
            while (count - present > 1) {
              const auto middle = present + (count - present) / 2;
              if (at(start + middle - 1).block == origin.block)
                present = middle;
              else
                count = middle;
            }
            count = present;
          }
        }
        const auto &buffer = buffers_.at(first.buffer_id);
        buffer.states.visit_ranges(first.byte_offset, count * stride,
            [&](std::size_t begin, std::size_t bytes, const auto &slot) {
              const auto relative_page = (begin - first.byte_offset) / stride;
              const auto &view = at(start + relative_page);
              layer.source_ranges.push_back({{first.buffer_id, begin}, bytes,
                  static_cast<std::size_t>(view.page_index), view.generation,
                  slot.allocation_generation(), state, value});
              return true;
            });
        start += count;
      }
    }
  };
  capture(published, [&](std::size_t index) {
    return storage.describe_published_fixed_reference(layer.storage_layer, index);
  }, VulkanKvRegisteredPageState::Occupied);
  capture(reserved.size(), [&](std::size_t index) { return reserved.describe(index); },
          VulkanKvRegisteredPageState::Reserved);
}

bool VulkanKvFixedBufferRegistry::compaction_layout_available(
    std::vector<CompactionLayer> layers) {
  CompactionLayout result;
  result.owner_ = shared_from_this();
  result.layers_ = std::move(layers);
  return pack_compaction(result, false) && result.moves_pages();
}

bool VulkanKvFixedBufferRegistry::fits_empty_contiguous_horizons(
    RequestPagedKvConfig config, std::span<const int> request_pages,
    std::span<const WorkspaceRequirement> workspaces) {
  return fits_contiguous_horizons(std::move(config), request_pages, workspaces,
                                  true);
}

std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>
VulkanKvFixedBufferRegistry::contiguous_horizon_regions(
    RequestPagedKvConfig config, std::span<const int> request_pages) const {
  config.resolve_layer_geometry();
  std::vector<CompactionLayer> regions;
  for (const auto pages : request_pages) {
    if (pages <= 0)
      throw std::invalid_argument("invalid contiguous KV lifetime horizon");
    for (int layer = 0; layer < config.layer_count; ++layer) {
      if (config.storage_layer(layer) != layer ||
          config.residency_for_layer(layer) == KvPageResidencyTier::Cpu)
        continue;
      const auto extent = growth_block_extent(runtime_->capability_snapshot(),
                                              config, layer, 1);
      CompactionLayer interval;
      interval.geometry = {extent.key_page_bytes, extent.key_stride,
                           extent.value_page_bytes, extent.value_stride};
      interval.destination_extents = interval.geometry.byte_extents(pages);
      interval.storage_layer = layer;
      interval.logical_request = config.request;
      regions.push_back(std::move(interval));
    }
  }
  return regions;
}

bool VulkanKvFixedBufferRegistry::fits_contiguous_horizons(
    RequestPagedKvConfig config, std::span<const int> request_pages,
    std::span<const WorkspaceRequirement> workspaces, bool empty_inventory) {
  return contiguous_layout_fits(
      contiguous_horizon_regions(std::move(config), request_pages),
      empty_inventory, workspaces);
}

// Snapshot sources carry no publication authority. They identify reusable
// byte extents in the private projection; omitted owners remain obstacles.
// Intrinsic admission instead asks whether the empty initialized pool fits.
bool VulkanKvFixedBufferRegistry::contiguous_layout_fits(
    std::vector<CompactionLayer> layers, bool empty_inventory,
    std::span<const WorkspaceRequirement> workspaces) {
  return require_layout_projection(std::move(layers), empty_inventory, workspaces)
      .fits(workspaces);
}

// Buffer roles and source/free ranges belong to one coherent registry
// observation. Destinations remain scalar byte geometry; no lease is granted.
struct VulkanKvFixedBufferRegistry::PackingInventory {
  struct Buffer {
    KvContiguousPackingBuffer geometry;
    std::size_t bytes;
    bool kv, initial_kv, draining;
    std::size_t free_bytes, free_suffix;
  };
  std::vector<Buffer> buffers;
  std::vector<VulkanKvByteRanges> available;
  void credit(VulkanKvPageLocation location, std::size_t bytes) {
    auto &ranges = available.at(location.buffer_id);
    if (!ranges.insert(location.byte_offset, bytes))
      process_fatal_invariant("retiring workspace overlaps a projected range");
    auto &buffer = buffers.at(location.buffer_id);
    buffer.free_bytes = ranges.bytes();
    buffer.free_suffix = ranges.free_suffix(buffer.bytes);
  }
};

struct VulkanKvFixedBufferRegistry::LayoutProjection::State {
  CompactionLayout sources;
  PackingInventory inventory;
  State(CompactionLayout captured, PackingInventory ranges)
      : sources(std::move(captured)), inventory(std::move(ranges)) {}
};

// Workspace-only publications select from the same inventory and packer as
// joint KV movement. Their policy pins every unnamed owner in place; only
// explicit superseded source leases contribute reusable bytes.
std::optional<VulkanKvFixedBufferRegistry::CompactionLayout>
VulkanKvFixedBufferRegistry::plan_execution_workspace_replacement(
    const QuiescentServiceGate::Exclusive &exclusive,
    std::span<const WorkspaceRequirement> workspaces,
    std::span<const WorkspaceRequirement> next_attention) {
  if (!exclusive.binds(*maintenance_gate_))
    throw std::invalid_argument("execution workspace replacement has no matching authority");
  std::vector<WorkspaceRequirement> required(workspaces.begin(), workspaces.end());
  required.insert(required.end(), next_attention.begin(), next_attention.end());
  auto layout = select_compaction_layout({}, {}, required, nullptr, {}, {}, nullptr,
                                         ExistingWorkspaces::FixedInPlace);
  if (layout)
    layout->maintenance_generation_ = maintenance_gate_->drained_generation();
  return layout;
}

bool VulkanKvFixedBufferRegistry::execution_workspace_replacement_fits(
    std::span<const WorkspaceRequirement> workspaces,
    std::vector<CompactionLayer> future_kv,
    std::span<const WorkspaceRequirement> future_attention,
    std::span<const WorkspaceRequirement> next_attention,
    std::span<const AllocationAccountingHandle> sources,
    ExistingWorkspaces existing_workspaces) {
  std::vector<WorkspaceRequirement> required(workspaces.begin(), workspaces.end());
  required.insert(required.end(), future_attention.begin(), future_attention.end());
  // The lifetime demand already covers that same owner's next attention
  // window. Keep an independent next owner rather than charging it twice.
  for (const auto &next : next_attention) {
    const auto found = std::ranges::find_if(required, [&](const auto &need) {
      return need.address == next.address && need.identity == next.identity &&
             need.allocation_accounting == next.allocation_accounting;
    });
    if (found == required.end())
      required.push_back(next);
    else {
      found->bytes = std::max(found->bytes, next.bytes);
      found->alignment = std::max(found->alignment, next.alignment);
      found->superseded_sources.insert(found->superseded_sources.end(),
                                      next.superseded_sources.begin(), next.superseded_sources.end());
    }
  }
  return require_layout_projection(std::move(future_kv), false, required,
                                   sources, existing_workspaces).fits(required);
}

bool VulkanKvFixedBufferRegistry::execution_workspace_replacement_satisfies_capacity_bounds(
    std::span<const WorkspaceRequirement> workspaces,
    std::span<const WorkspaceRequirement> next_attention,
    std::vector<CompactionLayer> future_kv,
    std::span<const AllocationAccountingHandle> source_families) {
  std::vector<WorkspaceRequirement> required(workspaces.begin(), workspaces.end());
  required.insert(required.end(), next_attention.begin(), next_attention.end());
  auto projection = require_layout_projection(std::move(future_kv), false, required,
                                               source_families);
  return projection.check(projection.state_->sources.layers_, required, {}, {}, nullptr, true);
}

VulkanKvFixedBufferRegistry::CompactionLayer
VulkanKvFixedBufferRegistry::CompactionLayer::destination_region() const {
  CompactionLayer result;
  result.storage_layer = storage_layer;
  result.geometry = geometry;
  result.logical_request = logical_request;
  result.destination_extents = destination_extents;
  return result;
}

// Capture and validate once, then release the registry monitor before any
// candidate packing. Sources are retained for this invocation's lifetime.
std::optional<VulkanKvFixedBufferRegistry::LayoutProjection>
VulkanKvFixedBufferRegistry::capture_layout_projection(
    std::vector<CompactionLayer> layers, bool empty_inventory,
    std::span<const WorkspaceRequirement> workspaces,
    std::span<const AllocationAccountingHandle> source_families,
    ProjectionSourceObservation *observation,
    ExistingWorkspaces existing_workspaces) {
  if (observation)
    *observation = {};
  CompactionLayout projection;
  projection.owner_ = shared_from_this();
  if (!empty_inventory) {
    projection.projected_source_families_.assign(source_families.begin(),
                                                 source_families.end());
    projection.record_projected_workspace_replacements(workspaces);
  }
  projection.layers_ = std::move(layers);
  for (auto &layer : projection.layers_) {
    if (empty_inventory)
      layer = layer.destination_region();
    layer.storage = nullptr;
    layer.keys = {};
    layer.values = {};
  }
  std::optional<PackingInventory> inventory;
  // Last-owner teardown may reenter the registry, including on capture failure.
  // Keep this guard outside the monitor so exception unwinding unlocks first.
  std::shared_ptr<WorkspaceLease::Record> capture_guard;
  {
    // Copy B buffer records and F free extents and validate the observed
    // source runs as described below. Relocatable workspaces also compare up
    // to W live records against A selected source families in O(W*A). The
    // in-place admission projection skips those comparisons. No packing,
    // driver operation, callback or completion wait runs inside this monitor.
    std::lock_guard lock(mutex_);
    inventory = capture_packing_inventory_locked(projection, false,
                                                 empty_inventory, observation, capture_guard,
                                                 existing_workspaces);
    if (inventory && !empty_inventory && existing_workspaces == ExistingWorkspaces::FixedInPlace) {
      // Retain only explicitly supplied candidate sources. A trial may credit
      // them, but the captured base image still treats every byte as occupied.
      std::unordered_set<const WorkspaceLease::Record *> held;
      for (const auto &need : workspaces)
        for (const auto &source : need.superseded_sources) {
          if (!source.record_ || source.record_->owner.get() != this)
            throw std::invalid_argument("workspace projection has a foreign replacement source");
          if (source.record_->active && held.insert(source.record_.get()).second)
            projection.stable_workspaces_.push_back(source);
        }
    }
  }
  if (!inventory)
    return std::nullopt;
  return LayoutProjection(std::make_shared<LayoutProjection::State>(
      std::move(projection), std::move(*inventory)));
}

VulkanKvFixedBufferRegistry::LayoutProjection
VulkanKvFixedBufferRegistry::require_layout_projection(
    std::vector<CompactionLayer> sources, bool empty_inventory,
    std::span<const WorkspaceRequirement> workspaces,
    std::span<const AllocationAccountingHandle> source_families,
    ExistingWorkspaces existing_workspaces, RequestId incoming_request) {
  ProjectionSourceObservation source;
  auto projection = capture_layout_projection(std::move(sources), empty_inventory,
      workspaces, source_families, &source, existing_workspaces);
  if (projection)
    return std::move(*projection);
  const std::array context{
      ProcessFatalContextValue{"runtime", runtime_->runtime_identity()},
      ProcessFatalContextValue{"request", incoming_request.value},
      ProcessFatalContextValue{"source_request", source.request.value},
      ProcessFatalContextValue{"layer_plus_one", static_cast<std::uint64_t>(source.storage_layer + 1)},
      ProcessFatalContextValue{"page_generation", source.page_generation},
      ProcessFatalContextValue{"buffer", source.location.buffer_id},
      ProcessFatalContextValue{"offset", source.location.byte_offset},
      ProcessFatalContextValue{"bytes", source.bytes},
      ProcessFatalContextValue{"expected_state", static_cast<std::uint64_t>(
          source.expected_state.value_or(VulkanKvRegisteredPageState::Unavailable))},
      ProcessFatalContextValue{"observed_state", static_cast<std::uint64_t>(
          source.observed_state.value_or(VulkanKvRegisteredPageState::Unavailable))},
  };
  process_fatal_invariant_with_context(
      source.reason ? source.reason : "KV layout source inventory is inconsistent", context);
}

// The canonical packer sees the same normalized source credit for every trial.
// Captured source guards do not authorize writes; live grants still precede
// work.
bool VulkanKvFixedBufferRegistry::LayoutProjection::fits(
    std::span<const WorkspaceRequirement> workspaces) const {
  std::vector<CompactionLayer> destinations;
  destinations.reserve(state_->sources.layers_.size());
  for (const auto &layer : state_->sources.layers_)
    destinations.push_back(layer.destination_region());
  return fits(std::move(destinations), workspaces);
}

bool VulkanKvFixedBufferRegistry::LayoutProjection::fits(
    std::vector<CompactionLayer> destinations,
    std::span<const WorkspaceRequirement> workspaces,
    std::span<const std::uint32_t> released_weight_roots,
    std::span<const WorkspaceLease> released_weight_ranges,
    std::string *failure_diagnostic) const {
  return check(std::move(destinations), workspaces, released_weight_roots,
               released_weight_ranges, failure_diagnostic, false);
}

bool VulkanKvFixedBufferRegistry::LayoutProjection::plan_cutoff(
    CutoffLayout &cutoff, std::span<const WorkspaceRequirement> workspaces,
    std::string *failure_diagnostic, WorkspaceLifetime *future) const {
  std::vector<CompactionLayer> destinations;
  destinations.reserve(state_->sources.layers_.size());
  for (const auto &layer : state_->sources.layers_)
    destinations.push_back(layer.destination_region());
  return check(std::move(destinations), workspaces, {}, {}, failure_diagnostic,
               false, &cutoff, future);
}

bool VulkanKvFixedBufferRegistry::LayoutProjection::check(
    std::vector<CompactionLayer> destinations,
    std::span<const WorkspaceRequirement> workspaces,
    std::span<const std::uint32_t> released_weight_roots,
    std::span<const WorkspaceLease> released_weight_ranges,
    std::string *failure_diagnostic, bool capacity_bounds, CutoffLayout *cutoff,
    WorkspaceLifetime *future) const {
  const auto packing = capacity_bounds ? PackingMode::CapacityBounds : PackingMode::CheckFit;
  if (failure_diagnostic)
    failure_diagnostic->clear();
  const auto refused = [&](const char *reason) {
    if (failure_diagnostic)
      *failure_diagnostic = reason;
    return false;
  };
  CompactionLayout target;
  target.owner_ = state_->sources.owner_;
  target.layers_ = std::move(destinations);
  // Cutoff binds to the physical source set. Only explicit supersession
  // authorizes retiring a scratch lease. A matching accounting family
  // alone does not release detached or still referenced generations.
  if (!cutoff)
    target.record_projected_workspace_replacements(workspaces);
  // A source observation is reusable across different desired-workspace
  // trials. Retain every old movable range unless this trial explicitly
  // replaces its family, including a source initially captured as replaced.
  // O(R log R + W log(R+1)) metadata for R requirements and W retained ranges;
  // all source/free-byte validation remains with the original capture.
  target.workspaces_.reserve(state_->sources.workspaces_.size() +
      state_->sources.projected_workspace_sources_.size() + workspaces.size());
  const auto append_retained = [&](const auto &sources) {
    for (const auto &source : sources) {
      const auto &family = source.lease.record_->allocation_accounting;
      if (!family || !std::binary_search(
              target.projected_workspace_replacements_.begin(),
              target.projected_workspace_replacements_.end(), family))
        target.workspaces_.push_back(source);
    }
  };
  append_retained(state_->sources.workspaces_);
  append_retained(state_->sources.projected_workspace_sources_);
  if (!target.owner_->append_workspace_requirements(target, workspaces))
    return refused("workspace requirement exceeds initialized backing");
  // A declared retired movable source contributes bytes but no destination.
  // Preserve all other captured readers and their original range demand.
  std::erase_if(target.workspaces_, [&](const auto &source) {
    return source.has_source && target.owner_->supersedes_workspace(target, *source.lease.record_);
  });
  // The same explicit source declaration funds a stopped joint layout and
  // its detached forecast. Unselected stable workspaces remain obstacles.
  // Copy the captured inventory only when this trial actually retires one.
  std::optional<PackingInventory> replacement_inventory;
  for (const auto &source : state_->sources.stable_workspaces_) {
    const auto &record = *source.record_;
    if (!target.owner_->supersedes_workspace(target, record))
      continue;
    if (!replacement_inventory)
      replacement_inventory.emplace(state_->inventory);
    replacement_inventory->credit(record.first, record.geometry.charged_bytes());
  }
  if (released_weight_roots.empty() && released_weight_ranges.empty()) {
    if (!target.owner_->pack_compaction_regions(target,
            replacement_inventory ? *replacement_inventory : state_->inventory,
            packing, failure_diagnostic, cutoff))
      return false;
    if (!future || !future->active)
      return true;
    // Check future KV against the actual stable destinations before any
    // reader drains. Keep only the new workspace prefix used by the same
    // lifetime check as a stopped grant. Explicit old stable leases retire.
    std::erase_if(target.workspaces_, [](const auto &move) { return move.has_source; });
    for (const auto &source : state_->sources.stable_workspaces_)
      if (target.owner_->supersedes_workspace(target, *source.record_))
        target.superseded_workspaces_.push_back({source, source.location(), {}, 0, {}, true});
    if (!target.preserves_workspace_lifetimes(
            std::move(future->layers), future->attention, future->sources))
      return refused("cutoff_fixed_gpu_lifetime");
    return true;
  }
  // A trial can price a whole-layer move before draining its readers. Stable
  // workspaces still require initialized KV backing and cannot use these roots.
  auto inventory = replacement_inventory ? std::move(*replacement_inventory)
                                         : state_->inventory;
  for (const auto id : released_weight_roots) {
    auto &buffer = inventory.buffers.at(id);
    if (buffer.kv || buffer.initial_kv || buffer.draining)
      return refused("released weight root is already KV or draining");
    auto &available = inventory.available.at(id);
    if (buffer.bytes && !available.insert(0, buffer.bytes))
      throw std::logic_error("weight projection already has a free range");
    buffer.kv = true;
    buffer.free_bytes = buffer.bytes;
    buffer.free_suffix = buffer.bytes;
  }
  for (const auto &lease : released_weight_ranges) {
    if (!lease.record_ ||
        lease.record_->identity.purpose != VulkanKvWorkspacePurpose::ModelWeight ||
        std::ranges::none_of(state_->sources.stable_workspaces_, [&](const auto &held) {
          return held.record_ == lease.record_;
        }))
      return refused("released weight range is not a captured model-weight lease");
    const auto location = lease.location();
    auto &buffer = inventory.buffers.at(location.buffer_id);
    if (!buffer.kv || buffer.draining)
      return refused("released weight range has no available KV backing");
    auto &available = inventory.available.at(location.buffer_id);
    if (!available.insert(location.byte_offset, lease.charged_bytes()))
      return refused("released weight range overlaps existing free capacity");
    buffer.free_bytes = available.bytes();
    buffer.free_suffix = available.free_suffix(buffer.bytes);
  }
  return target.owner_->pack_compaction_regions(
      target, inventory, packing, failure_diagnostic);
}

std::optional<bool> VulkanKvFixedBufferRegistry::project_contiguous_layout(
    std::vector<CompactionLayer> layers, bool empty_inventory,
    std::span<const WorkspaceRequirement> workspaces,
    std::span<const AllocationAccountingHandle> source_families,
    ProjectionSourceObservation *observation,
    ExistingWorkspaces existing_workspaces) {
  // Physical source guards move into the observation; fits copies only scalar
  // destinations. Compatibility callers use exactly one observation/trial.
  auto projection =
      capture_layout_projection(std::move(layers), empty_inventory, workspaces,
                                source_families, observation, existing_workspaces);
  if (!projection)
    return std::nullopt;
  return projection->fits(workspaces);
}

bool VulkanKvFixedBufferRegistry::pack_compaction(
    CompactionLayout &result, bool verify_storage, bool empty_inventory,
    std::string *failure_diagnostic, bool *sources_current,
    ProjectionSourceObservation *source_observation,
    std::span<const AllocationAccountingHandle> protected_workspaces,
    CompactionMovement::ReservedDestinations *grant,
    ExistingWorkspaces existing_workspaces,
    const CutoffLayout *binding) {
  // Planning holds this monitor for source validation, inventory capture and
  // stream packing, with the costs documented below. Reserving this layout
  // also updates the free intersections before another owner can take them.
  // All three operate on host range records.
  // Preserve the same last-owner release boundary on exceptional capture.
  std::shared_ptr<WorkspaceLease::Record> capture_guard;
  std::lock_guard lock(mutex_);
  auto inventory = capture_packing_inventory_locked(
      result, verify_storage, empty_inventory, source_observation, capture_guard,
      existing_workspaces, protected_workspaces);
  if (sources_current)
    *sources_current = bool(inventory);
  if (!inventory) {
    if (failure_diagnostic)
      *failure_diagnostic = "source_inventory_changed";
    return false;
  }
  if (!pack_compaction_regions(result, *inventory, PackingMode::Place, failure_diagnostic, nullptr, binding))
    return false;
  if (grant)
    claim_packed_compaction_locked(result, *grant);
  return true;
}

bool VulkanKvFixedBufferRegistry::supersedes_workspace(
    const CompactionLayout &layout, const WorkspaceLease::Record &record) const noexcept {
  using Purpose = VulkanKvWorkspacePurpose;
  const bool transient_execution = record.identity.purpose == Purpose::SharedExecution ||
      record.identity.purpose == Purpose::ExecutionAttention ||
      record.identity.purpose == Purpose::RequestSlot ||
      record.identity.purpose == Purpose::RequestSlotAuxiliary;
  const auto found = layout.superseded_sources_.find(&record);
  if (found == layout.superseded_sources_.end())
    return false;
  const auto &next = *found->second;
  if (record.address == WorkspaceAddress::Stable)
    return transient_execution && next.address == WorkspaceAddress::Stable;
  return next.address == WorkspaceAddress::Relocatable &&
         record.identity.purpose == Purpose::Attention && next.identity == record.identity &&
         next.allocation_accounting == record.allocation_accounting &&
         next.geometry.payload_bytes() != record.geometry.payload_bytes();
}

std::optional<VulkanKvFixedBufferRegistry::PackingInventory>
VulkanKvFixedBufferRegistry::capture_packing_inventory_locked(
    CompactionLayout &result, bool verify_storage, bool empty_inventory,
    ProjectionSourceObservation *source_observation,
    std::shared_ptr<WorkspaceLease::Record> &capture_guard,
    ExistingWorkspaces existing_workspaces,
    std::span<const AllocationAccountingHandle> protected_workspaces) {
  const auto capture_workspace = [&](const std::shared_ptr<WorkspaceLease::Record> &record) {
    if (!record || !record->active)
      return;
    CompactionLayout::WorkspaceMove move;
    move.lease.record_ = record;
    move.source = move.lease.location();
    move.has_source = true;
    const bool protected_workspace = record->allocation_accounting &&
        std::ranges::find(protected_workspaces, record->allocation_accounting) !=
            protected_workspaces.end();
    if (!protected_workspace && supersedes_workspace(result, *record)) {
      result.superseded_workspaces_.push_back(std::move(move));
      return;
    }
    if (existing_workspaces == ExistingWorkspaces::FixedInPlace)
      return; // Omitted owners stay occupied; this plan must not pin their lifetime.
    if (record->address == WorkspaceAddress::Stable || protected_workspace) {
      result.stable_workspaces_.push_back(std::move(move.lease));
      return;
    }
    const bool replaced_scratch = record->allocation_accounting &&
        std::binary_search(result.projected_workspace_replacements_.begin(),
                           result.projected_workspace_replacements_.end(),
                           record->allocation_accounting);
    if (replaced_scratch)
      result.projected_workspace_sources_.push_back(std::move(move));
    else
      result.workspaces_.push_back(std::move(move));
  };
  if (!empty_inventory) {
    if (existing_workspaces == ExistingWorkspaces::Relocatable) {
      for (const auto &weak : workspaces_) {
        capture_guard = weak.lock();
        capture_workspace(capture_guard);
      }
    } else {
      // Fixed-in-place policy needs only the explicit replacement sources.
      // In particular, a scoped move must not retain unrelated live leases
      // and delay capacity returns from a concurrent disjoint request.
      std::unordered_set<const WorkspaceLease::Record *> captured;
      for (const auto &need : result.workspaces_)
        for (const auto &source : need.superseded_sources)
          if (captured.insert(source.record_.get()).second)
            capture_workspace(source.record_);
    }
  }
  CompactionSourceRanges sources;
  if (!empty_inventory) {
    auto captured =
        compaction_source_ranges_locked(result, verify_storage, source_observation);
    if (!captured) {
      return std::nullopt;
    }
    sources = std::move(*captured);
  }
  const auto role = [&](const Entry &entry) {
    return empty_inventory ? entry.spec.initial_role : entry.role;
  };
  PackingInventory inventory;
  for (const auto id : result.restoring_weight_roots_) {
    const auto &entry = buffers_.at(id);
    if (entry.draining || entry.role != VulkanKvRegisteredBufferRole::Kv ||
        entry.spec.initial_role != VulkanKvRegisteredBufferRole::Weight)
      throw std::invalid_argument("KV compaction weight source is unavailable");
    // The excluded root may be read by this movement, but every live byte
    // must have a declared relocation source before it can become Weight.
    auto accounted = entry.free_ranges.bytes() +
                     entry.state_bytes(VulkanKvRegisteredPageState::Unavailable);
    for (const auto &range : sources[id])
      accounted += range.extent();
    if (entry.weight_readers || accounted != entry.states.size()) {
      if (source_observation) {
        source_observation->reason = "restoring_weight_root_has_unowned_ranges";
        source_observation->location = {id, 0};
      }
      return std::nullopt;
    }
  }
  auto &available = inventory.available;
  available.resize(buffers_.size());
  for (std::size_t id = 0; id < buffers_.size(); ++id) {
    const auto &entry = buffers_[id];
    if (empty_inventory) {
      if (role(entry) == VulkanKvRegisteredBufferRole::Kv &&
          !entry.states.empty())
        available[id].insert(0, entry.states.size());
    } else {
      available[id] = entry.free_ranges;
      for (const auto &range : sources[id])
        if (!available[id].insert(range.offset(), range.extent()))
          throw std::logic_error(
              "compaction source overlaps the free byte inventory");
    }
  }
  for (std::uint32_t id = 0; id < buffers_.size(); ++id) {
    const auto &entry = buffers_[id];
    const bool restoring = std::binary_search(result.restoring_weight_roots_.begin(),
                                               result.restoring_weight_roots_.end(), id);
    inventory.buffers.push_back(
        {{entry.spec.page_area_origin_bytes, entry.spec.page_stride_bytes,
          entry.key_preferred, entry.value_preferred},
         entry.states.size(),
         role(entry) == VulkanKvRegisteredBufferRole::Kv,
         entry.spec.initial_role == VulkanKvRegisteredBufferRole::Kv,
         restoring || (!empty_inventory && entry.draining),
         entry.free_ranges.bytes(),
         entry.free_ranges.free_suffix(entry.states.size())});
  }
  return inventory;
}

// Shared stream construction/packing for stopped destinations and read-only
// trials. Detached trials use immutable geometry/free extents, not live state.
// S streams, B buffers, F free extents: O(S log(S+1)+S*B*F), two attempts.
bool VulkanKvFixedBufferRegistry::pack_compaction_regions(
    CompactionLayout &result, const PackingInventory &inventory,
    PackingMode mode, std::string *failure_diagnostic,
    CutoffLayout *capture, const CutoffLayout *binding) {
  enum class StreamKind : std::uint64_t { Kv, Workspace };
  struct Stream : KvContiguousPackingStream {
    PlanePlacement *plane;
    CompactionLayout::WorkspaceMove *workspace;
    int storage_layer;
    std::optional<VulkanKvPageLocation> pinned;
  };
  std::vector<Stream> streams;
  // In the no-relocation control, admit only in-place growth. A published
  // plane determines its destination origin; unowned ranges still use the
  // same packing policy. Each source is visited once and pinned claims are
  // removed from the detached inventory before packing the remaining streams.
  const auto pin_plane = [&](const auto &layer, Stream &stream, bool value) {
    for (const auto &source : layer.source_ranges) {
      if (source.value != value ||
          source.first_page >= stream.geometry.charged_bytes() / stream.stride)
        continue;
      const auto offset = source.first_page * stream.stride;
      if (source.first.byte_offset < offset)
        return false;
      const VulkanKvPageLocation origin{source.first.buffer_id,
                                        source.first.byte_offset - offset};
      if (stream.pinned && *stream.pinned != origin)
        return false;
      stream.pinned = origin;
    }
    return true;
  };
  for (auto &layer : result.layers_) {
    const auto count = layer.geometry.reference_pages(layer.destination_extents);
    if (!count)
      continue;
    for (const bool value : {false, true}) {
      auto &pages = value ? layer.values : layer.keys;
      const auto stride = value ? layer.geometry.value_stride : layer.geometry.key_stride;
      const auto payload = value ? layer.geometry.value_payload : layer.geometry.key_payload;
      streams.push_back({
          {VulkanKvByteRangeGeometry::operand(payload, stride).repeated(count),
           stride, value ? KvContiguousStreamRole::Value : KvContiguousStreamRole::Key,
           {layer.logical_request.value, static_cast<std::uint64_t>(StreamKind::Kv),
            static_cast<std::uint64_t>(layer.storage_layer), value}},
          &pages, nullptr, layer.storage_layer, {}});
      if (relocation_disabled_ && !pin_plane(layer, streams.back(), value)) {
        if (failure_diagnostic)
          *failure_diagnostic = "existing_kv_plane_requires_relocation";
        return false;
      }
    }
  }
  for (auto &workspace : result.workspaces_) {
    const auto &identity = workspace.lease.record_->identity;
    streams.push_back({
        {workspace.lease.record_->geometry, 0, KvContiguousStreamRole::Workspace,
         {identity.request.value, static_cast<std::uint64_t>(StreamKind::Workspace),
          static_cast<std::uint64_t>(identity.purpose), identity.logical_offset}},
        nullptr, &workspace, -1, {}});
    if (relocation_disabled_ && workspace.has_source)
      streams.back().pinned = workspace.source;
  }
  const auto fail = [&](const Stream &stream, const char *reason,
                         const std::vector<VulkanKvByteRanges> *available = nullptr) {
    if (!failure_diagnostic)
      return;
    *failure_diagnostic = std::string(reason) + " stream=" +
        (stream.workspace ? "workspace" : stream.role == KvContiguousStreamRole::Value ? "value" : "key") +
        " layer=" + std::to_string(stream.storage_layer) +
        " required_bytes=" + std::to_string(stream.geometry.charged_bytes()) +
        " alignment_bytes=" + std::to_string(stream.geometry.alignment()) +
        " compatible_buffers=" + std::to_string(stream.compatible.size());
    if (stream.workspace) {
      const auto &identity = stream.workspace->lease.record_->identity;
      *failure_diagnostic += " workspace_purpose=" +
          std::to_string(static_cast<unsigned>(identity.purpose)) +
          " workspace_offset=" + std::to_string(identity.logical_offset);
    }
    for (std::size_t id = 0; id < inventory.buffers.size(); ++id) {
      const auto &entry = inventory.buffers[id];
      *failure_diagnostic +=
          " [remaining_buffer=" + std::to_string(id) +
          " capacity_bytes=" + std::to_string(entry.bytes) +
          " free_bytes=" + std::to_string(entry.free_bytes) +
          " initially_free_tail_bytes=" + std::to_string(entry.free_suffix);
      if (available)
        for (const auto &[begin, end] : available->at(id))
          *failure_diagnostic += " range_bytes=" + std::to_string(begin) + ":" + std::to_string(end - begin);
      *failure_diagnostic += "]";
    }
  };
  for (auto &stream : streams) {
    for (std::uint32_t id = 0; id < inventory.buffers.size(); ++id) {
      const auto &entry = inventory.buffers[id];
      if (!entry.draining && entry.kv &&
          stream.geometry.charged_bytes() <= entry.bytes &&
          (!stream.workspace ||
           stream.workspace->lease.record_->address !=
               WorkspaceAddress::Stable ||
           entry.initial_kv))
        stream.compatible.push_back(id);
    }
    if (stream.compatible.empty()) {
      fail(stream, "no_compatible_buffer");
      return false;
    }
  }
  if (mode == PackingMode::CapacityBounds)
    return kv_contiguous_capacity_bounds(streams, inventory.available, fail);
  std::vector<VulkanKvByteRanges> available_in_place;
  std::vector<Stream> pinned;
  if (relocation_disabled_) {
    available_in_place = inventory.available;
    for (auto &stream : streams) {
      if (!stream.pinned)
        continue;
      const auto place = *stream.pinned;
      if (std::ranges::find(stream.compatible, place.buffer_id) == stream.compatible.end() ||
          !available_in_place[place.buffer_id].erase(
              place.byte_offset, stream.geometry.charged_bytes())) {
        fail(stream, "fixed_source_cannot_grow_in_place", &available_in_place);
        return false;
      }
      stream.destination = place;
      pinned.push_back(stream);
    }
    std::erase_if(streams, [](const auto &stream) { return stream.pinned.has_value(); });
  }
  const auto &available = relocation_disabled_ ? available_in_place : inventory.available;
  const auto buffer_geometry = [&](std::uint32_t id) {
    return inventory.buffers[id].geometry;
  };
  // A committed reader cutoff fixes the addresses. A shorter MTP commit
  // may use a prefix of a plane. Equal workspace roles and shapes can swap
  // sources, just as in the movement assignment below.
  const auto slot_key = [](const Stream &stream) -> CutoffLayout::Key {
    return {stream.logical_owner, stream.geometry.alignment(),
            stream.workspace ? stream.geometry.charged_bytes() : stream.stride,
            stream.workspace ? stream.geometry.payload_bytes() : 0,
            stream.workspace && stream.workspace->lease.record_->address == WorkspaceAddress::Stable};
  };
  if (binding) {
    if (capture || binding->owner_ != this || binding->packing_count_ != 1)
      process_fatal_invariant("invalid cutoff placement count or registry");
    auto remaining = available;
    std::map<CutoffLayout::Key, std::size_t> used;
    for (auto &stream : streams) {
      const auto key = slot_key(stream);
      const auto found = binding->slots_.find(key);
      const auto index = used[key]++;
      if (found == binding->slots_.end() || index >= found->second.size()) {
        fail(stream, "missing_cutoff_destination");
        if (failure_diagnostic)
          *failure_diagnostic += " logical_request=" + std::to_string(stream.logical_owner[0]) +
              " role=" + std::to_string(stream.logical_owner[2]) +
              " source=" + std::to_string(stream.workspace && stream.workspace->has_source) +
              " occurrence=" + std::to_string(index);
        return false;
      }
      const auto &slot = found->second[index];
      const auto id = slot.first.buffer_id;
      const auto bytes = stream.geometry.charged_bytes();
      if (bytes > slot.bytes ||
          std::ranges::find(stream.compatible, id) == stream.compatible.end() ||
          !remaining[id].erase(slot.first.byte_offset, bytes)) {
        fail(stream, bytes > slot.bytes ? "cutoff_extent_grew" :
             std::ranges::find(stream.compatible, id) == stream.compatible.end()
                 ? "cutoff_buffer_changed" : "cutoff_range_occupied");
        if (failure_diagnostic)
          *failure_diagnostic += " cutoff_bytes=" + std::to_string(slot.bytes) +
              " logical_request=" + std::to_string(stream.logical_owner[0]) +
              " role=" + std::to_string(stream.logical_owner[2]);
        return false;
      }
      stream.destination = slot.first;
    }
  } else {
    ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::KvLayoutPacking);
    if (capture && ++capture->packing_count_ != 1)
      process_fatal_invariant("repeated cutoff placement calculation");
    if (!pack_kv_contiguous_ranges(streams, available, buffer_geometry, fail))
      return false;
    if (capture) {
      capture->owner_ = this;
      for (const auto &stream : streams)
        capture->slots_[slot_key(stream)].push_back(
            {*stream.destination, stream.geometry.charged_bytes()});
    }
  }
  if (mode == PackingMode::CheckFit && !capture)
    return true;
  streams.insert(streams.end(), pinned.begin(), pinned.end());
  for (auto &stream : streams) {
    const auto destination = stream.destination.value();
    if (stream.workspace) {
      stream.workspace->destination = destination;
      stream.workspace->destination_bytes = stream.geometry.charged_bytes();
    } else {
      *stream.plane = {destination, stream.stride, stream.geometry.charged_bytes() / stream.stride};
    }
  }
  if (failure_diagnostic)
    failure_diagnostic->clear();

  if (mode == PackingMode::CheckFit)
    return true;

  // Identical scratch roles/shapes own interchangeable target slots. Target
  // ranges are already fixed above; assign matching sources first so adding
  // one slot or revisiting a canonical layout does not permute old scratch.
  // This O(W^2) assignment changes no chosen range or logical allocation role.
  using WorkspaceKey = std::tuple<std::array<std::uint64_t, 4>, std::size_t,
                                  std::size_t, std::size_t, WorkspaceAddress>;
  std::map<WorkspaceKey, std::vector<CompactionLayout::WorkspaceMove *>> groups;
  for (auto &stream : streams)
    if (stream.workspace && !stream.pinned)
      groups[{stream.logical_owner, stream.geometry.payload_bytes(),
              stream.geometry.charged_bytes(), stream.geometry.alignment(),
              stream.workspace->lease.record_->address}].push_back(stream.workspace);
  const auto location_less = [](const auto &a, const auto &b) {
    return std::tie(a.buffer_id, a.byte_offset) < std::tie(b.buffer_id, b.byte_offset);
  };
  for (auto &[_, group] : groups) {
    if (group.size() < 2)
      continue;
    std::vector<VulkanKvPageLocation> destinations;
    for (const auto *workspace : group)
      destinations.push_back(workspace->destination);
    std::sort(destinations.begin(), destinations.end(), location_less);
    std::vector<bool> assigned(destinations.size(), false);
    std::vector<CompactionLayout::WorkspaceMove *> remaining;
    for (auto *workspace : group) {
      const auto found = workspace->lease.record_->active
          ? std::find(destinations.begin(), destinations.end(), workspace->source)
          : destinations.end();
      if (found == destinations.end()) {
        remaining.push_back(workspace);
        continue;
      }
      const auto index = static_cast<std::size_t>(found - destinations.begin());
      if (assigned[index])
        throw std::logic_error("canonical workspace target has duplicate sources");
      assigned[index] = true;
      workspace->destination = *found;
    }
    auto next = remaining.begin();
    for (std::size_t index = 0; index < destinations.size(); ++index)
      if (!assigned[index])
        (*next++)->destination = destinations[index];
  }

  return true;
}

bool VulkanKvFixedBufferRegistry::CompactionLayout::moves_pages()
    const noexcept {
  if (new_workspace_count_ || relocates_workspaces())
    return true;
  for (const auto &layer : layers_) {
    for (const auto &range : layer.source_ranges) {
      const auto &destination = range.value ? layer.values : layer.keys;
      if (range.first_page < destination.size() &&
          destination[range.first_page] != range.first)
        return true;
    }
  }
  return false;
}

bool VulkanKvFixedBufferRegistry::CompactionLayout::requires_publication()
    const noexcept {
  return moves_pages() ||
         std::any_of(layers_.begin(), layers_.end(), [](const auto &layer) {
           return layer.keys.size() != layer.source_reference_count() ||
                  layer.values.size() != layer.source_reference_count();
         });
}

bool VulkanKvFixedBufferRegistry::CompactionLayout::relocates_workspaces()
    const noexcept {
  // O(W) immutable plan metadata, no locks or GPU work. New requirements are
  // the leading entries and have no previous allocation to relocate.
  for (std::size_t index = new_workspace_count_; index < workspaces_.size();
       ++index) {
    const auto &workspace = workspaces_[index];
    if (workspace.destination_bytes && workspace.source != workspace.destination)
      return true;
  }
  return false;
}

struct VulkanKvFixedBufferRegistry::CompactionMovement::PendingSlotWorkspace {
  VulkanKvFixedBufferRegistry &owner;
  std::size_t bytes;
  bool reserved = false;

  ~PendingSlotWorkspace() { return_capacity(); }

  void reserve_capacity() {
    if (reserved)
      return;
    // O(1) capacity publication under the registry mutex. The exclusive
    // maintenance right prevents serving from claiming the stopped inventory.
    std::lock_guard lock(owner.mutex_);
    if (owner.slot_workspace_pending_bytes_)
      throw std::logic_error("slot workspace capacity is already reserved");
    owner.slot_workspace_pending_bytes_ = bytes;
    reserved = true;
  }

  void return_capacity() noexcept {
    if (!reserved)
      return;
    std::lock_guard lock(owner.mutex_);
    return_capacity_locked();
  }

  void return_capacity_locked() noexcept {
    if (!reserved || owner.slot_workspace_pending_bytes_ != bytes)
      process_fatal_invariant("invalid slot workspace capacity retirement");
    owner.slot_workspace_pending_bytes_ = 0;
    reserved = false;
  }
};

// Keep newly acquired destination bytes unavailable to other allocations.
// Ranges already owned by the movement's source allocate no second lease.
struct VulkanKvFixedBufferRegistry::CompactionMovement::ReservedDestinations {
  explicit ReservedDestinations(VulkanKvFixedBufferRegistry &registry)
      : owner(registry) {}
  using Range = CompactionLayout::DestinationRange;
  VulkanKvFixedBufferRegistry &owner;
  std::vector<Range> ranges;
  std::vector<std::shared_ptr<PublishedRange>> scoped_sources;
  // The copy may still read these owners. Keep them alive across CPU tier
  // publication without excluding transfer pins or returning bytes to the pool.
  std::vector<std::shared_ptr<PublishedRange>> evacuating_sources;
  std::vector<std::shared_ptr<FixedRun>> evacuating_runways;
  std::vector<VulkanKvByteRanges> evacuating_inventory;
  std::vector<CompactionLayer> evacuating_layers;
  std::vector<Range> evacuated_destinations;
  bool active = false;
  bool scoped = false;
  bool notify_return = true;

  ~ReservedDestinations() {
    if (!active)
      return;
    {
      std::lock_guard lock(owner.mutex_);
      release_locked();
    }
    if (notify_return)
      owner.runtime_->notify_allocation_progress();
  }

  // Collect the free intersection of one validated destination.
  // A lookup and traversal of only intersecting extents leave the map intact.
  static void collect_intersections(VulkanKvPageLocation first, std::size_t bytes,
                                    const VulkanKvByteRanges &inventory,
                                    std::vector<Range> &result) {
    const auto begin = static_cast<std::size_t>(first.byte_offset);
    const auto end = checked::try_add(begin, bytes).value();
    const auto &entries = inventory.entries();
    auto next = entries.lower_bound(begin);
    if (next != entries.begin() && std::prev(next)->second > begin)
      --next;
    for (; next != entries.end() && next->first < end; ++next) {
      const auto from = std::max(begin, next->first);
      const auto to = std::min(end, next->second);
      result.push_back({{first.buffer_id, from}, to - from});
    }
  }

  void collect(VulkanKvPageLocation first, std::size_t bytes) {
    collect_intersections(first, bytes, owner.buffers_[first.buffer_id].free_ranges,
                          ranges);
    if (!evacuating_inventory.empty())
      collect_intersections(first, bytes, evacuating_inventory[first.buffer_id],
                            evacuated_destinations);
  }
  void claim_locked() noexcept;
  void release_locked() noexcept;
  bool claim_evacuated_locked() noexcept;
};

VulkanKvFixedBufferRegistry::CompactionMovement::CompactionMovement(
    CompactionLayout layout)
    : layout_(std::move(layout)) {}
VulkanKvFixedBufferRegistry::CompactionMovement::~CompactionMovement() =
    default;
VulkanKvFixedBufferRegistry::CompactionMovement::CompactionMovement(
    CompactionMovement &&) noexcept = default;

VulkanKvFixedBufferRegistry::WorkspaceLease
VulkanKvFixedBufferRegistry::CompactionMovement::workspace_allocation(
    std::size_t index) const {
  if (!executed_ || index >= layout_.new_workspace_count_)
    throw std::logic_error("workspace allocation requested before publication or out of range");
  return layout_.workspaces_[index].lease;
}

// A reservation owns both unpublished plane tails. Publishing a prefix
// transfers those bytes to the layer. Abandoned growth keeps the remainder
// with this reservation.
class VulkanKvFixedBufferRegistry::FixedRun {
public:
  FixedRun(std::shared_ptr<VulkanKvFixedBufferRegistry> registry,
           AllocationAccountingHandle owner, GrowthInterval interval, Pair origin)
      : registry_(std::move(registry)), owner_(std::move(owner)),
        interval_(std::move(interval)), origin_(std::move(origin)) {}
  ~FixedRun() {
    if (active_ && remaining())
      registry_->release_unassigned_run(*this, consumed_);
  }
  FixedRun(const FixedRun &) = delete;
  FixedRun &operator=(const FixedRun &) = delete;

  std::size_t size() const noexcept { return interval_.count; }
  std::size_t remaining() const noexcept { return size() - consumed_; }
  const Pair &origin() const noexcept { return origin_; }
  const auto &geometry() const noexcept { return interval_.geometry; }
  int logical_begin() const noexcept { return block_->first_page; }
  std::size_t remaining_begin() const noexcept {
    return static_cast<std::size_t>(logical_begin()) + consumed_;
  }
  void attach(RequestId request, int layer, int logical_start) {
    const auto count = checked::try_narrow<int>(size());
    if (!count || logical_start < 0 || !checked::try_add(logical_start, count.value()))
      throw std::overflow_error("fixed KV run exceeds logical coordinate range");
    auto block = std::make_shared<VulkanKvPhysicalBlock>();
    block->request = request;
    block->storage_layer = layer;
    block->first_page = logical_start;
    block->page_count = count.value();
    block->key_page_stride_bytes = geometry().key_stride;
    block->value_page_stride_bytes = geometry().value_stride;
    block->runtime_identity = registry_->runtime_->runtime_identity();
    block->device_identity = registry_->runtime_->physical_device_identity();
    block->keys = registry_->buffer(origin_.key.buffer_id);
    block->values = registry_->buffer(origin_.value.buffer_id);
    block->fixed_registration = true;
    first_generation_ = claim_page_generations(size());
    block_ = std::move(block);
  }
  VulkanKvPhysicalPage describe(std::size_t index) const {
    const auto offset = consumed_ + index;
    const auto location = interval_.at(origin_, offset);
    auto result = VulkanKvPhysicalPage(
        block_, block_->first_page + static_cast<int>(offset), first_generation_ + offset,
        registry_->offset_bytes(location.key), registry_->offset_bytes(location.value),
        geometry().key_payload, geometry().value_payload);
    result.key_location = location.key;
    result.value_location = location.value;
    return result;
  }
  // The caller already holds the registry monitor for the complete commit.
  void publish_prefix(std::size_t count) noexcept {
    if (!active_ || count > remaining())
      process_fatal_invariant("fixed KV publication lost a prepared reservation");
    if (!count)
      return;
    const auto first = interval_.at(origin_, consumed_);
    const std::array planes{std::pair{first.key, geometry().key_stride},
                            std::pair{first.value, geometry().value_stride}};
    for (const auto &[location, stride] : planes) {
      auto &entry = registry_->buffers_[location.buffer_id];
      const auto bytes = count * stride;
      if (!entry.states.range_has_state(location.byte_offset, bytes,
                                       VulkanKvRegisteredPageState::Reserved))
        process_fatal_invariant("fixed KV publication lost reserved byte ranges");
      entry.set_byte_range(location.byte_offset, bytes, VulkanKvRegisteredPageState::Occupied);
    }
    consumed_ += count;
  }
  void trim(std::size_t keep) noexcept {
    if (!active_ || keep > remaining())
      process_fatal_invariant("fixed KV runway trim lost its reservation");
    if (keep == remaining())
      return;
    const auto begin = consumed_ + keep;
    registry_->release_unassigned_run(*this, begin);
    interval_.count = begin;
  }

  void deactivate_for_compaction() noexcept { active_ = false; }

private:
  friend class VulkanKvFixedBufferRegistry;
  friend class VulkanKvPageStorage;
  std::shared_ptr<VulkanKvFixedBufferRegistry> registry_;
  AllocationAccountingHandle owner_;
  GrowthInterval interval_;
  Pair origin_;
  std::shared_ptr<const VulkanKvPhysicalBlock> block_;
  std::uint64_t first_generation_ = 0;
  std::size_t consumed_ = 0;
  bool active_ = false;
};

// One published registered range owns both planes. In-flight readers pin
// intervals of that range, including single slices for compatibility.
// Retirement returns the gaps and transfers covered bytes to the active pins.
class VulkanKvFixedBufferRegistry::PublishedRange
    : public std::enable_shared_from_this<PublishedRange> {
public:
  using View = std::shared_ptr<const VulkanKvPhysicalPage>;

private:
  // The registry monitor also protects the sparse reader boundaries. Each
  // boundary describes the number of pins until the next boundary. Endpoint
  // counts preserve the split sites needed when any one pin is destroyed.
  class ReaderCoverage : public std::enable_shared_from_this<ReaderCoverage> {
    struct Boundary {
      std::size_t pins = 0;
      std::size_t endpoints = 0;
    };
    struct Pin {
      std::shared_ptr<ReaderCoverage> coverage;
      std::size_t begin;
      std::size_t end;
      bool registered = false;
      ~Pin() {
        if (registered)
          coverage->drop(*this);
      }
    };
  public:
    ReaderCoverage(std::shared_ptr<VulkanKvFixedBufferRegistry> registry,
                   AllocationAccountingHandle accounting, GrowthInterval interval, Pair origin)
        : registry_(std::move(registry)), accounting_(std::move(accounting)),
          interval_(std::move(interval)), origin_(std::move(origin)) {}

    std::shared_ptr<const void> add(std::size_t begin, std::size_t end) {
      auto pin = std::shared_ptr<Pin>(new Pin{shared_from_this(), begin, end});
      const auto start = split_at(begin);
      try {
        const auto stop = split_at(end);
        ++start->second.endpoints;
        ++stop->second.endpoints;
        for (auto part = start; part != stop; ++part)
          ++part->second.pins;
      } catch (...) {
        erase_unused_boundary(start);
        throw;
      }
      pin->registered = true;
      return pin;
    }
    void disable() noexcept { detached_ = true; }
    bool has_readers() const noexcept { return !boundaries_.empty(); }

    void retire(std::size_t count) noexcept {
      if (detached_ || retiring_)
        process_fatal_invariant("fixed KV reader range retired twice");
      std::size_t start = 0;
      bool occupied = false;
      for (const auto &[offset, boundary] : boundaries_) {
        const bool next = boundary.pins > 0;
        if (occupied == next)
          continue;
        change_state(start, offset - start, occupied ? VulkanKvRegisteredPageState::RetirementPending
                                                     : VulkanKvRegisteredPageState::Free);
        start = offset;
        occupied = next;
      }
      if (occupied)
        process_fatal_invariant("fixed KV reader coverage crosses the published boundary");
      change_state(start, count - start, VulkanKvRegisteredPageState::Free);
      retiring_ = true;
    }

    void change_state(std::size_t offset, std::size_t count,
                      VulkanKvRegisteredPageState state) noexcept {
      if (!count)
        return;
      const auto physical = interval_.at(origin_, offset);
      const std::array planes{std::pair{physical.key, interval_.geometry.key_stride},
                              std::pair{physical.value, interval_.geometry.value_stride}};
      for (const auto &[location, stride] : planes) {
        auto &entry = registry_->buffers_[location.buffer_id];
        const auto current = entry.states.at(location.byte_offset).state();
        if (current != VulkanKvRegisteredPageState::Occupied &&
            current != VulkanKvRegisteredPageState::RetirementPending)
          process_fatal_invariant("published fixed KV bytes have invalid occupancy");
        if (state == VulkanKvRegisteredPageState::Free)
          registry_->update_owner_live_range_locked(accounting_, location, count * stride, false);
        entry.set_byte_range(location.byte_offset, count * stride, state);
      }
    }

  private:
    using Boundaries = std::map<std::size_t, Boundary>;
    Boundaries::iterator split_at(std::size_t position) {
      auto next = boundaries_.lower_bound(position);
      if (next != boundaries_.end() && next->first == position)
        return next;
      const auto pins = next == boundaries_.begin() ? 0 : std::prev(next)->second.pins;
      return boundaries_.emplace_hint(next, position, Boundary{pins, 0});
    }
    void erase_unused_boundary(Boundaries::iterator it) noexcept {
      if (!it->second.endpoints)
        boundaries_.erase(it);
    }
    void drop(const Pin &pin) noexcept {
      bool freed = false;
      {
        std::lock_guard lock(registry_->mutex_);
        const auto begin = boundaries_.find(pin.begin);
        const auto end = boundaries_.find(pin.end);
        if (begin == boundaries_.end() || end == boundaries_.end())
          process_fatal_invariant("fixed KV reader lost its coverage");
        std::optional<std::size_t> free_begin;
        for (auto part = begin; part != end; ++part) {
          auto &pins = part->second.pins;
          if (!pins)
            process_fatal_invariant("fixed KV reader coverage underflow");
          if (--pins == 0 && retiring_ && !detached_) {
            if (!free_begin)
              free_begin = part->first;
          } else if (free_begin) {
            change_state(*free_begin, part->first - *free_begin, VulkanKvRegisteredPageState::Free);
            free_begin.reset();
            freed = true;
          }
        }
        if (free_begin) {
          change_state(*free_begin, end->first - *free_begin, VulkanKvRegisteredPageState::Free);
          freed = true;
        }
        --begin->second.endpoints;
        --end->second.endpoints;
        erase_unused_boundary(begin);
        erase_unused_boundary(end);
      }
      if (freed)
        registry_->runtime_->notify_allocation_progress();
    }

    std::shared_ptr<VulkanKvFixedBufferRegistry> registry_;
    AllocationAccountingHandle accounting_;
    GrowthInterval interval_;
    Pair origin_;
    Boundaries boundaries_;
    bool retiring_ = false;
    bool detached_ = false;
  };

public:
  PublishedRange(std::shared_ptr<VulkanKvFixedBufferRegistry> registry,
                 AllocationAccountingHandle accounting, GrowthInterval interval,
                 Pair origin, VulkanKvPhysicalPage first)
      : registry_(std::move(registry)), accounting_(std::move(accounting)),
        interval_(std::move(interval)), origin_(std::move(origin)), first_(std::move(first)),
        coverage_(std::make_shared<ReaderCoverage>(registry_, accounting_, interval_, origin_)) {}
  ~PublishedRange() {
    if (!active_)
      return;
    {
      std::lock_guard lock(registry_->mutex_);
      coverage_->retire(size());
    }
    registry_->runtime_->notify_allocation_progress();
  }

  std::size_t size() const noexcept { return interval_.count; }
  std::size_t begin() const noexcept { return static_cast<std::size_t>(first_.page_index); }
  std::size_t end() const noexcept { return begin() + size(); }
  bool uses_buffer(std::uint32_t buffer) const noexcept {
    return origin_.key.buffer_id == buffer || origin_.value.buffer_id == buffer;
  }
  VulkanKvPhysicalPage describe(std::size_t offset) const {
    if (offset >= size())
      throw std::out_of_range("published fixed KV reference is outside its range");
    const auto physical = interval_.at(origin_, offset);
    VulkanKvPhysicalPage view(first_.block, first_.page_index + static_cast<int>(offset),
        first_.generation + offset, registry_->offset_bytes(physical.key),
        registry_->offset_bytes(physical.value), first_.key_size_bytes, first_.value_size_bytes);
    view.key_location = physical.key;
    view.value_location = physical.value;
    return view;
  }
  View pin(std::size_t offset) const {
    auto physical = describe(offset);
    // Index only the actual views. The registry monitor serializes this
    // metadata with retirement and stopped relocation. O(log(V+1)) for V
    // active view coordinates, with no GPU operation or wait.
    std::lock_guard lock(registry_->mutex_);
    if (!active_ || relocating_)
      throw std::logic_error("fixed GPU KV range has no published owner");
    auto found = readers_.lower_bound(offset);
    if (found != readers_.end() && found->first == offset)
      if (auto retained = found->second.view.lock())
        return retained;
    auto owner = std::make_shared<SliceReader>(std::move(physical));
    View view(owner, &owner->page);
    const Reader reader{owner.get(), view};
    if (found == readers_.end() || found->first != offset)
      found = readers_.emplace_hint(found, offset, reader);
    else
      found->second = reader;
    try {
      owner->pin = coverage_->add(offset, offset + 1);
    } catch (...) {
      readers_.erase(found);
      throw;
    }
    owner->range = weak_from_this();
    return view;
  }
  View pin_range(std::size_t offset, std::size_t count) const {
    struct RetainedView {
      VulkanKvPhysicalPage first;
      std::shared_ptr<const void> pin;
    };
    auto view = std::make_shared<RetainedView>(RetainedView{describe(offset), {}});
    std::lock_guard lock(registry_->mutex_);
    if (!active_ || relocating_ || !count || count > size() - offset)
      throw std::logic_error("fixed KV reader exceeds its published range");
    view->pin = coverage_->add(offset, offset + count);
    return {view, &view->first};
  }
  void mark_retiring() noexcept {
    std::lock_guard lock(registry_->mutex_);
    if (!active_)
      process_fatal_invariant("retiring fixed KV range lost its ownership");
    coverage_->change_state(0, size(), VulkanKvRegisteredPageState::RetirementPending);
  }
  void deactivate_for_compaction() noexcept {
    active_ = false;
    coverage_->disable();
  }

private:
  friend class VulkanKvFixedBufferRegistry;
  friend class VulkanKvPageStorage;
  struct SliceReader {
    explicit SliceReader(VulkanKvPhysicalPage view) : page(std::move(view)) {}
    ~SliceReader() {
      if (auto storage = range.lock())
        storage->forget(*this);
    }
    VulkanKvPhysicalPage page;
    std::shared_ptr<const void> pin;
    std::weak_ptr<const PublishedRange> range;
  };
  struct Reader {
    const SliceReader *identity;
    std::weak_ptr<const VulkanKvPhysicalPage> view;
  };
  void forget(const SliceReader &reader) const noexcept {
    const auto offset = static_cast<std::size_t>(reader.page.page_index - first_.page_index);
    std::lock_guard lock(registry_->mutex_);
    const auto found = readers_.find(offset);
    if (found != readers_.end() && found->second.identity == &reader)
      readers_.erase(found);
  }
  std::shared_ptr<VulkanKvFixedBufferRegistry> registry_;
  AllocationAccountingHandle accounting_;
  GrowthInterval interval_;
  Pair origin_;
  VulkanKvPhysicalPage first_;
  mutable std::map<std::size_t, Reader> readers_;
  std::shared_ptr<ReaderCoverage> coverage_;
  bool active_ = false;
  bool relocating_ = false;
};

// The registry monitor keeps source reader exclusion and destination ownership
// in the same grant. Publication reopens source pins only inside the critical
// section that replaces their old physical ranges.
void VulkanKvFixedBufferRegistry::CompactionMovement::ReservedDestinations::
    claim_locked() noexcept {
  for (const auto &range : ranges)
    owner.buffers_[range.first.buffer_id].set_byte_range(
        range.first.byte_offset, range.bytes, VulkanKvRegisteredPageState::Reserved);
  for (const auto &source : scoped_sources)
    source->relocating_ = true;
  active = true;
}

void VulkanKvFixedBufferRegistry::CompactionMovement::ReservedDestinations::
    release_locked() noexcept {
  if (!active)
    process_fatal_invariant("KV movement destination reservation already returned");
  for (const auto &range : ranges)
    owner.buffers_[range.first.buffer_id].set_byte_range(
        range.first.byte_offset, range.bytes, VulkanKvRegisteredPageState::Free);
  for (const auto &source : scoped_sources)
    source->relocating_ = false;
  active = false;
}

bool VulkanKvFixedBufferRegistry::CompactionMovement::ReservedDestinations::
    claim_evacuated_locked() noexcept {
  if (evacuating_layers.empty())
    return true;
  if (std::ranges::any_of(evacuating_sources, [](const auto &source) {
        return source->coverage_->has_readers();
      }))
    return false;
  for (const auto &layer : evacuating_layers)
    for (const auto &range : layer.source_ranges) {
      const auto &entry = owner.buffers_[range.first.buffer_id];
      const auto state = range.state == VulkanKvRegisteredPageState::Occupied
          ? VulkanKvRegisteredPageState::RetirementPending : range.state;
      if (entry.draining || entry.role != VulkanKvRegisteredBufferRole::Kv ||
          !entry.states.visit_ranges(range.first.byte_offset, range.bytes,
              [&](std::size_t, std::size_t, const auto &slot) {
                return slot.state() == state &&
                       slot.allocation_generation() == range.allocation_generation;
              }))
        return false;
    }
  // All old source records are detached. Return their accounting and reserve
  // the consumed intersections under the same lock, before another allocation
  // can observe the vacated bytes. Other evacuated bytes are ordinary free space.
  for (const auto &source : evacuating_sources)
    source->deactivate_for_compaction();
  for (const auto &run : evacuating_runways)
    run->deactivate_for_compaction();
  for (const auto &layer : evacuating_layers)
    for (const auto &range : layer.source_ranges) {
      owner.update_owner_live_range_locked(layer.source_owner, range.first,
                                          range.bytes, false);
      owner.buffers_[range.first.buffer_id].set_byte_range(
          range.first.byte_offset, range.bytes, VulkanKvRegisteredPageState::Free);
    }
  for (const auto &range : evacuated_destinations)
    owner.buffers_[range.first.buffer_id].set_byte_range(
        range.first.byte_offset, range.bytes, VulkanKvRegisteredPageState::Reserved);
  ranges.insert(ranges.end(), evacuated_destinations.begin(), evacuated_destinations.end());
  evacuating_layers.clear();
  return true;
}

// A dedicated grant owns one pair of device buffers. Only legacy readers
// that ask for an interior slice create a view. A live view retains the
// underlying buffers through detachment. The common root is embedded in
// the grant and aliases that grant without a separate allocation.
class VulkanKvPageStorage::DedicatedRange
    : public std::enable_shared_from_this<DedicatedRange> {
public:
  DedicatedRange(std::shared_ptr<const VulkanKvPhysicalBlock> block,
                 std::uint64_t first_generation, std::size_t key_payload,
                 std::size_t value_payload)
      : first_(block, block->first_page, first_generation, 0, 0,
               key_payload, value_payload) {}

  const VulkanKvPhysicalBlock &block() const noexcept { return *first_.block; }

  std::shared_ptr<const VulkanKvPhysicalPage> pin(int index) const {
    const auto displacement = index - block().first_page;
    if (displacement < 0 || displacement >= block().page_count)
      throw std::out_of_range("dedicated GPU KV reference is outside its range");
    if (!displacement)
      return {shared_from_this(), &first_};
    // The monitor stabilizes at most V live compatibility views. Lookup and
    // insertion are O(log(V + 1)). No backing operation or GPU wait occurs.
    std::lock_guard lock(mutex_);
    auto found = views_.lower_bound(index);
    if (found != views_.end() && found->first == index)
      if (auto existing = found->second.reader.lock())
        return existing;
    const auto offset = static_cast<std::size_t>(displacement);
    auto holder = std::make_shared<Reader>(VulkanKvPhysicalPage(
        first_.block, index, first_.generation + offset,
        offset * block().key_page_stride_bytes, offset * block().value_page_stride_bytes,
        first_.key_size_bytes, first_.value_size_bytes));
    std::shared_ptr<const VulkanKvPhysicalPage> view(holder, &holder->page);
    const Observation observation{holder.get(), view};
    if (found != views_.end() && found->first == index)
      found->second = observation;
    else
      views_.emplace_hint(found, index, observation);
    // Arm the callback after the fallible insertion to avoid reentry when an
    // unregistered reader is destroyed on allocation failure.
    holder->owner = weak_from_this();
    return view;
  }

private:
  struct Reader {
    explicit Reader(VulkanKvPhysicalPage value) : page(std::move(value)) {}
    ~Reader() {
      if (auto grant = owner.lock())
        grant->forget(this);
    }
    VulkanKvPhysicalPage page;
    std::weak_ptr<const DedicatedRange> owner;
  };
  struct Observation {
    const Reader *identity;
    std::weak_ptr<const VulkanKvPhysicalPage> reader;
  };
  void forget(const Reader *reader) const noexcept {
    std::lock_guard lock(mutex_);
    const auto found = views_.find(reader->page.page_index);
    if (found != views_.end() && found->second.identity == reader)
      views_.erase(found);
  }
  VulkanKvPhysicalPage first_;
  mutable std::mutex mutex_;
  mutable std::map<int, Observation> views_;
};

VulkanKvFixedBufferRegistry::CompactionMovement
VulkanKvFixedBufferRegistry::prepare_compaction_movement(
    const QuiescentServiceGate::Exclusive &exclusive, CompactionLayout layout) {
  if (layout.owner_.get() != this || !exclusive.binds(*maintenance_gate_) ||
      layout.maintenance_generation_ !=
          maintenance_gate_->drained_generation())
    throw std::invalid_argument(
        "KV movement lacks layout or exclusive authority");
  CompactionMovement result(std::move(layout));
  validate_compaction(result.layout_);
  plan_compaction_scratch(result);
  initialize_compaction_movement(result);
  return result;
}

std::optional<VulkanKvFixedBufferRegistry::CompactionMovement>
VulkanKvFixedBufferRegistry::try_reserve_compaction(
    const QuiescentServiceGate::Work &work,
    std::span<const VulkanKvCompactionDemand> demands,
    std::span<const WorkspaceRequirement> workspaces,
    std::string *failure_diagnostic,
    std::span<const VulkanKvCompactionDemand> retiring,
    ExistingWorkspaces existing_workspaces,
    const CutoffLayout *binding) {
  if (!work.binds(*maintenance_gate_))
    throw std::invalid_argument("KV layout grant requires this registry's work right");
  auto grant = std::make_unique<CompactionMovement::ReservedDestinations>(*this);
  auto layout = select_compaction_layout(
      demands, retiring, workspaces, failure_diagnostic, {}, {}, grant.get(),
      existing_workspaces, CompactionSources::ExistingOrNew, binding);
  if (!layout)
    return std::nullopt;
  CompactionMovement result(std::move(*layout));
  result.reserved_destinations_ = std::move(grant);
  plan_compaction_scratch(result);
  return result;
}

VulkanKvFixedBufferRegistry::AllocationGrant::AllocationGrant(CompactionMovement movement)
    : movement_(std::move(movement)) {}

std::optional<VulkanKvFixedBufferRegistry::AllocationGrant>
VulkanKvFixedBufferRegistry::try_reserve_allocations(
    std::span<const VulkanKvCompactionDemand> new_kv,
    std::span<const WorkspaceRequirement> workspaces) {
  auto grant = std::make_unique<CompactionMovement::ReservedDestinations>(*this);
  // These destinations are still a coordinator-private tentative group. A
  // sibling miss must not synthesize a capacity event from our own rollback.
  // Published KV/workspace owners retain their ordinary release notifications.
  grant->notify_return = false;
  auto layout = select_compaction_layout(new_kv, {}, workspaces, nullptr, {}, {},
      grant.get(), ExistingWorkspaces::FixedInPlace, CompactionSources::NewOnly);
  if (!layout)
    return std::nullopt;
  CompactionMovement movement(std::move(*layout));
  movement.reserved_destinations_ = std::move(grant);
  return AllocationGrant(std::move(movement));
}

std::vector<VulkanKvFixedBufferRegistry::WorkspaceLease>
VulkanKvFixedBufferRegistry::AllocationGrant::publish() && {
  if (!movement_)
    process_fatal_invariant("new allocation grant was already consumed");
  auto movement = std::move(*movement_);
  movement_.reset();
  auto &layout = movement.layout_;
  std::vector<WorkspaceLease> result;
  result.reserve(layout.new_workspace_count_);
  for (std::size_t index = 0; index < layout.new_workspace_count_; ++index)
    result.push_back(layout.workspaces_[index].lease);
  // Metadata initialization may fail while destinations remain private. Once
  // ready, publication validates this same grant and performs no GPU operation.
  layout.owner_->initialize_compaction_movement(movement);
  if (movement.copies_ || !movement.relocations_.empty() || !movement.publications_.empty())
    process_fatal_invariant("source-free allocation grant acquired a movement");
  (void)movement.execute_reserved({});
  return result;
}

bool VulkanKvFixedBufferRegistry::CompactionMovement::preserves_workspace_lifetimes(
    std::vector<CompactionLayer> future_kv,
    std::span<const WorkspaceRequirement> future_attention,
    std::span<const AllocationAccountingHandle> sources) const {
  if (!reserved_destinations_ || !reserved_destinations_->active ||
      reserved_destinations_->scoped)
    return false;
  return layout_.preserves_workspace_lifetimes(
      std::move(future_kv), future_attention, sources, reserved_destinations_->ranges);
}

bool VulkanKvFixedBufferRegistry::CompactionLayout::preserves_workspace_lifetimes(
    std::vector<CompactionLayer> future_kv,
    std::span<const WorkspaceRequirement> future_attention,
    std::span<const AllocationAccountingHandle> sources,
    std::span<const DestinationRange> held) const {
  auto &registry = *owner_;
  CompactionLayout future;
  future.owner_ = owner_;
  future.layers_ = std::move(future_kv);
  future.projected_source_families_.assign(sources.begin(), sources.end());
  for (auto &layer : future.layers_)
    layer.storage = nullptr;
  future.record_projected_workspace_replacements(future_attention);

  std::shared_ptr<WorkspaceLease::Record> guard;
  std::optional<PackingInventory> inventory;
  {
    // Snapshot the range inventory and source leases under the registry
    // monitor. Packing operates on the detached copy after unlocking.
    std::lock_guard lock(registry.mutex_);
    inventory = registry.capture_packing_inventory_locked(
        future, false, false, nullptr, guard, ExistingWorkspaces::Relocatable);
  }
  if (!inventory)
    return false;
  // The funded plan also owns its exact old stable scratch. Its after-layout
  // forecast must spend the same retiring bytes as the grant and publication.
  for (const auto &workspace : superseded_workspaces_)
    if (workspace.lease.record_->address == WorkspaceAddress::Stable)
      inventory->credit(workspace.source, workspace.lease.charged_bytes());
  // Only the free intersections were reserved by this plan. Its other
  // destination bytes were part of the movable sources captured above.
  for (const auto &range : held)
    if (!inventory->available.at(range.first.buffer_id).insert(range.first.byte_offset,
                                                              range.bytes))
      return false;
  for (const auto &workspace : std::span(workspaces_).first(new_workspace_count_)) {
    if (workspace.lease.record_->address != WorkspaceAddress::Stable)
      continue;
    const auto destination = workspace.destination;
    if (!inventory->available.at(destination.buffer_id).erase(destination.byte_offset,
                                                               workspace.destination_bytes))
      return false;
  }
  return registry.append_workspace_requirements(future, future_attention) &&
         registry.pack_compaction_regions(future, *inventory, PackingMode::CheckFit);
}

void VulkanKvFixedBufferRegistry::claim_packed_compaction_locked(
    const CompactionLayout &layout, CompactionMovement::ReservedDestinations &grant) {
  validate_compaction_locked(layout, nullptr, &grant);
  grant.claim_locked();
}

std::vector<std::shared_ptr<TensorStorage>>
VulkanKvFixedBufferRegistry::CompactionMovement::prepare_stable_workspace_views(
    const QuiescentServiceGate::Exclusive &exclusive, std::size_t count,
    std::span<WorkspaceLease> attention) {
  if (!layout_.owner_ || !exclusive.binds(layout_.owner_->maintenance_gate()) ||
      !reserved_destinations_ || reserved_destinations_->scoped ||
      layout_.maintenance_generation_)
    throw std::logic_error("stable workspace views lack a funded compaction");
  return layout_.prepare_workspace_handoff(count, attention);
}

void VulkanKvFixedBufferRegistry::prepare_reserved_compaction(
    const QuiescentServiceGate::Exclusive &exclusive,
    CompactionMovement &movement) {
  if (movement.layout_.owner_.get() != this || !exclusive.binds(*maintenance_gate_) ||
      movement.layout_.maintenance_generation_ ||
      !movement.reserved_destinations_ || movement.reserved_destinations_->scoped)
    throw std::logic_error("KV compaction lacks its reserved layout or exclusive right");
  validate_compaction(movement.layout_, movement.reserved_destinations_.get());
  movement.layout_.maintenance_generation_ = maintenance_gate_->drained_generation();
  initialize_compaction_movement(movement);
}

std::optional<VulkanKvFixedBufferRegistry::CompactionMovement>
VulkanKvFixedBufferRegistry::try_reserve_execution_workspace_replacement(
    const QuiescentServiceGate::Work &work,
    std::span<const WorkspaceRequirement> workspaces,
    std::span<const WorkspaceRequirement> next_attention) {
  if (!work.binds(*maintenance_gate_))
    throw std::invalid_argument("execution workspace forecast lacks a work right");
  std::vector<WorkspaceRequirement> required(workspaces.begin(), workspaces.end());
  required.insert(required.end(), next_attention.begin(), next_attention.end());
  return try_reserve_compaction(work, {}, required, nullptr, {},
                                ExistingWorkspaces::FixedInPlace);
}

std::vector<std::shared_ptr<TensorStorage>>
VulkanKvFixedBufferRegistry::prepare_local_execution_workspace(
    const QuiescentServiceGate::Work &work, CompactionMovement &movement,
    std::span<WorkspaceLease> attention) {
  auto &layout = movement.layout_;
  if (!work.binds(*maintenance_gate_) || layout.owner_.get() != this ||
      !movement.reserved_destinations_ || movement.reserved_destinations_->scoped ||
      movement.executed_ || movement.scoped_prepared_ || layout.maintenance_generation_ ||
      !layout.layers_.empty() || layout.new_workspace_count_ != layout.workspaces_.size() ||
      std::ranges::any_of(layout.superseded_workspaces_, [](const auto &old) {
        return old.lease.record_->address != WorkspaceAddress::Stable;
      }))
    throw std::logic_error("local rebind requires a direct stable workspace grant");
  validate_compaction(layout, movement.reserved_destinations_.get());
  initialize_compaction_movement(movement);
  if (movement.copies_ || !movement.relocations_.empty() || !movement.publications_.empty())
    process_fatal_invariant("direct local rebind acquired a movement");
  if (attention.size() > layout.new_workspace_count_)
    throw std::logic_error("local attention grants exceed reserved workspace count");
  auto views = layout.prepare_workspace_handoff(
      layout.new_workspace_count_ - attention.size(), attention);
  movement.scoped_prepared_ = true;
  return views;
}

// Direct reservation settlement validates and publishes the retained byte
// intervals under the registry's existing mutex. The plan has no GPU copies.
// Once those ranges are installed, the attention alias has its own scalar
// publication under the attention mutex without a nested registry lock.
void VulkanKvFixedBufferRegistry::publish_local_execution_workspace(
    const QuiescentServiceGate::Work &work, CompactionMovement &movement,
    const std::shared_ptr<TensorStorage> &attention) {
  if (!work.binds(*maintenance_gate_) || movement.layout_.owner_.get() != this ||
      !movement.reserved_destinations_ || movement.reserved_destinations_->scoped ||
      !movement.scoped_prepared_ || movement.executed_ || movement.copies_ ||
      !movement.execute_reserved({}))
    process_fatal_invariant("missing prepared local workspace grant");
  std::lock_guard lock(execution_attention_workspace_mutex_);
  execution_attention_workspace_ = attention;
}

void VulkanKvFixedBufferRegistry::prepare_reserved_execution_workspace_replacement(
    const QuiescentServiceGate::Exclusive &exclusive, CompactionMovement &movement) {
  prepare_reserved_compaction(exclusive, movement);
}

bool VulkanKvFixedBufferRegistry::publish_reserved_execution_workspace_replacement(
    const QuiescentServiceGate::Exclusive &exclusive, CompactionMovement &movement) {
  return movement.execute_and_publish(exclusive, {});
}

std::optional<VulkanKvFixedBufferRegistry::CompactionMovement>
VulkanKvFixedBufferRegistry::try_reserve_scoped_compaction(
    const QuiescentServiceGate::Work &work, CompactionLayout layout,
    const WorkspaceRequirement *workspace, std::string &refusal,
    std::vector<CompactionLayer> retiring_layers) {
  if (layout.owner_.get() != this || !work.binds(*maintenance_gate_) ||
      (workspace && workspace->address != WorkspaceAddress::Relocatable) ||
      (!workspace && !retiring_layers.empty()))
    throw std::invalid_argument("scoped KV move has no matching owner");
  if (workspace && !append_workspace_requirements(layout, {workspace, 1})) {
    refusal = "workspace_byte_geometry_overflows";
    return std::nullopt;
  }
  CompactionMovement movement(std::move(layout));
  auto grant = std::make_unique<CompactionMovement::ReservedDestinations>(*this);
  {
    // The capture, packing and exact claim see one registry state. Existing
    // workspace and foreign KV ranges stay unavailable throughout.
    // Inspect the selected published and runway spans and copy the per-buffer
    // free extents. For S destination streams, B buffers and at most F available
    // extents per buffer, packing costs O(S log(S+1) + S*B*F). Validation visits
    // the intersecting extents. Adding a workspace also scans its weak inventory
    // to erase expired records. Reader coverage and byte ownership share this
    // mutex. Device calls and fence waits occur after unlocking.
    std::shared_ptr<WorkspaceLease::Record> capture_guard;
    std::lock_guard lock(mutex_);
    auto &target = movement.layout_;
    if (!retiring_layers.empty() && select_workspace_range_locked(
            target.workspaces_.front().lease.record_->geometry, false,
            workspace->address)) {
      refusal = "scope_workspace_already_fits_free_ranges";
      return std::nullopt;
    }
    for (const auto &layer : target.layers_)
      for (const auto &source : layer.storage->fixed_published_ranges_[layer.storage_layer]) {
        if (source->relocating_ || source->coverage_->has_readers()) {
          refusal = "scope_source_range_has_readers";
          return std::nullopt;
        }
        grant->scoped_sources.push_back(source);
      }
    const auto surviving = target.layers_.size();
    if (!retiring_layers.empty()) {
      grant->evacuating_inventory.resize(buffers_.size());
      for (auto &layer : retiring_layers) {
        auto &storage = *layer.storage;
        const auto &sources = storage.fixed_published_ranges_[layer.storage_layer];
        const auto &runs = storage.fixed_horizons_[layer.storage_layer].runs;
        if (sources.empty()) {
          refusal = "scope_demotion_has_no_published_source";
          return std::nullopt;
        }
        for (const auto &source : sources) {
          if (source->relocating_ || source->coverage_->has_readers()) {
            refusal = "scope_demotion_source_has_readers";
            return std::nullopt;
          }
          grant->evacuating_sources.push_back(source);
        }
        grant->evacuating_runways.insert(grant->evacuating_runways.end(),
                                        runs.begin(), runs.end());
        for (const auto &range : layer.source_ranges)
          if (!grant->evacuating_inventory[range.first.buffer_id].insert(
                  range.first.byte_offset, range.bytes))
            throw std::logic_error("scoped CPU evacuation names overlapping sources");
        layer.destination_extents = {};
        target.layers_.push_back(std::move(layer));
      }
    }
    const auto inventory = capture_packing_inventory_locked(
        target, true, false, nullptr, capture_guard, ExistingWorkspaces::FixedInPlace);
    if (!inventory) {
      refusal = "source_inventory_changed";
      return std::nullopt;
    }
    if (!pack_compaction_regions(target, *inventory, PackingMode::Place, &refusal))
      return std::nullopt;
    validate_compaction_locked(target, nullptr, grant.get());
    if (surviving < target.layers_.size()) {
      if (grant->evacuated_destinations.empty()) {
        refusal = "scope_layout_does_not_use_demoted_bytes";
        return std::nullopt;
      }
      auto retired = std::span(target.layers_).subspan(surviving);
      account_compaction_layer_retirements(
          std::span(target.layers_).first(surviving), retired);
      grant->evacuating_layers.assign(std::make_move_iterator(retired.begin()),
                                      std::make_move_iterator(retired.end()));
      target.layers_.resize(surviving);
      grant->ranges.reserve(grant->ranges.size() + grant->evacuated_destinations.size());
    }
    if (workspace) {
      auto &region = target.workspaces_.front();
      region.lease.record_->first = region.destination;
      std::erase_if(workspaces_, [](const auto &old) { return old.expired(); });
      workspaces_.emplace_back(region.lease.record_);
    }
    grant->scoped = true;
    // A failed private trial already advances to the next maintenance scope.
    // Returning its tentative grant must not manufacture another retry.
    grant->notify_return = false;
    grant->claim_locked();
  }
  movement.reserved_destinations_ = std::move(grant);
  plan_compaction_scratch(movement);
  return movement;
}

// The registry lock protects the free-range inventory until the scratch
// claim is installed. Collect source extents and intersect the ordered
// current/target free ranges once, retaining at most four candidate extents.
// A strided plane contributes its separate payload ranges. Claim enough
// aligned storage for the largest move, then release the lock before copy
// program selection. Neither section submits Vulkan work or waits for it.
void VulkanKvFixedBufferRegistry::plan_compaction_scratch(
    CompactionMovement &movement) {
  using Reservation = CompactionMovement::ReservedDestinations;
  constexpr auto word_bytes = sizeof(std::uint32_t);
  std::unique_lock lock(mutex_);
  movement.relocations_ = compaction_relocations(movement.layout_);
  if (movement.relocations_.empty())
    return;
  if (!compaction_scratch_)
    throw std::logic_error("VRAM movement lacks its initialized scratch");
  const auto &dedicated = compaction_scratch_->buffer();
  const auto dedicated_bytes = checked::try_narrow<std::size_t>(dedicated.size()).value();
  std::size_t useful_bytes = 0;
  for (const auto &move : movement.relocations_)
    if (move.source != move.destination)
      useful_bytes = std::max(useful_bytes, move.bytes);
  if (compaction_scratch_->mode || useful_bytes <= dedicated_bytes) {
    movement.scratch_regions_.push_back({runtime_->place(), dedicated, 0, dedicated_bytes});
    lock.unlock();
    plan_compaction_copy_program(movement);
    return;
  }

  std::vector<VulkanKvByteRanges> unassigned;
  const bool destinations_reserved = bool(movement.reserved_destinations_);
  if (!destinations_reserved)
    validate_compaction_locked(movement.layout_, nullptr, nullptr, &unassigned);

  struct ScratchCandidate {
    std::optional<VulkanKvPageLocation> location;
    std::size_t bytes;
  };
  std::array<ScratchCandidate, kMaxKvDefragScratchRegions> candidates{};
  candidates.front() = {std::nullopt, dedicated_bytes};
  // Keep the longest extents in a bounded list. Ties retain scan order,
  // including the dedicated buffer before an equally large pool range.
  const auto offer = [&](ScratchCandidate candidate) {
    const auto position = std::ranges::find_if(candidates, [&](const auto &entry) {
      return candidate.bytes > entry.bytes;
    });
    if (position == candidates.end())
      return;
    std::move_backward(position, std::prev(candidates.end()), candidates.end());
    *position = candidate;
  };
  for (std::uint32_t id = 0; id < buffers_.size(); ++id) {
    const auto &buffer = buffers_[id];
    if (buffer.draining || buffer.role != VulkanKvRegisteredBufferRole::Kv ||
        std::ranges::binary_search(movement.layout_.restoring_weight_roots_, id) ||
        (buffer.buffer.usage() & compaction_scratch_usage) != compaction_scratch_usage)
      continue;
    // An exact destination grant has already removed its free intersections.
    // A stopped layout without a grant may still have free destinations.
    const auto &free = buffer.free_ranges;
    const auto &remaining = destinations_reserved ? free : unassigned[id];
    auto live = free.begin(), target = remaining.begin();
    while (live != free.end() && target != remaining.end()) {
      const auto begin = std::max(live->first, target->first);
      const auto end = std::min(live->second, target->second);
      if (begin < end) {
        const auto offset = offset_bytes({id, begin});
        const auto padding = (word_bytes - offset % word_bytes) % word_bytes;
        const auto available = end - begin;
        if (padding < available) {
          const auto aligned = available - padding;
          const auto extent = aligned - aligned % word_bytes;
          if (extent)
            offer({VulkanKvPageLocation{id, begin + padding}, extent});
        }
      }
      if (live->second <= target->second)
        ++live;
      else
        ++target;
    }
  }
  auto reservation = std::make_unique<Reservation>(*this);
  auto remaining = useful_bytes;
  for (const auto &candidate : candidates) {
    if (!candidate.bytes)
      break;
    const auto bytes = std::min(remaining, candidate.bytes);
    if (candidate.location) {
      const auto location = *candidate.location;
      movement.scratch_regions_.push_back(
          {runtime_->place(), buffers_[location.buffer_id].buffer, offset_bytes(location), bytes});
      reservation->ranges.push_back({location, bytes});
    } else {
      movement.scratch_regions_.push_back({runtime_->place(), dedicated, 0, bytes});
    }
    remaining -= bytes;
    if (!remaining)
      break;
  }
  if (!reservation->ranges.empty()) {
    reservation->claim_locked();
    movement.borrowed_scratch_ = std::move(reservation);
  }
  lock.unlock();
  plan_compaction_copy_program(movement);
}

void VulkanKvFixedBufferRegistry::plan_compaction_copy_program(
    CompactionMovement &movement) {
  std::size_t scratch_bytes = 0;
  for (const auto &region : movement.scratch_regions_) {
    movement.scratch_region_bytes_.push_back(region.size_bytes);
    scratch_bytes = checked::try_add(scratch_bytes, region.size_bytes).value();
  }
  if (compaction_scratch_->mode) {
    try {
      movement.compressed_program_ = std::make_unique<CompressedRelocation>(
          plan_compressed_relocation(movement.relocations_, sizeof(std::uint32_t)));
      const auto &plan = *movement.compressed_program_;
      movement.compressed_partition_ = std::make_unique<CompressedRelocationPartition>(
          plan.choose_execution(scratch_bytes, compaction_scratch_->amplification, 1000));
    } catch (const std::exception &error) {
      emit_diagnostic_printf("KVDF compressed: phase=plan_refused reason=%s\n", error.what());
      throw;
    }
    return;
  }
  const auto &layout = movement.layout_;
  std::vector<VulkanKvMovementRegion> destinations, disposable;
  for (const auto &layer : layout.layers_)
    for (const auto &plane : {layer.keys, layer.values})
      if (!plane.empty())
        destinations.push_back({plane.origin, plane.size() * plane.stride});
  for (const auto &workspace : layout.workspaces_)
    destinations.push_back({workspace.destination, workspace.destination_bytes});
  for (auto id : layout.restoring_weight_roots_)
    destinations.push_back({{id, 0}, buffers_[id].spec.page_area_bytes});
  // A superseded workspace is held by this layout until publication. Its
  // contents are disposable only once the ordinary stopped gate has drained.
  for (const auto &workspace : layout.superseded_workspaces_)
    if ((buffers_[workspace.source.buffer_id].buffer.usage() & compaction_scratch_usage) ==
        compaction_scratch_usage)
      disposable.push_back({workspace.source, workspace.lease.charged_bytes()});
  const VulkanKvMovementReuse reuse{destinations, disposable};
  auto *replay = execution_diagnostic_kv_trace_enabled() ? &movement.replay_extents_ : nullptr;
  auto program = plan_vulkan_kv_cycle_cuts(movement.relocations_, scratch_bytes, &reuse, replay);
  if (program.host_scratch_bytes) {
    // Discrete-adapter fallback obtains system memory, not host-visible BAR
    // space. On unified heaps the normal Vulkan ledger charges the allocation.
    // No CPU map is needed: both ends of the spill use the existing queue.
    const auto properties = vk::MemoryPropertyFlagBits::eHostVisible;
    const auto discrete = runtime_->physical_device().getProperties().deviceType ==
                          vk::PhysicalDeviceType::eDiscreteGpu;
    const std::array preferences{VulkanMemoryTypePreference{
        properties, discrete ? vk::MemoryPropertyFlags(vk::MemoryPropertyFlagBits::eDeviceLocal)
                             : vk::MemoryPropertyFlags{}}};
    constexpr auto usage =
        vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst;
    const auto fallback = [&](const char *reason) {
      emit_diagnostic_printf(
          "KVDF host scratch refused: severity=warning runtime=%llu "
          "requested_bytes=%zu reason=%s fallback=gpu_copy_plan\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()),
          program.host_scratch_bytes, reason);
      program = select_vulkan_kv_range_copy_plan(
          movement.relocations_, movement.scratch_region_bytes_,
          runtime_->capability_snapshot().shader_int64, replay, &reuse).plan;
    };
    try {
      movement.host_scratch_ = runtime_->create_buffer_with_memory_type_preferences(
          program.host_scratch_bytes, usage, preferences);
    } catch (const VulkanMemoryTypeUnavailable &) {
      fallback("system_memory_type_unavailable");
    } catch (const std::length_error &) {
      fallback("backing_capacity");
    } catch (const vk::OutOfHostMemoryError &) {
      fallback("host_memory");
    } catch (const vk::OutOfDeviceMemoryError &) {
      fallback("driver_allocation");
    }
  }
  if (!vulkan_kv_copy_plan_uses_declared_ranges(
          movement.relocations_, program.copies, scratch_bytes, disposable,
          program.host_scratch_bytes))
    throw std::logic_error("VRAM movement escaped its declared byte ranges");
  movement.movement_program_ =
      std::make_unique<VulkanKvRangeCopyPlan>(std::move(program));
  if (replay && movement.movement_program_->reused_range_stages) {
    const auto append = [&](const auto &regions) {
      bool first = true;
      for (const auto &region : regions) {
        if (!first)
          movement.reuse_replay_ += ';';
        first = false;
        movement.reuse_replay_ += std::to_string(region.first.buffer_id) + ':' +
            std::to_string(region.first.byte_offset) + ':' + std::to_string(region.bytes);
      }
    };
    movement.reuse_replay_ = "protected=";
    append(destinations);
    movement.reuse_replay_ += " disposable=";
    append(disposable);
  }
}

std::vector<VulkanKvRangeRelocation>
VulkanKvFixedBufferRegistry::compaction_relocations(const CompactionLayout &layout) const {
  std::vector<VulkanKvRangeRelocation> moves;
  for (const auto &layer : layout.layers_) {
    for (bool value : {false, true}) {
      auto remaining = layer.committed_bytes
          ? std::optional(value ? layer.committed_bytes->values : layer.committed_bytes->keys)
          : std::nullopt;
      const auto &destination = value ? layer.values : layer.keys;
      const auto payload = value ? layer.geometry.value_payload : layer.geometry.key_payload;
      const auto stride = value ? layer.geometry.value_stride : layer.geometry.key_stride;
      for (const auto &source : layer.source_ranges) {
        if (source.value != value || source.first_page >= destination.size() ||
            (remaining && !*remaining))
          continue;
        if (source.bytes % stride)
          throw std::logic_error("KV movement source is not aligned to its stride");
        const auto references = std::min(source.bytes / stride,
                                        destination.size() - source.first_page);
        const auto append = [&](std::size_t offset, std::size_t extent) {
          const auto bytes = remaining ? std::min(*remaining, extent) : extent;
          if (!bytes)
            return;
          if (remaining)
            *remaining -= bytes;
          append_vulkan_kv_range(moves,
              {{source.first.buffer_id, source.first.byte_offset + offset * stride},
               destination.at(source.first_page + offset), bytes});
        };
        if (stride == payload && destination.stride == payload) {
          append(0, references * payload);
        } else {
          for (std::size_t index = 0; index < references && (!remaining || *remaining); ++index)
            append(index, payload);
        }
      }
      if (remaining && *remaining)
        throw std::logic_error("KV compaction source does not cover its committed bytes");
    }
  }
  for (const auto &workspace : layout.workspaces_) {
    if (!workspace.lease.record_->active)
      continue;
    moves.push_back({workspace.source, workspace.destination, workspace.lease.charged_bytes()});
  }
  return moves;
}

// Lower the selected copy program. The scoped worker does this off the
// coordinator so shader preparation and command recording can proceed
// while unrelated requests keep submitting.
namespace {

// Capture the planner input as one record so concurrent movements cannot
// interleave their ranges. Offsets are relative to the registered buffer area.
void trace_compressed_relocation_replay(
    std::uint64_t runtime, std::size_t scratch_bytes, std::uint32_t amplification,
    std::span<const VulkanKvRangeRelocation> moves) noexcept {
  try {
    std::string record = "KVDF compressed replay: runtime=" + std::to_string(runtime) +
        " scratch_bytes=" + std::to_string(scratch_bytes) +
        " amplification_milli=" + std::to_string(amplification) +
        " extents=" + std::to_string(moves.size()) + " ranges=";
    const char *separator = "";
    for (const auto &move : moves) {
      record += separator;
      record += std::to_string(move.source.buffer_id);
      record += ':';
      record += std::to_string(move.source.byte_offset);
      record += '>';
      record += std::to_string(move.destination.buffer_id);
      record += ':';
      record += std::to_string(move.destination.byte_offset);
      record += ':';
      record += std::to_string(move.bytes);
      separator = ";";
    }
    record += '\n';
    emit_diagnostic_record(record);
  } catch (...) {
    emit_diagnostic_printf("KVDF compressed replay unavailable: runtime=%llu extents=%zu\n",
                           static_cast<unsigned long long>(runtime), moves.size());
  }
}

} // namespace

void VulkanKvFixedBufferRegistry::initialize_compaction_movement(
    CompactionMovement &result) {
  std::size_t stable_bytes = 0;
  for (std::size_t index = 0; index < result.layout_.new_workspace_count_; ++index) {
    const auto &workspace = result.layout_.workspaces_[index];
    if (workspace.lease.record_->address == WorkspaceAddress::Stable) {
      const auto total = checked::try_add(
          stable_bytes, workspace.destination_bytes);
      if (!total)
        throw std::length_error("slot workspace byte count overflows");
      stable_bytes = total.value();
    }
  }
  if (stable_bytes) {
    result.pending_slot_workspace_.reset(
        new CompactionMovement::PendingSlotWorkspace{*this, stable_bytes});
    result.pending_slot_workspace_->reserve_capacity();
  }
  result.replacements_.reserve(result.layout_.layers_.size());
  for (const auto &layer : result.layout_.layers_) {
    layer.storage->ensure_allocation_accounting();
    CompactionMovement::Replacement replacement;
    const auto published = static_cast<std::size_t>(layer.published_pages);
    if (published) {
      const GrowthInterval interval{layer.geometry, published, {}};
      const Pair origin{layer.keys.front(), layer.values.front()};
      auto registry = shared_from_this();
      const auto &accounting = layer.storage->allocation_accounting_;
      FixedRun description(registry, accounting, interval, origin);
      description.attach(layer.logical_request, layer.storage_layer, 0);
      replacement.published.push_back(std::make_shared<PublishedRange>(
          std::move(registry), accounting, interval, origin, description.describe(0)));
    }
    if (layer.keys.size() > published) {
      auto runway = std::make_shared<FixedRun>(shared_from_this(),
          layer.storage->allocation_accounting_,
          GrowthInterval{layer.geometry, layer.keys.size() - published, {}},
          Pair{layer.keys.at(published), layer.values.at(published)});
      runway->attach(layer.logical_request, layer.storage_layer, layer.published_pages);
      replacement.runway.push_back(std::move(runway));
    }
    result.replacements_.push_back(std::move(replacement));
  }
  const auto slice = [&](VulkanKvPageLocation location, std::size_t bytes) {
    const auto &entry = buffers_.at(location.buffer_id);
    return VulkanBufferSlice{runtime_->place(), entry.buffer,
                             offset_bytes(location),
                             bytes};
  };
  if (const auto &plan = result.compressed_program_) {
    try {
      std::vector<VulkanBufferSlice> backings;
      backings.reserve(buffers_.size());
      for (const auto &entry : buffers_)
        backings.push_back({runtime_->place(), entry.buffer, entry.spec.page_area_origin_bytes,
                            entry.spec.page_area_bytes});
      const bool trace = execution_diagnostic_kv_trace_enabled();
      if (trace)
        trace_compressed_relocation_replay(runtime_->runtime_identity(),
            result.scratch_regions_.front().size_bytes, compaction_scratch_->amplification,
            result.relocations_);
      std::size_t metadata = 0;
      auto prepared = prepare_compressed_relocation(*plan, *result.compressed_partition_, backings,
          result.scratch_regions_.front(), &metadata);
      if (prepared) {
        result.copy_bytes_ = prepared.copy_bytes();
        const auto payload = plan->writes * plan->unit;
        const auto &selected = *result.compressed_partition_;
        result.scratch_copies_ = selected.staged_units();
        if (trace) {
          std::size_t direct_bytes = 0;
          for (const auto &group : plan->groups)
            if (plan->uses_direct_cycle(group, selected))
              direct_bytes += group.width * plan->nodes[group.root].edges * plan->unit;
          const auto wave_bytes = selected.wave_units * plan->unit;
          const auto cursor_bytes = selected.ordered() ? 0 : payload - wave_bytes - direct_bytes;
          const auto rejection = selected.program.rejection.empty()
              ? std::string_view("none") : selected.program.rejection;
          emit_diagnostic_printf(
              "KVDF compressed: phase=prepared runtime=%llu payload=%zu writes=%zu "
              "scratch_peak=%zu staged_bytes=%zu metadata_bytes=%zu nodes=%zu groups=%zu commands=%zu "
              "waves=%zu wave_bytes=%zu overlap_moves=%zu overlap_bytes=%zu "
              "direct_bytes=%zu cursor_bytes=%zu managed_bytes=%zu provisional_bytes=%zu "
              "program_calls=%zu program_stages=%zu blocked_tiles=%zu program_rejection=%.*s "
              "barriers=%zu copy_regions=%zu move_dispatches=%zu "
              "chained_regions=%zu chain_dispatches=%zu band_dispatches=%zu vector_records=%zu "
              "elided_scratch_bytes=%zu reason=%.*s\n",
              static_cast<unsigned long long>(runtime_->runtime_identity()), payload,
              result.copy_bytes_, selected.peak_scratch_units() * plan->unit,
              selected.staged_units() * plan->unit, metadata, plan->nodes.size(),
              plan->groups.size(), prepared.copy_count(), selected.waves.size(),
              wave_bytes, selected.overlap_moves, selected.overlap_units * plan->unit,
              direct_bytes, cursor_bytes, payload + selected.provisional * plan->unit,
              selected.provisional * plan->unit, selected.program.calls, selected.program.stages,
              selected.program.blocks, int(rejection.size()), rejection.data(),
              prepared.barrier_count(), selected.copy_regions, selected.move_dispatches,
              prepared.chained_regions(), prepared.chain_dispatches(),
              prepared.band_dispatches(), prepared.vector_records(), selected.elided_saves * plan->unit,
              int(selected.lowering_reason.size()), selected.lowering_reason.data());
        }
        result.copies_ = std::make_unique<PreparedSingleGpuFloat32CopyBatch>(std::move(prepared));
      }
    } catch (const std::exception &error) {
      emit_diagnostic_printf("KVDF compressed: phase=prepare_refused reason=%s\n", error.what());
      throw;
    }
    result.compressed_program_.reset();
    result.compressed_partition_.reset();
    return;
  }
  const auto &moves = result.relocations_;
  if (!moves.empty()) {
    const auto &scratch_sizes = result.scratch_region_bytes_;
    std::size_t scratch_bytes = 0;
    for (auto bytes : scratch_sizes)
      scratch_bytes = checked::try_add(scratch_bytes, bytes).value();
    const auto &rotation_scratch = result.scratch_regions_.front();
    const bool trace = execution_diagnostic_kv_trace_enabled();
    const auto device = runtime_->physical_device_name();
    std::size_t relocating_bytes = 0;
    if (trace) {
      std::size_t relocating = 0;
      for (const auto &move : moves) {
        if (move.source == move.destination) continue;
        const auto total = checked::try_add(relocating_bytes, move.bytes);
        if (!total)
          throw std::overflow_error("KV relocation payload bytes overflow");
        relocating_bytes = total.value();
        ++relocating;
      }
      vulformer::emit_diagnostic_printf(
            "KVDF movement: phase=planning runtime=%llu device=\"%.*s\" "
          "ranges=%zu relocating_ranges=%zu relocating_bytes=%zu scratch_bytes=%zu "
          "scratch_source=%s scratch_regions=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()),
          int(device.size()), device.data(), moves.size(), relocating, relocating_bytes,
          scratch_bytes, result.borrowed_scratch_ ? "kv_pool" : "dedicated",
          scratch_sizes.size());
    }
    const auto &plan = *result.movement_program_;
    const auto &diagnostic_extents = result.replay_extents_;
    if (trace) {
      // One replay row scales with coalesced extents, not token-page count.
      // Preserve exact registry-area-relative byte coordinates before submission;
      // totals alone cannot identify a layout-dependent device failure.
      std::string replay;
      for (const auto &extent : diagnostic_extents) {
        if (!replay.empty()) replay += ';';
        replay += std::to_string(extent.source.buffer_id) + ':' +
                  std::to_string(extent.source.byte_offset) + '>' +
                  std::to_string(extent.destination.buffer_id) + ':' +
                  std::to_string(extent.destination.byte_offset) + ':' +
                  std::to_string(extent.bytes);
      }
      std::string backings;
      for (std::size_t id = 0; id < buffers_.size(); ++id) {
        const auto &entry = buffers_[id];
        if (!backings.empty()) backings += ';';
        backings += std::to_string(id) + ':' +
                    std::to_string(entry.buffer.device_address()) + ':' +
                    std::to_string(entry.spec.page_area_origin_bytes) + ':' +
                    std::to_string(entry.spec.page_area_bytes) + ':' +
                    std::to_string(entry.buffer.size());
      }
      vulformer::emit_diagnostic_printf(
            "KVDF movement replay: runtime=%llu scratch_bytes=%zu extents=%zu "
          "format=source_buffer:source_byte>destination_buffer:destination_byte:bytes ranges=%s "
          "backings_format=buffer:device_address:origin_bytes:area_bytes:buffer_bytes backings=%s\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()),
          scratch_bytes, diagnostic_extents.size(), replay.c_str(),
          backings.c_str());
      if (!result.reuse_replay_.empty())
        vulformer::emit_diagnostic_printf(
            "KVDF movement reusable: runtime=%llu format=buffer:offset:bytes %s\n",
            static_cast<unsigned long long>(runtime_->runtime_identity()),
            result.reuse_replay_.c_str());
    }
    result.scratch_copies_ =
        checked::try_add(plan.scratch_stages, plan.host_stages).value();
    if (plan.scratch_stages == plan.reused_range_stages &&
        std::ranges::none_of(plan.copies, [](const auto &copy) {
          return copy.rotation_left_bytes != 0;
        }))
      result.borrowed_scratch_.reset();
    std::vector<SingleGpuFloat32DeviceCopy> copies;
    copies.reserve(plan.copies.size());
    const auto endpoint = [&](VulkanKvPageLocation location, std::size_t bytes,
                              bool scratch, bool host) {
      if (!scratch)
        return slice(location, bytes);
      if (host)
        return VulkanBufferSlice{runtime_->place(), result.host_scratch_,
                                 location.byte_offset, bytes};
      const auto &region = result.scratch_regions_.at(location.buffer_id);
      return VulkanBufferSlice{runtime_->place(), region.buffer,
                               region.offset_bytes + location.byte_offset, bytes};
    };
    for (const auto &copy : split_vulkan_kv_scratch_copies(plan.copies, scratch_sizes))
      copies.push_back({endpoint(copy.source, copy.bytes, copy.source_is_scratch,
                                 copy.host_transfer),
                         endpoint(copy.destination, copy.bytes,
                                  copy.destination_is_scratch, copy.host_transfer),
                         copy.reverse_exchange, copy.rotation_left_bytes});
    if (!copies.empty()) {
      // The planner consumes each saved source before rotations can reuse
      // the same disjoint range for their boundary heads.
      result.copies_ = std::make_unique<PreparedSingleGpuFloat32CopyBatch>(
          prepare_single_gpu_float32_copy_batch(
              copies, false, VulkanDeviceCopyOrdering::Sequential, &rotation_scratch,
              split_anv_compaction_copies_ ? VulkanCopyRegionLayout::IntelMesaSurface
                                          : VulkanCopyRegionLayout::Native,
              true));
      // The transfer batch also counts writes into the host staging backing.
      const auto transfer_writes = result.copies_->copy_bytes();
      if (transfer_writes < plan.host_staged_bytes)
        throw std::logic_error("KV movement host writes exceed its copy batch");
      result.copy_bytes_ = transfer_writes - plan.host_staged_bytes;
    }
    if (trace) {
      vulformer::emit_diagnostic_printf(
          "KVDF movement selection: runtime=%llu strategy=%s selected_write_bytes=%zu "
          "selected_commands=%zu barriers=%zu reused_range_stages=%zu "
          "peak_staged_bytes=%zu peak_reused_range_bytes=%zu "
          "host_scratch_bytes=%zu host_stages=%zu d2h_bytes=%zu h2d_bytes=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()),
          plan.host_stages ? "host_cycle_cuts" : plan.scratch_stages ? "staged_cycles" : "normal",
          result.copy_bytes_, result.copies_ ? result.copies_->copy_count() : 0,
          result.copies_ ? result.copies_->barrier_count() : 0,
          plan.reused_range_stages, plan.peak_staged_bytes, plan.peak_reused_range_bytes,
          plan.host_scratch_bytes, plan.host_stages, plan.host_staged_bytes, plan.host_staged_bytes);
      const auto exchanges = std::count_if(plan.copies.begin(), plan.copies.end(),
          [](const auto &move) { return move.reverse_exchange; });
      const auto dedicated = std::count_if(plan.copies.begin(), plan.copies.end(),
          [](const auto &move) { return move.rotation_left_bytes != 0; });
      // The prepared batch counts writes after device-specific lowering.
      char amplification[48] = "n/a";
      if (relocating_bytes)
        std::snprintf(amplification, sizeof(amplification), "%.3f",
                      double(result.copy_bytes_) / double(relocating_bytes));
      vulformer::emit_diagnostic_printf(
            "KVDF movement: phase=planned runtime=%llu device=\"%.*s\" "
          "moving_extents=%zu movement_records=%zu reverse_exchanges=%zu scratch_stages=%zu isolated_shifts=%zu rotations=%zu rotation_operations=%zu range_permutation=%d dedicated_rotations=%zu "
          "relocating_bytes=%zu write_bytes=%zu write_amplification=%s extra_copy_regions=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()),
          int(device.size()), device.data(), plan.moving_extents, plan.copies.size(),
          static_cast<std::size_t>(exchanges),
          plan.scratch_stages, plan.isolated_shifts, plan.rotations, plan.rotation_copies,
          int(plan.uses_range_permutation), static_cast<std::size_t>(dedicated),
          relocating_bytes, result.copy_bytes_, amplification,
          result.copies_ ? result.copies_->additional_copy_regions() : 0);
    }
  }
}

// Require the original stopped generation throughout the movement.
void VulkanKvFixedBufferRegistry::CompactionMovement::validate_exclusive(
    const QuiescentServiceGate::Exclusive &exclusive) const {
  if (!layout_.owner_ || !exclusive.binds(*layout_.owner_->maintenance_gate_) ||
      executed_ ||
      layout_.maintenance_generation_ !=
          layout_.owner_->maintenance_gate_->drained_generation())
    throw std::logic_error(
        "KV movement lost its exclusive authority or was already executed");
}

// Grant the selected free spans atomically with their last layout validation.
void VulkanKvFixedBufferRegistry::CompactionMovement::reserve_destinations(
    const QuiescentServiceGate::Exclusive &exclusive) {
  validate_exclusive(exclusive);
  if (reserved_destinations_ || pending_slot_workspace_)
    throw std::logic_error("KV movement already has a destination reservation");
  auto &owner = *layout_.owner_;
  auto grant = std::make_unique<ReservedDestinations>(owner);
  {
    std::lock_guard lock(owner.mutex_);
    owner.claim_packed_compaction_locked(layout_, *grant);
  }
  reserved_destinations_ = std::move(grant);
}

bool VulkanKvFixedBufferRegistry::CompactionMovement::execute_and_publish(
    const QuiescentServiceGate::Exclusive &exclusive,
    const std::function<bool()> &cancelled) {
  validate_exclusive(exclusive);
  return execute_reserved(cancelled);
}

std::shared_ptr<TensorStorage>
VulkanKvFixedBufferRegistry::CompactionMovement::prepare_scoped_workspace_storage() {
  if (executed_ || !reserved_destinations_ ||
      !reserved_destinations_->scoped ||
      layout_.new_workspace_count_ != 1)
    throw std::logic_error("scoped KV move has no unpublished workspace");
  return layout_.workspaces_.front().lease.storage();
}

void VulkanKvFixedBufferRegistry::CompactionMovement::validate_scoped(
    const QuiescentServiceGate::Work &work) const {
  if (executed_ || !layout_.owner_ || !work.binds(*layout_.owner_->maintenance_gate_) ||
      !reserved_destinations_ || !reserved_destinations_->scoped)
    throw std::logic_error("scoped KV move lost its exact authority");
}

void VulkanKvFixedBufferRegistry::CompactionMovement::prepare_scoped(
    const QuiescentServiceGate::Work &work) {
  validate_scoped(work);
  if (scoped_prepared_ || !reserved_destinations_->evacuating_layers.empty())
    throw std::logic_error("scoped KV move is already prepared or still owns D2H sources");
  layout_.owner_->initialize_compaction_movement(*this);
  scoped_prepared_ = true;
}

bool VulkanKvFixedBufferRegistry::CompactionMovement::execute_scoped(
    const QuiescentServiceGate::Work &work,
    const std::function<bool()> &cancelled) {
  validate_scoped(work);
  reserved_destinations_->notify_return = true;
  if (cancelled && cancelled()) {
    reserved_destinations_.reset();
    return false;
  }
  bool sources_settled;
  {
    // Check only the selected retiring owners and the state segments their
    // spans touch. Update the interval maps for the returned extents and their
    // reserved intersections under the same lock. The D2H completion wait
    // precedes this handoff.
    std::lock_guard lock(layout_.owner_->mutex_);
    sources_settled = reserved_destinations_->claim_evacuated_locked();
  }
  if (!sources_settled) {
    reserved_destinations_.reset();
    return false;
  }
  if (!scoped_prepared_)
    prepare_scoped(work);
  return execute_reserved(cancelled);
}

bool VulkanKvFixedBufferRegistry::CompactionMovement::execute_reserved(
    const std::function<bool()> &cancelled) {
  if (cancelled && cancelled()) {
    if (pending_slot_workspace_)
      pending_slot_workspace_->return_capacity();
    // A stopped caller can execute this same prepared batch after its final
    // pre-submit cancellation check. Its recorded scratch address stays held
    // until the movement is published or the prepared batch is destroyed.
    reserved_destinations_.reset();
    return false;
  }
  layout_.owner_->validate_compaction(layout_, reserved_destinations_.get());
  for (const auto &publication : publications_)
    publication->validate();
  if (pending_slot_workspace_)
    pending_slot_workspace_->reserve_capacity();
  // No cancellation or fallible preparation past the destructive boundary.
  const bool trace = copies_ && execution_diagnostic_kv_trace_enabled();
  const auto &runtime = layout_.owner_->runtime_;
  if (copies_) {
    const auto device = runtime->physical_device_name();
    if (trace)
      vulformer::emit_diagnostic_printf(
            "KVDF movement: phase=submitting runtime=%llu device=\"%.*s\" "
          "movement_commands=%zu copied_bytes=%zu scratch_stages=%zu "
          "gate_generation=%llu steady_ns=%llu\n",
          static_cast<unsigned long long>(runtime->runtime_identity()),
          int(device.size()), device.data(), copies_->copy_count(), copy_bytes_,
          scratch_copies_,
          static_cast<unsigned long long>(layout_.maintenance_generation_),
          static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
    copies_->submit();
    if (trace)
      vulformer::emit_diagnostic_printf(
            "KVDF movement: phase=submitted runtime=%llu device=\"%.*s\"\n",
          static_cast<unsigned long long>(runtime->runtime_identity()),
          int(device.size()), device.data());
    copies_->complete();
    if (trace)
      vulformer::emit_diagnostic_printf(
            "KVDF movement: phase=completed runtime=%llu device=\"%.*s\" "
          "gate_generation=%llu steady_ns=%llu\n",
          static_cast<unsigned long long>(runtime->runtime_identity()),
          int(device.size()), device.data(),
          static_cast<unsigned long long>(layout_.maintenance_generation_),
          static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
  }
  {
    const bool scoped = reserved_destinations_ && reserved_destinations_->scoped;
    auto publication_lock = scoped
        ? layout_.owner_->lock_compaction_source_inventory()
        : std::unique_lock<std::mutex>{};
    layout_.owner_->publish_compaction(*this);
    for (auto &publication : publications_)
      publication->publish(scoped);
  }
  if (trace)
    emit_diagnostic_printf(
        "KVDF movement: phase=published runtime=%llu gate_generation=%llu steady_ns=%llu\n",
        static_cast<unsigned long long>(runtime->runtime_identity()),
        static_cast<unsigned long long>(layout_.maintenance_generation_),
        static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
  if (host_scratch_.is_valid()) {
    // Both the copy command and the movement own the backing until the
    // last restore is settled and the layout has been published.
    copies_.reset();
    host_scratch_ = {};
  }
  if (copy_bytes_)
    layout_.owner_->completed_defragmentations_.fetch_add(1, std::memory_order_relaxed);
  executed_ = true;
  return true;
}

// Validate every fallible ownership/generation condition before submission.
// The stopped domain or the exact source-and-destination grant, together with
// the placement borrows, retains this proof through publication.
std::optional<VulkanKvFixedBufferRegistry::CompactionSourceRanges>
VulkanKvFixedBufferRegistry::compaction_source_ranges_locked(
    const CompactionLayout &layout, bool verify_storage,
    ProjectionSourceObservation *observation) const {
  ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::KvLayoutSourceValidation);
  // The registry monitor protects allocation generations and reusable bytes.
  // Sort A source families, then validate R source and workspace ranges and
  // their V visited state intervals. This costs O(A log(A+1) +
  // R log(S+A+R+1) + V) for S registered state intervals, plus a buffer walk.
  // Virtual destination sizes remain scalar extents. No GPU operation or wait.
  std::vector<VulkanKvByteRanges> available(buffers_.size());
  const auto unavailable = [&](ProjectionSourceObservation detail)
      -> std::optional<CompactionSourceRanges> {
    if (observation)
      *observation = detail;
    return std::nullopt;
  };
  std::vector<const AllocationAccounting *> families;
  families.reserve(layout.projected_source_families_.size());
  for (const auto &family : layout.projected_source_families_) {
    if (!family || family->registry != this)
      throw std::invalid_argument("foreign projected KV source family");
    families.push_back(family.get());
  }
  std::sort(families.begin(), families.end(), std::less<const AllocationAccounting *>{});
  families.erase(std::unique(families.begin(), families.end()), families.end());
  const auto include = [&](VulkanKvPageLocation first, std::size_t count) {
    if (available.at(first.buffer_id).insert(first.byte_offset, count))
      return true;
    if (!verify_storage)
      return false;
    throw std::logic_error("KV compaction source ranges overlap");
  };
  for (const auto &layer : layout.layers_) {
    const auto *storage = layer.storage;
    if (verify_storage &&
        (!storage || storage->transfer_generation_ != layer.storage_generation ||
         layer.storage_generation == std::numeric_limits<std::uint64_t>::max() ||
         (layer.source_owner && storage->allocation_accounting_ != layer.source_owner) ||
         storage->address_revisions_[layer.storage_layer] != layer.source_address_revision ||
         storage->horizon_revisions_[layer.storage_layer] != layer.source_horizon_revision ||
         storage->published_fixed_reference_count(layer.storage_layer) !=
             static_cast<std::size_t>(layer.published_pages) ||
         storage->fixed_horizons_[layer.storage_layer].size() !=
             layer.source_reference_count() - layer.published_pages))
      throw std::logic_error("KV compaction source extent changed");
    // A destination for an empty layer acquires its accounting owner when
    // movement is prepared. Any existing source ranges already have an owner.
    if (!layer.source_owner &&
        (layer.source_reference_count() != 0 || !layer.source_ranges.empty()))
      throw std::logic_error("KV movement lacks its source range owner");
    if (layer.source_owner) {
      if (layer.source_owner->registry != this)
        throw std::logic_error("invalid observed KV range owner");
      const bool whole_owner = std::binary_search(families.begin(), families.end(),
          layer.source_owner.get(), std::less<const AllocationAccounting *>{});
      for (const auto &range : layer.source_ranges) {
        const auto &entry = buffers_.at(range.first.buffer_id);
        ProjectionSourceObservation detail;
        detail.request = layer.logical_request;
        detail.storage_layer = layer.storage_layer;
        detail.page = static_cast<int>(range.first_page);
        detail.page_generation = range.first_page_generation;
        detail.location = range.first;
        detail.bytes = range.bytes;
        detail.expected_state = range.state;
        if (entry.draining || entry.role != VulkanKvRegisteredBufferRole::Kv) {
          detail.reason = entry.draining ? "page_buffer_draining"
                                         : "page_buffer_role_changed";
          return unavailable(detail);
        }
        const auto stride = range.value ? layer.geometry.value_stride
                                        : layer.geometry.key_stride;
        const bool current = entry.states.visit_ranges(range.first.byte_offset,
            range.bytes, [&](std::size_t begin, std::size_t bytes, const auto &slot) {
              const bool same_allocation =
                  slot.allocation_generation() == range.allocation_generation;
              // Publishing reserved KV consumes the same bytes at the same
              // address. A capacity projection may keep charging them.
              // A movement still needs the exact published source state.
              const bool same_capacity = !verify_storage &&
                  range.state == VulkanKvRegisteredPageState::Reserved &&
                  slot.state() == VulkanKvRegisteredPageState::Occupied;
              if (same_allocation && (slot.state() == range.state || same_capacity))
                return true;
              detail.reason = !same_allocation
                  ? "allocation_generation_changed" : "page_state_changed";
              const auto displaced = (begin - range.first.byte_offset) / stride;
              detail.page += static_cast<int>(displaced);
              if (displaced)
                detail.page_generation = 0;
              detail.location.byte_offset = begin;
              detail.bytes = bytes;
              detail.observed_state = slot.state();
              return false;
            });
        if (!current)
          return unavailable(detail);
        if (!whole_owner && !include(range.first, range.bytes)) {
          detail.reason = "page_range_overlap";
          return unavailable(detail);
        }
      }
    }
  }
  // Retired readers may still own GPU bytes after a CPU placement publishes.
  // Include their merged live ranges in the simulation of that family's
  // capacity. The registry still owns every physical release.
  for (const auto *family : families) {
    for (std::uint32_t buffer = 0; buffer < family->live_ranges.size(); ++buffer) {
      const auto &entry = buffers_[buffer];
      for (const auto &[begin, end] : family->live_ranges[buffer]) {
        const VulkanKvPageLocation first{buffer, begin};
        const auto family_range = [&](const char *reason) {
          ProjectionSourceObservation detail;
          detail.reason = reason;
          detail.location = first;
          detail.bytes = end - begin;
          return detail;
        };
        if (entry.draining || entry.role != VulkanKvRegisteredBufferRole::Kv)
          return unavailable(
              family_range(entry.draining ? "family_buffer_draining"
                                          : "family_buffer_role_changed"));
        std::optional<ProjectionSourceObservation> invalid;
        entry.states.visit_ranges(begin, end - begin,
            [&](std::size_t offset, std::size_t bytes, const auto &slot) {
              if (is_live_kv_state(slot.state()))
                return true;
              invalid = family_range("family_range_state_invalid");
              invalid->location.byte_offset = offset;
              invalid->bytes = bytes;
              invalid->observed_state = slot.state();
              return false;
            });
        if (invalid)
          return unavailable(*invalid);
        if (!include(first, end - begin))
          return unavailable(family_range("family_range_overlap"));
      }
    }
  }
  const std::array workspace_sources{
      std::span<const CompactionLayout::WorkspaceMove>(layout.workspaces_),
      std::span<const CompactionLayout::WorkspaceMove>(layout.superseded_workspaces_),
      std::span<const CompactionLayout::WorkspaceMove>(layout.projected_workspace_sources_)};
  for (const auto sources : workspace_sources)
  for (const auto &workspace : sources) {
    const auto &record = *workspace.lease.record_;
    if (!record.active) {
      if (record.owner.get() != this)
        throw std::logic_error("planned workspace has a foreign owner");
      continue;
    }
    if (record.owner.get() != this || record.first != workspace.source)
      throw std::logic_error("workspace compaction source changed");
    const auto &entry = buffers_.at(workspace.source.buffer_id);
    const auto refuse_workspace = [&](const char *reason) {
      ProjectionSourceObservation detail;
      detail.reason = reason;
      detail.request = record.identity.request;
      detail.location = workspace.source;
      detail.bytes = record.geometry.charged_bytes();
      detail.expected_state = record.page_state();
      return unavailable(detail);
    };
    if (entry.draining || entry.role != VulkanKvRegisteredBufferRole::Kv)
      return refuse_workspace(entry.draining ? "workspace_buffer_draining"
                                             : "workspace_buffer_role_changed");
    if (!entry.states.range_has_state(workspace.source.byte_offset,
          record.geometry.charged_bytes(), record.page_state()))
      throw std::logic_error("workspace compaction source occupancy changed");
    const auto range = bytes::try_size_byte_range(
        workspace.source.byte_offset, record.geometry.charged_bytes());
    if (!range)
      throw std::overflow_error("workspace compaction source range overflows");
    if (!include(workspace.source, range.value().extent()))
      return refuse_workspace("workspace_range_overlap");
  }
  CompactionSourceRanges sources(buffers_.size());
  for (std::size_t buffer = 0; buffer < available.size(); ++buffer)
    for (const auto &[begin, end] : available[buffer])
      sources[buffer].push_back(
          bytes::try_size_byte_range(begin, end - begin).value());
  return sources;
}

void VulkanKvFixedBufferRegistry::validate_compaction(
    const CompactionLayout &layout,
    const CompactionMovement::ReservedDestinations *reserved) const {
  std::lock_guard lock(mutex_);
  validate_compaction_locked(layout, reserved, nullptr);
}

void VulkanKvFixedBufferRegistry::validate_compaction_locked(
    const CompactionLayout &layout,
    const CompactionMovement::ReservedDestinations *reserved,
    CompactionMovement::ReservedDestinations *collect_free_destinations,
    std::vector<VulkanKvByteRanges> *unassigned) const {
  // After source validation the monitor copies B buffer records and F free
  // extents and performs O((R+D) log(F+R+D+1)) interval work for R merged
  // sources and D destination regions. Private host metadata only.
  auto available = compaction_source_ranges_locked(layout);
  if (!available)
    throw std::logic_error("KV compaction source role changed");
  std::vector<VulkanKvByteRanges> destinations;
  destinations.reserve(buffers_.size());
  for (std::size_t id = 0; id < buffers_.size(); ++id) {
    destinations.push_back(buffers_[id].free_ranges);
    for (const auto &range : available->at(id))
      if (!destinations.back().insert(range.offset(), range.extent()))
        throw std::logic_error("KV compaction sources overlap the free inventory");
  }
  if (reserved)
    for (const auto &range : reserved->ranges) {
      const auto &first = range.first;
      if (!buffers_[first.buffer_id].states.range_has_state(
              first.byte_offset, range.bytes, VulkanKvRegisteredPageState::Reserved) ||
          !destinations[first.buffer_id].insert(first.byte_offset, range.bytes))
        throw std::logic_error("KV movement destination reservation changed");
    }
  // Claim only in this private inventory. Failed claims consume no capacity;
  // stable and omitted owners never enter its available ranges.
  const auto claim_destination = [&](VulkanKvPageLocation first, std::size_t bytes) {
    if (!destinations.at(first.buffer_id).erase(first.byte_offset, bytes))
      return false;
    if (collect_free_destinations)
      collect_free_destinations->collect(first, bytes);
    return true;
  };
  for (const auto &layer : layout.layers_) {
    if (layer.keys.size() != layer.values.size())
      throw std::logic_error("KV compaction stream lengths differ");
    for (const bool value : {false, true}) {
      const auto &stream = value ? layer.values : layer.keys;
      if (stream.empty())
        continue;
      const auto stride = value ? layer.geometry.value_stride : layer.geometry.key_stride;
      const auto payload = value ? layer.geometry.value_payload : layer.geometry.key_payload;
      const auto geometry = VulkanKvByteRangeGeometry::operand(payload, stride).repeated(stream.size());
      const auto first = stream.front();
      const auto &entry = buffers_.at(first.buffer_id);
      if (stream.stride != stride || stream.size() != layer.geometry.reference_pages(layer.destination_extents))
        throw std::logic_error("KV compaction plane differs from its requested byte extent");
      if (entry.draining || entry.role != VulkanKvRegisteredBufferRole::Kv ||
          !geometry.aligned(first.byte_offset, entry.spec.page_area_origin_bytes) ||
          !claim_destination(first, geometry.charged_bytes()))
        throw std::logic_error("KV compaction destination is no longer available");
    }
  }
  for (const auto &workspace : layout.workspaces_) {
    const auto &record = *workspace.lease.record_;
    const auto first = workspace.destination;
    const auto &entry = buffers_.at(first.buffer_id);
    if (workspace.destination_bytes != record.geometry.charged_bytes())
      throw std::logic_error("workspace compaction extent changed");
    if (entry.draining || entry.role != VulkanKvRegisteredBufferRole::Kv ||
        (record.address == WorkspaceAddress::Stable && entry.spec.initial_role != VulkanKvRegisteredBufferRole::Kv) ||
        !record.geometry.aligned(first.byte_offset, entry.spec.page_area_origin_bytes))
      throw std::logic_error("workspace compaction destination geometry changed");
    if (!claim_destination(first, workspace.destination_bytes))
      throw std::logic_error("workspace compaction destination is occupied");
  }
  if (unassigned)
    *unassigned = std::move(destinations);
}

void VulkanKvFixedBufferRegistry::publish_compaction(
    CompactionMovement &movement) noexcept {
  // The registry monitor returns R source byte ranges and publishes D
  // destinations and workspaces with ordered interval updates. Old reader
  // pins are invalidated by their backing ranges. Workspace aliases update
  // their buffer and offset. Copying and GPU
  // completion precede this lock.
  std::lock_guard lock(mutex_);
  if (movement.pending_slot_workspace_)
    movement.pending_slot_workspace_->return_capacity_locked();
  if (movement.reserved_destinations_)
    movement.reserved_destinations_->release_locked();
  if (movement.borrowed_scratch_)
    movement.borrowed_scratch_->release_locked();
  for (const auto &workspace : movement.layout_.superseded_workspaces_) {
    auto &record = *workspace.lease.record_;
    release_workspace_locked(record);
    record.active = false;
  }
  for (const auto &layer : movement.layout_.layers_) {
    for (const auto &source : layer.source_ranges) {
      update_owner_live_range_locked(layer.source_owner, source.first, source.bytes, false);
      buffers_[source.first.buffer_id].set_byte_range(
          source.first.byte_offset, source.bytes, VulkanKvRegisteredPageState::Free);
    }
    auto &horizon = layer.storage->fixed_horizons_[layer.storage_layer];
    for (const auto &run : horizon.runs)
      run->deactivate_for_compaction();
    for (const auto &range : layer.storage->fixed_published_ranges_[layer.storage_layer])
      range->deactivate_for_compaction();
  }
  for (const auto &workspace : movement.layout_.workspaces_) {
    if (!workspace.lease.record_->active)
      continue;
    buffers_[workspace.source.buffer_id].set_byte_range(
        workspace.source.byte_offset, workspace.lease.charged_bytes(),
        VulkanKvRegisteredPageState::Free);
  }
  for (const auto &workspace : movement.layout_.workspaces_) {
    auto &record = *workspace.lease.record_;
    const auto old_reference_slots = record.legacy_reference_slots();
    record.first = workspace.destination;
    const auto new_reference_slots = record.legacy_reference_slots();
    if (record.active && old_reference_slots != new_reference_slots) {
      if (workspace_usage_.legacy_current_reference_slots < old_reference_slots)
        process_fatal_invariant("workspace relocation reference accounting underflow");
      workspace_usage_.legacy_current_reference_slots -= old_reference_slots;
      add_legacy_workspace_slots_locked(new_reference_slots);
    }
    if (!record.active)
      publish_workspace_range_locked(record);
    record.active = true;
    if (auto storage = record.storage.lock()) {
      const auto &entry = buffers_[record.first.buffer_id];
      storage->relocate_vulkan_range(
          entry.buffer, offset_bytes(record.first));
    }
    buffers_[record.first.buffer_id].set_byte_range(
        record.first.byte_offset, record.geometry.charged_bytes(), record.page_state());
  }
  for (std::size_t index = 0; index < movement.layout_.layers_.size();
       ++index) {
    const auto &layer = movement.layout_.layers_[index];
    auto &replacement = movement.replacements_[index];
    auto &interval = layer.storage->strided_prefixes_[layer.storage_layer];
    interval = {layer.keys.size(), layer.keys.stride, layer.values.stride};
    // These complete plane destinations were validated before copying. The
    // logical horizon divides each into its published prefix and unused tail.
    const auto published = static_cast<std::size_t>(layer.published_pages);
    for (const auto &plane : {layer.keys, layer.values}) {
      if (plane.empty())
        continue;
      update_owner_live_range_locked(layer.storage->allocation_accounting_,
                                     plane.origin, plane.size() * plane.stride, true);
      if (published)
        buffers_[plane.origin.buffer_id].set_byte_range(
            plane.origin.byte_offset, published * plane.stride,
            VulkanKvRegisteredPageState::Occupied);
      if (plane.size() > published) {
        const auto tail = plane.at(published);
        buffers_[tail.buffer_id].set_byte_range(
            tail.byte_offset, (plane.size() - published) * plane.stride,
            VulkanKvRegisteredPageState::Reserved);
      }
    }
    for (const auto &range : replacement.published)
      range->active_ = true;
    layer.storage->fixed_published_ranges_[layer.storage_layer].swap(replacement.published);
    auto &horizon = layer.storage->fixed_horizons_[layer.storage_layer];
    horizon.clear();
    if (!replacement.runway.empty()) {
      replacement.runway.front()->active_ = true;
      horizon.runs.swap(replacement.runway);
      horizon.references = layer.keys.size() - published;
    }
    layer.storage->transfer_generation_ = layer.storage_generation + 1;
    if (published)
      layer.storage->address_revisions_[layer.storage_layer] =
          layer.storage->transfer_generation_;
    auto &horizon_revision = layer.storage->horizon_revisions_[layer.storage_layer];
    if (horizon_revision == std::numeric_limits<std::uint64_t>::max())
      process_fatal_invariant("fixed KV horizon revision overflow");
    ++horizon_revision;
  }
}

std::shared_ptr<VulkanKvFixedBufferRegistry>
VulkanKvFixedBufferRegistry::create(
    std::shared_ptr<VulkanRuntime> runtime,
    std::span<const VulkanKvRegisteredBufferSpec> specs,
    const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &budget_by_heap,
    std::uint32_t other_descriptor_slots,
    std::span<const VulkanDeviceBuffer> existing_buffers) {
  return create_registered_buffers(std::move(runtime), specs, budget_by_heap,
                                   other_descriptor_slots, existing_buffers,
                                   0, {});
}

std::shared_ptr<VulkanKvFixedBufferRegistry>
VulkanKvFixedBufferRegistry::create_registered_buffers(
    std::shared_ptr<VulkanRuntime> runtime,
    std::span<const VulkanKvRegisteredBufferSpec> specs,
    const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &budget_by_heap,
    std::uint32_t other_descriptor_slots,
    std::span<const VulkanDeviceBuffer> existing_buffers,
    std::size_t first_workspace,
    std::span<const std::shared_ptr<TensorStorage>> workspace_roots) {
  // Validate the whole selected inventory and its exact heap charges before
  // allocating any buffer. Construction is the only descriptor-ID boundary.
  if (!runtime || specs.empty())
    throw std::invalid_argument(
        "fixed Vulkan KV buffers need a runtime and inventory");
  const auto &capability = runtime->capability_snapshot();
  const auto descriptor_limit =
      std::min(capability.max_per_stage_storage_buffers,
               capability.max_descriptor_set_storage_buffers);
  if (other_descriptor_slots > descriptor_limit ||
      specs.size() > descriptor_limit - other_descriptor_slots ||
      specs.size() > std::numeric_limits<std::uint32_t>::max() ||
      specs.size() > capability.max_memory_allocation_count)
    throw std::length_error(
        "fixed Vulkan KV buffer inventory exceeds device limits");
  const auto alignment = checked::try_narrow<std::size_t>(
      capability.min_storage_buffer_offset_alignment);
  if (!alignment || alignment.value() == 0)
    throw std::length_error("fixed Vulkan KV storage alignment is unavailable");
  const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                     vk::BufferUsageFlagBits::eTransferSrc |
                     vk::BufferUsageFlagBits::eTransferDst;
  if (!existing_buffers.empty() && existing_buffers.size() != specs.size())
    throw std::invalid_argument(
        "fixed registry import count differs from specifications");
  std::vector<std::uint64_t> imported_ids;
  for (std::size_t index = 0; index < existing_buffers.size(); ++index) {
    const auto &buffer = existing_buffers[index];
    if (!buffer.is_valid())
      continue;
    const bool workspace = index >= first_workspace &&
                           index - first_workspace < workspace_roots.size();
    const auto initial_role = workspace ? VulkanKvRegisteredBufferRole::Kv
                                        : VulkanKvRegisteredBufferRole::Weight;
    if (buffer.runtime() != runtime ||
        buffer.size() != specs[index].size_bytes ||
        (buffer.usage() & usage) != usage ||
        !(buffer.memory_properties() &
          vk::MemoryPropertyFlagBits::eDeviceLocal) ||
        specs[index].initial_role != initial_role ||
        std::find(imported_ids.begin(), imported_ids.end(),
                  buffer.storage_identity()) != imported_ids.end())
      throw std::invalid_argument(
          "fixed registry import is incompatible or duplicated");
    imported_ids.push_back(buffer.storage_identity());
  }
  std::vector<VulkanBufferAllocationRequirement> requirements;
  requirements.reserve(specs.size());
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> planned{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> newly_allocated{};
  for (std::size_t index = 0; index < specs.size(); ++index) {
    const auto &spec = specs[index];
    const auto area_end =
        checked::try_add(spec.page_area_origin_bytes, spec.page_area_bytes);
    if (!spec.size_bytes ||
        spec.size_bytes > capability.single_storage_buffer_limit() ||
        spec.page_area_bytes == 0 || spec.page_stride_bytes == 0 ||
        spec.page_area_bytes < spec.page_stride_bytes ||
        spec.page_payload_bytes == 0 ||
        spec.page_payload_bytes > spec.page_stride_bytes ||
        spec.page_area_origin_bytes % alignment.value() != 0 ||
        spec.page_stride_bytes % VulkanKvByteRangeGeometry::operand_alignment != 0 || !area_end ||
        area_end.value() > spec.size_bytes)
      throw std::invalid_argument("fixed Vulkan KV buffer geometry is invalid");
    auto requirement =
        runtime->buffer_allocation_requirement(spec.size_bytes, usage);
    const bool imported =
        !existing_buffers.empty() && existing_buffers[index].is_valid();
    if (imported) {
      const auto &buffer = existing_buffers[index];
      requirement.bytes = buffer.allocation_size();
      requirement.heap_index = buffer.allocation_heap_index();
    }
    const auto next =
        checked::try_add(planned[requirement.heap_index], requirement.bytes);
    if (!next)
      throw std::length_error("fixed Vulkan KV physical charge overflows");
    planned[requirement.heap_index] = next.value();
    if (!imported) {
      const auto added = checked::try_add(
          newly_allocated[requirement.heap_index], requirement.bytes);
      if (!added || !budget_by_heap[requirement.heap_index] ||
          added.value() > budget_by_heap[requirement.heap_index] ||
          added.value() > requirement.heap_capacity_bytes)
        throw std::length_error(
            "fixed Vulkan KV buffer exceeds selected heap budget");
      newly_allocated[requirement.heap_index] = added.value();
    }
    requirements.push_back(requirement);
  }
  auto result = std::shared_ptr<VulkanKvFixedBufferRegistry>(
      new VulkanKvFixedBufferRegistry(std::move(runtime)));
  result->buffers_.reserve(specs.size());
  std::array<std::optional<VulkanFutureDeviceAllocationReservation>,
             VK_MAX_MEMORY_HEAPS>
      futures;
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    if (!newly_allocated[heap])
      continue;
    futures[heap] = result->runtime_->try_reserve_device_local_future_bytes(
        newly_allocated[heap], heap);
    if (!futures[heap])
      throw std::length_error("fixed Vulkan KV buffer heap is unavailable");
  }
  for (std::size_t index = 0; index < specs.size(); ++index) {
    const auto &spec = specs[index];
    const auto &requirement = requirements[index];
    Entry entry;
    entry.spec = spec;
    entry.role = spec.initial_role;
    entry.buffer =
        !existing_buffers.empty() && existing_buffers[index].is_valid()
            ? existing_buffers[index]
            : result->runtime_->create_reserved_device_local_buffer(
                  spec.size_bytes, usage, *futures[requirement.heap_index]);
    if (entry.buffer.allocation_size() != requirement.bytes ||
        entry.buffer.allocation_heap_index() != requirement.heap_index)
      throw std::logic_error("fixed Vulkan KV physical charge changed");
    entry.storage = TensorStorage::make_vulkan(
        result->runtime_->place(), TensorMemoryKind::GpuDeviceLocal, entry.buffer);
    const auto usable_bytes = VulkanKvByteRangeGeometry::usable_bytes(
        spec.page_area_bytes, VulkanKvByteRangeGeometry::operand_alignment);
    entry.initialize_bytes(usable_bytes,
                       spec.initial_role == VulkanKvRegisteredBufferRole::Kv
                           ? VulkanKvRegisteredPageState::Free
                           : VulkanKvRegisteredPageState::Unavailable);
    result->buffers_.push_back(std::move(entry));
  }
  result->charge_by_heap_ = planned;
  result->adopt_startup_workspace_roots(first_workspace, workspace_roots);
  return result;
}

void VulkanKvFixedBufferRegistry::adopt_startup_workspace_roots(
    std::size_t first,
    std::span<const std::shared_ptr<TensorStorage>> workspace_roots) {
  if (workspace_roots.empty())
    return;
  // The registry is private. Prepare metadata for all leases before attaching
  // any of them to a storage already owned by the backend.
  workspaces_.reserve(workspace_roots.size());
  std::vector<std::shared_ptr<WorkspaceLease::Record>> records;
  records.reserve(workspace_roots.size());
  const auto owner = shared_from_this();
  for (std::size_t index = 0; index < workspace_roots.size(); ++index) {
    const auto buffer_id = static_cast<std::uint32_t>(first + index);
    const auto bytes = buffers_[buffer_id].states.size();
    auto record = std::make_shared<WorkspaceLease::Record>(
        owner, VulkanKvByteRangeGeometry::operand(bytes, bytes));
    record->first = {buffer_id, 0};
    record->set_address(WorkspaceAddress::Stable);
    record->notify_release = true;
    record->identity = {RequestId{}, VulkanKvWorkspacePurpose::SharedExecution, index};
    records.push_back(std::move(record));
  }
  for (std::size_t index = 0; index < records.size(); ++index) {
    auto &record = *records[index];
    buffers_[record.first.buffer_id].set_byte_range(
        0, record.geometry.charged_bytes(), record.page_state());
    publish_workspace_range_locked(record);
    record.active = true;
    record.storage = workspace_roots[index];
    workspaces_.emplace_back(records[index]);
    workspace_roots[index]->retain_vulkan_workspace(std::move(records[index]));
  }
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
VulkanKvFixedBufferRegistry::additional_charge_by_heap(
    const VulkanRequestHeapCapacityBaseline &baseline) const {
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> charges{};
  if (compaction_scratch_) {
    const auto &buffer = compaction_scratch_->buffer();
    if (!baseline.includes(buffer))
      charges[buffer.allocation_heap_index()] = buffer.allocation_size();
  }
  for (const auto &entry : buffers_) {
    if (baseline.includes(entry.buffer))
      continue;
    const auto heap = entry.buffer.allocation_heap_index();
    const auto next =
        checked::try_add(charges[heap], entry.buffer.allocation_size());
    if (!next)
      throw std::length_error("fixed registry additional charge overflows");
    charges[heap] = next.value();
  }
  return charges;
}

const VulkanDeviceBuffer &
VulkanKvFixedBufferRegistry::buffer(std::uint32_t id) const {
  return buffers_.at(id).buffer;
}

const std::shared_ptr<TensorStorage> &
VulkanKvFixedBufferRegistry::buffer_storage(std::uint32_t id) const {
  // Entries and buffer identity are immutable after registry construction.
  return buffers_.at(id).storage;
}

const VulkanKvRegisteredBufferSpec &
VulkanKvFixedBufferRegistry::spec(std::uint32_t id) const {
  return buffers_.at(id).spec;
}

std::size_t VulkanKvFixedBufferRegistry::offset_bytes(
    VulkanKvPageLocation location) const {
  const auto &entry = buffers_.at(location.buffer_id);
  if (location.byte_offset >= entry.spec.page_area_bytes)
    throw std::out_of_range("registered VRAM location exceeds backing capacity");
  const auto relative = checked::try_narrow<std::size_t>(location.byte_offset);
  const auto offset = relative
      ? checked::try_add(entry.spec.page_area_origin_bytes, relative.value())
      : checked::Result<std::size_t>::failure();
  if (!offset)
    throw std::overflow_error("registered VRAM byte offset overflows");
  return offset.value();
}

vk::DescriptorBufferInfo
VulkanKvFixedBufferRegistry::descriptor(std::uint32_t id) const {
  const auto &entry = buffers_.at(id);
  return {entry.buffer.buffer(), 0, entry.spec.size_bytes};
}

std::size_t VulkanKvFixedBufferRegistry::capacity_bytes(std::uint32_t id) const {
  // Physical capacity is immutable. Role transitions reset state metadata
  // under the registry lock, so do not read its mutable size from this getter.
  return VulkanKvByteRangeGeometry::usable_bytes(
      buffers_.at(id).spec.page_area_bytes, VulkanKvByteRangeGeometry::operand_alignment);
}
std::size_t VulkanKvFixedBufferRegistry::free_bytes(std::uint32_t id) const {
  std::lock_guard lock(mutex_);
  const auto &entry = buffers_.at(id);
  return entry.draining ? 0 : entry.free_ranges.bytes();
}
std::size_t VulkanKvFixedBufferRegistry::diagnostic_free_bytes() const {
  std::lock_guard lock(mutex_);
  const auto bytes = checked::try_narrow<std::size_t>(
      placement_capacity_bytes_locked(true));
  if (!bytes)
    throw std::overflow_error("shared KV free byte diagnostic overflows");
  return bytes.value();
}

std::size_t VulkanKvFixedBufferRegistry::page_capacity(std::uint32_t id) const {
  return capacity_bytes(id) / buffers_.at(id).spec.page_stride_bytes;
}

std::size_t VulkanKvFixedBufferRegistry::free_pages(std::uint32_t id) const {
  std::lock_guard lock(mutex_);
  if (buffers_.at(id).draining)
    return 0;
  return buffers_.at(id).state_count(VulkanKvRegisteredPageState::Free);
}

std::size_t VulkanKvFixedBufferRegistry::diagnostic_free_reference_slots() const {
  std::lock_guard lock(mutex_);
  std::size_t result = 0;
  for (const auto &buffer : buffers_)
    if (buffer.role == VulkanKvRegisteredBufferRole::Kv && !buffer.draining)
      result += buffer.state_count(VulkanKvRegisteredPageState::Free);
  return result;
}

// Observe role capacity under the allocation/last-use lock. O(F) free extents
// for the largest-range diagnostic, with cached totals and no GPU work or
// nested locking; this never traverses physical bytes or logical token pages.
VulkanKvFixedBufferSnapshot
VulkanKvFixedBufferRegistry::snapshot(std::uint32_t id) const {
  std::lock_guard lock(mutex_);
  return buffers_.at(id).snapshot();
}

VulkanKvFixedBufferSnapshot
VulkanKvFixedBufferRegistry::Entry::snapshot() const noexcept {
  return {role, draining, role_generation, weight_readers,
          state_count(VulkanKvRegisteredPageState::Unavailable),
          state_count(VulkanKvRegisteredPageState::Free),
          state_count(VulkanKvRegisteredPageState::Reserved),
          state_count(VulkanKvRegisteredPageState::Occupied),
          state_count(VulkanKvRegisteredPageState::Workspace),
          state_count(VulkanKvRegisteredPageState::RetirementPending),
          state_count(VulkanKvRegisteredPageState::SlotWorkspace),
          {states.size(), state_bytes(VulkanKvRegisteredPageState::Unavailable),
           state_bytes(VulkanKvRegisteredPageState::Free),
           state_bytes(VulkanKvRegisteredPageState::Reserved),
           state_bytes(VulkanKvRegisteredPageState::Occupied),
           state_bytes(VulkanKvRegisteredPageState::Workspace),
           state_bytes(VulkanKvRegisteredPageState::RetirementPending),
           state_bytes(VulkanKvRegisteredPageState::SlotWorkspace),
           free_ranges.largest_range_bytes()}};
}

std::optional<VulkanKvRegistryLayoutSnapshot>
VulkanKvFixedBufferRegistry::try_observe_layout(std::size_t range_budget) const {
  VulkanKvRegistryLayoutSnapshot result;
  result.buffers.resize(buffers_.size());
  result.retained_ranges.reserve(range_budget);
  // O(B + F + K*log(R+1)) for B buffers, total F free extents, retained
  // budget K and R state extents; details also copy O(W) stable workspace
  // records. The largest-range diagnostic accounts for the F traversal.
  // Capture retains no execution lease and performs no GPU operation.
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock())
    return std::nullopt;
  result.captured_at = std::chrono::steady_clock::now();
  if (!buffers_.empty())
    result.identity = buffers_.front().buffer.storage_identity();
  for (std::size_t i = 0; i < buffers_.size(); ++i) {
    const auto &entry = buffers_[i];
    const auto begin = result.retained_ranges.size();
    const auto budget = (range_budget - begin) / (buffers_.size() - i);
    if (budget && !entry.states.empty())
      entry.states.visit_ranges(0, entry.states.size(),
          [&](std::size_t offset, std::size_t bytes, const auto &state) {
            result.retained_ranges.push_back({offset, bytes, state});
            return result.retained_ranges.size() - begin < budget;
          });
    result.buffers[i] = {entry.spec, entry.snapshot(), entry.slot_generation_epoch,
                         entry.states.size(), entry.free_ranges.free_suffix(entry.states.size()),
                         begin, result.retained_ranges.size() - begin};
  }
  if (range_budget)
    result.slot_workspace_ranges.assign(slot_workspace_ranges_.begin(),
                                        slot_workspace_ranges_.end());
  result.slot_workspace_pending_bytes = slot_workspace_pending_bytes_;
  return result;
}

// The registered backings share one reusable byte resource independently of
// the reference geometries used to size their original physical buffers.
KvPlacementResourceIdentity VulkanKvFixedBufferRegistry::resource() const {
  return {runtime_->runtime_identity(), runtime_->physical_device_identity(),
          std::numeric_limits<std::uint32_t>::max(),
          buffers_.front().buffer.storage_identity()};
}

std::vector<KvPlacementResourceCharge>
VulkanKvFixedBufferRegistry::resource_charges(std::uint64_t bytes, bool growth) const {
  if (!bytes)
    return {};
  return {{resource(), growth ? 0 : bytes, growth ? bytes : 0}};
}

std::vector<KvPlacementResourceBudget>
VulkanKvFixedBufferRegistry::placement_budgets(bool free_only) const {
  // O(B) cached byte counts under the registry lock; no range copy or wait.
  std::lock_guard lock(mutex_);
  return {{resource(), placement_capacity_bytes_locked(free_only)}};
}

std::uint64_t VulkanKvFixedBufferRegistry::placement_capacity_bytes_locked(
    bool free_only, std::optional<std::uint32_t> heap) const {
  std::uint64_t total = 0;
  for (const auto &entry : buffers_) {
    if (entry.role != VulkanKvRegisteredBufferRole::Kv || entry.draining ||
        (heap && entry.buffer.allocation_heap_index() != *heap))
      continue;
    const auto next = checked::try_add(total, static_cast<std::uint64_t>(
        free_only ? entry.free_ranges.bytes() : entry.states.size()));
    if (!next)
      throw std::overflow_error("shared KV byte capacity overflows");
    total = next.value();
  }
  return total;
}

std::optional<VulkanKvFixedBufferRegistry::PrefillHeapPressure>
VulkanKvFixedBufferRegistry::try_prefill_heap_pressure(
    std::span<const VulkanKvByteRangeGeometry> attention) const {
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock())
    return std::nullopt;
  return prefill_heap_pressure_locked(attention);
}

VulkanKvFixedBufferRegistry::PrefillHeapPressure
VulkanKvFixedBufferRegistry::prefill_heap_pressure() const {
  std::lock_guard lock(mutex_);
  return prefill_heap_pressure_locked({});
}

VulkanKvFixedBufferRegistry::PrefillHeapPressure
VulkanKvFixedBufferRegistry::prefill_heap_pressure_locked(
    std::span<const VulkanKvByteRangeGeometry> attention) const {
  // The physical accounting owner publishes one combined charge without
  // exposing its driver-budget mutex to the registry.
  // Free-byte lookup scales with the registered buffers, regardless of KV
  // length, allocation count, or fragmentation.
  const auto heap = runtime_->selected_device_local_heap_index();
  const auto mode_bytes = shared_execution_bytes_by_heap_[heap];
  const auto free = placement_capacity_bytes_locked(true, heap);
  const auto excluded = checked::try_add(free, mode_bytes);
  const auto charged = runtime_->selected_heap_charge_bytes();
  if (!excluded || excluded.value() > charged)
    process_fatal_invariant("prefill pressure heap charge differs from KV inventory");
  bool attention_ranges_fit = true;
  if (attention.size() == 1) {
    attention_ranges_fit = select_workspace_range_locked(
        attention.front(), false, WorkspaceAddress::Relocatable).has_value();
  } else if (!attention.empty()) {
    // Only widening reviews and overlapping entrances need more than one
    // extent. Use private byte intervals and the allocator's alignment rule.
    struct FreeBuffer {
      std::size_t origin;
      VulkanKvByteRanges free;
    };
    std::vector<FreeBuffer> available;
    for (const auto &entry : buffers_)
      if (!entry.draining && entry.role == VulkanKvRegisteredBufferRole::Kv)
        available.push_back({entry.spec.page_area_origin_bytes, entry.free_ranges});
    for (const auto &extent : attention) {
      bool fits = false;
      for (auto &entry : available) {
        const auto begin = entry.free.find(extent, entry.origin);
        if (begin && entry.free.erase(*begin, extent.charged_bytes())) {
          fits = true;
          break;
        }
      }
      if (!fits) {
        attention_ranges_fit = false;
        break;
      }
    }
  }
  // Initialized arenas remain physically charged. Their unused ranges
  // are neither live request data nor fungible KV bytes. Width feasibility
  // checks the corresponding compatible arena independently.
  std::uint64_t data = charged - excluded.value();
  constexpr auto host = vk::MemoryPropertyFlagBits::eHostVisible;
  constexpr auto storage = vk::BufferUsageFlagBits::eStorageBuffer;
  const VulkanInitializedBufferPool *previous = nullptr;
  for (const auto &pool : {runtime_->serving_pool({}, host),
                           runtime_->serving_pool(storage, host),
                           runtime_->serving_pool(storage, {})}) {
    if (!pool || pool.get() == previous)
      continue;
    previous = pool.get();
    for (std::size_t i = 0; i < pool->backing_count(); ++i) {
      const auto &backing = pool->backing(i);
      if (backing.is_valid() && backing.allocation_heap_index() == heap)
        data -= std::min(data, pool->snapshot(i).free_bytes);
    }
  }
  return PrefillHeapPressure{data, mode_bytes, free, attention_ranges_fit};
}

std::vector<KvPlacementResourceBudget>
VulkanKvFixedBufferRegistry::placement_budgets_for_movable_allocations(
    std::span<const AllocationAccountingHandle> owners) const {
  // O(B+R*log(R+1)+R*B+W*log(R+1)) for B buffers, R selected families
  // and W live scratch records. KV counts stay cached; no KV-page scan or
  // GPU work occurs. Strong scratch guards retire after the registry unlock.
  std::vector<std::shared_ptr<WorkspaceLease::Record>> workspaces;
  std::lock_guard lock(mutex_);
  auto total = placement_capacity_bytes_locked(true);
  std::vector<const AllocationAccounting *> unique;
  unique.reserve(owners.size());
  for (const auto &owner : owners) {
    if (!owner || owner->registry != this)
      throw std::invalid_argument("foreign movable KV accounting owner");
    unique.push_back(owner.get());
  }
  std::sort(unique.begin(), unique.end(), std::less<const AllocationAccounting *>{});
  unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
  const bool check = kv_placement_checks_enabled();
  // Only the opt-in check walks live intervals. Its work is
  // O(R*log(R+S+1)+S) for R physical intervals and S intersecting state records.
  // It shares the registry monitor with the exact free/credit observation.
  std::map<std::uint32_t, VulkanKvByteRanges> checked_ranges;
  for (const auto *owner : unique) {
    if (check) {
      std::vector<std::uint64_t> observed(buffers_.size());
      const auto fail = [&](const char *reason, std::uint32_t buffer,
                            std::uint64_t offset, std::uint64_t bytes,
                            std::uint64_t cached, std::uint64_t actual) {
        const std::array detail{
            ProcessFatalContextValue{"runtime", runtime_->runtime_identity()},
            ProcessFatalContextValue{"device", runtime_->physical_device_identity()},
            ProcessFatalContextValue{"accounting_owner",
                reinterpret_cast<std::uintptr_t>(owner)},
            ProcessFatalContextValue{"buffer", buffer},
            ProcessFatalContextValue{"offset", offset},
            ProcessFatalContextValue{"bytes", bytes},
            ProcessFatalContextValue{"cached_bytes", cached},
            ProcessFatalContextValue{"observed_bytes", actual}};
        process_fatal_invariant_with_context(reason, detail);
      };
      for (std::uint32_t buffer = 0; buffer < owner->live_ranges.size(); ++buffer) {
        const auto &entry = buffers_[buffer];
        for (const auto &[begin, end] : owner->live_ranges[buffer]) {
          const auto bytes = end - begin;
          if (end > entry.states.size())
            fail("kv-placement allocation exceeds its backing", buffer,
                 begin, bytes, entry.states.size(), 0);
          entry.states.visit_ranges(begin, bytes,
              [&](std::size_t offset, std::size_t length, const auto &slot) {
                if (!is_live_kv_state(slot.state()))
                  fail("kv-placement allocation state mismatch", buffer,
                       offset, length, 0, 0);
                return true;
              });
          if (!checked_ranges[buffer].insert(begin, bytes))
            fail("kv-placement movable allocation overlap", buffer,
                 begin, bytes, 0, 0);
          const auto next = checked::try_add(observed[buffer],
                                            static_cast<std::uint64_t>(bytes));
          if (!next)
            fail("kv-placement allocation sum overflow", buffer,
                 begin, bytes, 0, observed[buffer]);
          observed[buffer] = next.value();
        }
      }
      for (std::size_t buffer = 0; buffer < observed.size(); ++buffer) {
        const auto cached = owner->bytes_by_buffer[buffer];
        if (cached != observed[buffer])
          fail("kv-placement allocation accounting mismatch", buffer, 0, 0,
               cached, observed[buffer]);
      }
    }
    for (std::size_t buffer = 0; buffer < owner->bytes_by_buffer.size(); ++buffer) {
      const auto bytes = owner->bytes_by_buffer[buffer];
      const auto &entry = buffers_.at(buffer);
      if (entry.role != VulkanKvRegisteredBufferRole::Kv || entry.draining)
        continue;
      const auto next = checked::try_add(total, bytes);
      if (!next)
        throw std::overflow_error("movable KV byte capacity overflows");
      total = next.value();
    }
  }
  workspaces.reserve(workspaces_.size());
  for (const auto &weak : workspaces_) {
    auto record = weak.lock();
    if (record && record->active)
      workspaces.push_back(std::move(record));
  }
  for (const auto &record : workspaces) {
    if (record->address != WorkspaceAddress::Relocatable ||
        !record->allocation_accounting ||
        !std::binary_search(unique.begin(), unique.end(),
            record->allocation_accounting.get(),
            std::less<const AllocationAccounting *>{}))
      continue;
    const auto first = record->first;
    const auto bytes = record->geometry.charged_bytes();
    const auto &entry = buffers_.at(first.buffer_id);
    if (entry.role != VulkanKvRegisteredBufferRole::Kv || entry.draining)
      continue;
    if (check &&
        (!entry.states.range_has_state(first.byte_offset, bytes,
                                       VulkanKvRegisteredPageState::Workspace) ||
         !checked_ranges[first.buffer_id].insert(first.byte_offset, bytes))) {
      const std::array detail{
          ProcessFatalContextValue{"runtime", runtime_->runtime_identity()},
          ProcessFatalContextValue{"accounting_owner",
              reinterpret_cast<std::uintptr_t>(record->allocation_accounting.get())},
          ProcessFatalContextValue{"buffer", first.buffer_id},
          ProcessFatalContextValue{"offset", first.byte_offset},
          ProcessFatalContextValue{"bytes", bytes}};
      process_fatal_invariant_with_context(
          "kv-placement scratch accounting state or overlap mismatch", detail);
    }
    const auto next = checked::try_add(total, static_cast<std::uint64_t>(bytes));
    if (!next)
      throw std::overflow_error("movable scratch byte capacity overflows");
    total = next.value();
  }
  if (check && total > placement_capacity_bytes_locked(false)) {
    const std::array detail{
        ProcessFatalContextValue{"runtime", runtime_->runtime_identity()},
        ProcessFatalContextValue{"device", runtime_->physical_device_identity()},
        ProcessFatalContextValue{"credited_bytes", total},
        ProcessFatalContextValue{"capacity_bytes", placement_capacity_bytes_locked(false)}};
    process_fatal_invariant_with_context(
        "kv-placement movable budget exceeds its backing", detail);
  }
  return {{resource(), total}};
}

std::vector<KvPlacementResourceCharge>
VulkanKvFixedBufferRegistry::owner_range_charges(
    const VulkanKvFixedPagePairRequirement &geometry, std::size_t published,
    std::size_t runway) const {
  if (!published && !runway)
    return {};
  const auto key = VulkanKvByteRangeGeometry::operand(geometry.key_payload, geometry.key_stride);
  const auto value = VulkanKvByteRangeGeometry::operand(geometry.value_payload, geometry.value_stride);
  const auto bytes = [&](std::size_t count) -> std::uint64_t {
    if (!count)
      return 0;
    const auto total = checked::try_add(key.repeated(count).charged_bytes(),
                                        value.repeated(count).charged_bytes());
    if (!total)
      throw std::overflow_error("shared KV byte demand overflows");
    return total.value();
  };
  return {{resource(), bytes(published), bytes(runway)}};
}

std::vector<KvPlacementResourceCharge>
VulkanKvFixedBufferRegistry::growth_charges(
    const VulkanKvFixedPagePairRequirement &geometry, int page_count) const {
  if (page_count < 0)
    throw std::invalid_argument("negative fixed KV growth");
  return owner_range_charges(geometry, 0, static_cast<std::size_t>(page_count));
}

std::vector<KvPlacementResourceCharge>
VulkanKvFixedBufferRegistry::compaction_charges(const CompactionLayer &layer) const {
  const auto count = layer.keys.size();
  if (!layer.storage || layer.storage->fixed_buffers().get() != this ||
      layer.published_pages < 0 || count < static_cast<std::size_t>(layer.published_pages) ||
      count != layer.values.size() || (count &&
          (layer.keys.stride != layer.geometry.key_stride ||
           layer.values.stride != layer.geometry.value_stride)))
    throw std::invalid_argument("KV compaction destination geometry changed");
  return owner_range_charges(layer.geometry, count, 0);
}

VulkanKvRegisteredPageState
VulkanKvFixedBufferRegistry::page_state(VulkanKvPageLocation location) const {
  std::lock_guard lock(mutex_);
  return buffers_.at(location.buffer_id).states.at(location.byte_offset);
}

// Select a complete batch against private free extents, not a backing-sized
// state image. For F free extents, B buffers and S selected intervals, work
// under the caller's registry lock is O(F+S*(B+F)+S*log(F+S+1)). Metadata only;
// no driver calls, callbacks or completion waits. Failed selection is inert.
std::vector<VulkanKvFixedBufferRegistry::Pair>
VulkanKvFixedBufferRegistry::select_origins(
    std::span<const GrowthInterval> intervals, bool contiguous,
    bool preserve_predecessor_growth) const {
  if (intervals.empty())
    return {};
  std::vector<VulkanKvByteRanges> available;
  available.reserve(buffers_.size());
  for (const auto &entry : buffers_)
    available.push_back(entry.free_ranges);
  const auto preference = [&](std::size_t index, bool value)
      -> std::optional<VulkanKvPageLocation> {
    const auto &origin = intervals[index].adjacent_origin;
    if (!origin)
      return std::nullopt;
    return value ? origin->value : origin->key;
  };
  const auto select = [&](std::size_t index, bool value) {
    const auto &plane = intervals[index].geometry;
    const auto stride = value ? plane.value_stride : plane.key_stride;
    const auto geometry = intervals[index].plane_extent(value);
    const auto eligible = [&](std::uint32_t id) {
      return id < buffers_.size() && !buffers_[id].draining &&
             buffers_[id].role == VulkanKvRegisteredBufferRole::Kv;
    };
    if (const auto exact = preference(index, value)) {
      if (eligible(exact->buffer_id) &&
          geometry.aligned(exact->byte_offset,
                           buffers_[exact->buffer_id].spec.page_area_origin_bytes) &&
          available[exact->buffer_id].erase(exact->byte_offset, geometry.charged_bytes()))
        return *exact;
      // Ordinary contiguous growth keeps its exact tail. Explicit fragmented
      // fixture/relocation selection may choose another free range instead.
      if (contiguous)
        throw VulkanKvFixedCapacityExceeded(value
            ? "shared KV adjacent value byte range is exhausted"
            : "shared KV adjacent key byte range is exhausted");
    }
    std::optional<VulkanKvPageLocation> selected;
    auto best_affinity = std::pair{std::numeric_limits<unsigned>::max(),
                                   std::numeric_limits<std::size_t>::max()};
    std::size_t best_run = 0;
    for (std::uint32_t id = 0; id < buffers_.size(); ++id) {
      if (!eligible(id))
        continue;
      const auto &entry = buffers_[id];
      // Among equivalent roles, retain wider backing for the wider operand.
      // Imported buffers can have an older or unrelated reference stride.
      const auto reference = entry.spec.page_stride_bytes;
      const auto role = unsigned(reference != stride) * 2 +
                        unsigned(!(value ? entry.value_preferred : entry.key_preferred));
      const auto affinity = std::pair{role, std::max(reference, stride) - std::min(reference, stride)};
      for (const auto &[begin, end] : available[id]) {
        auto first = geometry.place(begin, end, entry.spec.page_area_origin_bytes);
        if (!first || affinity > best_affinity ||
            (affinity == best_affinity && end - begin <= best_run))
          continue;
        if (contiguous && preserve_predecessor_growth && *first &&
            entry.states.at(*first - 1) != VulkanKvRegisteredPageState::Free)
          if (auto centered = geometry.place(begin, end, entry.spec.page_area_origin_bytes, true))
            first = centered;
        selected = VulkanKvPageLocation{id, *first};
        best_affinity = affinity;
        best_run = end - begin;
      }
    }
    if (!selected || !available[selected->buffer_id].erase(selected->byte_offset, geometry.charged_bytes()))
      throw VulkanKvFixedCapacityExceeded(value
          ? "shared KV value byte ranges are exhausted"
          : "shared KV key byte ranges are exhausted");
    return *selected;
  };
  std::vector<Pair> result(intervals.size());
  try {
    // Fragmented fixtures group identical K and V plane shapes separately.
    // Production placement selects both complete owner planes together.
    const bool separate_planes = !contiguous && std::all_of(intervals.begin(), intervals.end(),
        [](const auto &interval) {
          const auto &g = interval.geometry;
          return g.key_payload == g.value_payload && g.key_stride == g.value_stride;
        });
    for (std::size_t i = 0; i < intervals.size(); ++i) {
      result[i].key = select(i, false);
      if (!separate_planes)
        result[i].value = select(i, true);
    }
    if (separate_planes)
      for (std::size_t i = 0; i < intervals.size(); ++i)
        result[i].value = select(i, true);
  } catch (const VulkanKvFixedCapacityExceeded &) {
    if (contiguous && preserve_predecessor_growth)
      return select_origins(intervals, true, false);
    throw;
  }
  return result;
}

VulkanKvByteRangeGeometry VulkanKvFixedBufferRegistry::GrowthInterval::plane_extent(
    bool value) const {
  return VulkanKvByteRangeGeometry::operand(
      value ? geometry.value_payload : geometry.key_payload,
      value ? geometry.value_stride : geometry.key_stride).repeated(count);
}

VulkanKvFixedBufferRegistry::Pair VulkanKvFixedBufferRegistry::GrowthInterval::at(
    const Pair &origin, std::size_t index) const {
  const auto advance = [index](VulkanKvPageLocation location, std::size_t stride) {
    const auto delta = checked::try_multiply(static_cast<std::uint64_t>(index),
                                             static_cast<std::uint64_t>(stride));
    if (!delta)
      throw VulkanKvFixedCapacityExceeded("KV interval stride overflows");
    const auto offset = checked::try_add(location.byte_offset, delta.value());
    if (!offset)
      throw VulkanKvFixedCapacityExceeded("KV interval address overflows");
    return VulkanKvPageLocation{location.buffer_id, offset.value()};
  };
  return {advance(origin.key, geometry.key_stride), advance(origin.value, geometry.value_stride)};
}

// Registry acquisition validates all R interval origins before publishing any
// range. Each K/V plane updates the state and live-range indexes once. No
// device call, completion wait or per-slice allocation occurs under this lock.
std::vector<std::shared_ptr<VulkanKvFixedBufferRegistry::FixedRun>>
VulkanKvFixedBufferRegistry::acquire_runs(
    const AllocationAccountingHandle &owner,
    std::span<const GrowthInterval> intervals, bool contiguous, bool preserve_predecessor_growth) {
  std::vector<GrowthInterval> fragments;
  if (!contiguous) {
    for (const auto &interval : intervals)
      for (std::size_t i = 0; i < interval.count; ++i)
        fragments.push_back({interval.geometry, 1, interval.adjacent_origin
            ? std::optional(interval.at(*interval.adjacent_origin, i)) : std::nullopt});
    intervals = fragments;
  }
  if (!owner || owner->registry != this)
    throw std::invalid_argument("fixed KV run has no matching accounting owner");
  const auto registry = shared_from_this();
  std::vector<std::shared_ptr<FixedRun>> runs;
  runs.reserve(intervals.size());
  std::lock_guard lock(mutex_);
  const auto origins = select_origins(intervals, contiguous, preserve_predecessor_growth);
  for (std::size_t i = 0; i < intervals.size(); ++i)
    runs.push_back(std::make_shared<FixedRun>(registry, owner, intervals[i], origins[i]));
  // Each selected owner plane is one allocation generation. Publication or
  // retirement of a subrange can split it later without invalidating peers.
  for (std::size_t i = 0; i < intervals.size(); ++i) {
    for (bool value : {false, true}) {
      const auto location = value ? origins[i].value : origins[i].key;
      const auto bytes = intervals[i].plane_extent(value).charged_bytes();
      buffers_[location.buffer_id].set_byte_range(
          location.byte_offset, bytes,
          VulkanKvRegisteredPageState::Reserved);
      update_owner_live_range_locked(owner, location, bytes, true);
    }
    runs[i]->active_ = true;
  }
  return runs;
}

void VulkanKvFixedBufferRegistry::release_unassigned_run(
    const FixedRun &run, std::size_t begin) noexcept {
  // At most two reserved ranges, including any existing state splits. Drop
  // the lock before notifying the runtime's admission/maintenance waiters.
  {
    std::lock_guard lock(mutex_);
    const auto tail = run.interval_.at(run.origin_, begin);
    const auto count = run.size() - begin;
    for (bool value : {false, true}) {
      const auto first = value ? tail.value : tail.key;
      const auto stride = value ? run.interval_.geometry.value_stride
                                : run.interval_.geometry.key_stride;
      auto &buffer = buffers_[first.buffer_id];
      if (buffer.states.at(first.byte_offset).state() != VulkanKvRegisteredPageState::Reserved)
        process_fatal_invariant("unassigned fixed KV range is not reserved");
      update_owner_live_range_locked(run.owner_, first, count * stride, false);
      buffer.set_byte_range(first.byte_offset, count * stride, VulkanKvRegisteredPageState::Free);
    }
  }
  runtime_->notify_allocation_progress();
}

// Under the registry lock selection copies F free ranges and searches up to F
// ranges per physical owner, plus ordered range claims. It constructs O(R)
// origins for R owner intervals, independently of their token capacities.
void VulkanKvFixedBufferRegistry::ensure_growth_capacity(
    std::span<const GrowthInterval> intervals) const {
  std::lock_guard lock(mutex_);
  (void)select_origins(intervals, true, true);
}

void VulkanKvFixedBufferRegistry::update_owner_live_range_locked(
    const AllocationAccountingHandle &owner, VulkanKvPageLocation first,
    std::size_t bytes, bool active) noexcept try {
  if (!owner || owner->registry != this || first.buffer_id >= owner->bytes_by_buffer.size())
    process_fatal_invariant("KV range has no matching buffer accounting owner");
  auto &ranges = owner->live_ranges[first.buffer_id];
  const bool valid = active ? ranges.insert(first.byte_offset, bytes)
                            : ranges.erase(first.byte_offset, bytes);
  if (!valid)
    process_fatal_invariant("KV lease disagrees with the live range index");
  auto &count = owner->bytes_by_buffer[first.buffer_id];
  if (active) {
    const auto next = checked::try_add(count, static_cast<std::uint64_t>(bytes));
    if (!next)
      process_fatal_invariant("KV lease accounting byte count overflows");
    count = next.value();
  } else {
    if (count < bytes)
      process_fatal_invariant("KV lease accounting byte count underflows");
    count -= bytes;
  }
} catch (...) {
  process_fatal_invariant("fixed KV lease range accounting failed");
}

bool VulkanKvPhysicalPage::matches_strided_address(
    const VulkanKvPhysicalPage &origin, std::size_t distance,
    std::size_t key_stride, std::size_t value_stride) const noexcept {
  if (!block || !origin.block)
    return false;
  if (block != origin.block &&
      (!block->fixed_registration || !origin.block->fixed_registration ||
       block->keys.storage_identity() != origin.block->keys.storage_identity() ||
       block->values.storage_identity() != origin.block->values.storage_identity() ||
       block->key_page_stride_bytes != origin.block->key_page_stride_bytes ||
       block->value_page_stride_bytes != origin.block->value_page_stride_bytes))
    return false;
  const auto key_delta = checked::try_multiply(distance, key_stride);
  const auto value_delta = checked::try_multiply(distance, value_stride);
  return key_delta && value_delta && key_offset_bytes >= origin.key_offset_bytes &&
         value_offset_bytes >= origin.value_offset_bytes &&
         key_offset_bytes - origin.key_offset_bytes == key_delta.value() &&
         value_offset_bytes - origin.value_offset_bytes == value_delta.value();
}

void VulkanKvPageStorage::StridedPrefix::include(
    const VulkanKvPhysicalPage &origin, const VulkanKvPhysicalPage &view) noexcept {
  if (static_cast<std::size_t>(view.page_index) != references)
    return;
  if (!references) {
    key_stride = origin.block->key_page_stride_bytes;
    value_stride = origin.block->value_page_stride_bytes;
  } else if (references == 1 && origin.block->fixed_registration) {
    if (view.key_offset_bytes < origin.key_offset_bytes ||
        view.value_offset_bytes < origin.value_offset_bytes)
      return;
    const auto key_step = view.key_offset_bytes - origin.key_offset_bytes;
    const auto value_step = view.value_offset_bytes - origin.value_offset_bytes;
    if (!view.matches_strided_address(origin, references, key_step, value_step))
      return;
    key_stride = key_step;
    value_stride = value_step;
  } else if (!view.matches_strided_address(origin, references, key_stride, value_stride)) {
    return;
  }
  ++references;
}

std::size_t VulkanKvPhysicalBlock::allocation_bytes() const {
  if (fixed_registration)
    return 0;
  const auto key_bytes =
      checked::try_narrow<std::size_t>(keys.allocation_size());
  const auto value_bytes =
      checked::try_narrow<std::size_t>(values.allocation_size());
  if (!key_bytes || !value_bytes)
    throw std::overflow_error("Vulkan KV allocation charge overflows size_t");
  const auto total = checked::try_add(key_bytes.value(), value_bytes.value());
  if (!total)
    throw std::overflow_error("Vulkan KV allocation charge overflows");
  return total.value();
}

VulkanKvPageStorage::PreparedGrowth::PreparedGrowth(
    PreparedGrowth &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      base_page_count_(other.base_page_count_),
      target_page_count_(other.target_page_count_),
      transfer_generation_(other.transfer_generation_),
      added_allocation_bytes_(other.added_allocation_bytes_),
      selected_layer_(other.selected_layer_),
      replaces_dedicated_(other.replaces_dedicated_),
      fixed_publications_(std::move(other.fixed_publications_)),
      horizon_revisions_(std::move(other.horizon_revisions_)),
      dedicated_(std::move(other.dedicated_)),
      reserved_runs_(std::move(other.reserved_runs_)) {}

VulkanKvPageStorage::PreparedGrowth &
VulkanKvPageStorage::PreparedGrowth::operator=(
    PreparedGrowth &&other) noexcept {
  if (this == &other)
    return *this;
  owner_ = std::exchange(other.owner_, nullptr);
  base_page_count_ = other.base_page_count_;
  target_page_count_ = other.target_page_count_;
  transfer_generation_ = other.transfer_generation_;
  added_allocation_bytes_ = other.added_allocation_bytes_;
  selected_layer_ = other.selected_layer_;
  replaces_dedicated_ = other.replaces_dedicated_;
  fixed_publications_ = std::move(other.fixed_publications_);
  horizon_revisions_ = std::move(other.horizon_revisions_);
  dedicated_ = std::move(other.dedicated_);
  reserved_runs_ = std::move(other.reserved_runs_);
  return *this;
}

VulkanKvPageStorage::VulkanKvPageStorage(std::shared_ptr<VulkanRuntime> runtime,
                                         RequestPagedKvConfig config)
    : runtime_(std::move(runtime)), config_(std::move(config)) {
  if (!runtime_)
    throw std::invalid_argument("Vulkan KV storage requires a runtime");
  config_.resolve_layer_geometry();
  config_.validate();
  if (config_.residency != KvPageResidencyTier::Gpu ||
      config_.backing != KvPageBackingKind::GpuMemory)
    throw std::invalid_argument(
        "Vulkan KV storage requires GPU residency and GPU backing");
  strided_prefixes_.resize(static_cast<std::size_t>(config_.layer_count));
  address_revisions_.resize(static_cast<std::size_t>(config_.layer_count));
  horizon_revisions_.resize(static_cast<std::size_t>(config_.layer_count));
  transferred_layers_.resize(static_cast<std::size_t>(config_.layer_count),
                             false);
  for (int layer = 0; layer < config_.layer_count; ++layer)
    if (config_.storage_layer(layer) == layer &&
        config_.residency_for_layer(layer) == KvPageResidencyTier::Cpu)
      transferred_layers_[static_cast<std::size_t>(layer)] = true;
}

VulkanKvPageStorage::VulkanKvPageStorage(
    std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
    int retained_storage_layer,
    std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers,
    VulkanKvFixedBufferRegistry::AllocationAccountingHandle allocation_accounting)
    : VulkanKvPageStorage(std::move(runtime), std::move(config)) {
  if (retained_storage_layer < 0 ||
      retained_storage_layer >= config_.layer_count ||
      config_.storage_layer(retained_storage_layer) != retained_storage_layer)
    throw std::invalid_argument(
        "Vulkan KV retained layer is not a physical owner");
  if (fixed_buffers) {
    if (fixed_buffers->runtime_.get() != runtime_.get())
      throw std::invalid_argument("fixed Vulkan KV registry runtime mismatch");
    fixed_buffers_ = std::move(fixed_buffers);
    allocation_accounting_ = std::move(allocation_accounting);
    if (allocation_accounting_ && allocation_accounting_->registry != fixed_buffers_.get())
      throw std::invalid_argument("foreign KV storage accounting owner");
    fixed_published_ranges_.resize(static_cast<std::size_t>(config_.layer_count));
    fixed_horizons_.resize(static_cast<std::size_t>(config_.layer_count));
  }
  // A movement destination owns one indivisible physical unit. Marking every
  // peer owner transferred lets canonical growth preserve the original alias
  // map without allocating unrelated layers.
  for (int layer = 0; layer < config_.layer_count; ++layer)
    if (config_.storage_layer(layer) == layer &&
        layer != retained_storage_layer)
      transferred_layers_[static_cast<std::size_t>(layer)] = true;
}

VulkanKvPageStorage::VulkanKvPageStorage(
    std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
    std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers)
    : VulkanKvPageStorage(std::move(runtime), std::move(config)) {
  if (!fixed_buffers || fixed_buffers->runtime_.get() != runtime_.get())
    throw std::invalid_argument("fixed Vulkan KV registry runtime mismatch");
  fixed_buffers_ = std::move(fixed_buffers);
  ensure_allocation_accounting();
  fixed_published_ranges_.resize(static_cast<std::size_t>(config_.layer_count));
  fixed_horizons_.resize(static_cast<std::size_t>(config_.layer_count));
}

void VulkanKvPageStorage::ensure_allocation_accounting() {
  if (fixed_buffers_ && !allocation_accounting_)
    allocation_accounting_ =
        std::make_shared<VulkanKvFixedBufferRegistry::AllocationAccounting>(
            fixed_buffers_.get(), fixed_buffers_->buffers_.size());
}

std::size_t VulkanKvPageStorage::published_fixed_reference_count(int layer) const noexcept {
  const auto &ranges = fixed_published_ranges_[layer];
  return ranges.empty() ? 0 : ranges.back()->end();
}

const VulkanKvPageStorage::PublishedFixedRange &
VulkanKvPageStorage::published_fixed_range_at(int layer, std::size_t index) const {
  const auto &ranges = fixed_published_ranges_[layer];
  const auto after = std::upper_bound(ranges.begin(), ranges.end(), index,
      [](std::size_t position, const auto &range) { return position < range->begin(); });
  if (after == ranges.begin() || index >= (*std::prev(after))->end()) {
    const auto previous_end = after == ranges.begin()
                                  ? 0 : (*std::prev(after))->end();
    throw std::logic_error(
        "fixed KV range is missing: request=" +
        std::to_string(config_.request.value) +
        " runtime=" + std::to_string(runtime_->runtime_identity()) +
        " layer=" + std::to_string(layer) + " page=" + std::to_string(index) +
        " logical_pages=" + std::to_string(page_count_) +
        " published_ranges=" + std::to_string(ranges.size()) +
        " previous_end=" + std::to_string(previous_end) +
        " next_begin=" + (after == ranges.end()
                              ? "none" : std::to_string((*after)->begin())));
  }
  return **std::prev(after);
}

std::size_t VulkanKvPageStorage::published_fixed_run_end(int layer, std::size_t index) const {
  return published_fixed_range_at(layer, index).end();
}

VulkanKvPhysicalPage VulkanKvPageStorage::describe_published_fixed_reference(
    int layer, std::size_t index) const {
  const auto &range = published_fixed_range_at(layer, index);
  return range.describe(index - range.begin());
}

void VulkanKvPageStorage::reserve_pages(int required_page_count) {
  if (required_page_count <= page_count_) {
    if (required_page_count < 0)
      throw std::invalid_argument("Vulkan KV page count must be nonnegative");
    return;
  }
  commit_growth(prepare_growth(required_page_count));
}

std::uint64_t VulkanKvPageStorage::project_growth_allocation_bytes(
    int required_page_count) const {
  return project_growth_allocation_plan(required_page_count).total_bytes;
}

VulkanKvGrowthAllocationPlan
VulkanKvPageStorage::project_growth_allocation_plan(
    int required_page_count) const {
  return project_growth_allocation_plan_from(page_count_, required_page_count);
}

VulkanKvGrowthAllocationPlan
VulkanKvPageStorage::project_growth_allocation_plan_from(
    int base_page_count, int required_page_count) const {
  if (base_page_count < 0 || required_page_count < 0)
    throw std::invalid_argument("Vulkan KV page count must be nonnegative");
  if (required_page_count <= base_page_count)
    return {};
  // Fixed physical allocations were charged once at registry construction.
  // A read-only snapshot checks page capacity; preparation remains the atomic
  // acquisition point if another request changes the free inventory.
  if (fixed_buffers_) {
    std::vector<VulkanKvFixedBufferRegistry::GrowthInterval> intervals;
    append_fixed_growth_requirements(required_page_count, intervals);
    fixed_buffers_->ensure_growth_capacity(intervals);
    return {};
  }
  const auto additional = required_page_count - base_page_count;
  const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                     vk::BufferUsageFlagBits::eTransferSrc |
                     vk::BufferUsageFlagBits::eTransferDst;
  VulkanKvGrowthAllocationPlan plan;
  bool has_retained_physical_layer = false;
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    if (config_.storage_layer(layer) != layer ||
        transferred_layers_[static_cast<std::size_t>(layer)])
      continue;
    has_retained_physical_layer = true;
    const auto extent = growth_block_extent(runtime_->capability_snapshot(),
                                            config_, layer, additional);
    const auto keys =
        runtime_->buffer_allocation_requirement(extent.key_bytes, usage);
    const auto values =
        runtime_->buffer_allocation_requirement(extent.value_bytes, usage);
    const auto add = [&](const VulkanBufferAllocationRequirement &requirement) {
      const auto heap_next = checked::try_add(
          plan.bytes_by_heap[requirement.heap_index], requirement.bytes);
      const auto total_next =
          checked::try_add(plan.total_bytes, requirement.bytes);
      if (!heap_next || !total_next)
        throw std::overflow_error(
            "Vulkan KV growth allocation charge overflows");
      auto &capacity = plan.capacity_by_heap[requirement.heap_index];
      if (capacity && capacity != requirement.heap_capacity_bytes)
        throw std::logic_error("Vulkan KV projected heap capacity changed");
      capacity = requirement.heap_capacity_bytes;
      plan.bytes_by_heap[requirement.heap_index] = heap_next.value();
      plan.total_bytes = total_next.value();
    };
    add(keys);
    add(values);
  }
  if (!has_retained_physical_layer)
    throw std::logic_error("Vulkan KV storage has no retained physical layer");
  return plan;
}

VulkanKvGrowthAllocationPlan
VulkanKvPageStorage::project_horizon_growth_allocation_plan_from(
    int base_page_count, int required_page_count) const {
  auto bulk =
      project_growth_allocation_plan_from(base_page_count, required_page_count);
  const auto steps = required_page_count - base_page_count;
  if (fixed_buffers_ || steps <= 1)
    return bulk;
  // Each one-page growth has the same buffer geometry. Multiplication keeps
  // long-context planning constant-time while covering page-by-page decode.
  const auto one_page =
      project_growth_allocation_plan_from(base_page_count, base_page_count + 1);
  VulkanKvGrowthAllocationPlan result;
  for (std::size_t heap = 0; heap < result.bytes_by_heap.size(); ++heap) {
    const auto incremental = checked::try_multiply(
        one_page.bytes_by_heap[heap], static_cast<std::uint64_t>(steps));
    if (!incremental)
      throw std::overflow_error("KV incremental horizon charge overflows");
    result.bytes_by_heap[heap] =
        std::max(bulk.bytes_by_heap[heap], incremental.value());
    const auto bulk_capacity = bulk.capacity_by_heap[heap];
    const auto incremental_capacity = one_page.capacity_by_heap[heap];
    result.capacity_by_heap[heap] =
        bulk_capacity && incremental_capacity
            ? std::min(bulk_capacity, incremental_capacity)
            : std::max(bulk_capacity, incremental_capacity);
    const auto total =
        checked::try_add(result.total_bytes, result.bytes_by_heap[heap]);
    if (!total)
      throw std::overflow_error("KV horizon growth charge overflows");
    result.total_bytes = total.value();
  }
  return result;
}

int VulkanKvPageStorage::token_horizon_page_count(int committed_tokens,
                                                  int horizon_tokens) const {
  if (committed_tokens < 0 || horizon_tokens < 0)
    throw std::invalid_argument("Vulkan KV token horizon must be nonnegative");
  const auto projected_tokens =
      checked::try_add(static_cast<std::size_t>(committed_tokens),
                       static_cast<std::size_t>(horizon_tokens));
  if (!projected_tokens)
    throw std::overflow_error("Vulkan KV token horizon overflows");
  const auto rounded =
      checked::try_add(projected_tokens.value(),
                       static_cast<std::size_t>(config_.tokens_per_page - 1));
  if (!rounded)
    throw std::overflow_error("Vulkan KV token page rounding overflows");
  const auto pages = checked::try_narrow<int>(
      rounded.value() / static_cast<std::size_t>(config_.tokens_per_page));
  if (!pages)
    throw std::overflow_error("Vulkan KV token horizon exceeds page count");
  return std::max(page_count_, pages.value());
}

VulkanKvTokenHorizonProjection
VulkanKvPageStorage::project_token_horizon(int committed_tokens,
                                           int horizon_tokens) const {
  const auto required =
      token_horizon_page_count(committed_tokens, horizon_tokens);
  return {required, project_growth_allocation_plan(required)};
}

// Declare missing pairs and physical-layer intervals once for projection and
// allocation. Aliases/transferred owners add no stream; retained future pages
// extend the owned tail even before they are published.
void VulkanKvPageStorage::append_fixed_growth_requirements(
    int required_pages,
    std::vector<VulkanKvFixedBufferRegistry::GrowthInterval> &intervals, int selected_layer) const {
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    if ((selected_layer >= 0 && layer != selected_layer) ||
        config_.storage_layer(layer) != layer || transferred_layers_[layer])
      continue;
    const auto &reserved = fixed_horizons_[layer];
    const auto owned = page_count_ + static_cast<int>(reserved.size());
    if (required_pages <= owned)
      continue;
    VulkanKvFixedBufferRegistry::GrowthInterval interval{
        fixed_page_geometry(layer), static_cast<std::size_t>(required_pages - owned), {}};
    if (!reserved.empty()) {
      const auto last = reserved.describe(reserved.size() - 1);
      interval.adjacent_origin = interval.at({*last.key_location, *last.value_location}, 1);
    } else if (const auto published = published_fixed_reference_count(layer)) {
      const auto last = describe_published_fixed_reference(layer, published - 1);
      if (last.key_location && last.value_location)
        interval.adjacent_origin = interval.at({*last.key_location, *last.value_location}, 1);
    }
    intervals.push_back(std::move(interval));
  }
}

VulkanKvPageStorage::PreparedGrowth VulkanKvPageStorage::prepare_growth(
    int required_page_count,
    std::span<VulkanFutureDeviceAllocationReservation> futures,
    std::optional<int> settled_prefix) {
  if (required_page_count <= page_count_)
    throw std::invalid_argument("Vulkan KV growth must add pages");
  if (fixed_buffers_) {
    if (!futures.empty())
      throw std::invalid_argument("fixed Vulkan KV growth needs no future allocation");
    return prepare_fixed_publication(required_page_count);
  }

  const auto previous_capacity = static_cast<std::int64_t>(page_count_) * config_.tokens_per_page;
  if (settled_prefix && (*settled_prefix < 0 || *settled_prefix > previous_capacity))
    throw std::invalid_argument("dedicated KV growth prefix exceeds its old backing");
  const int first_unit = settled_prefix ? 0 : page_count_;
  const int additional = required_page_count - first_unit;
  PreparedGrowth prepared;
  prepared.replaces_dedicated_ = settled_prefix.has_value();
  prepared.dedicated_.resize(config_.layer_count);
  dedicated_grants_.resize(config_.layer_count);
  std::vector<SingleGpuFloat32DeviceCopy> copies;
  bool has_retained_owner = false;
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    if (config_.storage_layer(layer) != layer || transferred_layers_[layer])
      continue;
    has_retained_owner = true;
    const auto extent = growth_block_extent(runtime_->capability_snapshot(), config_, layer, 1);
    auto block = make_block(runtime_, config_, layer, first_unit, additional, futures);
    const auto charge = checked::try_add(prepared.added_allocation_bytes_, block->allocation_bytes());
    if (!charge)
      throw std::overflow_error("Vulkan KV storage charge overflows");
    prepared.added_allocation_bytes_ = charge.value();
    auto &grants = dedicated_grants_[layer];
    if (settled_prefix && *settled_prefix) {
      if (grants.size() != 1 || grants.front()->block().first_page != 0)
        throw std::logic_error("dedicated KV replacement has no complete source extent");
      const auto &source = grants.front()->block();
      const auto layout = config_.token_layout(layer).prefix(*settled_prefix);
      const auto unit = config_.token_layout(layer).prefix(config_.tokens_per_page);
      if (source.key_page_stride_bytes != unit.keys || source.value_page_stride_bytes != unit.values ||
          block->key_page_stride_bytes != unit.keys || block->value_page_stride_bytes != unit.values)
        throw std::logic_error("dedicated KV replacement requires dense planes");
      const auto append = [&](const VulkanDeviceBuffer &old_plane,
                              const VulkanDeviceBuffer &new_plane, std::size_t bytes) {
        copies.push_back({{runtime_->place(), old_plane, 0, bytes},
                          {runtime_->place(), new_plane, 0, bytes}});
      };
      append(source.keys, block->keys, layout.keys);
      append(source.values, block->values, layout.values);
    }
    prepared.dedicated_[layer] = std::make_shared<DedicatedRange>(
        std::move(block), claim_page_generations(additional),
        extent.key_page_bytes, extent.value_page_bytes);
    reserve_growth_metadata(grants, prepared.replaces_dedicated_ ? 1 : grants.size() + 1);
  }
  if (!has_retained_owner)
    throw std::logic_error("Vulkan KV storage has no retained physical layer");
  if (!checked::try_add(retained_allocation_bytes_, prepared.added_allocation_bytes_))
    throw std::overflow_error("Vulkan KV storage charge overflows");
  // All destination allocations exist before the copy. The request owner
  // has settled the producer. A copy failure leaves every old plane current.
  if (!copies.empty())
    prepare_single_gpu_float32_copy_batch(copies).execute();
  prepared.owner_ = this;
  prepared.base_page_count_ = page_count_;
  prepared.target_page_count_ = required_page_count;
  prepared.transfer_generation_ = transfer_generation_;
  return prepared;
}

// Build all destinations before the logical reservation commits. Existing
// runway remains reserved if preparation is discarded. New reservations
// acquired for this transaction return both planes when it is discarded.
VulkanKvPageStorage::PreparedGrowth
VulkanKvPageStorage::prepare_fixed_publication(int required_pages) {
  PreparedGrowth prepared;
  prepared.fixed_publications_.resize(static_cast<std::size_t>(config_.layer_count));
  prepared.horizon_revisions_ = horizon_revisions_;
  std::vector<VulkanKvFixedBufferRegistry::GrowthInterval> intervals;
  append_fixed_growth_requirements(required_pages, intervals);
  ensure_allocation_accounting();
  auto additions = fixed_buffers_->acquire_runs(allocation_accounting_, intervals, true, true);
  std::size_t next = 0;
  bool has_retained_owner = false;
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    if (config_.storage_layer(layer) != layer || transferred_layers_[layer])
      continue;
    has_retained_owner = true;
    std::size_t pending = required_pages - page_count_;
    auto &grants = prepared.fixed_publications_[layer];
    auto &ranges = fixed_published_ranges_[layer];
    const auto stage = [&](const auto &run, std::size_t count) {
      const auto start = run->remaining_begin();
      const bool extends = grants.empty() && !ranges.empty() &&
                           ranges.back()->end() == start &&
                           ranges.back()->first_.block == run->block_;
      auto destination = extends ? ranges.back() : std::make_shared<PublishedFixedRange>(
          fixed_buffers_, allocation_accounting_,
          VulkanKvFixedBufferRegistry::GrowthInterval{run->geometry(), count, {}},
          run->interval_.at(run->origin(), run->consumed_), run->describe(0));
      grants.push_back({run, std::move(destination), start, count, extends});
      pending -= count;
    };
    const auto &horizon = fixed_horizons_[layer];
    for (const auto &run : horizon.runs) {
      if (!pending)
        break;
      stage(run, std::min(pending, run->remaining()));
    }
    if (pending) {
      auto &addition = additions.at(next++);
      addition->attach(config_.request, layer, page_count_ + static_cast<int>(horizon.size()));
      stage(addition, pending);
    }
    reserve_growth_metadata(ranges, ranges.size() + grants.size() -
                                        (!grants.empty() && grants.front().extends_destination));
  }
  if (!has_retained_owner)
    throw std::logic_error("Vulkan KV storage has no retained physical layer");
  prepared.owner_ = this;
  prepared.base_page_count_ = page_count_;
  prepared.target_page_count_ = required_pages;
  prepared.transfer_generation_ = transfer_generation_;
  return prepared;
}

void VulkanKvPageStorage::publish_fixed_growth(PreparedGrowth &prepared) noexcept {
  if (prepared.horizon_revisions_ != horizon_revisions_)
    process_fatal_invariant("fixed KV horizon changed during physical growth");
  {
    // Commit each pair of planes under the same registry monitor. Work is
    // proportional to the number of prepared ranges and state runs. No
    // compatibility view, device operation or wait enters this lock.
    std::lock_guard lock(fixed_buffers_->mutex_);
    for (std::size_t layer = 0; layer < prepared.fixed_publications_.size(); ++layer) {
      auto &ranges = fixed_published_ranges_[layer];
      for (const auto &grant : prepared.fixed_publications_[layer]) {
        auto &run = *grant.reservation;
        auto &range = *grant.destination;
        if (run.remaining_begin() != grant.start)
          process_fatal_invariant("fixed KV publication changed its offset");
        run.publish_prefix(grant.count);
        if (grant.extends_destination) {
          range.interval_.count += grant.count;
        } else {
          range.active_ = true;
          ranges.push_back(grant.destination);
        }
      }
    }
  }
  for (std::size_t layer = 0; layer < prepared.fixed_publications_.size(); ++layer) {
    const auto &grants = prepared.fixed_publications_[layer];
    if (grants.empty())
      continue;
    auto &horizon = fixed_horizons_[layer];
    const auto additional = static_cast<std::size_t>(prepared.target_page_count_ - page_count_);
    horizon.references -= std::min(additional, horizon.references);
    const auto live = std::find_if(horizon.runs.begin(), horizon.runs.end(),
        [](const auto &run) { return run->remaining() != 0; });
    horizon.runs.erase(horizon.runs.begin(), live);
    auto &prefix = strided_prefixes_[layer];
    const auto origin = describe_published_fixed_reference(static_cast<int>(layer), 0);
    for (const auto &grant : grants) {
      if (prefix.references != grant.start)
        continue;
      const auto &range = *grant.destination;
      const auto start = grant.start - range.begin();
      prefix.include(origin, range.describe(start));
      if (grant.count > 1) {
        prefix.include(origin, range.describe(start + 1));
        if (prefix.references == grant.start + 2 &&
            prefix.key_stride == range.interval_.geometry.key_stride &&
            prefix.value_stride == range.interval_.geometry.value_stride)
          prefix.references += grant.count - 2;
      }
    }
  }
}

// The reserved horizon and logical append share the same range selector.
// Reserving in advance keeps only the new byte ranges and their geometry.
VulkanKvPageStorage::PreparedGrowth VulkanKvPageStorage::prepare_fixed_run_horizon(
    int required_pages, int selected_layer, bool preserve_predecessor_growth, bool contiguous) {
  if (required_pages <= page_count_)
    throw std::invalid_argument("fixed KV horizon must extend published storage");
  PreparedGrowth prepared;
  prepared.reserved_runs_.resize(static_cast<std::size_t>(config_.layer_count));
  prepared.horizon_revisions_ = horizon_revisions_;
  std::vector<VulkanKvFixedBufferRegistry::GrowthInterval> intervals;
  append_fixed_growth_requirements(required_pages, intervals, selected_layer);
  auto additions = fixed_buffers_->acquire_runs(allocation_accounting_, intervals, contiguous,
                                                preserve_predecessor_growth);
  std::size_t next = 0;
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    if ((selected_layer >= 0 && layer != selected_layer) ||
        config_.storage_layer(layer) != layer || transferred_layers_[layer])
      continue;
    auto &horizon = fixed_horizons_[layer];
    auto &pending = prepared.reserved_runs_[layer];
    auto begin = page_count_ + static_cast<int>(horizon.size());
    while (begin < required_pages) {
      auto run = std::move(additions.at(next++));
      run->attach(config_.request, layer, begin);
      begin += static_cast<int>(run->size());
      pending.push_back(std::move(run));
    }
    reserve_growth_metadata(horizon.runs, horizon.runs.size() + pending.size());
  }
  prepared.owner_ = this;
  prepared.base_page_count_ = page_count_;
  prepared.target_page_count_ = required_pages;
  prepared.transfer_generation_ = transfer_generation_;
  prepared.selected_layer_ = selected_layer;
  return prepared;
}

VulkanKvPageStorage::PreparedGrowth VulkanKvPageStorage::prepare_fixed_horizon(
    int storage_layer, int required_pages, bool preserve_predecessor_growth) {
  if (!fixed_buffers_ || storage_layer < 0 ||
      storage_layer >= config_.layer_count ||
      config_.storage_layer(storage_layer) != storage_layer ||
      transferred_layers_[storage_layer])
    throw std::invalid_argument("invalid fixed KV horizon owner");
  return prepare_fixed_run_horizon(required_pages, storage_layer, preserve_predecessor_growth);
}

VulkanKvPageStorage::PreparedRelocation::PreparedRelocation() = default;
VulkanKvPageStorage::PreparedRelocation::~PreparedRelocation() = default;
std::size_t
VulkanKvPageStorage::PreparedRelocation::copy_bytes() const noexcept {
  return copies_ ? copies_->copy_bytes() : 0;
}
VulkanKvPageStorage::PreparedRelocation::PreparedRelocation(
    PreparedRelocation &&other) noexcept {
  *this = std::move(other);
}
VulkanKvPageStorage::PreparedRelocation &
VulkanKvPageStorage::PreparedRelocation::operator=(
    PreparedRelocation &&other) noexcept {
  if (this != &other) {
    copies_ = std::move(other.copies_);
    replacements_ = std::move(other.replacements_);
    owner_ = std::exchange(other.owner_, nullptr);
    source_buffer_ = other.source_buffer_;
    role_generation_ = other.role_generation_;
    generation_ = other.generation_;
  }
  return *this;
}

bool VulkanKvPageStorage::layer_uses_buffer(int layer,
                                            std::uint32_t buffer) const {
  if (!fixed_buffers_ || layer < 0 || layer >= config_.layer_count ||
      config_.storage_layer(layer) != layer || transferred_layers_[layer])
    return false;
  return std::ranges::any_of(fixed_published_ranges_[layer],
             [buffer](const auto &range) { return range->uses_buffer(buffer); }) ||
         fixed_horizons_[layer].uses_buffer(buffer);
}

VulkanKvPageStorage::PreparedRelocation VulkanKvPageStorage::prepare_relocation(
    std::uint32_t draining_buffer, std::optional<int> committed_tokens) {
  if (!fixed_buffers_)
    throw std::invalid_argument("KV relocation requires fixed buffers");
  const auto source_role = fixed_buffers_->snapshot(draining_buffer);
  if (source_role.role != VulkanKvRegisteredBufferRole::Kv ||
      !source_role.draining)
    throw std::invalid_argument("KV relocation source is not draining");
  if (transfer_generation_ == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("KV relocation generation overflows");
  if (committed_tokens &&
      (*committed_tokens < 0 ||
       static_cast<std::uint64_t>(*committed_tokens) >
           static_cast<std::uint64_t>(page_count_) * config_.tokens_per_page))
    throw std::invalid_argument("KV evacuation extent exceeds published storage");

  PreparedRelocation prepared;
  prepared.source_buffer_ = draining_buffer;
  prepared.role_generation_ = source_role.role_generation;
  prepared.generation_ = transfer_generation_;
  std::vector<VulkanKvFixedBufferRegistry::GrowthInterval> intervals;
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    // A physical owner moves with its remaining reserved runway. The
    // coordinator holds that request's placement boundary throughout.
    if (!layer_uses_buffer(layer, draining_buffer))
      continue;
    const auto published = published_fixed_reference_count(layer);
    const auto reserved = fixed_horizons_[layer].size();
    prepared.replacements_.push_back(
        {layer, published, reserved, horizon_revisions_[layer], {}, {}});
    intervals.push_back({fixed_page_geometry(layer), published + reserved, {}});
  }

  auto destinations = fixed_buffers_->acquire_runs(allocation_accounting_, intervals, true, false);
  std::vector<VulkanKvRangeRelocation> moves;
  for (std::size_t index = 0; index < destinations.size(); ++index) {
    auto &replacement = prepared.replacements_[index];
    auto &run = destinations[index];
    const auto layer = replacement.layer;
    run->attach(config_.request, layer, 0);
    const auto &geometry = run->geometry();
    if (replacement.published) {
      replacement.destination.push_back(std::make_shared<PublishedFixedRange>(
          fixed_buffers_, allocation_accounting_,
          VulkanKvFixedBufferRegistry::GrowthInterval{geometry, replacement.published, {}},
          run->origin(), run->describe(0)));
    }
    // The one reserved run owns the complete destination before copy. Once
    // published it retains only the unused part, if any.
    replacement.runway.push_back(run);

    for (const bool value : {false, true}) {
      const auto payload = value ? geometry.value_payload : geometry.key_payload;
      const auto stride = value ? geometry.value_stride : geometry.key_stride;
      auto remaining = replacement.published * payload;
      if (committed_tokens) {
        const auto extent = config_.token_layout(layer).prefix(*committed_tokens);
        remaining = value ? extent.values : extent.keys;
      }
      for (std::size_t begin = 0; begin < replacement.published && remaining;) {
        const auto source = describe_published_fixed_reference(layer, begin);
        const auto count = stride == payload ? published_fixed_run_end(layer, begin) - begin : 1;
        const auto bytes = std::min(remaining, count * payload);
        const auto &destination = run->interval_.at(run->origin(), begin);
        append_vulkan_kv_range(moves,
            {value ? *source.value_location : *source.key_location,
             value ? destination.value : destination.key, bytes});
        begin += count;
        remaining -= bytes;
      }
      if (remaining)
        throw std::logic_error("KV evacuation source lost committed bytes");
    }
  }
  const auto slice = [&](VulkanKvPageLocation location, std::size_t bytes) {
    return VulkanBufferSlice{runtime_->place(), fixed_buffers_->buffer(location.buffer_id),
                             fixed_buffers_->offset_bytes(location), bytes};
  };
  std::vector<SingleGpuFloat32DeviceCopy> copies;
  copies.reserve(moves.size());
  for (const auto &move : moves)
    copies.push_back({slice(move.source, move.bytes), slice(move.destination, move.bytes)});
  if (!copies.empty())
    prepared.copies_ = std::make_unique<PreparedSingleGpuFloat32CopyBatch>(
        prepare_single_gpu_float32_copy_batch(copies));
  prepared.owner_ = this;
  return prepared;
}

bool VulkanKvPageStorage::PreparedRelocation::execute_and_publish(
    const std::function<bool()> &cancelled) {
  if (!owner_ || owner_->transfer_generation_ != generation_)
    throw std::logic_error("KV relocation lost its storage epoch");
  if (cancelled && cancelled())
    return false;
  ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::KvEvacuation);
  if (copies_) {
    // Completing the canonical batch consumes its metadata. Retain the size
    // before execution, then account for real writes even if publication
    // cancels.
    const auto bytes = copies_->copy_bytes();
    copies_->execute();
    owner_->runtime_->instrumentation().kv_evacuation_bytes.fetch_add(
        bytes, std::memory_order_relaxed);
  }
  if (cancelled && cancelled())
    return false;
  const auto role = owner_->fixed_buffers_->snapshot(source_buffer_);
  if (!role.draining || role.role != VulkanKvRegisteredBufferRole::Kv ||
      role.role_generation != role_generation_ ||
      owner_->transfer_generation_ != generation_)
    throw std::logic_error("KV relocation source changed before publication");
  for (const auto &replacement : replacements_) {
    const auto layer = replacement.layer;
    if (owner_->published_fixed_reference_count(layer) != replacement.published ||
        owner_->fixed_horizons_[layer].size() != replacement.reserved ||
        owner_->horizon_revisions_[layer] != replacement.horizon_revision)
      throw std::logic_error("KV relocation extent changed before publication");
  }
  {
    // O(R) owner publications, each applying one exact paired range
    // transition. Keep old allocations alive until after the monitor is
    // released. All copies and role checks already completed.
    std::lock_guard lock(owner_->fixed_buffers_->mutex_);
    for (auto &replacement : replacements_) {
      const auto layer = replacement.layer;
      auto &run = *replacement.runway.front();
      run.publish_prefix(replacement.published);
      if (!replacement.destination.empty())
        replacement.destination.front()->active_ = true;
      replacement.destination.swap(owner_->fixed_published_ranges_[layer]);
      owner_->strided_prefixes_[layer] = {
          run.size(), run.geometry().key_stride, run.geometry().value_stride};
      if (replacement.published)
        owner_->address_revisions_[layer] = generation_ + 1;
      auto &revision = owner_->horizon_revisions_[layer];
      if (revision == std::numeric_limits<std::uint64_t>::max())
        process_fatal_invariant("fixed KV horizon revision overflow");
      ++revision;
    }
  }
  for (auto &replacement : replacements_) {
    auto &horizon = owner_->fixed_horizons_[replacement.layer];
    horizon.clear();
    if (replacement.reserved) {
      horizon.runs.swap(replacement.runway);
      horizon.references = replacement.reserved;
    }
    for (const auto &range : replacement.destination)
      range->mark_retiring();
  }
  if (!replacements_.empty())
    ++owner_->transfer_generation_;
  // Only actual outstanding readers retain any of the old bytes.
  replacements_.clear();
  owner_ = nullptr;
  return true;
}

// Both publication forms consume an exact preparation of this storage epoch.
void VulkanKvPageStorage::validate_growth(
    const PreparedGrowth &prepared) const noexcept {
  const auto layers = !prepared.reserved_runs_.empty() ? prepared.reserved_runs_.size()
      : !prepared.fixed_publications_.empty() ? prepared.fixed_publications_.size()
      : prepared.dedicated_.size();
  if (prepared.owner_ != this || prepared.base_page_count_ != page_count_ ||
      prepared.target_page_count_ <= page_count_ ||
      prepared.transfer_generation_ != transfer_generation_ ||
      layers != static_cast<std::size_t>(config_.layer_count))
    process_fatal_invariant("Vulkan KV growth publication identity");
}

// Retain a future physical owner's slots without exposing a logical page or
// writing bytes. Replacement releases only superseded unpublished leases.
void VulkanKvPageStorage::retain_fixed_horizon(
    PreparedGrowth prepared) noexcept {
  validate_growth(prepared);
  if (!fixed_buffers_ || prepared.reserved_runs_.empty())
    process_fatal_invariant("fixed Vulkan KV horizon publication");
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    if ((prepared.selected_layer_ >= 0 && prepared.selected_layer_ != layer) ||
        config_.storage_layer(layer) != layer || transferred_layers_[layer])
      continue;
    if (prepared.horizon_revisions_[layer] != horizon_revisions_[layer])
      process_fatal_invariant("fixed KV horizon changed during preparation");
    trim_reserved_horizon(layer, prepared.target_page_count_ - page_count_);
    for (auto &run : prepared.reserved_runs_[layer])
      append_reserved_run(layer, std::move(run));
  }
}

void VulkanKvPageStorage::trim_reserved_horizon(int layer, std::size_t keep) noexcept {
  auto &horizon = fixed_horizons_[layer];
  if (keep >= horizon.size())
    return;
  const auto end = static_cast<std::size_t>(page_count_) + keep;
  auto &runs = horizon.runs;
  const auto first_removed = std::lower_bound(runs.begin(), runs.end(), end,
      [](const auto &run, std::size_t position) { return run->remaining_begin() < position; });
  if (first_removed != runs.begin()) {
    auto &last = **std::prev(first_removed);
    last.trim(end - last.remaining_begin());
  }
  runs.erase(first_removed, runs.end());
  horizon.references = keep;
  auto &prefix = strided_prefixes_[layer];
  if (prefix.references > end)
    prefix.references = end;
  auto &revision = horizon_revisions_[layer];
  if (revision == std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("fixed KV horizon revision overflow");
  ++revision;
}

void VulkanKvPageStorage::append_reserved_run(
    int layer, std::shared_ptr<VulkanKvFixedBufferRegistry::FixedRun> run) noexcept {
  auto &horizon = fixed_horizons_[layer];
  const auto begin = static_cast<std::size_t>(page_count_) + horizon.size();
  if (static_cast<std::size_t>(run->logical_begin()) != begin ||
      horizon.runs.size() == horizon.runs.capacity())
    process_fatal_invariant("fixed KV range no longer appends to prepared horizon");
  auto &prefix = strided_prefixes_[layer];
  if (prefix.references == begin) {
    const auto first = run->describe(0);
    std::optional<VulkanKvPhysicalPage> existing_origin;
    if (published_fixed_reference_count(layer))
      existing_origin.emplace(describe_published_fixed_reference(layer, 0));
    else if (!horizon.empty())
      existing_origin.emplace(horizon.describe(0));
    const auto &origin = existing_origin ? *existing_origin : first;
    prefix.include(origin, first);
    if (run->size() > 1) {
      // The second slice establishes the stride if the first slice started
      // a new proof. The remainder shares this run's fixed plane strides.
      prefix.include(origin, run->describe(1));
      if (prefix.references == begin + 2 &&
          prefix.key_stride == run->geometry().key_stride &&
          prefix.value_stride == run->geometry().value_stride)
        prefix.references += run->size() - 2;
    }
  }
  horizon.references += run->size();
  horizon.runs.push_back(std::move(run));
  if (horizon_revisions_[layer] == std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("fixed KV horizon revision overflow");
  ++horizon_revisions_[layer];
}

void VulkanKvPageStorage::clear_fixed_horizon(int storage_layer) {
  if (!fixed_buffers_ || config_.storage_layer(storage_layer) != storage_layer)
    throw std::invalid_argument("invalid fixed KV horizon release");
  trim_reserved_horizon(storage_layer, 0);
}

int VulkanKvPageStorage::fixed_horizon_pages(int storage_layer) const {
  if (!fixed_buffers_ || config_.storage_layer(storage_layer) != storage_layer)
    throw std::invalid_argument("invalid fixed KV horizon query");
  return page_count_ +
         static_cast<int>(fixed_horizons_.at(storage_layer).size());
}

std::uint64_t
VulkanKvPageStorage::fixed_horizon_revision(int storage_layer) const {
  return horizon_revisions_.at(storage_layer);
}

bool VulkanKvPageStorage::fixed_horizon_is_dense(int storage_layer) const {
  const auto total = fixed_horizon_pages(storage_layer);
  if (total < 2)
    return true;
  const auto &prefix = strided_prefixes_[storage_layer];
  const auto geometry = fixed_page_geometry(storage_layer);
  return prefix.references == static_cast<std::size_t>(total) &&
         prefix.key_stride == geometry.key_stride &&
         prefix.value_stride == geometry.value_stride;
}

VulkanKvPhysicalPage VulkanKvPageStorage::ReservedHorizon::describe(std::size_t index) const {
  if (index >= size())
    throw std::out_of_range("fixed KV horizon position");
  const auto absolute = runs.front()->remaining_begin() + index;
  const auto after = std::upper_bound(runs.begin(), runs.end(), absolute,
      [](std::size_t position, const auto &run) { return position < run->remaining_begin(); });
  const auto &run = **std::prev(after);
  return run.describe(absolute - run.remaining_begin());
}

bool VulkanKvPageStorage::ReservedHorizon::uses_buffer(std::uint32_t buffer) const noexcept {
  return std::ranges::any_of(runs, [buffer](const auto &run) {
    return run->origin().key.buffer_id == buffer || run->origin().value.buffer_id == buffer;
  });
}

void VulkanKvPageStorage::commit_growth(PreparedGrowth prepared) noexcept {
  validate_growth(prepared);
  if (prepared.selected_layer_ >= 0 || !prepared.reserved_runs_.empty())
    process_fatal_invariant("partial fixed KV horizon used as logical growth");
  if (!prepared.fixed_publications_.empty()) {
    publish_fixed_growth(prepared);
    page_count_ = prepared.target_page_count_;
    return;
  }
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    auto &grant = prepared.dedicated_[layer];
    if (!grant)
      continue;
    auto &grants = dedicated_grants_[layer];
    if (prepared.replaces_dedicated_ && !grants.empty()) {
      grants.clear();
      auto &generation = address_revisions_[layer];
      if (generation == std::numeric_limits<std::uint64_t>::max())
        process_fatal_invariant("dedicated KV address generation overflows");
      ++generation;
    }
    if (grants.empty()) {
      const auto &block = grant->block();
      strided_prefixes_[layer] = {static_cast<std::size_t>(block.page_count),
                                   block.key_page_stride_bytes, block.value_page_stride_bytes};
    }
    grants.push_back(std::move(grant));
  }
  if (prepared.replaces_dedicated_)
    retained_allocation_bytes_ = prepared.added_allocation_bytes_;
  else
    retained_allocation_bytes_ += prepared.added_allocation_bytes_;
  page_count_ = prepared.target_page_count_;
}

std::shared_ptr<const VulkanKvPhysicalPage>
VulkanKvPageStorage::page(int semantic_layer, int page_index) const {
  if (semantic_layer < 0 || semantic_layer >= config_.layer_count ||
      page_index < 0 || page_index >= page_count_)
    throw std::out_of_range("Vulkan KV page index is out of range");
  const auto owner = config_.storage_layer(semantic_layer);
  if (transferred_layers_[static_cast<std::size_t>(owner)])
    throw std::runtime_error("Vulkan KV physical layer was transferred");
  if (!fixed_buffers_) {
    const auto &grants = dedicated_grants_.at(owner);
    const auto after = std::upper_bound(grants.begin(), grants.end(), page_index,
        [](int index, const DedicatedGrant &grant) { return index < grant->block().first_page; });
    if (after == grants.begin())
      throw std::logic_error("dedicated GPU KV interval is missing");
    return (*std::prev(after))->pin(page_index);
  }
  const auto index = static_cast<std::size_t>(page_index);
  const auto &range = published_fixed_range_at(owner, index);
  return range.pin(index - range.begin());
}

// Placement consumes capacity-domain projections from this canonical owner.
// Fixed pages use slot constraints; growth blocks retain their physical heaps.
std::vector<KvPlacementResourceCharge>
VulkanKvPageStorage::layer_placement_charges(int storage_layer) const {
  if (config_.storage_layer(storage_layer) != storage_layer)
    throw std::invalid_argument(
        "KV placement charge requires a physical owner");
  if (fixed_buffers_)
    return fixed_buffers_->owner_range_charges(
        fixed_page_geometry(storage_layer), published_fixed_reference_count(storage_layer), 0);
  const auto heaps = layer_allocation_bytes_by_heap(storage_layer);
  std::vector<KvPlacementResourceCharge> result;
  for (std::uint32_t heap = 0; heap < heaps.size(); ++heap)
    if (heaps[heap])
      result.push_back({{runtime_->runtime_identity(),
                         runtime_->physical_device_identity(), heap},
                        heaps[heap],
                        0});
  return result;
}

std::vector<KvPlacementResourceCharge>
VulkanKvPageStorage::placement_growth_charges(int storage_layer, int base_pages,
                                              int required_pages) const {
  if (base_pages < 0 || required_pages < 0)
    throw std::invalid_argument("negative KV placement extent");
  const auto additional = std::max(0, required_pages - base_pages);
  if (!additional)
    return {};
  if (fixed_buffers_)
    return fixed_growth_charges(storage_layer, additional);
  VulkanKvPageStorage projection(runtime_, config_, storage_layer);
  const auto plan = projection.project_horizon_growth_allocation_plan_from(
      base_pages, required_pages);
  std::vector<KvPlacementResourceCharge> result;
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap)
    if (plan.bytes_by_heap[heap])
      result.push_back({{runtime_->runtime_identity(),
                         runtime_->physical_device_identity(), heap},
                        0,
                        plan.bytes_by_heap[heap]});
  return result;
}

// Resolve both desired horizons through the same geometry/heap owner used by
// actual growth. Source retention and temporary occupancy are not target price.
VulkanKvFixedPagePairRequirement
VulkanKvPageStorage::fixed_page_geometry(int storage_layer) const {
  if (storage_layer < 0 || storage_layer >= config_.layer_count ||
      config_.storage_layer(storage_layer) != storage_layer)
    throw std::invalid_argument("KV destination geometry needs a physical layer");
  const auto extent = growth_block_extent(runtime_->capability_snapshot(),
                                          config_, storage_layer, 1);
  return {extent.key_page_bytes, extent.key_stride,
          extent.value_page_bytes, extent.value_stride};
}

KvPlacementDestinationDemand VulkanKvPageStorage::placement_destination_demand(
    int storage_layer, std::int64_t required_token_end,
    std::int64_t preferred_token_end, int maximum_pages) const {
  if (required_token_end < 0 || preferred_token_end < required_token_end ||
      maximum_pages <= 0 || storage_layer < 0 ||
      storage_layer >= config_.layer_count ||
      config_.storage_layer(storage_layer) != storage_layer)
    throw std::invalid_argument("invalid KV destination horizon");
  const auto token_limit = std::min<std::int64_t>(
      std::int64_t(maximum_pages) * config_.tokens_per_page,
      std::numeric_limits<int>::max());
  const auto resolve = [&](std::int64_t end) {
    const auto tokens = static_cast<int>(std::min(end, token_limit));
    const auto pages = ceil_div_tokens_to_pages(tokens, config_.tokens_per_page);
    return KvPlacementHorizonDemand{
        tokens, pages, placement_growth_charges(storage_layer, 0, pages)};
  };
  return {resolve(required_token_end), resolve(preferred_token_end)};
}

std::vector<KvPlacementResourceCharge>
VulkanKvPageStorage::retained_placement_charges(
    int storage_layer, const PreparedGrowth *horizon) const {
  if (horizon) {
    validate_growth(*horizon);
    if (horizon->selected_layer_ != storage_layer)
      throw std::invalid_argument("foreign fixed horizon projection");
  }
  if (!fixed_buffers_)
    return layer_placement_charges(storage_layer);
  const auto runway = horizon ? static_cast<std::size_t>(horizon->target_page_count_ - page_count_)
                               : fixed_horizons_[storage_layer].size();
  return fixed_buffers_->owner_range_charges(
      fixed_page_geometry(storage_layer), published_fixed_reference_count(storage_layer), runway);
}

std::vector<KvPlacementResourceCharge>
VulkanKvPageStorage::fixed_growth_charges(int storage_layer,
                                          int additional_pages) const {
  if (!fixed_buffers_ || config_.storage_layer(storage_layer) != storage_layer)
    throw std::invalid_argument(
        "fixed KV projection requires a physical owner");
  return fixed_buffers_->growth_charges(fixed_page_geometry(storage_layer), additional_pages);
}

VulkanKvPageStorage::PublishedRun
VulkanKvPageStorage::published_run(int semantic_layer, int first_reference) const {
  auto first = page(semantic_layer, first_reference);
  const auto &block = *first->block;
  const int within = first_reference - block.first_page;
  if (within < 0 || within >= block.page_count)
    throw std::logic_error("KV reference is outside its physical block");
  int count = std::min(page_count_ - first_reference, block.page_count - within);
  if (fixed_buffers_) {
    const int layer = config_.storage_layer(semantic_layer);
    const auto index = static_cast<std::size_t>(first_reference);
    count = static_cast<int>(published_fixed_run_end(layer, index) - index);
  }
  return {std::move(first), count};
}

VulkanKvPageStorage::PublishedRun
VulkanKvPageStorage::pin_published_run(int semantic_layer, int first_reference,
                                       int maximum_references) const {
  if (first_reference < 0 || first_reference >= page_count_ || maximum_references <= 0)
    throw std::out_of_range("GPU KV reader interval is outside published storage");
  if (!fixed_buffers_) {
    auto run = published_run(semantic_layer, first_reference);
    run.references = std::min(run.references, maximum_references);
    return run; // A dedicated view retains its complete backing buffer.
  }
  const int layer = config_.storage_layer(semantic_layer);
  const auto index = static_cast<std::size_t>(first_reference);
  if (transferred_layers_.at(layer))
    throw std::runtime_error("Vulkan KV physical layer was transferred");
  const auto &range = published_fixed_range_at(layer, index);
  const auto count = std::min(static_cast<std::size_t>(maximum_references), range.end() - index);
  return {range.pin_range(index - range.begin(), count), static_cast<int>(count)};
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
VulkanKvPageStorage::layer_allocation_bytes_by_heap(int storage_layer) const {
  if (config_.storage_layer(storage_layer) != storage_layer)
    throw std::invalid_argument("KV charge requires a physical owner");
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> result{};
  if (fixed_buffers_)
    return result; // Shared backing is charged once by its registry.
  if (dedicated_grants_.empty())
    return result;
  for (const auto &grant : dedicated_grants_.at(storage_layer)) {
    const auto &block = grant->block();
    for (const auto *buffer : {&block.keys, &block.values}) {
      const auto heap = buffer->allocation_heap_index();
      const auto added =
          checked::try_add(result.at(heap), buffer->allocation_size());
      if (!added)
        throw std::overflow_error("KV retained heap charge overflows");
      result[heap] = added.value();
    }
  }
  return result;
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
VulkanKvPageStorage::retained_allocations_by_heap() const {
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> result{};
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    if (config_.storage_layer(layer) != layer || transferred_layers_[layer])
      continue;
    const auto allocation = layer_allocation_bytes_by_heap(layer);
    for (std::size_t heap = 0; heap < result.size(); ++heap) {
      const auto next = checked::try_add(result[heap], allocation[heap]);
      if (!next)
        throw std::overflow_error("dedicated KV heap allocation overflows");
      result[heap] = next.value();
    }
  }
  return result;
}

VulkanKvPageStorage::RetiredLayer VulkanKvPageStorage::retire_layer(
    int storage_layer, PublishedExtent expected) {
  auto retired = detach_layer(storage_layer, expected);
  if (fixed_buffers_) {
    for (const auto &range : retired.fixed_ranges_)
      range->mark_retiring();
  }
  return retired;
}

// Retain the exact completed source through worker acknowledgement. Moving
// the backing records avoids building a second slice list just for retirement.
VulkanKvPageStorage::RetiredLayer VulkanKvPageStorage::detach_layer(
    int storage_layer, PublishedExtent expected) {
  if (config_.storage_layer(storage_layer) != storage_layer)
    throw std::invalid_argument("Vulkan KV layer is not a physical owner");
  if (transferred_layers_.at(storage_layer))
    throw std::runtime_error("Vulkan KV physical layer was transferred");
  if (published_extent(storage_layer) != expected)
    throw std::logic_error("GPU KV transfer source changed");
  if (transfer_generation_ == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("Vulkan KV transfer generation overflows");
  std::size_t charge = 0;
  for (const auto heap_bytes : layer_allocation_bytes_by_heap(storage_layer)) {
    const auto sum = checked::try_add(charge, static_cast<std::size_t>(heap_bytes));
    if (!sum)
      throw std::overflow_error("Vulkan KV layer charge overflows");
    charge = sum.value();
  }
  if (charge > retained_allocation_bytes_)
    throw std::logic_error("Vulkan KV retained charge is inconsistent");
  retained_allocation_bytes_ -= charge;
  transferred_layers_[static_cast<std::size_t>(storage_layer)] = true;
  ++transfer_generation_;
  RetiredLayer retired;
  if (fixed_buffers_) {
    fixed_horizons_[storage_layer].clear();
    retired.fixed_ranges_ = std::move(fixed_published_ranges_[storage_layer]);
  } else {
    retired.dedicated_grants_ = std::move(dedicated_grants_[storage_layer]);
  }
  strided_prefixes_[storage_layer] = {};
  return retired;
}

} // namespace vulformer

#endif
