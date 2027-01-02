#include "core/diagnostic_record.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "core/source_location.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "model_utils.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "gemm_backend.hpp"
#include "execution/service_runtime/cached_token_capacity.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "execution/vulkan_provider/vulkan_kv_compactor.hpp"
#include "tensor_arena.hpp"
#include "vulkan_initialized_buffer_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vulformer {

namespace {
std::atomic<bool> placement_checks_enabled{false};


// Report the settled movement's fixed-size counts with its placement boundary
// held. The log sink may block on I/O. No fence wait occurs here.
void log_layer_movement(const char *direction, std::uint64_t request, int layer,
                        const SettledVulkanKvLayerMovement &settled) {
  if (!execution_diagnostic_kv_trace_enabled())
    return;
  const auto stats = settled.transfer_statistics();
  emit_diagnostic_printf(
      "KVDF %s_layer: request_id=%llu layer=%d copy_commands=%zu "
      "copy_regions=%zu compute_to_transfer_barriers=%zu transfer_batches=%zu "
      "staging_host_accesses=%zu staging_maps=%zu transfer_bytes=%zu "
      "host_layout_copy_bytes=%zu "
      "settlement_us=%llu\n",
      direction, static_cast<unsigned long long>(request), layer,
      stats.copy_commands, stats.copy_regions,
      stats.compute_to_transfer_barriers, stats.queue_submissions,
      stats.staging_host_accesses, stats.staging_maps, stats.transfer_bytes,
      stats.host_layout_copy_bytes,
      static_cast<unsigned long long>(settled.settlement_microseconds()));
}
}

void set_kv_placement_checks_enabled(bool enabled) noexcept {
  placement_checks_enabled.store(enabled, std::memory_order_release);
}

bool kv_placement_checks_enabled() noexcept {
  return placement_checks_enabled.load(std::memory_order_acquire);
}

// No request mutation or concurrent movement is permitted at this boundary.
// O(L^2 + A) metadata for L layers and A aliases: the existing ownership
// predicate derives the physical layer extent from semantic geometry. Movement
// accessors take their own short metadata locks; no GPU work or wait is issued.
void VulkanKvRequestReservation::validate_settled_placement(
    const RequestPagedKvConfig &published) const {
  const auto fail = [&](int layer, const std::string &rule) {
    throw std::runtime_error(
        std::string("KV placement check: rule=") + rule +
        " request=" + std::to_string(config_.request.value) +
        " layer=" + std::to_string(layer) +
        " runtime=" + std::to_string(runtime_->runtime_identity()));
  };
  if (published.request != config_.request ||
      published.layer_count != config_.layer_count ||
      published.tokens_per_page != config_.tokens_per_page)
    fail(-1, "published_request_geometry");
  std::size_t cpu_layers = 0;
  for (int layer = 0; layer < physical_layer_extent_; ++layer) {
    if (config_.storage_layer(layer) != layer || !owns_physical_layer(layer))
      continue;
    const auto tier = config_.residency_for_layer(layer);
    cpu_layers += tier == KvPageResidencyTier::Cpu;
    if (published.residency_for_layer(layer) != tier ||
        !observed_layer_tier(layer, tier))
      fail(layer, "published_tier_summary");
    if (config_.is_fixed_cpu_layer(layer) && tier != KvPageResidencyTier::Cpu)
      fail(layer, "fixed_cpu_layer_moved");
    if (!movements_[layer])
      continue; // An untouched initial owner needs no movement authority yet.
    const auto &movement = *movements_[layer];
    const auto unit = movement.placement_unit();
    if (unit.current_domain != tier ||
        unit.identity.request != config_.request ||
        unit.identity.storage_layer != layer ||
        unit.charge.ordering_tokens_per_page != config_.tokens_per_page)
      fail(layer, "movement_identity_or_geometry");
    for (const auto semantic : unit.consuming_semantic_layers)
      if (published.storage_layer(semantic) != layer ||
          published.residency_for_layer(semantic) != tier)
        fail(layer, "published_semantic_alias");
    const auto cpu = movement.cpu_provider();
    const auto gpu = movement.gpu_provider();
    if (movement.gpu_resident() != (tier == KvPageResidencyTier::Gpu) ||
        (tier == KvPageResidencyTier::Gpu ? !gpu || bool(cpu)
                                          : !cpu || bool(gpu)))
      fail(layer, "movement_provider_tier");
    if (cpu && cpu->identity() != unit.identity)
      fail(layer, "cpu_provider_generation expected=" +
                      std::to_string(unit.identity.generation) + " observed=" +
                      std::to_string(cpu->identity().generation));
    // A fresh CPU owner can grow before movement's optional ranking snapshot
    // is refreshed. The logical reservation table, not that cached price,
    // owns how many pages the provider must actually expose.
    const auto logical_pages = request_page_count(config_.request);
    if (cpu && cpu->page_count() != static_cast<std::size_t>(logical_pages))
      fail(layer,
           "cpu_provider_pages expected=" + std::to_string(logical_pages) +
               " observed=" + std::to_string(cpu->page_count()));
  }
  if (cpu_layers != observed_cpu_owned_layers_.load(std::memory_order_acquire))
    fail(-1, "owned_cpu_layer_count");
}

void VulkanAttentionSplitCandidateParameters::validate() const {
  if ((forced_partitions != -1 && forced_partitions != 0 &&
       forced_partitions != 2 && forced_partitions != 4 &&
       forced_partitions != 8 && forced_partitions != 16 &&
       forced_partitions != 32) ||
      minimum_visible_tokens < 128 || minimum_visible_tokens > 8192 ||
      tokens_per_partition < 64 || tokens_per_partition > 4096 ||
      maximum_partitions < 2 ||
      maximum_partitions > VulkanAttentionSplitScratchLayout::maximum_partitions ||
      maximum_base_workgroups < 16 || maximum_base_workgroups > 2048)
    throw std::invalid_argument("invalid split attention experiment setting");
}

VulkanAttentionSplitScratchLayout VulkanAttentionSplitScratchLayout::plan(
    std::size_t partitions, std::size_t members,
    std::size_t output_member_elements, std::size_t query_heads,
    std::size_t alignment) {
  if (partitions < 2 || partitions > maximum_partitions || !members ||
      !output_member_elements || !query_heads || !alignment)
    throw std::invalid_argument("invalid split attention scratch shape");
  const auto multiply = [](std::size_t left, std::size_t right) {
    const auto result = checked::try_multiply(left, right);
    if (!result)
      throw std::length_error("split attention scratch size overflows");
    return result.value();
  };
  VulkanAttentionSplitScratchLayout result;
  const auto items = multiply(partitions, members);
  result.partial_bytes =
      multiply(multiply(items, output_member_elements), sizeof(float));
  const auto aligned = checked::try_align_up(result.partial_bytes, alignment);
  if (!aligned)
    throw std::length_error("split attention scratch alignment overflows");
  result.statistics_offset = aligned.value();
  result.statistics_bytes =
      multiply(multiply(items, query_heads), 2 * sizeof(float));
  const auto total =
      checked::try_add(result.statistics_offset, result.statistics_bytes);
  if (!total)
    throw std::length_error("split attention scratch extent overflows");
  result.total_bytes = total.value();
  return result;
}

std::size_t VulkanAttentionSplitScratchLayout::retained_layer_backing_bytes(
    std::span<const LayerShape> layers, std::size_t members,
    std::size_t alignment, std::size_t partitions) {
  std::size_t total = 0;
  for (const auto &layer : layers) {
    const auto bytes = plan(partitions, members,
                            layer.output_member_elements, layer.query_heads,
                            alignment).total_bytes;
    const auto stride = checked::try_align_up(bytes, alignment);
    if (!stride)
      throw std::length_error("split attention layer stride overflows");
    const auto retained = checked::try_multiply(stride.value(),
                                               retained_generations);
    if (!retained)
      throw std::length_error("split attention layer generations overflow");
    const auto next = checked::try_add(total, retained.value());
    if (!next)
      throw std::length_error("split attention layer backing overflows");
    total = next.value();
  }
  return total;
}

namespace {
using PlacementCapacity = std::map<KvPlacementResourceIdentity, std::uint64_t>;
void add_capacity(PlacementCapacity &capacity,
                  const KvPlacementResourceIdentity &resource,
                  std::uint64_t bytes) {
  const auto total = checked::try_add(capacity[resource], bytes);
  if (!total)
    throw std::overflow_error("KV placement capacity overflows");
  capacity[resource] = total.value();
}
PlacementCapacity free_placement_capacity(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const std::shared_ptr<VulkanKvFixedBufferRegistry> &fixed) {
  PlacementCapacity result;
  if (fixed) {
    for (const auto &budget : fixed->placement_budgets())
      result.emplace(budget.resource, budget.available_bytes);
  } else {
    const auto available = runtime->available_device_heap_bytes();
    for (std::uint32_t heap = 0; heap < available.size(); ++heap)
      result.emplace(
          KvPlacementResourceIdentity{runtime->runtime_identity(),
                                      runtime->physical_device_identity(),
                                      heap},
          available[heap]);
  }
  return result;
}
// Retained capacity is already absent from free budgets. Credit it once before
// comparing the entire proposed set, independently of its heap or slot domain.
void credit_retained(PlacementCapacity &capacity,
                     const KvPhysicalPlacementUnitSpec &unit) {
  for (const auto &charge : unit.charge.resources)
    add_capacity(capacity, charge.resource,
                 charge.actual_allocator_charge_bytes);
}
int project_resident_placement(
    PlacementCapacity &capacity, KvPhysicalPlacementUnitSpec &unit,
    const std::shared_ptr<VulkanKvPageStorage> &storage, int layer,
    int retained_pages) {
  if (!storage->fixed_buffers()) {
    credit_retained(capacity, unit);
    return retained_pages;
  }
  // A fixed horizon already owns its future slots. Charge and credit those
  // physical slots exactly once, then project only growth beyond that horizon.
  // The movement metadata can have cleared its old growth projection while
  // the storage still retains the reserved pages.
  unit.charge.resources = storage->retained_placement_charges(layer);
  for (auto &charge : unit.charge.resources) {
    const auto total = checked::try_add(charge.actual_allocator_charge_bytes,
                                        charge.projected_growth_charge_bytes);
    if (!total)
      throw std::overflow_error("fixed KV retained horizon charge overflows");
    charge.actual_allocator_charge_bytes = total.value();
    charge.projected_growth_charge_bytes = 0;
  }
  // The fixed registry already sampled free plus all current/old/staged
  // allocations of this exact storage family atomically. Adding the current
  // provider again would double-credit it and miss CPU-published old sources.
  return storage->fixed_horizon_pages(layer);
}
void set_projected_growth(KvPhysicalPlacementUnitSpec &unit,
                          std::span<const KvPlacementResourceCharge> growth) {
  for (auto &charge : unit.charge.resources)
    charge.projected_growth_charge_bytes = 0;
  for (const auto &charge : growth) {
    const auto found = std::find_if(
        unit.charge.resources.begin(), unit.charge.resources.end(),
        [&](const auto &entry) { return entry.resource == charge.resource; });
    if (found == unit.charge.resources.end())
      unit.charge.resources.push_back(charge);
    else
      found->projected_growth_charge_bytes =
          charge.projected_growth_charge_bytes;
  }
  std::erase_if(unit.charge.resources, [](const auto &charge) {
    return !charge.actual_allocator_charge_bytes &&
           !charge.projected_growth_charge_bytes;
  });
}
std::vector<KvPlacementResourceBudget>
placement_budgets(std::span<const KvPhysicalPlacementUnitSpec> units,
                  const PlacementCapacity &capacity) {
  std::vector<KvPlacementResourceBudget> result;
  for (const auto &unit : units)
    for (const auto *charges : {&unit.charge.resources,
                                &unit.charge.comparison_resources})
      for (const auto &charge : *charges)
        if (std::none_of(result.begin(), result.end(), [&](const auto &budget) {
              return budget.resource == charge.resource;
            })) {
          const auto found = capacity.find(charge.resource);
          if (found == capacity.end())
            throw std::invalid_argument("KV placement has no capacity owner");
          result.push_back({charge.resource, found->second});
        }
  return result;
}
} // namespace

std::vector<KvPlacementResourceBudget>
VulkanKvRequestReservation::available_placement_budgets(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const std::shared_ptr<VulkanKvFixedBufferRegistry> &fixed_buffers) {
  std::vector<KvPlacementResourceBudget> result;
  for (const auto &[resource, bytes] :
       free_placement_capacity(runtime, fixed_buffers))
    result.push_back({resource, bytes});
  return result;
}

VulkanKvRequestReservation::VulkanKvRequestReservation(
    std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
    int maximum_request_pages)
    : VulkanKvRequestReservation(
          runtime, std::move(config), maximum_request_pages,
          runtime->empty_request_heap_capacity_baseline()) {}

VulkanKvRequestReservation::VulkanKvRequestReservation(
    std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
    int maximum_request_pages, VulkanRequestHeapCapacityBaseline baseline,
    std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers,
    std::shared_ptr<VulkanInitializedBufferPool> attention_pool,
    std::shared_ptr<VulkanKvMovementStagingPool> movement_pool,
    KvPhysicalRepresentation representation,
    std::shared_ptr<VulkanKvMovementStaging> idle_staging,
    std::span<const std::uint8_t> owned_physical_layers,
    std::shared_ptr<VulkanKvCpuDestinationBudget> cpu_destination_budget,
    VulkanAttentionSplitCandidateParameters split_parameters,
    std::shared_ptr<VulkanInitializedBufferPool> encoded_status_pool,
    std::size_t command_capacity_granularity_pages,
    AttentionWorkspaceSource workspace_source,
    std::span<const std::shared_ptr<VulkanInitializedBufferPool>>
        added_encoded_status_pools)
    : runtime_(std::move(runtime)), config_(std::move(config)),
      owned_physical_layers_(owned_physical_layers.begin(),
                             owned_physical_layers.end()),
      maximum_request_pages_(maximum_request_pages),
      maximum_request_tokens_(checked_token_mul(maximum_request_pages,
                                               config_.tokens_per_page)),
      fixed_buffers_(std::move(fixed_buffers)),
      cpu_destination_budget_(std::move(cpu_destination_budget)),
      attention_pool_(std::move(attention_pool)),
      workspace_source_(workspace_source),
      split_parameters_(split_parameters),
      command_capacity_granularity_pages_(command_capacity_granularity_pages
                                             ? command_capacity_granularity_pages
                                             : default_command_capacity_granularity_pages),
      movement_pool_(std::move(movement_pool)),
      idle_staging_(std::move(idle_staging)),
      capacity_baseline_(std::move(baseline)) {
  if (maximum_request_pages_ <= 0)
    throw std::invalid_argument("GPU KV allocation capacity must be positive");
  if (workspace_source_ == AttentionWorkspaceSource::SharedKvPages &&
      (!fixed_buffers_ || attention_pool_))
    throw std::invalid_argument(
        "shared attention workspace requires the KV registry and no dedicated pool");
  split_parameters_.validate();
  if (fixed_buffers_)
    additional_fixed_charge_ =
        fixed_buffers_->additional_charge_by_heap(capacity_baseline_);
  config_.resolve_layer_geometry();
  config_.validate();
  physical_layer_extent_ = config_.physical_layer_count();
  if (config_.block_format) {
    const auto alignment = std::max<std::size_t>(
        sizeof(std::uint32_t),
        runtime_->capability_snapshot().min_storage_buffer_offset_alignment);
    const auto stride = checked::try_align_up(sizeof(std::uint32_t), alignment);
    const auto bytes = stride ? checked::try_multiply(
                                    stride.value(), static_cast<std::size_t>(
                                                        physical_layer_extent_))
                              : checked::Result<std::size_t>::failure();
    if (!bytes || !bytes.value() ||
        bytes.value() > runtime_->capability_snapshot().single_storage_buffer_limit())
      throw std::length_error("encoded GPU KV status inventory exceeds limits");
    encoded_candidate_status_stride_ = stride.value();
    if (encoded_status_pool) {
      auto lease = encoded_status_pool->try_acquire(
          0, bytes.value(), alignment);
      for (const auto &pool : added_encoded_status_pools) {
        if (lease)
          break;
        lease = pool->try_acquire(0, bytes.value(), alignment);
      }
      if (!lease)
        throw std::length_error("initialized encoded GPU KV status is full");
      encoded_candidate_status_ = lease->buffer();
      encoded_candidate_status_base_offset_ = lease->offset();
      encoded_candidate_status_lease_ = std::move(*lease);
    } else {
      encoded_candidate_status_ = runtime_->create_buffer(
          bytes.value(), vk::BufferUsageFlagBits::eStorageBuffer,
          vk::MemoryPropertyFlagBits::eHostVisible |
              vk::MemoryPropertyFlagBits::eHostCoherent,
          false, VulkanBufferMappingMode::Persistent);
    }
    if (!encoded_candidate_status_.persistent_mapped_data())
      throw std::runtime_error("encoded GPU KV status is not host mapped");
    if (!encoded_status_pool && encoded_candidate_status_.memory_properties() &
        vk::MemoryPropertyFlagBits::eDeviceLocal) {
      const auto heap = encoded_candidate_status_.allocation_heap_index();
      if (heap >= VK_MAX_MEMORY_HEAPS)
        throw std::logic_error("encoded GPU KV status has no physical heap");
      encoded_status_charge_[heap] =
          encoded_candidate_status_.allocation_size();
    }
  }
  if (!owned_physical_layers.empty() &&
      owned_physical_layers.size() !=
          static_cast<std::size_t>(physical_layer_extent_))
    throw std::invalid_argument("GPU KV physical owner mask size");
  if (config_.residency != KvPageResidencyTier::Gpu ||
      config_.backing != KvPageBackingKind::GpuMemory)
    throw std::invalid_argument("GPU KV reservation requires GPU backing");
  observed_cpu_by_layer_ =
      std::make_unique<std::atomic<std::uint8_t>[]>(
          static_cast<std::size_t>(physical_layer_extent_));
  for (int layer = 0; layer < physical_layer_extent_; ++layer) {
    if (config_.storage_layer(layer) != layer || !owns_physical_layer(layer))
      continue;
    ++owned_physical_layer_count_;
    if (config_.residency_for_layer(layer) == KvPageResidencyTier::Cpu) {
      observed_cpu_owned_layers_.fetch_add(1, std::memory_order_relaxed);
      observed_cpu_by_layer_[layer].store(1, std::memory_order_relaxed);
    }
  }
  storage_ = fixed_buffers_
                 ? std::make_shared<VulkanKvPageStorage>(runtime_, config_,
                                                         fixed_buffers_)
                 : std::make_shared<VulkanKvPageStorage>(runtime_, config_);
  if (!config_.physical_layer_residency.empty()) {
    movements_.resize(physical_layer_extent_);
    for (int layer = 0; layer < physical_layer_extent_; ++layer) {
      if (config_.storage_layer(layer) != layer ||
          config_.residency_for_layer(layer) != KvPageResidencyTier::Cpu ||
          (!owned_physical_layers.empty() &&
           !owned_physical_layers[static_cast<std::size_t>(layer)]))
        continue;
      KvPhysicalPlacementUnitSpec unit;
      unit.identity = {config_.request, 1,
                       static_cast<std::uint64_t>(layer) + 1, 1, layer};
      unit.current_domain = KvPageResidencyTier::Cpu;
      unit.representation = representation;
      for (int semantic = 0; semantic < config_.layer_count; ++semantic)
        if (config_.storage_layer(semantic) == layer)
          unit.consuming_semantic_layers.push_back(semantic);
      movements_[layer] = std::make_unique<VulkanKvLayerMovementAuthority>(
          storage_, runtime_, std::move(unit));
    }
  }
}

VulkanKvRequestReservation::VulkanKvRequestReservation(
    std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
    int maximum_request_pages,
    std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers)
    : VulkanKvRequestReservation(
          runtime, std::move(config), maximum_request_pages,
          runtime->empty_request_heap_capacity_baseline(),
          std::move(fixed_buffers)) {
  if (!fixed_buffers_)
    throw std::invalid_argument("fixed GPU KV reservation is invalid");
}

VulkanKvRequestReservation::~VulkanKvRequestReservation() {
  if (!released_.exchange(true) && active_set_ &&
      placement_active_.load(std::memory_order_acquire))
    active_set_->placement_facts_changed();
}
std::unique_lock<std::shared_mutex>
VulkanKvRequestReservation::try_lock_placement() {
  return std::unique_lock<std::shared_mutex>(placement_mutex_,
                                             std::try_to_lock);
}
std::shared_lock<std::shared_mutex>
VulkanKvRequestReservation::try_read_placement() const {
  return std::shared_lock<std::shared_mutex>(placement_mutex_, std::try_to_lock);
}
std::shared_lock<std::shared_mutex>
VulkanKvRequestReservation::try_lock_growth_extent() const {
  return std::shared_lock<std::shared_mutex>(*growth_extent_mutex_,
                                             std::try_to_lock);
}
std::unique_lock<std::shared_mutex>
VulkanKvRequestReservation::lock_placement() {
  return std::unique_lock<std::shared_mutex>(placement_mutex_);
}
void VulkanKvRequestReservation::note_planned_tokens(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation, int token_end) {
  const bool horizon_changed = token_end > planned_token_end_;
  planned_token_end_ = std::max(planned_token_end_.load(), token_end);
  bool released_fixed_horizon = false;
  for (int layer = 0; layer < physical_layer_extent_; ++layer) {
    if (config_.storage_layer(layer) != layer || !owns_physical_layer(layer))
      continue;
    const auto storage = fixed_buffers_ &&
                             config_.residency_for_layer(layer) == KvPageResidencyTier::Gpu
                         ? layer_storage(layer) : nullptr;
    const auto revision = storage ? storage->fixed_horizon_revision(layer) : 0;
    bind_movement(boundary, layer, representation).note_planned_tokens(token_end);
    released_fixed_horizon |= storage && storage->fixed_horizon_revision(layer) != revision;
  }
  if (released_fixed_horizon)
    refresh_compaction_observation();
  if ((horizon_changed || released_fixed_horizon) && active_set_)
    active_set_->placement_facts_changed();
}

bool VulkanKvRequestReservation::can_rewind_retained_prefix(
    const RequestPagedKvState::PlacementBoundary &boundary,
    int prefix_tokens) const noexcept {
  if (!boundary.binds_backend(*this) || prefix_tokens <= 0 ||
      prefix_tokens > boundary.committed_tokens())
    return false;
  const auto old_tokens = boundary.committed_tokens();
  for (std::size_t layer = 0; layer < movements_.size(); ++layer)
    if (movements_[layer] &&
        !movements_[layer]->can_rewind_retained_prefix(old_tokens,
                                                       prefix_tokens))
      return false;
  return true;
}

void VulkanKvRequestReservation::publish_retained_prefix_rewind(
    const RequestPagedKvState::PlacementBoundary &boundary,
    int prefix_tokens) noexcept {
  if (!can_rewind_retained_prefix(boundary, prefix_tokens))
    process_fatal_invariant("retained KV reservation prefix rewind");
  const auto old_tokens = boundary.committed_tokens();
  for (auto &movement : movements_)
    if (movement)
      movement->publish_retained_prefix_rewind(old_tokens, prefix_tokens);
  planned_token_end_ = prefix_tokens;
  if (active_set_)
    active_set_->placement_facts_changed();
}

const RequestPagedKvConfig &
VulkanKvRequestReservation::config() const noexcept {
  return config_;
}

VulkanBufferSlice VulkanKvRequestReservation::encoded_candidate_status(
    int physical_layer) const {
  if (!config_.block_format || !encoded_candidate_status_.is_valid() ||
      physical_layer < 0 || physical_layer >= physical_layer_extent_ ||
      config_.storage_layer(physical_layer) != physical_layer)
    throw std::invalid_argument("encoded GPU KV status layer is invalid");
  return {encoded_candidate_status_.place(), encoded_candidate_status_,
          encoded_candidate_status_base_offset_ +
              static_cast<std::size_t>(physical_layer) *
              encoded_candidate_status_stride_,
          sizeof(std::uint32_t)};
}

bool VulkanKvRequestReservation::observed_tier_exists(
    KvPageResidencyTier tier) const noexcept {
  const auto cpu =
      observed_cpu_owned_layers_.load(std::memory_order_acquire);
  return tier == KvPageResidencyTier::Cpu
             ? cpu != 0
             : tier == KvPageResidencyTier::Gpu &&
                   cpu < owned_physical_layer_count_;
}

bool VulkanKvRequestReservation::observed_layer_tier(
    int physical_layer, KvPageResidencyTier tier) const noexcept {
  if (physical_layer < 0 || physical_layer >= physical_layer_extent_ ||
      config_.storage_layer(physical_layer) != physical_layer ||
      !owns_physical_layer(physical_layer) ||
      (tier != KvPageResidencyTier::Cpu &&
       tier != KvPageResidencyTier::Gpu))
    return false;
  const bool cpu = observed_cpu_by_layer_[physical_layer].load(
                       std::memory_order_acquire) != 0;
  return tier == KvPageResidencyTier::Cpu ? cpu : !cpu;
}

int VulkanKvRequestReservation::total_pages() const noexcept {
  return maximum_request_pages_;
}

int VulkanKvRequestReservation::execution_page_limit() const noexcept {
  return execution_.maximum_attention_pages_
             ? static_cast<int>(std::min<std::size_t>(
                   maximum_request_pages_, execution_.maximum_attention_pages_))
             : maximum_request_pages_;
}

std::size_t VulkanKvRequestReservation::attention_recording_capacity_pages(
    std::size_t required) const {
  const auto limit = std::min<std::size_t>(
      execution_page_limit(),
      std::numeric_limits<std::uint32_t>::max() / config_.tokens_per_page);
  if (!required || required > limit)
    throw std::invalid_argument("attention recording exceeds initialized capacity");
  const auto rounded = checked::try_align_up(
      required, command_capacity_granularity_pages_);
  // An overflowing or last partial bucket is clipped to the initialized
  // bound; rounding cannot turn an admitted extent into an allocation demand.
  return rounded ? std::min(rounded.value(), limit) : limit;
}

void VulkanKvRequestReservation::retain_initial_fixed_horizon(
    int required_pages, bool preserve_predecessor_growth) {
  if (!fixed_buffers_ || required_pages <= 0 || storage_->page_count() != 0)
    throw std::invalid_argument("invalid initial fixed KV horizon");
  bool has_gpu_layer = false;
  for (int layer = 0; layer < config_.layer_count; ++layer)
    if (config_.storage_layer(layer) == layer &&
        config_.residency_for_layer(layer) == KvPageResidencyTier::Gpu)
      has_gpu_layer = true;
  if (!has_gpu_layer)
    return;
  // Select all physical-layer intervals against one registry snapshot, then
  // publish them together. Failure leaves neither partial horizon nor leases.
  storage_->retain_fixed_horizon(storage_->prepare_fixed_run_horizon(
      required_pages, -1, preserve_predecessor_growth));
}

bool VulkanKvRequestReservation::try_retain_future_fixed_horizon(
    RequestId request, int required_pages) {
  auto prepared = prepare_active_gpu_growth(request, required_pages);
  if (!prepared)
    return false;
  prepared->commit();
  return true;
}

std::unique_ptr<RequestPagedKvActiveGrowthPreparation>
VulkanKvRequestReservation::prepare_active_gpu_growth(
    RequestId request, int required_pages, KvPageReservationStatus *refusal) {
  if (!fixed_buffers_ || !storage_ || released_.load() ||
      request != config_.request || required_pages <= 0)
    throw std::invalid_argument("invalid future fixed KV horizon");
  if (required_pages > maximum_request_pages_) {
    if (refusal)
      refusal->message = "GPU KV horizon exceeds request capacity: runtime=" +
          std::to_string(runtime_->runtime_identity()) + " required=" +
          std::to_string(required_pages) + " maximum=" + std::to_string(maximum_request_pages_);
    return {};
  }
  class FixedHorizonPreparation final
      : public RequestPagedKvActiveGrowthPreparation {
  public:
    explicit FixedHorizonPreparation(std::shared_ptr<std::shared_mutex> extent)
        : extent_(std::move(extent)) {}
    using Growth = std::pair<std::shared_ptr<VulkanKvPageStorage>,
                             VulkanKvPageStorage::PreparedGrowth>;
    std::vector<Growth> growth;
    void commit() noexcept override {
      std::unique_lock lock(*extent_);
      for (auto &[owner, pages] : growth)
        owner->retain_fixed_horizon(std::move(pages));
      growth.clear();
    }
  private:
    std::shared_ptr<std::shared_mutex> extent_;
  };
  // Bounded fixed-pool metadata for the selected layers. Preparing a run
  // can grow the horizon's host inventory, with no transfer or fence wait.
  std::unique_lock growth_extent(*growth_extent_mutex_);
  auto prepared = std::make_unique<FixedHorizonPreparation>(growth_extent_mutex_);
  prepared->growth.reserve(
      static_cast<std::size_t>(physical_layer_extent_));
  int preparing_layer = -1;
  try {
    for (int layer = 0; layer < physical_layer_extent_; ++layer) {
      if (config_.storage_layer(layer) != layer ||
          config_.residency_for_layer(layer) != KvPageResidencyTier::Gpu)
        continue;
      auto owner = layer_storage(layer);
      if (!owner)
        throw std::logic_error("future GPU KV layer lost physical owner");
      if (owner->fixed_horizon_pages(layer) >= required_pages)
        continue;
      preparing_layer = layer;
      prepared->growth.emplace_back(
          owner, owner->prepare_fixed_horizon(layer, required_pages));
    }
  } catch (const VulkanKvFixedCapacityExceeded &error) {
    if (refusal) {
      refusal->fixed_layout_blocked = true;
      refusal->message = "runtime=" + std::to_string(runtime_->runtime_identity()) +
          " layer=" + std::to_string(preparing_layer) + " " + error.what();
    }
    return {};
  }
  return prepared;
}

int VulkanKvRequestReservation::fixed_horizon_pages(int semantic_layer) const {
  const auto storage = layer_storage(semantic_layer);
  if (!storage)
    throw std::logic_error("CPU KV layer has no fixed GPU horizon");
  return storage->fixed_horizon_pages(config_.storage_layer(semantic_layer));
}

KvPageReservationStatus
VulkanKvRequestReservation::reserve_initial(RequestId request,
                                            int token_capacity) {
  if (!storage_ || released_.load())
    throw std::logic_error("GPU KV reservation was released");
  if (request != config_.request || token_capacity != 0)
    throw std::invalid_argument(
        "GPU KV initial reservation requires its exact empty request");
  int previous = unreserved_owner;
  if (!published_allocation_units_.compare_exchange_strong(previous, 0))
    return {false, 0, previous, maximum_request_pages_ - previous,
            KvPageReservationFailureReason::DuplicateRequest,
            "Request already has GPU KV capacity"};
  return {true, 0, 0, maximum_request_pages_,
          KvPageReservationFailureReason::None, {}};
}

// Resolve every semantic alias through its complete physical owner's current
// provider. A promoted layer owns a new growth storage; the original storage
// retains only layers which have never transferred away.
std::shared_ptr<VulkanKvPageStorage>
VulkanKvRequestReservation::layer_storage(int layer) const {
  const auto owner = config_.storage_layer(layer);
  if (static_cast<std::size_t>(owner) < movements_.size() && movements_[owner])
    return movements_[owner]->gpu_provider();
  return storage_;
}
std::vector<std::shared_ptr<VulkanKvPageStorage>>
VulkanKvRequestReservation::gpu_storages() const {
  std::vector<std::shared_ptr<VulkanKvPageStorage>> result;
  for (int layer = 0; layer < physical_layer_extent_; ++layer) {
    if (config_.storage_layer(layer) != layer ||
        config_.residency_for_layer(layer) != KvPageResidencyTier::Gpu)
      continue;
    auto storage = layer_storage(layer);
    if (!storage)
      throw std::logic_error("GPU KV layer has no current storage");
    if (std::find(result.begin(), result.end(), storage) == result.end())
      result.push_back(std::move(storage));
  }
  return result;
}
VulkanKvGrowthAllocationPlan
VulkanKvRequestReservation::growth_allocation_plan(int logical_tokens) const {
  if (!storage_ || logical_tokens < 0 ||
      logical_tokens > maximum_request_tokens_)
    throw std::invalid_argument("invalid request KV growth projection");
  VulkanKvGrowthAllocationPlan plan;
  const auto pages =
      ceil_div_tokens_to_pages(logical_tokens, config_.tokens_per_page);
  const auto storages = gpu_storages();
  if (fixed_buffers_) {
    std::vector<VulkanKvFixedBufferRegistry::GrowthInterval> intervals;
    for (const auto &storage : storages)
      storage->append_fixed_growth_requirements(pages, intervals);
    fixed_buffers_->ensure_growth_capacity(intervals);
  } else {
    for (const auto &storage : storages)
      if (storage->page_count() < pages)
        plan.add(storage->project_growth_allocation_plan_from(0, pages));
  }
  return plan;
}

bool VulkanKvRequestReservation::growth_capacity_available(
    int logical_tokens) const {
  try {
    (void)growth_allocation_plan(logical_tokens);
    return true;
  } catch (const VulkanKvFixedCapacityExceeded &) {
    return false;
  }
}

bool VulkanKvRequestReservation::fixed_request_fits(int logical_tokens) const {
  PlacementCapacity demand;
  const auto pages =
      ceil_div_tokens_to_pages(logical_tokens, config_.tokens_per_page);
  try {
    for (int layer = 0; layer < physical_layer_extent_; ++layer) {
      if (config_.storage_layer(layer) != layer ||
          !owns_physical_layer(layer) || has_host_storage(layer))
        continue;
      for (const auto &charge :
           layer_storage(layer)->placement_growth_charges(layer, 0, pages))
        add_capacity(demand, charge.resource,
                     charge.projected_total_charge_bytes());
    }
  } catch (const VulkanKvFixedCapacityExceeded &) {
    return false;
  }
  for (const auto &budget : fixed_buffers_->placement_budgets(false))
    if (demand[budget.resource] > budget.available_bytes)
      return false;
  return true;
}

KvPageReservationStatus
VulkanKvRequestReservation::ensure_capacity(RequestId request,
                                            int logical_tokens, int committed_tokens) {
  // Serialize this owner's current and replacement extents. Dedicated growth
  // prices and allocates each physical layer's two planes and waits for the
  // prefix copy. Fixed growth nests the registry's range-fit and claim work.
  std::unique_lock growth_extent(*growth_extent_mutex_);
  try {
    return ensure_capacity_impl(request, logical_tokens, committed_tokens);
  } catch (const VulkanKvFixedCapacityExceeded &) {
    const auto pages = request_page_count(request);
    const auto free = maximum_request_pages_ - pages;
    const auto failure = fixed_request_fits(logical_tokens)
        ? KvPageReservationFailureReason::TransientCapacityExceeded
        : KvPageReservationFailureReason::PermanentCapacityExceeded;
    // The existing fit check walks layer charges while growth is protected.
    // Formatting adds bounded scalar fields, no page scan or GPU wait, and
    // identifies a rare failure without adding normal-serving log traffic.
    char diagnostic[320];
    std::snprintf(diagnostic, sizeof(diagnostic),
        "Fixed GPU KV pool cannot retain complete page growth: request=%llu "
        "runtime=%llu requested_tokens=%d request_pages=%d "
        "free_logical_pages=%d failure=%s",
        static_cast<unsigned long long>(request.value),
        static_cast<unsigned long long>(runtime_->runtime_identity()),
        logical_tokens, pages, free,
        kv_page_reservation_failure_reason_name(failure));
    return {false, 0, pages, free, failure, diagnostic, std::nullopt, true};
  }
}

bool VulkanKvRequestReservation::permits_active_gpu_growth() const noexcept {
  if (!fixed_buffers_ || !storage_ || released_.load())
    return false;
  for (int layer = 0; layer < config_.layer_count; ++layer) {
    if (config_.storage_layer(layer) != layer ||
        !owns_physical_layer(layer))
      continue;
    if (config_.residency_for_layer(layer) != KvPageResidencyTier::Gpu)
      return false;
    const auto index = static_cast<std::size_t>(layer);
    if (index < movements_.size() && movements_[index] &&
        !movements_[index]->gpu_resident())
      return false;
  }
  return true;
}

KvPageReservationStatus
VulkanKvRequestReservation::ensure_capacity_impl(RequestId request,
                                                 int logical_tokens, int committed_tokens) {
  if (!storage_ || released_.load())
    throw std::logic_error("GPU KV reservation was released");
  if (request != config_.request)
    throw std::invalid_argument("GPU KV request identity mismatch");
  const int current = published_allocation_units_.load(std::memory_order_acquire);
  const int free = maximum_request_pages_ - std::max(current, 0);
  if (logical_tokens < 0)
    return {false, 0, 0, free, KvPageReservationFailureReason::InvalidArgument,
            "Negative required tokens"};
  if (current == unreserved_owner)
    return {false, 0, 0, free, KvPageReservationFailureReason::UnknownRequest,
            "Request has no GPU KV capacity"};
  if (logical_tokens > maximum_request_tokens_)
    return {false, 0, current, free,
            KvPageReservationFailureReason::PermanentCapacityExceeded,
            "Request exceeds total GPU KV capacity"};
  const auto needed =
      ceil_div_tokens_to_pages(logical_tokens, config_.tokens_per_page);
  if (needed <= current)
    return {true, 0, current, free, KvPageReservationFailureReason::None, {}};
  // Pin each physical heap's exact K/V charge before creating any buffer;
  // partial claims unwind by RAII if another heap cannot accommodate growth.
  std::vector<std::pair<VulkanKvLayerMovementAuthority *,
                        std::shared_ptr<const CpuKvLayerProvider>>>
      host_growth;
  for (auto &movement : movements_)
    if (movement && !movement->gpu_resident())
      host_growth.emplace_back(movement.get(),
                               movement->prepare_cpu_growth(
                                   needed, committed_tokens, maximum_request_pages_,
                                   cpu_destination_budget_.get()));
  const auto projected = growth_allocation_plan(logical_tokens);
  auto prospective_kv = retained_allocation_bytes_by_heap_;
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    const auto next =
        checked::try_add(prospective_kv[heap], projected.bytes_by_heap[heap]);
    if (!next)
      return {false,
              0,
              current,
              free,
              KvPageReservationFailureReason::PermanentCapacityExceeded,
              "Complete GPU request footprint exceeds its physical heap"};
    prospective_kv[heap] = next.value();
  }
  if (classify_complete_requirement(prospective_kv) ==
      VulkanRequestCapacityReservationStatus::PermanentCapacityExceeded)
    return {false,
            0,
            current,
            free,
            KvPageReservationFailureReason::PermanentCapacityExceeded,
            "Complete GPU request footprint exceeds its physical heap"};
  std::vector<VulkanFutureDeviceAllocationReservation> futures;
  futures.reserve(VK_MAX_MEMORY_HEAPS);
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    const auto bytes = projected.bytes_by_heap[heap];
    if (!bytes)
      continue;
    auto future = runtime_->try_reserve_device_local_future_bytes(bytes, heap);
    if (!future) {
      const auto permanent =
          classify_complete_requirement(prospective_kv) ==
          VulkanRequestCapacityReservationStatus::PermanentCapacityExceeded;
      return {false,
              0,
              current,
              free,
              permanent
                  ? KvPageReservationFailureReason::PermanentCapacityExceeded
                  : KvPageReservationFailureReason::TransientCapacityExceeded,
              "Selected GPU heap cannot retain KV page growth"};
    }
    futures.push_back(std::move(*future));
  }
  std::vector<std::pair<std::shared_ptr<VulkanKvPageStorage>,
                        VulkanKvPageStorage::PreparedGrowth>>
      growth;
  std::uint64_t actual = 0;
  try {
    for (const auto &storage : gpu_storages()) {
      if (storage->page_count() >= needed)
        continue;
      const auto settled_prefix = fixed_buffers_ ? std::nullopt : std::optional(committed_tokens);
      auto prepared = storage->prepare_growth(needed, futures, settled_prefix);
      const auto total = checked::try_add(
          actual,
          static_cast<std::uint64_t>(prepared.added_allocation_bytes()));
      if (!total)
        throw std::overflow_error("KV combined growth charge overflows");
      actual = total.value();
      growth.emplace_back(storage, std::move(prepared));
    }
  } catch (const vk::OutOfDeviceMemoryError &) {
    // Nothing has been published. RAII releases partial destination buffers
    // and their claims before adaptive planning reevaluates demotion.
    return {false,
            0,
            current,
            free,
            KvPageReservationFailureReason::TransientCapacityExceeded,
            "Vulkan driver cannot allocate planned KV growth"};
  }
  if (actual != projected.total_bytes)
    throw std::runtime_error(
        "Vulkan KV growth allocation differs from its device requirement");
  // Runtime heap accounting retains old allocations held by readers. Count
  // only the newly published backing as this owner's new capacity charge.
  auto retained_kv = prospective_kv;
  if (!fixed_buffers_) {
    for (const auto &[storage, prepared] : growth) {
      const auto old = storage->retained_allocations_by_heap();
      for (std::size_t heap = 0; heap < old.size(); ++heap) {
        if (old[heap] > retained_kv[heap])
          process_fatal_invariant("dedicated KV replaced an unowned allocation");
        retained_kv[heap] -= old[heap];
      }
    }
  }
  for (auto &[storage, prepared] : growth)
    storage->commit_growth(std::move(prepared));
  if (!host_growth.empty()) {
    const int token_capacity = needed * config_.tokens_per_page;
    for (auto &[movement, provider] : host_growth)
      movement->commit_cpu_growth(std::move(provider), token_capacity);
  }
  retained_allocation_bytes_by_heap_ = retained_kv;
  // The public extent advances only after every owner's prepared backing is
  // published and its retained allocation charge is recorded.
  published_allocation_units_.store(needed, std::memory_order_release);
  return {true, needed - current, needed, maximum_request_pages_ - needed,
          KvPageReservationFailureReason::None, {}};
}

void VulkanKvRequestReservation::release(RequestId request) {
  if (request != config_.request)
    throw std::invalid_argument("GPU KV release identity mismatch");
  // Idle history is outside the active target. Its withdrawal only returns
  // capacity, leaving a sampled budget conservative; it cannot invalidate an
  // otherwise stopped placement. Live retirement still invalidates exactly
  // once, before its physical owners are dropped.
  if (!released_.exchange(true) && active_set_ &&
      placement_active_.load(std::memory_order_acquire))
    active_set_->placement_facts_changed();
  published_allocation_units_.store(unreserved_owner, std::memory_order_release);
  execution_.movement_staging_.reset();
  // A peer's placement projection may retain these owners through its copy.
  // Retirement invalidates that publication without waiting in the coordinator.
  std::unique_lock lock(placement_mutex_, std::try_to_lock);
  if (lock.owns_lock()) {
    movements_.clear();
    storage_.reset();
  }
}
int VulkanKvRequestReservation::request_page_count(RequestId request) const {
  return request == config_.request
      ? std::max(0, published_allocation_units_.load(std::memory_order_acquire))
      : 0;
}
int VulkanKvRequestReservation::request_token_capacity(RequestId request) const {
  return request_page_count(request) * config_.tokens_per_page;
}

std::size_t VulkanKvRequestReservation::copy_committed_prefix_from(
    const VulkanKvRequestReservation &source, int tokens) const {
  if (&source == this || source.runtime_ != runtime_ || tokens <= 0 ||
      source.committed_observation_->load(std::memory_order_acquire) < tokens ||
      committed_observation_->load(std::memory_order_acquire) ||
      source.config_.tokens_per_page != config_.tokens_per_page ||
      source.config_.layer_geometry != config_.layer_geometry ||
      source.config_.block_format != config_.block_format ||
      source.config_.encoded_key_only != config_.encoded_key_only ||
      source.owned_physical_layers_ != owned_physical_layers_)
    throw std::logic_error("Vulkan KV prefix copy has incompatible source or destination");

  const int page_tokens = config_.tokens_per_page;
  const int live_pages = ceil_div_tokens_to_pages(tokens, page_tokens);
  std::vector<SingleGpuFloat32DeviceCopy> copies;
  std::vector<std::shared_ptr<const VulkanKvPhysicalPage>> ranges;
  for (int layer = 0; layer < config_.physical_layer_count(); ++layer) {
    if (config_.storage_layer(layer) != layer || !owns_physical_layer(layer))
      continue;
    if (source.config_.residency_for_layer(layer) != KvPageResidencyTier::Gpu ||
        config_.residency_for_layer(layer) != KvPageResidencyTier::Gpu)
      throw std::logic_error("Vulkan KV prefix copy requires resident layer ranges");
    const auto from = source.layer_storage(layer);
    const auto to = layer_storage(layer);
    if (!from || !to || from->page_count() < live_pages || to->page_count() < live_pages)
      throw std::logic_error("Vulkan KV prefix copy exceeds a physical owner");
    const auto layout = config_.token_layout(layer);
    const auto full = layout.prefix(page_tokens);
    for (int page = 0; page < live_pages;) {
      auto input = from->pin_published_run(layer, page, live_pages - page);
      auto output = to->pin_published_run(layer, page, live_pages - page);
      if (!input.first || !output.first || input.references <= 0 ||
          output.references <= 0)
        throw std::logic_error("Vulkan KV prefix copy has no published range");
      const auto &old_block = *input.first->block;
      const auto &new_block = *output.first->block;
      const auto dense = [&](const VulkanKvPhysicalBlock &block) {
        return block.key_page_stride_bytes == full.keys &&
               block.value_page_stride_bytes == full.values;
      };
      const auto extent = dense(old_block) && dense(new_block)
          ? std::min(input.references, output.references) : 1;
      const auto remaining = static_cast<std::size_t>(tokens) -
                             static_cast<std::size_t>(page) * page_tokens;
      const auto bytes = layout.prefix(std::min(remaining,
          static_cast<std::size_t>(extent) * page_tokens));
      const auto append = [&](const VulkanDeviceBuffer &old_buffer,
                              const VulkanDeviceBuffer &new_buffer,
                              std::size_t old_offset, std::size_t new_offset,
                              std::size_t size) {
        copies.push_back({{runtime_->place(), old_buffer, old_offset, size},
                          {runtime_->place(), new_buffer, new_offset, size}});
      };
      append(old_block.keys, new_block.keys, input.first->key_offset_bytes,
             output.first->key_offset_bytes, bytes.keys);
      append(old_block.values, new_block.values, input.first->value_offset_bytes,
             output.first->value_offset_bytes, bytes.values);
      ranges.push_back(std::move(input.first));
      ranges.push_back(std::move(output.first));
      page += extent;
    }
  }
  if (copies.empty())
    throw std::logic_error("Vulkan KV prefix copy has no physical planes");
  auto batch = prepare_single_gpu_float32_copy_batch(copies);
  const auto bytes = batch.copy_bytes();
  batch.execute();
  return bytes;
}

bool VulkanKvRequestReservation::has_host_storage(int layer) const noexcept {
  return layer >= 0 && layer < config_.layer_count &&
         config_.residency_for_layer(layer) == KvPageResidencyTier::Cpu &&
         static_cast<std::size_t>(config_.storage_layer(layer)) <
             movements_.size() &&
         movements_[config_.storage_layer(layer)] &&
         !movements_[config_.storage_layer(layer)]->gpu_resident();
}
VulkanKvRequestReservation::CpuStorage
VulkanKvRequestReservation::resident_cpu_storage(int layer) const noexcept {
  if (!has_host_storage(layer))
    return {};
  const auto provider =
      movements_[config_.storage_layer(layer)]->cpu_provider();
  return provider ? CpuStorage{provider->page_count(), provider->allocation_bytes()}
                  : CpuStorage{};
}
std::optional<RequestPagedKvHostRange>
VulkanKvRequestReservation::host_token_range(int layer, int begin, int count) const {
  if (!has_host_storage(layer))
    throw std::logic_error("request KV has no host provider for this layer");
  return movements_[config_.storage_layer(layer)]->cpu_provider()->host_token_range(begin, count);
}

std::uint64_t
VulkanKvRequestReservation::placement_generation(int layer) const {
  const auto owner = config_.storage_layer(layer);
  return static_cast<std::size_t>(owner) < movements_.size() &&
                 movements_[owner]
             ? movements_[owner]->generation()
             : 1;
}

std::vector<VulkanKvCompactionDemand>
VulkanKvRequestReservation::describe_gpu_kv_horizon(int required_pages) const {
  if (!fixed_buffers_ || required_pages < 0 || required_pages > total_pages())
    throw std::invalid_argument("invalid request GPU horizon description");
  std::vector<VulkanKvCompactionDemand> demands;
  for (int layer = 0; layer < config_.layer_count; ++layer)
    if (config_.storage_layer(layer) == layer && owns_physical_layer(layer) &&
        config_.residency_for_layer(layer) == KvPageResidencyTier::Gpu)
      demands.push_back({layer_storage(layer).get(), layer, required_pages});
  return demands;
}

void VulkanKvRequestReservation::append_compaction_demands(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::vector<VulkanKvCompactionDemand> &demands, int required_pages) {
  if (!boundary.binds_backend(*this))
    throw std::invalid_argument("invalid request compaction boundary");
  const auto described = describe_gpu_kv_horizon(required_pages);
  if (request_page_count(config_.request))
    for (const auto &demand : described)
      (void)bind_movement_at_boundary(demand.semantic_layer, representation,
                                     boundary.committed_tokens());
  demands.insert(demands.end(), described.begin(), described.end());
}

void VulkanKvRequestReservation::bind_compaction_source_prefixes(
    const RequestPagedKvState::PlacementBoundary &boundary,
    VulkanKvFixedBufferRegistry::CompactionLayout &layout) const {
  if (!boundary.binds_backend(*this) || layout.owner_ != fixed_buffers_)
    throw std::invalid_argument("invalid KV compaction source boundary");
  const auto tokens = boundary.committed_tokens();
  for (auto &layer : layout.layers_) {
    if (layer.storage_layer >= config_.layer_count ||
        layer_storage(layer.storage_layer).get() != layer.storage)
      continue;
    if (tokens > std::int64_t(layer.published_pages) * config_.tokens_per_page)
      throw std::logic_error("committed KV prefix exceeds published GPU storage");
    layer.committed_bytes = config_.token_layout(layer.storage_layer).prefix(tokens);
  }
}

void VulkanKvRequestReservation::attach_compaction_publication(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    VulkanKvFixedBufferRegistry::CompactionMovement &movement) {
  if (!boundary.binds_backend(*this) || !fixed_buffers_ || movement.executed_)
    throw std::invalid_argument(
        "invalid request compaction publication boundary");
  for (const auto &existing : movement.publications_)
    if (existing->owner_ == this)
      throw std::logic_error("duplicate request compaction publication");
  auto publication = std::make_unique<VulkanKvCompactionPublication>();
  publication->owner_ = this;
  publication->active_set_ = active_set_;
  for (std::size_t index = 0; index < movement.layout().layers().size();
       ++index) {
    const auto &layer = movement.layout().layers()[index];
    // Request IDs are service-local. Two services sharing one registry may
    // use the same ID; only the canonical physical owner identifies this one.
    if (layer.storage_layer >= config_.layer_count ||
        layer_storage(layer.storage_layer).get() != layer.storage)
      continue;
    if (!layer.published_pages)
      continue;
    auto &authority = bind_movement_at_boundary(
        layer.storage_layer, representation, boundary.committed_tokens());
    publication->layers_.push_back(authority.prepare_compaction(layer));
  }
  movement.publications_.push_back(std::move(publication));
}

void VulkanKvCompactionPublication::validate() const {
  for (const auto &layer : layers_)
    layer.validate();
}
void VulkanKvCompactionPublication::publish(bool refresh_scoped_observation) noexcept {
  for (auto &layer : layers_)
    layer.publish();
  if (active_set_)
    active_set_->placement_facts_changed();
  if (refresh_scoped_observation)
    owner_->refresh_compaction_observation();
}

VulkanKvLayerMovementAuthority &VulkanKvRequestReservation::bind_movement(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    KvPhysicalRepresentation representation) {
  if (!boundary.binds_backend(*this) || !storage_ ||
      config_.storage_layer(layer) != layer || !owns_physical_layer(layer) ||
      boundary.committed_tokens() < 0)
    throw std::invalid_argument(
        "KV movement requires its exact quiescent physical request owner");
  return bind_movement_at_boundary(layer, representation,
                                   boundary.committed_tokens());
}
VulkanKvLayerMovementAuthority &
VulkanKvRequestReservation::bind_movement_at_boundary(
    int layer, KvPhysicalRepresentation representation, int committed_tokens) {
  if (!owns_physical_layer(layer))
    throw std::invalid_argument("KV movement has a foreign physical layer");
  if (movements_.empty())
    movements_.resize(physical_layer_extent_);
  if (config_.physical_layer_residency.empty())
    config_.physical_layer_residency.assign(physical_layer_extent_,
                                            config_.residency);
  const int token_capacity = request_token_capacity(config_.request);
  const int allocation_units = request_page_count(config_.request);
  auto &movement = movements_[layer];
  if (!movement) {
    KvPhysicalPlacementUnitSpec unit;
    unit.identity = {config_.request, 1, static_cast<std::uint64_t>(layer) + 1,
                     1, layer};
    unit.current_domain = KvPageResidencyTier::Gpu;
    unit.representation = representation;
    unit.charge.retained_page_count = allocation_units;
    unit.charge.projected_page_count = allocation_units;
    unit.charge.projected_token_count = committed_tokens;
    unit.charge.resources = storage_->layer_placement_charges(layer);
    for (int semantic = 0; semantic < config_.layer_count; ++semantic)
      if (config_.storage_layer(semantic) == layer)
        unit.consuming_semantic_layers.push_back(semantic);
    if (!token_capacity && !committed_tokens)
      movement = std::make_unique<VulkanKvLayerMovementAuthority>(
          storage_, runtime_, std::move(unit));
    else
      movement = std::make_unique<VulkanKvLayerMovementAuthority>(
          storage_, std::move(unit), token_capacity, committed_tokens);
  } else {
    if (movement->placement_unit().representation != representation)
      throw std::invalid_argument(
          "KV movement representation differs from its retained owner");
    movement->synchronize_extent(token_capacity, committed_tokens);
  }
  return *movement;
}

VulkanKvLayerDemotionRequirements
VulkanKvRequestReservation::layer_demotion_requirements(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    KvPhysicalRepresentation representation) {
  auto required = bind_movement(boundary, layer, representation)
                      .requirements(boundary.committed_tokens());
  const auto staging = execution_.movement_staging_
                           ? execution_.movement_staging_.get()
                           : idle_staging_.get();
  if (staging)
    required.staging_allocation_bytes =
        staging->allocation_requirement(required.staging_payload_bytes).bytes;
  return required;
}
PreparedVulkanKvLayerMovement
VulkanKvRequestReservation::prepare_layer_demotion(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    KvPhysicalRepresentation representation, std::size_t cpu_capacity_bytes,
    std::uint64_t staging_capacity_bytes,
    PreallocatedVulkanKvCpuDestination *destination,
    VulkanKvMovementStaging *maintenance_staging) {
  auto &movement = bind_movement(boundary, layer, representation);
  const auto identity = movement.placement_unit().identity;
  // The registry's exclusive movement owns a wider staging span. Ordinary
  // request movement continues to use its protected per-request lease.
  auto *staging = maintenance_staging;
  if (!staging)
    staging = execution_.movement_staging_ ? execution_.movement_staging_.get()
                                           : idle_staging_.get();
  return movement.prepare_gpu_to_cpu(identity, boundary.committed_tokens(),
                                     cpu_capacity_bytes, staging_capacity_bytes,
                                     staging, destination);
}

std::optional<
    std::vector<VulkanKvRequestReservation::PreallocatedDemotionDestination>>
VulkanKvRequestReservation::prepare_all_cpu_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    VulkanKvCpuDestinationBudget &budget) {
  auto reserved = reserve_all_cpu_destinations(boundary, representation, budget);
  if (!reserved)
    return std::nullopt;
  return materialize_cpu_destinations(boundary, std::move(*reserved));
}

std::optional<VulkanKvRequestReservation::ReservedCpuDestinations>
VulkanKvRequestReservation::reserve_all_cpu_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    VulkanKvCpuDestinationBudget &budget) {
  std::vector<int> layers;
  layers.reserve(physical_layer_extent_);
  for (int layer = 0; layer < physical_layer_extent_; ++layer) {
    if (config_.storage_layer(layer) != layer || !owns_physical_layer(layer) ||
        config_.residency_for_layer(layer) != KvPageResidencyTier::Gpu)
      continue;
    layers.push_back(layer);
  }
  return reserve_cpu_destinations(boundary, representation, layers, &budget);
}

std::shared_ptr<VulkanKvMovementStaging>
VulkanKvRequestReservation::plan_demotion_staging(
    const RequestPagedKvState::PlacementBoundary &boundary,
    const ReservedCpuDestinations &destinations) {
  if (!boundary.binds_backend(*this) || destinations.owner_ != this ||
      destinations.committed_tokens_ != boundary.committed_tokens())
    throw std::invalid_argument("demotion staging has no matching source grant");
  std::size_t payload = 0;
  for (const auto &unit : destinations.units_)
    payload = std::max(payload, layer_movement_payload_bytes(
        boundary, unit.layer, destinations.representation_));
  auto *existing = execution_.movement_staging_
      ? execution_.movement_staging_.get() : idle_staging_.get();
  if (!payload || (existing && !existing->allocation_requirement(payload).bytes))
    return {};
  return VulkanKvMovementStaging::plan_bulk(runtime_, payload);
}

std::optional<
    std::vector<VulkanKvRequestReservation::PreallocatedDemotionDestination>>
VulkanKvRequestReservation::prepare_selected_cpu_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::span<const int> physical_layers,
    VulkanKvCpuDestinationBudget &budget) {
  return prepare_cpu_destinations(boundary, representation, physical_layers,
                                   &budget);
}

std::optional<
    std::vector<VulkanKvRequestReservation::PreallocatedDemotionDestination>>
VulkanKvRequestReservation::prepare_selected_cpu_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::span<const int> physical_layers) {
  return prepare_cpu_destinations(boundary, representation, physical_layers,
                                   cpu_destination_budget_.get());
}

// Eager callers retain their destination-first contract through the same two
// phases used by coordinator funding and worker backing construction.
std::optional<
    std::vector<VulkanKvRequestReservation::PreallocatedDemotionDestination>>
VulkanKvRequestReservation::prepare_cpu_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::span<const int> physical_layers,
    VulkanKvCpuDestinationBudget *budget) {
  auto reserved = reserve_cpu_destinations(boundary, representation,
                                           physical_layers, budget);
  if (!reserved)
    return std::nullopt;
  return materialize_cpu_destinations(boundary, std::move(*reserved));
}

std::optional<VulkanKvRequestReservation::ReservedCpuDestinations>
VulkanKvRequestReservation::reserve_selected_cpu_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::span<const int> physical_layers) {
  return reserve_cpu_destinations(boundary, representation, physical_layers,
                                  cpu_destination_budget_.get());
}

// Transfer the single grant authority as well as its credits. A moved-from
// token must not look like an authorized empty destination set to a worker.
VulkanKvRequestReservation::ReservedCpuDestinations::ReservedCpuDestinations(
    ReservedCpuDestinations &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      committed_tokens_(other.committed_tokens_),
      representation_(other.representation_), units_(std::move(other.units_)) {}

VulkanKvRequestReservation::ReservedCpuDestinations &
VulkanKvRequestReservation::ReservedCpuDestinations::operator=(
    ReservedCpuDestinations &&other) noexcept {
  if (this != &other) {
    units_ = std::move(other.units_);
    owner_ = std::exchange(other.owner_, nullptr);
    committed_tokens_ = other.committed_tokens_;
    representation_ = other.representation_;
  }
  return *this;
}

// O(selected layers + synchronized page metadata), with aggregate credit
// acquisition through the existing host budget. No host payload allocation,
// staging-driver query, data transfer or completion wait occurs in this phase.
std::optional<VulkanKvRequestReservation::ReservedCpuDestinations>
VulkanKvRequestReservation::reserve_cpu_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::span<const int> physical_layers,
    VulkanKvCpuDestinationBudget *budget) {
  if (!boundary.binds_backend(*this))
    throw std::invalid_argument("CPU KV preparation needs request boundary");
  ReservedCpuDestinations result;
  result.owner_ = this;
  result.committed_tokens_ = boundary.committed_tokens();
  result.representation_ = representation;
  result.units_.reserve(physical_layers.size());
  std::vector<std::size_t> bytes;
  bytes.reserve(physical_layers.size());
  std::set<int> seen;
  for (const auto layer : physical_layers) {
    if (layer < 0 || layer >= physical_layer_extent_ ||
        config_.storage_layer(layer) != layer || !owns_physical_layer(layer) ||
        config_.residency_for_layer(layer) != KvPageResidencyTier::Gpu ||
        !seen.insert(layer).second)
      throw std::invalid_argument(
          "CPU KV destination selection is duplicate or foreign");
    const auto unit = bind_movement(boundary, layer, representation).placement_unit();
    const auto required = VulkanKvLayerMovementAuthority::cpu_destination_bytes_for(
        config_, layer, unit.charge.retained_page_count);
    bytes.push_back(required);
    result.units_.push_back({layer, required, unit.identity, {}});
  }
  std::optional<std::vector<VulkanKvCpuDestinationBudget::Lease>> credits;
  if (budget) {
    credits = budget->try_reserve_many(bytes);
    if (!credits)
      return std::nullopt;
  }
  if (credits)
    for (std::size_t index = 0; index < result.units_.size(); ++index)
      result.units_[index].credit = std::move(credits->at(index));
  return result;
}

// The worker constructs every host backing before the first copy. It consumes
// coordinator-granted credits and may report actual allocation failure; it
// neither checks available budget nor chooses a different destination size.
std::vector<VulkanKvRequestReservation::PreallocatedDemotionDestination>
VulkanKvRequestReservation::materialize_cpu_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    ReservedCpuDestinations reserved) {
  if (reserved.owner_ != this || !boundary.binds_backend(*this) ||
      boundary.committed_tokens() != reserved.committed_tokens_)
    throw std::invalid_argument("CPU KV grant has another owner or horizon");
  std::vector<PreallocatedDemotionDestination> destinations;
  destinations.reserve(reserved.units_.size());
  for (auto &unit : reserved.units_) {
    auto &movement = bind_movement(boundary, unit.layer, reserved.representation_);
    destinations.push_back(
        {unit.layer, movement.prepare_cpu_destination(
                         unit.identity, reserved.committed_tokens_, unit.bytes,
                         std::move(unit.credit))});
  }
  return destinations;
}
// Switch one layer's metadata after physical completion. Target publication
// borrows the original worker's settlement so its large owners can retire
// after coordinator acknowledgement; direct callers retain immediate cleanup.
void VulkanKvRequestReservation::publish_layer_demotion(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    SettledVulkanKvLayerMovement &&settled, bool retain_settled_resources) {
  if (!boundary.binds_backend(*this) || layer < 0 ||
      static_cast<std::size_t>(layer) >= movements_.size() ||
      !movements_[layer] || !settled.binds(*movements_[layer]))
    throw std::invalid_argument(
        "KV demotion settlement binds another request or layer");
  log_layer_movement("demote", config_.request.value, layer, settled);
  const auto released =
      layer_storage(layer)->layer_allocation_bytes_by_heap(layer);
  // All fallible validation precedes the canonical provider switch. Future
  // plans observe the new tier through the same reservation-owned config.
  (void)settled.publish_cpu(retain_settled_resources);
  config_.physical_layer_residency[layer] = KvPageResidencyTier::Cpu;
  boundary.publish_physical_residency(*this, layer, KvPageResidencyTier::Cpu);
  observed_cpu_by_layer_[layer].store(1, std::memory_order_release);
  observed_cpu_owned_layers_.fetch_add(1, std::memory_order_release);
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    if (released[heap] > retained_allocation_bytes_by_heap_[heap])
      process_fatal_invariant("KV demotion released unowned heap credit");
    retained_allocation_bytes_by_heap_[heap] -= released[heap];
  }
  if (active_set_)
    active_set_->placement_facts_changed();
}

std::size_t VulkanKvRequestReservation::demote_gpu_layers(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    const std::function<bool()> &cancelled,
    const std::function<void()> &published,
    std::span<const int> physical_layers,
    VulkanKvMovementStaging *maintenance_staging) {
  if (!boundary.binds_backend(*this))
    throw std::invalid_argument("KV demotion requires its placement boundary");
  std::size_t moved = 0;
  for (int layer = 0; layer < physical_layer_extent_; ++layer) {
    if (config_.storage_layer(layer) != layer || !owns_physical_layer(layer) ||
        config_.residency_for_layer(layer) != KvPageResidencyTier::Gpu ||
        (!physical_layers.empty() &&
         std::find(physical_layers.begin(), physical_layers.end(), layer) ==
             physical_layers.end()))
      continue;
    if (cancelled && cancelled())
      return moved;
    const auto required =
        layer_demotion_requirements(boundary, layer, representation);
    auto submitted = prepare_layer_demotion(boundary, layer, representation,
                                            required.cpu_destination_bytes,
                                            required.staging_allocation_bytes,
                                            nullptr, maintenance_staging)
                         .submit();
    if (cancelled && cancelled())
      submitted.request_cancel();
    auto settled = submitted.settle();
    if (settled.cancelled() || (cancelled && cancelled()))
      return moved;
    publish_layer_demotion(boundary, layer, std::move(settled));
    ++moved;
    if (published)
      published();
  }
  return moved;
}

std::optional<std::size_t>
VulkanKvRequestReservation::demote_gpu_layers_preallocated(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    VulkanKvCpuDestinationBudget &budget,
    const QuiescentServiceGate::Exclusive &exclusive,
    const std::function<bool()> &cancelled,
    const std::function<void()> &published) {
  if (!fixed_buffers_ || !exclusive.binds(fixed_buffers_->maintenance_gate()) ||
      !boundary.binds_backend(*this))
    throw std::invalid_argument(
        "idle demotion requires its exclusive registry and request boundary");
  std::optional<std::vector<PreallocatedDemotionDestination>> destinations;
  try {
    destinations =
        prepare_all_cpu_destinations(boundary, representation, budget);
  } catch (const std::bad_alloc &) {
    // No copy has started; every provisional destination releases its budget
    // and GPU placement remains authoritative.
    return std::nullopt;
  }
  if (!destinations)
    return std::nullopt;
  return demote_gpu_layers_with_destinations(boundary, representation,
                                             std::move(*destinations),
                                             exclusive, cancelled, published);
}

std::size_t VulkanKvRequestReservation::demote_gpu_layers_with_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::vector<PreallocatedDemotionDestination> destinations,
    const QuiescentServiceGate::Exclusive &exclusive,
    const std::function<bool()> &cancelled,
    const std::function<void()> &published) {
  if (!fixed_buffers_ || !exclusive.binds(fixed_buffers_->maintenance_gate()) ||
      !boundary.binds_backend(*this))
    throw std::invalid_argument(
        "KV demotion needs its exclusive registry and request boundary");
  return demote_prepared_layers(
      boundary, representation, std::move(destinations), cancelled,
      [&](int layer, SettledVulkanKvLayerMovement settled) {
        publish_layer_demotion(boundary, layer, std::move(settled));
        if (published)
          published();
        return true;
      });
}

std::size_t VulkanKvRequestReservation::demote_gpu_layers_with_destinations(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::vector<PreallocatedDemotionDestination> destinations,
    const QuiescentServiceGate::Work &work,
    const std::function<bool()> &cancelled,
    const std::function<bool(int, SettledVulkanKvLayerMovement)> &publish,
    VulkanKvMovementStaging *maintenance_staging) {
  if (!fixed_buffers_ || !work.binds(fixed_buffers_->maintenance_gate()) ||
      !boundary.binds_backend(*this) || !publish)
    throw std::invalid_argument(
        "target demotion needs its covering work and request boundary");
  return demote_prepared_layers(boundary, representation,
                                std::move(destinations), cancelled, publish,
                                maintenance_staging);
}

// One physical prepare/submit/settle lifecycle serves stopped and target-local
// callers. Publication consumes each settlement before the next layer reuses
// the same staging span. An abandoned settled copy leaves its source intact.
std::size_t VulkanKvRequestReservation::demote_prepared_layers(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::vector<PreallocatedDemotionDestination> destinations,
    const std::function<bool()> &cancelled,
    const std::function<bool(int, SettledVulkanKvLayerMovement)> &publish,
    VulkanKvMovementStaging *maintenance_staging) {
  std::size_t moved = 0;
  for (auto &unit : destinations) {
    if (cancelled && cancelled())
      break;
    const auto required =
        layer_demotion_requirements(boundary, unit.layer, representation);
    auto submitted = prepare_layer_demotion(
                         boundary, unit.layer, representation,
                         required.cpu_destination_bytes,
                         maintenance_staging
                             ? maintenance_staging->allocation_requirement().bytes
                             : required.staging_allocation_bytes,
                         &unit.destination, maintenance_staging)
                         .submit();
    if (cancelled && cancelled())
      submitted.request_cancel();
    auto settled = submitted.settle();
    if (settled.cancelled() || (cancelled && cancelled()))
      break;
    if (!publish(unit.layer, std::move(settled)))
      break;
    ++moved;
  }
  return moved;
}

VulkanKvLayerPromotionRequirements
VulkanKvRequestReservation::layer_promotion_requirements(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    KvPhysicalRepresentation representation, int horizon_tokens,
    std::span<const VulkanKvResidentGrowthInput> resident_units,
    const std::shared_ptr<VulkanKvPageStorage> &destination) {
  auto required =
      bind_movement(boundary, layer, representation)
          .promotion_requirements(boundary.committed_tokens(), horizon_tokens,
                                  resident_units, destination);
  const auto staging = execution_.movement_staging_
                           ? execution_.movement_staging_.get()
                           : idle_staging_.get();
  if (movement_pool_ && staging)
    required.staging_allocation_bytes =
        staging->allocation_requirement(required.staging_payload_bytes).bytes;
  return required;
}
// Source payload and destination feasibility have independent preparation
// lifetimes. Delegate payload pricing without probing any GPU destination.
std::size_t VulkanKvRequestReservation::layer_movement_payload_bytes(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    KvPhysicalRepresentation representation) {
  return bind_movement(boundary, layer, representation)
      .staging_payload_bytes(boundary.committed_tokens());
}

// The movement authority owns destination geometry and allocator selection.
// This seam separates actual range claims from host packing and GPU submission.
VulkanKvLayerMovementAuthority::PromotionDestinationPlan
VulkanKvRequestReservation::project_layer_promotion_destination(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    KvPhysicalRepresentation representation, int horizon_tokens,
    int required_token_end) {
  auto &movement = bind_movement(boundary, layer, representation);
  return movement.project_fixed_promotion_destination(
      movement.placement_unit().identity, boundary.committed_tokens(),
      horizon_tokens, required_token_end);
}

std::shared_ptr<VulkanKvPageStorage>
VulkanKvRequestReservation::reserve_layer_promotion_destination(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    KvPhysicalRepresentation representation, int horizon_tokens,
    bool preserve_predecessor_growth) {
  auto &movement = bind_movement(boundary, layer, representation);
  return movement.reserve_fixed_promotion_destination(
      movement.placement_unit().identity, boundary.committed_tokens(),
      horizon_tokens, preserve_predecessor_growth);
}

PreparedVulkanKvLayerMovement
VulkanKvRequestReservation::prepare_layer_promotion(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    KvPhysicalRepresentation representation, int horizon_tokens,
    std::span<const VulkanKvResidentGrowthInput> resident_units,
    std::uint64_t staging_capacity_bytes, bool preserve_predecessor_growth,
    VulkanKvMovementStaging *maintenance_staging,
    std::shared_ptr<VulkanKvPageStorage> destination) {
  auto &movement = bind_movement(boundary, layer, representation);
  auto *staging = maintenance_staging;
  if (!staging && movement_pool_)
    staging = execution_.movement_staging_ ? execution_.movement_staging_.get()
                                           : idle_staging_.get();
  return movement.prepare_cpu_to_gpu(
      movement.placement_unit().identity, boundary.committed_tokens(),
      horizon_tokens, resident_units, staging_capacity_bytes, staging,
      preserve_predecessor_growth, std::move(destination));
}
// Publish the exact funded GPU destination once. Retained consumed resources
// remain with the calling worker, without preserving source lookup authority.
void VulkanKvRequestReservation::publish_layer_promotion(
    const RequestPagedKvState::PlacementBoundary &boundary, int layer,
    SettledVulkanKvLayerMovement &&settled, bool retain_settled_resources) {
  if (!boundary.binds_backend(*this) || layer < 0 ||
      static_cast<std::size_t>(layer) >= movements_.size() ||
      !movements_[layer] || !settled.binds(*movements_[layer]))
    throw std::invalid_argument(
        "KV promotion settlement binds another request or layer");
  log_layer_movement("promote", config_.request.value, layer, settled);
  // Exact settled movement owns destination publication and source retirement.
  // The request publishes its tier only after that owner accepted the switch.
  const auto storage = settled.publish_gpu(retain_settled_resources);
  const auto added = storage->layer_allocation_bytes_by_heap(layer);
  for (std::size_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    const auto total =
        checked::try_add(retained_allocation_bytes_by_heap_[heap], added[heap]);
    if (!total)
      process_fatal_invariant("KV promotion retained charge overflow");
    retained_allocation_bytes_by_heap_[heap] = total.value();
  }
  config_.physical_layer_residency[layer] = KvPageResidencyTier::Gpu;
  boundary.publish_physical_residency(*this, layer, KvPageResidencyTier::Gpu);
  observed_cpu_by_layer_[layer].store(0, std::memory_order_release);
  observed_cpu_owned_layers_.fetch_sub(1, std::memory_order_release);
  if (active_set_)
    active_set_->placement_facts_changed();
}

VulkanKvRequestReservation::EvacuationObservation
VulkanKvRequestReservation::evacuate_fixed_buffer(
    const RequestPagedKvState::PlacementBoundary &boundary,
    std::uint32_t buffer, KvPhysicalRepresentation representation,
    const std::function<bool()> &cancelled) {
  if (!fixed_buffers_ || !boundary.binds_backend(*this))
    throw std::invalid_argument(
        "fixed evacuation requires its canonical placement boundary");
  EvacuationObservation result;
  const auto stopped = [&] { return cancelled && cancelled(); };
  for (const auto &storage : gpu_storages()) {
    if (stopped())
      return result;
    try {
      auto relocation = storage->prepare_relocation(buffer, boundary.committed_tokens());
      const auto bytes = relocation.copy_bytes();
      if (!relocation.execute_and_publish(cancelled))
        return result;
      result.copied_bytes += bytes;
      // The same movement authority refreshes its page generations and actual
      // compatible-slot charges without changing provider/logical identity.
      for (int layer = 0; layer < physical_layer_extent_; ++layer)
        if (config_.storage_layer(layer) == layer &&
            layer_storage(layer) == storage)
          (void)bind_movement(boundary, layer, representation);
    } catch (const VulkanKvFixedCapacityExceeded &) {
      // No partial destination was published. Demote exactly the complete
      // physical owners that still retain source slots, including aliases.
      for (int layer = 0; layer < physical_layer_extent_; ++layer) {
        if (!storage->layer_uses_buffer(layer, buffer))
          continue;
        if (stopped())
          return result;
        const auto required =
            layer_demotion_requirements(boundary, layer, representation);
        auto submitted =
            prepare_layer_demotion(boundary, layer, representation,
                                   required.cpu_destination_bytes,
                                   required.staging_allocation_bytes)
                .submit();
        if (stopped())
          submitted.request_cancel();
        auto settled = submitted.settle();
        if (settled.cancelled() || stopped())
          return result;
        publish_layer_demotion(boundary, layer, std::move(settled));
        ++result.demoted_layers;
      }
    }
  }
  result.completed = true;
  return result;
}

VulkanKvRequestReservation::PlacementCandidates
VulkanKvRequestReservation::demotion_candidates(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation, int next_token_capacity,
    const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &headroom,
    bool fixed_layout_blocked) {
  if (!boundary.binds_backend(*this))
    throw std::invalid_argument(
        "KV strategy requires its canonical planning boundary");
  PlacementCandidates result;
  if (!boundary.committed_tokens())
    return result;
  PlacementCapacity retained_credit;
  for (int layer = 0; layer < physical_layer_extent_; ++layer) {
    if (config_.storage_layer(layer) != layer || !owns_physical_layer(layer))
      continue;
    auto unit = bind_movement(boundary, layer, representation).placement_unit();
    if (unit.current_domain != KvPageResidencyTier::Gpu)
      continue;
    credit_retained(retained_credit, unit);
    const auto required_pages = std::max(
        request_page_count(config_.request),
        ceil_div_tokens_to_pages(next_token_capacity, config_.tokens_per_page));
    const auto storage = layer_storage(layer);
    set_projected_growth(
        unit, storage->placement_growth_charges(layer, storage->page_count(),
                                                required_pages));
    unit.charge.projected_page_count = required_pages;
    unit.charge.projected_token_count =
        std::max(boundary.committed_tokens(), next_token_capacity);
    result.units.push_back(std::move(unit));
  }
  if (result.units.empty())
    return result;
  auto available = free_placement_capacity(runtime_, fixed_buffers_);
  for (const auto &[resource, credit] : retained_credit)
    add_capacity(available, resource, credit);
  if (!fixed_buffers_)
    for (std::uint32_t heap = 0; heap < headroom.size(); ++heap) {
      auto &capacity = available[{runtime_->runtime_identity(),
                                  runtime_->physical_device_identity(), heap}];
      capacity -= std::min(capacity, headroom[heap]);
    }
  else if (fixed_layout_blocked ||
           std::any_of(headroom.begin(), headroom.end(),
                       [](auto bytes) { return bytes != 0; }))
    for (auto &[resource, capacity] : available)
      capacity = 0;
  result.budgets = placement_budgets(result.units, available);
  return result;
}

VulkanKvRequestReservation::PlacementCandidates
VulkanKvRequestReservation::promotion_candidates(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation, int next_token_capacity) {
  if (!boundary.binds_backend(*this) || next_token_capacity < 0)
    throw std::invalid_argument(
        "KV restoration requires its canonical planning boundary");
  PlacementCandidates result;
  if (!boundary.committed_tokens())
    return result;
  for (int layer = 0; layer < physical_layer_extent_; ++layer) {
    if (config_.storage_layer(layer) != layer || !owns_physical_layer(layer) ||
        config_.is_fixed_cpu_layer(layer) ||
        config_.residency_for_layer(layer) != KvPageResidencyTier::Cpu)
      continue;
    auto unit = bind_movement(boundary, layer, representation).placement_unit();
    auto geometry = config_;
    geometry.physical_layer_residency[layer] = KvPageResidencyTier::Gpu;
    VulkanKvPageStorage projection(runtime_, std::move(geometry), layer,
                                   fixed_buffers_);
    // A restored execution changes the consumer, not the destination geometry
    // owner. Resolve its admitted horizon just as the joint active snapshot
    // does; the CPU source's reserved pages are not a destination price.
    const auto requested_end =
        std::max(boundary.committed_tokens(), next_token_capacity);
    unit.charge.destination_demand = projection.placement_destination_demand(
        layer, requested_end, requested_end, execution_page_limit());
    const auto &required = unit.charge.destination_demand->required;
    unit.charge.resources = required.resources;
    // The source can retain spare pages beyond the resumed child's horizon.
    // Keep the legacy growth projection monotonic, as the active snapshot
    // does; complete destination demand above alone prices the target extent.
    unit.charge.projected_page_count =
        std::max(unit.charge.retained_page_count, required.page_count);
    unit.charge.projected_token_count = required.token_end;
    unit.charge.ordering_token_count = required.token_end;
    result.units.push_back(std::move(unit));
  }
  if (!result.units.empty())
    result.budgets = placement_budgets(
        result.units, free_placement_capacity(runtime_, fixed_buffers_));
  return result;
}

std::shared_ptr<const VulkanKvPhysicalPage>
VulkanKvRequestReservation::PublishedLayer::at(std::size_t index) const {
  if (index >= count_)
    throw std::out_of_range("GPU KV reference exceeds the published layer");
  std::shared_lock lock(*growth_extent_);
  return storage_->page(layer_, static_cast<int>(index));
}

VulkanKvPageStorage::PublishedRun
VulkanKvRequestReservation::PublishedLayer::run_at(std::size_t index) const {
  if (index >= count_)
    throw std::out_of_range("GPU KV run starts outside the published layer");
  std::shared_lock lock(*growth_extent_);
  auto run = storage_->published_run(layer_, static_cast<int>(index));
  run.references = static_cast<int>(std::min(
      static_cast<std::size_t>(run.references), count_ - index));
  return run;
}

VulkanKvPageStorage::PublishedRun
VulkanKvRequestReservation::PublishedLayer::pin_run(std::size_t index,
                                                     std::size_t maximum_references) const {
  if (index >= count_)
    throw std::out_of_range("GPU KV reader starts outside the published layer");
  std::shared_lock lock(*growth_extent_);
  return storage_->pin_published_run(layer_, static_cast<int>(index),
      static_cast<int>(std::min(maximum_references, count_ - index)));
}

std::vector<VulkanKvPageStorage::PublishedRun>
VulkanKvRequestReservation::PublishedLayer::pin_prefix(std::size_t references) const {
  if (references > count_)
    throw std::out_of_range("GPU KV reader prefix exceeds the published layer");
  // O(physical runs), holding only the growth snapshot and each run's
  // allocator pin. No work is submitted and no device completion is awaited.
  std::shared_lock lock(*growth_extent_);
  std::vector<VulkanKvPageStorage::PublishedRun> runs;
  for (std::size_t index = 0; index < references;) {
    auto run = storage_->pin_published_run(
        layer_, static_cast<int>(index), static_cast<int>(references - index));
    if (run.references <= 0)
      process_fatal_invariant("published GPU KV prefix run has no references");
    index += static_cast<std::size_t>(run.references);
    runs.push_back(std::move(run));
  }
  return runs;
}

VulkanKvRequestReservation::PublishedLayer
VulkanKvRequestReservation::published_layer(int layer) const {
  if (!storage_ || released_.load())
    throw std::logic_error("GPU KV reservation was released");
  const auto count = request_page_count(config_.request);
  auto storage = layer_storage(layer);
  if (!storage)
    throw std::logic_error("CPU KV layer cannot supply a GPU interval");
  return {std::move(storage), growth_extent_mutex_, layer,
          static_cast<std::size_t>(count)};
}

bool VulkanKvRequestReservation::has_contiguous_layer_storage(int layer) const {
  return contiguous_layer_page_strides(layer).has_value();
}

std::optional<VulkanKvRequestReservation::StridedOwnerPrefix>
VulkanKvRequestReservation::strided_owner_prefix(int layer) const {
  std::shared_lock lock(*growth_extent_mutex_);
  return strided_owner_prefix_locked(layer);
}

std::optional<VulkanKvRequestReservation::StridedOwnerPrefix>
VulkanKvRequestReservation::strided_owner_prefix_locked(int layer) const {
  const auto token_capacity = request_token_capacity(config_.request);
  if (!token_capacity)
    return std::nullopt;
  const auto storage = layer_storage(layer);
  if (!storage)
    throw std::logic_error("CPU KV layer cannot supply a GPU interval");
  const auto &prefix = storage->strided_prefixes_.at(config_.storage_layer(layer));
  if (!prefix.references)
    return std::nullopt;
  return StridedOwnerPrefix{storage->page(layer, 0), prefix.references, prefix.key_stride,
                            prefix.value_stride, token_capacity};
}

std::optional<VulkanKvRequestReservation::TokenPlaneBinding>
VulkanKvRequestReservation::bind_contiguous_tokens(
    int layer, int begin, int end) const {
  // An authorized predecessor may still build its view while the coordinator
  // appends a successor's pages. Snapshot the prefix and pin its exact runs
  // under the same growth guard. No dispatched work or fence owns this lock.
  std::shared_lock lock(*growth_extent_mutex_);
  const auto prefix = strided_owner_prefix_locked(layer);
  if (!prefix || begin < 0 || begin >= end || end > prefix->published_tokens)
    return std::nullopt;
  const int unit_width = config_.tokens_per_page;
  const auto layout = config_.token_layout(layer);
  const auto allocation_unit = layout.prefix(unit_width);
  const auto last = static_cast<std::size_t>((end - 1) / unit_width);
  if (last >= prefix->references || prefix->key_stride != allocation_unit.keys ||
      prefix->value_stride != allocation_unit.values)
    return std::nullopt;
  const auto offset = layout.prefix(begin);
  const auto extent = layout.prefix(end - begin);
  const auto &origin = *prefix->origin;
  const auto bind = [&](const VulkanDeviceBuffer &buffer, std::size_t origin_offset,
                        std::size_t displacement, std::size_t size) {
    const auto first = checked::try_add(origin_offset, displacement);
    if (!first || first.value() > buffer.size() || size > buffer.size() - first.value())
      throw std::logic_error("contiguous GPU KV token interval exceeds its backing");
    return VulkanBufferSlice{buffer.place(), buffer, first.value(), size};
  };
  TokenPlaneBinding result{
      bind(origin.block->keys, origin.key_offset_bytes, offset.keys, extent.keys),
      bind(origin.block->values, origin.value_offset_bytes, offset.values, extent.values),
      {}};
  const auto storage = layer_storage(layer);
  for (auto index = static_cast<std::size_t>(begin / unit_width); index <= last;) {
    auto run = storage->pin_published_run(
        layer, static_cast<int>(index), static_cast<int>(last - index + 1));
    result.leases.push_back(std::move(run.first));
    index += static_cast<std::size_t>(run.references);
  }
  return result;
}

std::optional<std::pair<std::size_t, std::size_t>>
VulkanKvRequestReservation::contiguous_layer_page_strides(int layer) const {
  const auto prefix = strided_owner_prefix(layer);
  if (!prefix || prefix->references < static_cast<std::size_t>(
          ceil_div_tokens_to_pages(prefix->published_tokens, config_.tokens_per_page)))
    return std::nullopt;
  return std::pair{prefix->key_stride, prefix->value_stride};
}

bool VulkanKvRequestReservation::has_contiguous_token_prefix(
    int layer, int required_token_end) const {
  if (required_token_end <= 0)
    return false;
  const auto prefix = strided_owner_prefix(layer);
  const auto unit = config_.token_layout(layer).prefix(config_.tokens_per_page);
  return prefix && prefix->published_tokens >= required_token_end &&
         prefix->references >= static_cast<std::size_t>(
             ceil_div_tokens_to_pages(required_token_end, config_.tokens_per_page)) &&
         prefix->key_stride == unit.keys && prefix->value_stride == unit.values;
}

std::size_t
VulkanKvRequestReservation::retained_allocation_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto charge : retained_allocation_bytes_by_heap_) {
    const auto next = checked::try_add(total, static_cast<std::size_t>(charge));
    if (!next)
      process_fatal_invariant("request KV retained bytes overflow");
    total = next.value();
  }
  return storage_ && !released_.load() ? total : 0;
}

// The placement lease excludes logical work; the caller has already retired
// command/attention readers. Unpublished horizon leases can then be returned
// without changing any committed page or semantic token extent.
void VulkanKvRequestReservation::detach_execution_resources(
    const RequestPagedKvState::PlacementBoundary &boundary) {
  if (!boundary.binds_backend(*this) || released_.load())
    throw std::invalid_argument(
        "Vulkan execution detachment requires its KV boundary");
  if (fixed_buffers_) {
    for (int layer = 0; layer < physical_layer_extent_; ++layer) {
      if (config_.storage_layer(layer) != layer ||
          !owns_physical_layer(layer) ||
          config_.residency_for_layer(layer) != KvPageResidencyTier::Gpu)
        continue;
      layer_storage(layer)->clear_fixed_horizon(layer);
    }
  }
  for (std::size_t layer = 0; layer < movements_.size(); ++layer) {
    if (config_.storage_layer(static_cast<int>(layer)) ==
            static_cast<int>(layer) &&
        movements_[layer]) {
      auto &movement = bind_movement_at_boundary(
          layer, movements_[layer]->placement_unit().representation,
          boundary.committed_tokens());
      movement.release_growth_projection();
    }
  }
  execution_ = {};
  planned_token_end_ = boundary.committed_tokens();
}

// Resume may bind a new execution plan around existing KV only at the same
// quiescent boundary used by placement, after the former plan was detached.
void VulkanKvRequestReservation::rebind_execution_resources(
    const RequestPagedKvState::PlacementBoundary &boundary,
    std::size_t maximum_attention_buffer_bytes,
    const VulkanBufferAllocationRequirement &maximum_attention_requirement,
    std::span<const VulkanBufferAllocationRequirement> backend_requirements,
    int maximum_movable_tokens, std::size_t maximum_attention_pages) {
  auto prepared = prepare_execution_resources(
      boundary, maximum_attention_buffer_bytes, maximum_attention_requirement,
      backend_requirements, maximum_movable_tokens, maximum_attention_pages);
  std::move(prepared).publish(boundary);
}

void VulkanKvRequestReservation::bind_complete_request_allocation_requirements(
    std::size_t maximum_attention_buffer_bytes,
    const VulkanBufferAllocationRequirement &maximum_attention_requirement,
    std::span<const VulkanBufferAllocationRequirement> backend_requirements,
    int maximum_movable_tokens, std::size_t maximum_attention_pages) {
  if (!storage_ || storage_->page_count() != 0)
    throw std::invalid_argument("cold Vulkan execution binding already has KV");
  execution_ = prepare_execution_requirements(
      maximum_attention_buffer_bytes, maximum_attention_requirement,
      backend_requirements, maximum_movable_tokens, maximum_attention_pages);
}

VulkanBufferAllocationRequirement
VulkanKvRequestReservation::attention_allocation_requirement(
    std::size_t buffer_bytes) const {
  if (!buffer_bytes || uses_shared_attention_workspace())
    return {};
  constexpr auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                         vk::BufferUsageFlagBits::eTransferSrc |
                         vk::BufferUsageFlagBits::eTransferDst;
  return runtime_->buffer_allocation_requirement(buffer_bytes, usage);
}

bool VulkanKvRequestReservation::valid_attention_allocation_requirement(
    std::size_t buffer_bytes,
    const VulkanBufferAllocationRequirement &requirement) const noexcept {
  if (!buffer_bytes || (uses_shared_attention_workspace() && !requirement.bytes))
    return !requirement.bytes;
  return buffer_bytes <= requirement.bytes &&
         requirement.heap_index < VK_MAX_MEMORY_HEAPS &&
         requirement.heap_capacity_bytes;
}

// Both cold admission and settled resume use this single plan/materialization
// owner. An existing live plan cannot be replaced before explicit detachment.
VulkanKvRequestReservation::ExecutionResources
VulkanKvRequestReservation::prepare_execution_requirements(
    std::size_t maximum_attention_buffer_bytes,
    const VulkanBufferAllocationRequirement &maximum_attention_requirement,
    std::span<const VulkanBufferAllocationRequirement> backend_requirements,
    int maximum_movable_tokens, std::size_t maximum_attention_pages) {
  if (!storage_ || released_.load() ||
      execution_.attention_workspace_reservation_ ||
      execution_.complete_request_requirements_bound_ ||
      !valid_attention_allocation_requirement(
          maximum_attention_buffer_bytes, maximum_attention_requirement))
    throw std::invalid_argument(
        "invalid complete Vulkan request allocation requirements");
  if (maximum_movable_tokens < 0)
    throw std::invalid_argument("invalid demotion staging token bound");
  auto staging =
      maximum_movable_tokens
          ? std::make_unique<VulkanKvMovementStaging>(
                runtime_, config_, maximum_movable_tokens, movement_pool_)
          : nullptr;
  auto complete = execution_.complete_non_kv_bytes_by_heap_;
  const auto add = [&](const VulkanBufferAllocationRequirement &requirement) {
    if (!requirement.bytes)
      return; // An initialized backing owns this physical charge already.
    if (requirement.heap_index >= VK_MAX_MEMORY_HEAPS ||
        !requirement.heap_capacity_bytes)
      throw std::invalid_argument(
          "invalid complete Vulkan request allocation requirement");
    const auto next =
        checked::try_add(complete[requirement.heap_index], requirement.bytes);
    if (!next)
      throw std::length_error(
          "complete Vulkan request allocation requirement overflows");
    complete[requirement.heap_index] = next.value();
  };
  if (staging && staging->allocation_requirement().device_local)
    add(staging->allocation_requirement());
  if (maximum_attention_buffer_bytes && !uses_initialized_attention_workspace())
    add(maximum_attention_requirement);
  for (const auto &requirement : backend_requirements)
    add(requirement);
  ExecutionResources result;
  result.maximum_attention_workspace_buffer_bytes_ =
      maximum_attention_buffer_bytes;
  if (maximum_attention_buffer_bytes)
    result.maximum_attention_workspace_requirement_ =
        maximum_attention_requirement;
  result.complete_non_kv_bytes_by_heap_ = complete;
  result.complete_request_requirements_bound_ = true;
  result.movement_staging_ = std::move(staging);
  result.maximum_attention_pages_ = maximum_attention_pages;
  return result;
}

VulkanKvRequestReservation::PreparedExecutionResources::
    PreparedExecutionResources(VulkanKvRequestReservation &owner,
                               ExecutionResources resources)
    : owner_(&owner),
      resources_(std::make_shared<ExecutionResources>(std::move(resources))) {}

VulkanKvRequestReservation::ExecutionResources &
VulkanKvRequestReservation::PreparedExecutionResources::resources() const {
  if (!resources_ || !resources_->complete_request_requirements_bound_)
    throw std::logic_error("prepared Vulkan execution resources were consumed");
  return *resources_;
}

VulkanKvRequestReservation::PreparedExecutionResources
VulkanKvRequestReservation::prepare_execution_resources(
    const RequestPagedKvState::PlacementBoundary &boundary,
    std::size_t maximum_attention_buffer_bytes,
    const VulkanBufferAllocationRequirement &maximum_attention_requirement,
    std::span<const VulkanBufferAllocationRequirement> backend_requirements,
    int maximum_movable_tokens, std::size_t maximum_attention_pages) {
  if (!boundary.binds_backend(*this))
    throw std::invalid_argument(
        "private Vulkan execution plan requires its KV boundary");
  return PreparedExecutionResources(
      *this, prepare_execution_requirements(
                 maximum_attention_buffer_bytes, maximum_attention_requirement,
                 backend_requirements, maximum_movable_tokens,
                 maximum_attention_pages));
}

VulkanRequestCapacityReservationStatus VulkanKvRequestReservation::
    PreparedExecutionResources::reserve_movement_staging() {
  return owner_->reserve_movement_staging(resources());
}

VulkanRequestCapacityReservationStatus
VulkanKvRequestReservation::PreparedExecutionResources::
    reserve_attention_workspace(bool defer_initialized_acquisition) {
  auto &candidate = resources();
  return owner_->reserve_attention_workspace(
      candidate, candidate.maximum_attention_workspace_buffer_bytes_,
      candidate.maximum_attention_workspace_requirement_.value_or(
          VulkanBufferAllocationRequirement{}),
      defer_initialized_acquisition, resources_);
}

VulkanRequestCapacityReservationStatus
VulkanKvRequestReservation::PreparedExecutionResources::
    classify_failed_request_allocation() const noexcept {
  if (!resources_ || !resources_->complete_request_requirements_bound_)
    process_fatal_invariant(
        "private execution allocation classification lost its plan");
  return owner_->classify_complete_requirement(
      owner_->retained_allocation_bytes_by_heap_, *resources_);
}

VulkanKvRequestReservation::AttentionWorkspaceResize
VulkanKvRequestReservation::PreparedExecutionResources::
    attention_workspace_plan(
        std::size_t bytes, const VulkanBufferAllocationRequirement &requirement,
        std::size_t preferred_bytes) const {
  (void)resources();
  AttentionWorkspaceResize plan{
      owner_, bytes, requirement, {}, preferred_bytes};
  plan.prepared_execution_ = resources_;
  plan.prepared_owner_ = owner_;
  return plan;
}


// The placement owner serializes this exact handoff. All potentially fallible
// allocations belong to preparation, including table and generation wrappers.
void VulkanKvRequestReservation::PreparedExecutionResources::publish(
    const RequestPagedKvState::PlacementBoundary &boundary) && noexcept {
  if (!resources_ || !resources_->complete_request_requirements_bound_ ||
      !boundary.binds_backend(*owner_) || owner_->released_.load() ||
      owner_->execution_.complete_request_requirements_bound_ ||
      owner_->execution_.attention_workspace_reservation_)
    process_fatal_invariant(
        "private execution publication lost its stopped owner");
  if (resources_->private_attention_dedicated_)
    resources_->private_attention_dedicated_->enable_release_notification();
  if (resources_->private_attention_shared_)
    resources_->private_attention_shared_->enable_release_notification();
  resources_->private_attention_dedicated_.reset();
  resources_->private_attention_shared_.reset();
  owner_->execution_ = std::move(*resources_);
  *resources_ =
      {}; // Outstanding private plans must not target a consumed payload.
  resources_.reset();
}

VulkanKvRequestReservation::ExecutionResources &
VulkanKvRequestReservation::attention_workspace_execution(
    const AttentionWorkspaceResize &plan) {
  if (!plan.reservation)
    throw std::invalid_argument("attention workspace plan has no reservation");
  if (plan.prepared_execution_ && plan.prepared_owner_ != plan.reservation)
    throw std::invalid_argument(
        "private attention plan names another reservation");
  return plan.prepared_execution_ ? *plan.prepared_execution_
                                  : plan.reservation->execution_;
}

VulkanRequestCapacityReservationStatus
VulkanKvRequestReservation::reserve_movement_staging() {
  return reserve_movement_staging(execution_);
}

VulkanRequestCapacityReservationStatus
VulkanKvRequestReservation::reserve_movement_staging(
    ExecutionResources &resources) {
  if (!resources.complete_request_requirements_bound_ ||
      !resources.movement_staging_)
    throw std::logic_error("request has no movement staging plan");
  if (resources.movement_staging_->try_reserve())
    return VulkanRequestCapacityReservationStatus::Reserved;
  return classify_complete_requirement(retained_allocation_bytes_by_heap_,
                                       resources);
}

VulkanRequestCapacityReservationStatus
VulkanKvRequestReservation::classify_complete_requirement(
    const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &retained_kv_bytes)
    const noexcept {
  return classify_complete_requirement(retained_kv_bytes, execution_);
}

VulkanRequestCapacityReservationStatus
VulkanKvRequestReservation::classify_complete_requirement(
    const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &retained_kv_bytes,
    const ExecutionResources &resources) const noexcept {
  auto complete = retained_kv_bytes;
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
    const auto next = checked::try_add(complete[heap],
                                       encoded_status_charge_[heap]);
    if (!next)
      return VulkanRequestCapacityReservationStatus::
          PermanentCapacityExceeded;
    complete[heap] = next.value();
  }
  // Fixed pool allocations remain live across every request and role change.
  // Their physical charge is owned by the registry, never by a page lease.
  if (fixed_buffers_)
    for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
      const auto next =
          checked::try_add(complete[heap], additional_fixed_charge_[heap]);
      if (!next)
        return VulkanRequestCapacityReservationStatus::
            PermanentCapacityExceeded;
      complete[heap] = next.value();
    }

  if (resources.complete_request_requirements_bound_) {
    for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap) {
      const auto next = checked::try_add(
          complete[heap], resources.complete_non_kv_bytes_by_heap_[heap]);
      if (!next)
        return VulkanRequestCapacityReservationStatus::
            PermanentCapacityExceeded;
      complete[heap] = next.value();
    }
  } else if (resources.attention_workspace_reservation_) {
    const auto heap = resources.attention_workspace_reservation_->heap_index();
    if (heap >= VK_MAX_MEMORY_HEAPS)
      return VulkanRequestCapacityReservationStatus::PermanentCapacityExceeded;
    const auto next = checked::try_add(
        complete[heap], resources.attention_workspace_reservation_->bytes());
    if (!next)
      return VulkanRequestCapacityReservationStatus::PermanentCapacityExceeded;
    complete[heap] = next.value();
  }
  for (std::uint32_t heap = 0; heap < VK_MAX_MEMORY_HEAPS; ++heap)
    if (complete[heap] &&
        !capacity_baseline_.intrinsically_fits(heap, complete[heap], 0))
      return VulkanRequestCapacityReservationStatus::PermanentCapacityExceeded;
  return VulkanRequestCapacityReservationStatus::TransientCapacityExceeded;
}

VulkanRequestCapacityReservationStatus
VulkanKvRequestReservation::reserve_attention_workspace(
    std::size_t maximum_buffer_bytes,
    const VulkanBufferAllocationRequirement &maximum_requirement,
    bool defer_initialized_acquisition) {
  return reserve_attention_workspace(execution_, maximum_buffer_bytes,
                                     maximum_requirement,
                                     defer_initialized_acquisition, {});
}

VulkanRequestCapacityReservationStatus
VulkanKvRequestReservation::reserve_attention_workspace(
    ExecutionResources &resources, std::size_t maximum_buffer_bytes,
    const VulkanBufferAllocationRequirement &maximum_requirement,
    bool defer_initialized_acquisition,
    const std::shared_ptr<ExecutionResources> &private_resources) {
  if (!maximum_buffer_bytes && !maximum_requirement.bytes &&
      resources.complete_request_requirements_bound_ &&
      !resources.maximum_attention_workspace_buffer_bytes_) {
    resources.attention_workspace_materialized_ = true;
    return VulkanRequestCapacityReservationStatus::Reserved;
  }
  if (resources.complete_request_requirements_bound_ &&
      (!resources.maximum_attention_workspace_requirement_ ||
       maximum_buffer_bytes !=
           resources.maximum_attention_workspace_buffer_bytes_ ||
       maximum_requirement.bytes !=
           resources.maximum_attention_workspace_requirement_->bytes ||
       maximum_requirement.heap_index !=
           resources.maximum_attention_workspace_requirement_->heap_index ||
       maximum_requirement.heap_capacity_bytes !=
           resources.maximum_attention_workspace_requirement_
               ->heap_capacity_bytes ||
       maximum_requirement.device_local !=
           resources.maximum_attention_workspace_requirement_->device_local))
    throw std::invalid_argument(
        "Vulkan attention workspace differs from complete request plan");
  if (uses_initialized_attention_workspace()) {
    if (attention_pool_ &&
        maximum_buffer_bytes > attention_pool_->backing(0).size())
      return VulkanRequestCapacityReservationStatus::PermanentCapacityExceeded;
    // Shared serving binds a provisional shape before the coordinator knows
    // the actual cohort rows. Admission owns no range: validate physical fit
    // only when that exact execution extent is claimed. Dedicated pools still
    // validate their fixed backing above; eager callers retain their contract.
    if (defer_initialized_acquisition)
      return VulkanRequestCapacityReservationStatus::Reserved;
    if (workspace_source_ == AttentionWorkspaceSource::SharedKvPages &&
        !fixed_buffers_->workspace_fits_empty(
            maximum_buffer_bytes,
            attention_workspace_alignment()))
      return VulkanRequestCapacityReservationStatus::PermanentCapacityExceeded;
    if (private_resources) {
      AttentionWorkspaceResize plan{this, maximum_buffer_bytes,
                                    maximum_requirement};
      plan.prepared_execution_ = private_resources;
      plan.prepared_owner_ = this;
      auto group = try_prepare_initialized_resources({&plan, 1});
      if (!group)
        return VulkanRequestCapacityReservationStatus::
            TransientCapacityExceeded;
      std::move(*group).publish();
    } else if (!try_resize_attention_workspace(maximum_buffer_bytes,
                                               maximum_requirement)) {
      return VulkanRequestCapacityReservationStatus::TransientCapacityExceeded;
    }
    prepare_attention_workspace(resources);
    return VulkanRequestCapacityReservationStatus::Reserved;
  }
  auto future = runtime_->try_reserve_device_local_future_bytes(
      maximum_requirement.bytes, maximum_requirement.heap_index);
  if (!future) {
    if (maximum_requirement.heap_index >= VK_MAX_MEMORY_HEAPS)
      throw std::invalid_argument("GPU attention workspace heap is invalid");
    if (resources.complete_request_requirements_bound_)
      return classify_complete_requirement(retained_allocation_bytes_by_heap_,
                                           resources);
    auto prospective = retained_allocation_bytes_by_heap_;
    const auto total = checked::try_add(
        prospective[maximum_requirement.heap_index], maximum_requirement.bytes);
    if (!total)
      return VulkanRequestCapacityReservationStatus::PermanentCapacityExceeded;
    prospective[maximum_requirement.heap_index] = total.value();
    return classify_complete_requirement(prospective, resources);
  }
  retain_attention_workspace_reservation(
      resources, std::move(*future), maximum_buffer_bytes, maximum_requirement);
  try {
    prepare_attention_workspace(resources);
  } catch (const vk::OutOfDeviceMemoryError &) {
    return classify_complete_requirement(retained_allocation_bytes_by_heap_,
                                         resources);
  }
  return VulkanRequestCapacityReservationStatus::Reserved;
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
VulkanKvRequestReservation::attention_workspace_growth_requirement(
    const VulkanBufferAllocationRequirement &requirement) const {
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> growth{};
  if (uses_initialized_attention_workspace())
    return growth;
  if (!requirement.bytes)
    return growth;
  if (requirement.heap_index >= VK_MAX_MEMORY_HEAPS)
    throw std::invalid_argument("invalid attention workspace heap");
  const auto retained =
      execution_.attention_workspace_reservation_ &&
              execution_.attention_workspace_reservation_->heap_index() ==
                  requirement.heap_index
          ? execution_.attention_workspace_reservation_->bytes()
          : 0;
  growth[requirement.heap_index] =
      requirement.bytes - std::min(requirement.bytes, retained);
  return growth;
}

std::vector<std::weak_ptr<TensorStorage>>
VulkanKvRequestReservation::retire_prefill_attention_workspace() {
  if (!uses_initialized_attention_workspace() || !execution_.track_prefill_attention_)
    return {};
  // Only the coordinator calls this after the final all-layer prefill boundary.
  // Earlier GPU readers keep their own references; no wait or physical free.
  execution_.track_prefill_attention_ = false;
  (void)try_resize_attention_workspace(0, {});
  execution_.attention_workspace_materialized_ = false;
  return std::move(execution_.prefill_attention_generations_);
}

RequestPagedKvConfig VulkanKvRequestReservation::projected_config(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::span<const KvPhysicalPlacementDecision> target) {
  for (int layer = 0; layer < physical_layer_extent_; ++layer)
    if (config_.storage_layer(layer) == layer && owns_physical_layer(layer))
      (void)bind_movement(boundary, layer, representation);
  return project_config_value(target);
}

RequestPagedKvConfig VulkanKvRequestReservation::projected_config(
    const std::shared_lock<std::shared_mutex> &placement,
    std::span<const KvPhysicalPlacementDecision> target) const {
  if (!placement.owns_lock() || placement.mutex() != &placement_mutex_)
    throw std::invalid_argument("KV projection needs its placement read lease");
  return project_config_value(target);
}

// Both stopped and live projections share identity matching and alias geometry.
// O(L+T) metadata for L physical layers/T selected units; no mutation or GPU
// wait. Read each matching identity without copying its charge vectors.
RequestPagedKvConfig VulkanKvRequestReservation::project_config_value(
    std::span<const KvPhysicalPlacementDecision> target) const {
  auto result = config_;
  if (result.physical_layer_residency.empty())
    result.physical_layer_residency.assign(result.physical_layer_count(),
                                           result.residency);
  for (const auto &selected : target) {
    if (selected.identity.request != config_.request)
      continue;
    const int layer = selected.identity.storage_layer;
    if (layer < 0 || layer >= result.physical_layer_count() ||
        result.storage_layer(layer) != layer || !owns_physical_layer(layer))
      continue;
    if (static_cast<std::size_t>(layer) >= movements_.size() || !movements_[layer])
      continue; // No selected movement identity exists for an untouched owner.
    if (selected.identity == movements_[layer]->placement_identity())
      result.physical_layer_residency[layer] = selected.domain;
  }
  return result;
}

// Preserve the initialized pool's existing suballocation convention. This is
// an allocation-owner result, not a Vulkan feature or model-admission gate.
std::size_t VulkanKvRequestReservation::attention_workspace_alignment() const noexcept {
  return attention_workspace_alignment(*runtime_);
}

std::size_t VulkanKvRequestReservation::attention_workspace_alignment(
    const VulkanRuntime &runtime) noexcept {
  constexpr std::size_t kInitializedAttentionWorkspaceAlignment = 256;
  return std::max(kInitializedAttentionWorkspaceAlignment,
                 runtime.capability_snapshot().min_storage_buffer_offset_alignment);
}

bool VulkanKvRequestReservation::AttentionWorkspaceResize::needs_attention_range(
    std::size_t covered_bytes) const {
  if (buffer_bytes <= covered_bytes || funded_workspace)
    return false;
  const auto &previous = attention_workspace_execution(*this).prepared_attention_workspace_storage_;
  return !previous || previous->capacity_bytes() < buffer_bytes;
}

std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement>
VulkanKvRequestReservation::attention_workspace_requirements(
    std::span<const AttentionWorkspaceResize> plans,
    std::size_t stopped_live_plans) {
  std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement> result;
  result.reserve(plans.size());
  for (const auto &plan : plans) {
    // The stopped coordinator may resize exclusively owned scratch. A
    // detached reader generation remains an ordinary movable workspace.
    std::vector<VulkanKvFixedBufferRegistry::WorkspaceLease> superseded;
    if (result.size() < stopped_live_plans) {
      const auto &old =
          attention_workspace_execution(plan).prepared_attention_workspace_storage_;
      if (old && old.use_count() == 1 && old->capacity_bytes() != plan.buffer_bytes)
        superseded = plan.reservation->storage_->fixed_buffers()->retain_workspace_sources(
            std::array<std::shared_ptr<const void>, 1>{old});
    }
    result.push_back({plan.buffer_bytes, plan.reservation->attention_workspace_alignment(),
        VulkanKvFixedBufferRegistry::WorkspaceAddress::Relocatable,
        {plan.reservation->config_.request, VulkanKvWorkspacePurpose::Attention},
        plan.reservation->storage_->allocation_accounting(),
        std::move(superseded)});
  }
  return result;
}

// Stage new ranges before publishing any of them. The owning coordinator or
// planner serializes reservations; pool locks only protect individual range maps.
// Validate the complete owner set before changing or claiming any range.
void VulkanKvRequestReservation::validate_initialized_attention_workspace_plans(
    std::span<const AttentionWorkspaceResize> plans) {
  for (std::size_t index = 0; index < plans.size(); ++index) {
    const auto &plan = plans[index];
    const auto *owner = plan.reservation;
    if (!owner || !owner->uses_initialized_attention_workspace() ||
        !attention_workspace_execution(plan)
             .complete_request_requirements_bound_ ||
        !owner->valid_attention_allocation_requirement(
            plan.buffer_bytes, plan.requirement))
      throw std::invalid_argument("invalid initialized attention workspace plan");
    // An exact layout may prepare its own unpublished request lease. A
    // published registry lease can also be adopted through the existing path.
    if (plan.funded_workspace &&
        (owner->workspace_source_ != AttentionWorkspaceSource::SharedKvPages ||
         (!plan.funded_workspace->belongs_to(*owner->fixed_buffers_) &&
          !plan.funded_workspace->matches_attention_owner(
              *owner->fixed_buffers_, owner->config_.request)) ||
         !plan.buffer_bytes || plan.funded_workspace->size() < plan.buffer_bytes))
      throw std::invalid_argument("joint attention workspace does not match its reservation");
    for (std::size_t previous = 0; previous < index; ++previous)
      if (plans[previous].reservation == owner)
        process_fatal_invariant("duplicate grouped attention reservation");
    if (owner->attention_pool_ &&
        plan.buffer_bytes > owner->attention_pool_->backing(0).size())
      throw std::length_error(
          "initialized GPU attention workspace exceeds backing capacity: "
          "requested_bytes=" + std::to_string(plan.buffer_bytes) +
          " backing_bytes=" +
          std::to_string(owner->attention_pool_->backing(0).size()));
  }
}

// Acquire the whole private group before allocating its publication metadata.
// Failure or abandonment changes no execution binding on any participant.
std::optional<VulkanKvRequestReservation::PreparedInitializedAttentionWorkspaces>
VulkanKvRequestReservation::try_prepare_initialized_resources(
    std::span<const AttentionWorkspaceResize> plans,
    const AttentionWorkspaceResize **refused,
    std::span<const VulkanKvCompactionDemand> new_kv) {
  return prepare_initialized_resources(plans, refused, nullptr, {}, new_kv);
}

std::optional<VulkanKvRequestReservation::PreparedInitializedAttentionWorkspaces>
VulkanKvRequestReservation::prepare_initialized_resources(
    std::span<const AttentionWorkspaceResize> plans,
    const AttentionWorkspaceResize **refused,
    const AttentionWorkspaceResize *scoped_plan,
    const std::shared_ptr<TensorStorage> &scoped_workspace,
    std::span<const VulkanKvCompactionDemand> new_kv) {
  if (refused)
    *refused = nullptr;
  validate_initialized_attention_workspace_plans(plans);
  using Group = PreparedInitializedAttentionWorkspaces;
  std::vector<Group::Entry> entries;
  entries.reserve(plans.size());
  for (const auto &plan : plans) {
    Group::Entry entry;
    entry.plan = plan;
    entry.previous = attention_workspace_execution(plan)
                         .prepared_attention_workspace_storage_;
    entry.track_prefill =
        attention_workspace_execution(plan).track_prefill_attention_;
    entries.push_back(std::move(entry));
  }
  // Resolve existing bindings once for this grouped attempt. The producer
  // owns request-private bindings; the published execution root is retained
  // through the same covering Work. A different preference changes only the
  // new range geometry, never this selected old binding.
  for (std::size_t index = 0; index < entries.size(); ++index) {
    auto &entry = entries[index];
    const auto &plan = entry.plan;
    if (!plan.buffer_bytes)
      continue;
    if (&plans[index] == scoped_plan)
      entry.candidate = scoped_workspace;
    else if (plan.funded_workspace)
      entry.candidate = plan.funded_workspace->storage();
    else {
      entry.execution_workspace = plan.reservation->execution_attention_workspace(plan.buffer_bytes);
      if (!entry.execution_workspace && entry.previous &&
          entry.previous->capacity_bytes() >= plan.buffer_bytes)
        entry.candidate = entry.previous;
    }
  }
  VulkanRuntime *preferred_workspace_runtime = nullptr;
  const auto acquire_group = [&](bool prefer_spare) {
    using Registry = VulkanKvFixedBufferRegistry;
    struct Batch {
      std::shared_ptr<Registry> registry;
      std::vector<VulkanKvCompactionDemand> kv;
      std::vector<Registry::WorkspaceRequirement> workspace;
      std::vector<std::size_t> entries;
      std::optional<Registry::AllocationGrant> grant;
    };
    std::map<const Registry *, Batch> batches;
    const auto batch_for = [&](const std::shared_ptr<Registry> &registry) -> Batch & {
      auto &batch = batches[registry.get()];
      batch.registry = registry;
      return batch;
    };
    for (const auto &demand : new_kv) {
      if (!demand.storage || !demand.storage->fixed_buffers())
        throw std::invalid_argument("initialized request range has no KV registry");
      batch_for(demand.storage->fixed_buffers()).kv.push_back(demand);
    }
    if (refused)
      *refused = nullptr;
    for (std::size_t index = 0; index < entries.size(); ++index) {
      auto &entry = entries[index];
      const auto &plan = entry.plan;
      auto &owner = *plan.reservation;
      if (!plan.buffer_bytes || entry.candidate || entry.execution_workspace)
        continue;
      const auto alignment = owner.attention_workspace_alignment();
      if (owner.attention_pool_) {
        // A dedicated initialized backing has a different physical owner.
        // Keep its tentative lease alongside the shared registry grants; no
        // partial group is published if any other participant cannot fit.
        entry.dedicated = owner.attention_pool_->try_acquire(
            0, plan.buffer_bytes, alignment,
            VulkanInitializedBufferPool::RangeKind::Used, false);
        if (!entry.dedicated) {
          if (refused) *refused = &plans[index];
          return false;
        }
        continue;
      }
      const bool take_spare = prefer_spare && plan.preferred_bytes > plan.buffer_bytes;
      if (take_spare)
        preferred_workspace_runtime = owner.runtime_.get();
      auto &batch = batch_for(owner.fixed_buffers_);
      batch.entries.push_back(index);
      batch.workspace.push_back({take_spare ? plan.preferred_bytes : plan.buffer_bytes,
          alignment, Registry::WorkspaceAddress::Relocatable,
          {owner.config_.request, VulkanKvWorkspacePurpose::Attention},
          owner.storage_->allocation_accounting()});
    }
    // Each registry packs KV and attention together once. Retain all exact
    // grants before publishing any device; no per-layer exception retry or
    // independent attention allocation can consume a sibling's capacity.
    for (auto &[_, batch] : batches) {
      auto grant = batch.registry->try_reserve_allocations(batch.kv, batch.workspace);
      if (!grant) {
        if (refused && !batch.entries.empty())
          *refused = &plans[batch.entries.front()];
        return false;
      }
      batch.grant.emplace(std::move(*grant));
    }
    for (auto &[_, batch] : batches) {
      auto ranges = std::move(*batch.grant).publish();
      if (ranges.size() != batch.entries.size())
        process_fatal_invariant("initialized request grant omitted a workspace");
      for (std::size_t index = 0; index < ranges.size(); ++index)
        entries[batch.entries[index]].shared.emplace(std::move(ranges[index]));
    }
    return true;
  };
  const bool use_required_ranges = !acquire_group(true);
  if (use_required_ranges) {
    if (!preferred_workspace_runtime)
      return std::nullopt; // Exact demand was already tried.
    for (auto &entry : entries) {
      entry.dedicated.reset();
      entry.shared.reset();
    }
    if (!acquire_group(false))
      return std::nullopt;
  }
  // TensorStorage construction and weak-generation vector growth can fail.
  // Do both while every candidate remains private, never during publication.
  for (auto &entry : entries) {
    const auto &owner = *entry.plan.reservation;
    if (entry.dedicated)
      entry.candidate = TensorStorage::make_vulkan(
          owner.runtime_->place(), TensorMemoryKind::GpuDeviceLocal,
          *entry.dedicated);
    if (entry.shared)
      entry.candidate = entry.shared->storage();
    if (entry.candidate && entry.track_prefill &&
        entry.candidate != entry.previous) {
      entry.generations = attention_workspace_execution(entry.plan)
                              .prefill_attention_generations_;
      std::erase_if(entry.generations,
                    [](const auto &old) { return old.expired(); });
      entry.generations.emplace_back(entry.candidate);
      entry.replace_generations = true;
    }
  }
  if (use_required_ranges)
    preferred_workspace_runtime->report_feature_fallback(
        "attention workspace lookahead", "preferred ranges could not be funded",
        "required ranges");
  return Group(std::move(entries));
}

std::optional<VulkanKvRequestReservation::ScopedAttentionRepair>
VulkanKvRequestReservation::try_prepare_scoped_attention_repair(
    const QuiescentServiceGate::Work &work,
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation,
    std::span<const AttentionWorkspaceResize> plans,
    const AttentionWorkspaceResize &selected, std::string &refusal,
    std::span<const int> retiring_layers) {
  refusal.clear();
  if (!selected.reservation || !boundary.binds_backend(*selected.reservation) ||
      !selected.reservation->uses_shared_attention_workspace() ||
      selected.funded_workspace || !selected.buffer_bytes ||
      std::ranges::none_of(plans, [&](const auto &plan) { return &plan == &selected; })) {
    refusal = "scope_has_no_exact_shared_owner";
    return std::nullopt;
  }
  auto &owner = *selected.reservation;
  auto placement = owner.try_lock_placement();
  if (!placement.owns_lock()) {
    refusal = "scope_placement_busy";
    return std::nullopt;
  }
  std::vector<VulkanKvCompactionDemand> demands;
  owner.append_compaction_demands(boundary, representation, demands);
  VulkanKvFixedBufferRegistry::CompactionLayout layout;
  layout.owner_ = owner.fixed_buffers_;
  layout.layers_ = layout.owner_->capture_compaction_layers(demands);
  owner.bind_compaction_source_prefixes(boundary, layout);
  std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> retiring;
  if (!retiring_layers.empty()) {
    const auto survivors = std::stable_partition(
        layout.layers_.begin(), layout.layers_.end(), [&](const auto &layer) {
          return std::ranges::find(retiring_layers, layer.storage_layer) ==
                 retiring_layers.end();
        });
    retiring.assign(std::make_move_iterator(survivors),
                    std::make_move_iterator(layout.layers_.end()));
    layout.layers_.erase(survivors, layout.layers_.end());
    if (retiring.size() != retiring_layers.size())
      throw std::invalid_argument("scoped CPU evacuation names nonresident layers");
  }
  const auto requirements = attention_workspace_requirements({&selected, 1});
  auto movement = layout.owner_->try_reserve_scoped_compaction(
      work, std::move(layout), &requirements.front(), refusal, std::move(retiring));
  if (!movement)
    return std::nullopt;
  owner.attach_compaction_publication(boundary, representation, *movement);
  auto attention = prepare_initialized_resources(
      plans, nullptr, &selected, movement->prepare_scoped_workspace_storage());
  if (!attention) {
    refusal = "scope_other_attention_owner_capacity";
    return std::nullopt;
  }
  return ScopedAttentionRepair{owner, std::move(*movement), std::move(*attention)};
}

// Describe only this request's complete target and retained source prefixes.
// The caller holds its placement lock and boundary; registry capture reads
// range metadata, without allocating device storage or copying KV data.
std::optional<VulkanKvFixedBufferRegistry::CompactionLayout>
VulkanKvRequestReservation::describe_scoped_kv_growth(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation, int tokens) {
  if (tokens <= 0 || !boundary.binds_backend(*this) || !fixed_buffers_)
    throw std::invalid_argument("scoped KV growth lacks its request or registry");
  const auto pages = checked_cached_token_page_count(tokens, config_.tokens_per_page);
  if (pages > static_cast<std::size_t>(total_pages()))
    return std::nullopt;
  std::vector<VulkanKvCompactionDemand> demands;
  append_compaction_demands(boundary, representation, demands, static_cast<int>(pages));
  VulkanKvFixedBufferRegistry::CompactionLayout layout;
  layout.owner_ = fixed_buffers_;
  layout.layers_ = fixed_buffers_->capture_compaction_layers(demands);
  bind_compaction_source_prefixes(boundary, layout);
  return layout;
}

// Use the same demand descriptor as the eventual claim, but keep every peer
// and workspace fixed. Lock contention supplies no capacity conclusion.
VulkanKvRequestReservation::ScopedKvGrowthFit
VulkanKvRequestReservation::project_scoped_kv_growth(
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation, int tokens) {
  auto placement = try_lock_placement();
  if (!placement.owns_lock())
    return ScopedKvGrowthFit::PlacementBusy;
  auto layout = describe_scoped_kv_growth(boundary, representation, tokens);
  if (!layout)
    return ScopedKvGrowthFit::InsufficientCapacity;
  const bool fits = fixed_buffers_->require_layout_projection(
      std::move(layout->layers_), false, {}, {},
      VulkanKvFixedBufferRegistry::ExistingWorkspaces::FixedInPlace, config_.request)
      .fits();
  return fits ? ScopedKvGrowthFit::Fits : ScopedKvGrowthFit::InsufficientCapacity;
}

std::optional<VulkanKvRequestReservation::ScopedKvGrowthRepair>
VulkanKvRequestReservation::try_prepare_scoped_kv_growth_repair(
    const QuiescentServiceGate::Work &work,
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation, int required_tokens,
    std::string &refusal, const AttentionWorkspaceResize *attention) {
  if (required_tokens <= 0 || !boundary.binds_backend(*this) || !fixed_buffers_)
    throw std::invalid_argument("scoped KV growth lacks its request or registry");
  if (attention && (attention->reservation != this || !uses_shared_attention_workspace()))
    throw std::invalid_argument("scoped growth attention has another owner");
  auto placement = try_lock_placement();
  if (!placement.owns_lock()) {
    refusal = "scope_placement_busy";
    return std::nullopt;
  }
  auto layout = describe_scoped_kv_growth(boundary, representation, required_tokens);
  if (!layout) {
    refusal = "scope_growth_exceeds_request_horizon";
    return std::nullopt;
  }
  const auto requirements = attention
      ? attention_workspace_requirements({attention, 1})
      : std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement>{};
  auto movement = fixed_buffers_->try_reserve_scoped_compaction(
      work, std::move(*layout), requirements.empty() ? nullptr : &requirements.front(),
      refusal, {});
  if (!movement)
    return std::nullopt;
  attach_compaction_publication(boundary, representation, *movement);
  std::optional<PreparedInitializedAttentionWorkspaces> grant;
  if (attention) {
    grant = prepare_initialized_resources(
        {attention, 1}, nullptr, attention, movement->prepare_scoped_workspace_storage());
    if (!grant)
      throw std::logic_error("funded scoped growth omitted its attention range");
  }
  return ScopedKvGrowthRepair{*this, std::move(*movement), std::move(grant)};
}

void VulkanKvRequestReservation::refresh_compaction_observation() noexcept {
  try {
    std::shared_ptr<VulkanKvCompactor> compactor;
    {
      std::lock_guard lock(fixed_buffers_->mutex_);
      compactor = fixed_buffers_->compactor_.lock();
    }
    if (compactor)
      compactor->refresh_placement(*this);
  } catch (...) {
    const ProcessFatalContextValue context[]{
        {"request", config_.request.value}, {"runtime", runtime_->runtime_identity()}};
    process_fatal_current_exception("KV compaction source publication", context);
  }
}

void VulkanKvRequestReservation::ScopedKvGrowthRepair::prepare_copy(
    const QuiescentServiceGate::Work &work,
    const RequestPagedKvState::PlacementBoundary &boundary) {
  if (!boundary.binds_backend(*owner_))
    throw std::invalid_argument("scoped KV growth has another request owner");
  auto placement = owner_->lock_placement();
  movement_.prepare_scoped(work);
}

bool VulkanKvRequestReservation::ScopedKvGrowthRepair::execute(
    const QuiescentServiceGate::Work &work,
    const RequestPagedKvState::PlacementBoundary &boundary,
    const std::function<bool()> &cancelled) {
  if (!boundary.binds_backend(*owner_))
    throw std::invalid_argument("scoped KV growth has another request owner");
  auto placement = owner_->lock_placement();
  settled_ = movement_.execute_scoped(work, cancelled);
  return settled_;
}

std::optional<VulkanKvRequestReservation::PreparedInitializedAttentionWorkspaces>
VulkanKvRequestReservation::ScopedAttentionRepair::execute(
    const QuiescentServiceGate::Work &work,
    const RequestPagedKvState::PlacementBoundary &boundary,
    const std::function<bool()> &cancelled) && {
  if (!boundary.binds_backend(*owner_))
    throw std::invalid_argument("scoped KV repair has another request owner");
  // The placement observation lock is local to this request. Hold it across
  // the copy to keep its address generations out of concurrent projections.
  // The move's metadata locks are acquired only for validation/publication.
  auto placement = owner_->lock_placement();
  if (!movement_.execute_scoped(work, cancelled))
    return std::nullopt;
  return std::move(attention_);
}

// Metadata publication is allocation-free across the complete owner set.
// A prepared grant cannot be reused after another actor changes its bindings.
void VulkanKvRequestReservation::PreparedInitializedAttentionWorkspaces::
    publish() && noexcept {
  if (published_)
    process_fatal_invariant("initialized attention group published twice");
  for (const auto &entry : entries_) {
    const auto &execution = attention_workspace_execution(entry.plan);
    if (!execution.complete_request_requirements_bound_ ||
        execution.prepared_attention_workspace_storage_ != entry.previous ||
        execution.track_prefill_attention_ != entry.track_prefill)
      process_fatal_invariant("initialized attention grant lost its owner");
    if (entry.plan.funded_workspace &&
        !entry.plan.funded_workspace->belongs_to(
            *entry.plan.reservation->fixed_buffers_))
      process_fatal_invariant("initialized attention grant was not published");
  }
  for (auto &entry : entries_) {
    auto &execution = attention_workspace_execution(entry.plan);
    if (entry.plan.prepared_execution_) {
      if (entry.dedicated)
        execution.private_attention_dedicated_ = std::move(entry.dedicated);
      if (entry.shared)
        execution.private_attention_shared_ = std::move(entry.shared);
      if (!entry.plan.buffer_bytes) {
        execution.private_attention_dedicated_.reset();
        execution.private_attention_shared_.reset();
      }
    } else {
      if (entry.dedicated)
        entry.dedicated->enable_release_notification();
      if (entry.shared)
        entry.shared->enable_release_notification();
    }
    if (entry.replace_generations)
      execution.prefill_attention_generations_.swap(entry.generations);
    execution.prepared_attention_workspace_storage_ = std::move(entry.candidate);
    execution.maximum_attention_workspace_buffer_bytes_ = entry.plan.buffer_bytes;
    execution.maximum_attention_workspace_requirement_.reset();
    if (entry.plan.buffer_bytes)
      execution.maximum_attention_workspace_requirement_ = entry.plan.requirement;
    if (entry.plan.prepared_execution_ || entry.plan.buffer_bytes)
      execution.attention_workspace_materialized_ = true;
  }
  published_ = true;
}

// Keep the ordinary last-reader reuse policy while sharing private acquisition
// and no-fail publication with pre-start admission. Only this eager caller may
// discard an insufficient unreferenced old range to make a retry fit.
bool VulkanKvRequestReservation::try_resize_initialized_attention_workspaces(
    std::span<const AttentionWorkspaceResize> plans,
    const AttentionWorkspaceResize **refused) {
  for (const auto &plan : plans)
    if (plan.prepared_execution_)
      throw std::invalid_argument(
          "private execution requires strict attention preparation");
  auto prepared = try_prepare_initialized_resources(plans, refused);
  if (!prepared) {
    bool released = false;
    for (const auto &plan : plans) {
      auto &storage = attention_workspace_execution(plan)
                          .prepared_attention_workspace_storage_;
      if (storage && (!plan.buffer_bytes ||
                      storage->capacity_bytes() < plan.buffer_bytes) &&
          storage.use_count() == 1) {
        storage.reset();
        released = true;
      }
    }
    if (!released)
      return false;
    prepared = try_prepare_initialized_resources(plans, refused);
    if (!prepared)
      return false;
  }
  std::move(*prepared).publish();
  return true;
}

bool VulkanKvRequestReservation::try_resize_attention_workspace(
    std::size_t buffer_bytes,
    const VulkanBufferAllocationRequirement &requirement,
    std::size_t preferred_bytes) {
  if (!execution_.complete_request_requirements_bound_ ||
      !valid_attention_allocation_requirement(buffer_bytes, requirement))
    throw std::invalid_argument("invalid adaptive attention workspace plan");
  if (uses_initialized_attention_workspace()) {
    const AttentionWorkspaceResize plan{
        this, buffer_bytes, requirement, {}, preferred_bytes};
    return try_resize_initialized_attention_workspaces({&plan, 1});
  }
  auto complete = execution_.complete_non_kv_bytes_by_heap_;
  if (execution_.maximum_attention_workspace_requirement_) {
    const auto &previous = *execution_.maximum_attention_workspace_requirement_;
    auto &charge = complete[previous.heap_index];
    if (charge < previous.bytes)
      process_fatal_invariant("adaptive attention plan charge underflow");
    charge -= previous.bytes;
  }
  if (buffer_bytes) {
    auto &charge = complete[requirement.heap_index];
    const auto next = checked::try_add(charge, requirement.bytes);
    if (!next)
      throw std::overflow_error("adaptive attention plan charge overflows");
    charge = next.value();
    if (execution_.attention_workspace_reservation_ &&
        execution_.attention_workspace_reservation_->heap_index() ==
            requirement.heap_index) {
      if (!execution_.attention_workspace_reservation_->try_resize_to(
              requirement.bytes))
        return false;
    } else {
      auto next_claim = runtime_->try_reserve_device_local_future_bytes(
          requirement.bytes, requirement.heap_index);
      if (!next_claim)
        return false;
      execution_.attention_workspace_reservation_ = std::move(*next_claim);
    }
  } else {
    execution_.prepared_attention_workspace_ = {};
    execution_.attention_workspace_reservation_.reset();
  }
  execution_.complete_non_kv_bytes_by_heap_ = complete;
  execution_.maximum_attention_workspace_buffer_bytes_ = buffer_bytes;
  execution_.maximum_attention_workspace_requirement_.reset();
  if (buffer_bytes)
    execution_.maximum_attention_workspace_requirement_ = requirement;
  return true;
}

VulkanRequestCapacityReservationStatus
VulkanKvRequestReservation::classify_failed_request_allocation()
    const noexcept {
  if (!execution_.complete_request_requirements_bound_)
    return VulkanRequestCapacityReservationStatus::PermanentCapacityExceeded;
  return classify_complete_requirement(retained_allocation_bytes_by_heap_);
}

// An admitted attention operation may retain this owner beyond service
// terminal publication, so its future credit cannot live only in a service
// request record.
void VulkanKvRequestReservation::retain_attention_workspace_reservation(
    VulkanFutureDeviceAllocationReservation future,
    std::size_t maximum_buffer_bytes,
    const VulkanBufferAllocationRequirement &maximum_requirement) {
  retain_attention_workspace_reservation(
      execution_, std::move(future), maximum_buffer_bytes, maximum_requirement);
}

void VulkanKvRequestReservation::retain_attention_workspace_reservation(
    ExecutionResources &resources,
    VulkanFutureDeviceAllocationReservation future,
    std::size_t maximum_buffer_bytes,
    const VulkanBufferAllocationRequirement &maximum_requirement) {
  if (!future || !future.belongs_to(runtime_.get()) ||
      resources.attention_workspace_reservation_ || !maximum_buffer_bytes ||
      maximum_buffer_bytes > maximum_requirement.bytes ||
      maximum_requirement.bytes != future.bytes() ||
      maximum_requirement.heap_index != future.heap_index())
    throw std::invalid_argument("GPU attention workspace reservation mismatch");
  resources.maximum_attention_workspace_buffer_bytes_ = maximum_buffer_bytes;
  resources.maximum_attention_workspace_requirement_ = maximum_requirement;
  resources.attention_workspace_reservation_.emplace(std::move(future));
}

VulkanFutureDeviceAllocationReservation *
VulkanKvRequestReservation::attention_workspace_reservation() noexcept {
  return execution_.attention_workspace_reservation_
             ? &*execution_.attention_workspace_reservation_
             : nullptr;
}

void VulkanKvRequestReservation::prepare_attention_workspace() {
  prepare_attention_workspace(execution_);
}

void VulkanKvRequestReservation::prepare_attention_workspace(
    ExecutionResources &resources) {
  resources.attention_workspace_materialized_ = true;
  if (uses_initialized_attention_workspace()) {
    if (resources.maximum_attention_workspace_buffer_bytes_ &&
        !resources.prepared_attention_workspace_storage_ &&
        !execution_attention_workspace(resources.maximum_attention_workspace_buffer_bytes_))
      throw std::logic_error("initialized attention range was not acquired");
    return;
  }
  if (!resources.maximum_attention_workspace_buffer_bytes_ ||
      (resources.prepared_attention_workspace_.is_valid() &&
       resources.prepared_attention_workspace_.size() ==
           resources.maximum_attention_workspace_buffer_bytes_))
    return;
  if (!resources.attention_workspace_reservation_ ||
      !resources.maximum_attention_workspace_requirement_)
    throw std::logic_error(
        "planned attention workspace has no allocation claim");
  // Optional promotion only reserves prospective credit. Retire the old
  // physical buffer after final provider selection, avoiding reallocations
  // when promotion is deferred and the actual attention shape stays unchanged.
  resources.prepared_attention_workspace_ = {};
  if (!resources.attention_workspace_reservation_->try_resize_to(
          resources.maximum_attention_workspace_requirement_->bytes))
    process_fatal_invariant("attention workspace shrink increased its claim");
  const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                     vk::BufferUsageFlagBits::eTransferDst |
                     vk::BufferUsageFlagBits::eTransferSrc;
  resources.prepared_attention_workspace_ =
      runtime_->create_reserved_device_local_buffer(
          resources.maximum_attention_workspace_buffer_bytes_, usage,
          *resources.attention_workspace_reservation_);
}

VulkanDeviceBuffer VulkanKvRequestReservation::prepared_attention_workspace(
    std::size_t logical_bytes) const {
  if (!execution_.attention_workspace_materialized_)
    return {};
  if (!logical_bytes || !execution_.prepared_attention_workspace_.is_valid() ||
      logical_bytes > execution_.prepared_attention_workspace_.size())
    throw std::logic_error(
        "attention execution exceeds its prepared workspace");
  return execution_.prepared_attention_workspace_;
}

std::shared_ptr<TensorStorage>
VulkanKvRequestReservation::prepared_attention_workspace_storage(
    std::size_t logical_bytes) const {
  if (!uses_initialized_attention_workspace())
    return {};
  if (auto prepared = try_prepared_attention_workspace_storage(logical_bytes))
    return prepared;
  throw std::logic_error(
        "attention execution exceeds its initialized workspace: request=" +
        std::to_string(config_.request.value) +
        " runtime=" + std::to_string(runtime_->runtime_identity()) +
        " requested_bytes=" + std::to_string(logical_bytes) +
        " planned_bytes=" +
        std::to_string(execution_.maximum_attention_workspace_buffer_bytes_) +
        " retained_bytes=" + std::to_string(
            execution_.prepared_attention_workspace_storage_
                ? execution_.prepared_attention_workspace_storage_->capacity_bytes()
                : 0) +
        " materialized=" +
        std::to_string(execution_.attention_workspace_materialized_));
}

std::shared_ptr<TensorStorage>
VulkanKvRequestReservation::execution_attention_workspace(
    std::size_t logical_bytes) const {
  if (!logical_bytes || !uses_shared_attention_workspace())
    return {};
  auto storage = fixed_buffers_->execution_attention_workspace();
  return storage && storage->capacity_bytes() >= logical_bytes
      ? std::move(storage) : std::shared_ptr<TensorStorage>{};
}

std::shared_ptr<TensorStorage>
VulkanKvRequestReservation::try_prepared_attention_workspace_storage(
    std::size_t logical_bytes) const noexcept {
  if (!uses_initialized_attention_workspace() ||
      !execution_.attention_workspace_materialized_)
    return {};
  if (auto workspace = execution_attention_workspace(logical_bytes))
    return workspace;
  return try_request_attention_workspace_storage(logical_bytes);
}

// O(1) metadata and the existing shared-root mutex lookup. No allocation,
// materialization, reader claim or driver call is performed.
bool VulkanKvRequestReservation::has_attention_workspace_capacity(
    std::size_t logical_bytes, bool request_binding_owned) const {
  return uses_initialized_attention_workspace() &&
      (execution_attention_workspace(logical_bytes) ||
       (request_binding_owned &&
        try_request_attention_workspace_storage(logical_bytes)));
}

std::shared_ptr<TensorStorage>
VulkanKvRequestReservation::try_request_attention_workspace_storage(
    std::size_t logical_bytes) const noexcept {
  if (!execution_.attention_workspace_materialized_ || !logical_bytes ||
      !execution_.prepared_attention_workspace_storage_ ||
      logical_bytes >
          execution_.prepared_attention_workspace_storage_->capacity_bytes())
    return {};
  return execution_.prepared_attention_workspace_storage_;
}

std::shared_ptr<TensorStorage>
VulkanKvRequestReservation::try_prepared_split_attention_workspace_storage(
    std::size_t logical_bytes, std::size_t preferred_bytes) const {
  if (!uses_initialized_attention_workspace() ||
      !execution_.attention_workspace_materialized_ || !logical_bytes)
    return {};
  const auto alignment = attention_workspace_alignment();
  if (!attention_pool_) {
    auto lease = fixed_buffers_->try_acquire_workspace(
        std::max(logical_bytes, preferred_bytes), alignment, true,
        VulkanKvFixedBufferRegistry::WorkspaceAddress::Relocatable,
        {config_.request, VulkanKvWorkspacePurpose::SplitAttention});
    if (!lease && preferred_bytes > logical_bytes) {
      lease = fixed_buffers_->try_acquire_workspace(
          logical_bytes, alignment, true,
          VulkanKvFixedBufferRegistry::WorkspaceAddress::Relocatable,
          {config_.request, VulkanKvWorkspacePurpose::SplitAttention});
      if (lease)
        runtime_->report_feature_fallback(
            "split attention workspace lookahead",
            "preferred scratch range could not be funded", "required scratch range");
    }
    return lease ? lease->storage() : nullptr;
  }
  if (attention_pool_->backing_count() < 2)
    return {};
  auto lease = attention_pool_->try_acquire(1, logical_bytes, alignment);
  if (!lease)
    return {};
  // The storage retains the range through the prepared command and last GPU
  // reader. A subsequent split bucket never reuses an in-flight range.
  return TensorStorage::make_vulkan(runtime_->place(),
                                    TensorMemoryKind::GpuDeviceLocal,
                                    std::move(*lease));
}

// A driver may select different device-local heaps for different buffer sizes.
// Only the pre-admitted buffer shape is known to fit the retained future claim.
std::size_t VulkanKvRequestReservation::attention_workspace_buffer_bytes(
    std::size_t logical_bytes,
    const VulkanBufferAllocationRequirement &actual_requirement) const {
  if (uses_initialized_attention_workspace()) {
    // The latest chunk's logical requirement can be smaller than a live
    // predecessor's. Validate against the same funded range used at binding.
    if (!try_prepared_attention_workspace_storage(logical_bytes))
      throw std::length_error(
          "GPU attention summary exceeds its pooled shape: request=" +
          std::to_string(config_.request.value) + " runtime=" +
          std::to_string(runtime_->runtime_identity()) + " requested_bytes=" +
          std::to_string(logical_bytes) + " planned_bytes=" +
          std::to_string(execution_.maximum_attention_workspace_buffer_bytes_));
    return logical_bytes;
  }
  if (!execution_.attention_workspace_reservation_)
    return logical_bytes;
  if (!logical_bytes ||
      logical_bytes > execution_.maximum_attention_workspace_buffer_bytes_)
    throw std::length_error("GPU attention summary exceeds its admitted shape");
  if (logical_bytes == execution_.maximum_attention_workspace_buffer_bytes_)
    return logical_bytes;
  if (actual_requirement.heap_index ==
          execution_.attention_workspace_reservation_->heap_index() &&
      actual_requirement.bytes <=
          execution_.attention_workspace_reservation_->bytes())
    return logical_bytes;
  return execution_.maximum_attention_workspace_buffer_bytes_;
}

// Registration is a short metadata operation. Expired entries are compacted
// here; snapshots retain requests only through their publication decision.
void VulkanKvPlacementActiveSet::register_request(
    const std::shared_ptr<VulkanKvRequestReservation> &request,
    const RequestPagedKvState::PlacementBoundary &boundary,
    KvPhysicalRepresentation representation, int token_end,
    int policy_token_end, bool active) {
  if (!request || !boundary.binds_backend(*request) || request->active_set_ ||
      request->released_.load() || policy_token_end < 0)
    throw std::invalid_argument(
        "active KV registration requires a new canonical request");
  request->note_planned_tokens(boundary, representation, token_end);
  std::lock_guard lock(mutex_);
  std::erase_if(requests_,
                [](const auto &entry) { return entry.request.expired(); });
  requests_.push_back({request, policy_token_end});
  request->active_set_ = shared_from_this();
  request->placement_active_.store(active, std::memory_order_release);
  if (active)
    placement_facts_changed();
}
void VulkanKvPlacementActiveSet::set_request_policy_horizon(
    const VulkanKvRequestReservation &request, int policy_token_end) {
  if (policy_token_end < 0)
    throw std::invalid_argument("KV placement policy horizon is negative");
  std::lock_guard lock(mutex_);
  for (auto &entry : requests_) {
    if (entry.request.lock().get() != &request)
      continue;
    if (entry.policy_token_end != policy_token_end) {
      entry.policy_token_end = policy_token_end;
      placement_facts_changed();
    }
    return;
  }
  throw std::logic_error("KV placement policy horizon has no active owner");
}
void VulkanKvPlacementActiveSet::set_request_active(
    const VulkanKvRequestReservation &request, bool active) noexcept {
  // O(R) weak-owner probes for R registry entries and one atomic transition.
  // A final temporary owner may retire provider resources under this monitor;
  // that existing cleanup has no latency bound. No explicit GPU wait occurs.
  std::lock_guard lock(mutex_);
  for (auto &entry : requests_) {
    const auto peer = entry.request.lock();
    if (peer.get() != &request)
      continue;
    if (peer->placement_active_.exchange(
            active, std::memory_order_acq_rel) != active) {
      placement_facts_changed();
    }
    return;
  }
  process_fatal_invariant("retained KV has no active-set registration");
}
void VulkanKvPlacementActiveSet::placement_facts_changed(
    vulformer::SourceLocation origin) noexcept {
  last_revision_change_origin_.store(origin.function_name(),
                                     std::memory_order_relaxed);
  if (revision_.fetch_add(1, std::memory_order_acq_rel) ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("active KV set revision exhausted");
}

bool VulkanKvPlacementActiveSet::has_active_placement_owner() noexcept {
  // O(R * L) immutable geometry checks, for R entries and at most L physical
  // layers. Weak-owner teardown has the same provider-defined cost as above;
  // this scan acquires no placement/growth lease and performs no GPU work.
  std::lock_guard lock(mutex_);
  for (const auto &entry : requests_) {
    const auto request = entry.request.lock();
    if (!request || !request->placement_active_.load(std::memory_order_acquire) ||
        request->released_.load(std::memory_order_acquire))
      continue;
    // Geometry and ownership are immutable; do not inspect live movement
    // objects merely to find whether any adaptive owner remains.
    for (int layer = 0; layer < request->physical_layer_extent_; ++layer)
      if (!request->config_.is_fixed_cpu_layer(layer) &&
          request->config_.storage_layer(layer) == layer &&
          request->owns_physical_layer(layer))
        return true;
  }
  return false;
}

// Avoid constructing charges and page-source inventories when a capacity-only
// policy has nothing to change. This observes current facts, never a previous
// target. A later actual growth/workspace miss still requests full repair.
bool VulkanKvPlacementActiveSet::needs_residency_plan_review(
    const KvLayerPlacementStrategy &strategy) {
  // Entrance eagerness alone says nothing about an arbitrary global policy.
  // Only an explicit strategy promise justifies omitting its complete review.
  if (!strategy.can_skip_resident_review())
    return true;
  struct Peer {
    std::shared_ptr<VulkanKvRequestReservation> request;
    int policy_token_end;
  };
  std::vector<Peer> peers;
  std::uint64_t revision;
  {
    // O(R) weak-owner reads and vector allocation for R registered requests.
    // No placement/growth lock, policy callback, driver call or GPU wait.
    // Final weak-owner retirement has the provider's existing teardown cost.
    std::lock_guard lock(mutex_);
    revision = revision_.load(std::memory_order_acquire);
    peers.reserve(requests_.size());
    for (const auto &entry : requests_)
      if (auto request = entry.request.lock();
          request && request->placement_active_.load(std::memory_order_acquire) &&
          !request->released_.load(std::memory_order_acquire))
        peers.push_back({std::move(request), entry.policy_token_end});
  }
  std::vector<int> required_ends;
  required_ends.reserve(peers.size());
  for (const auto &peer : peers) {
    // Try-only O(L) residency/alias metadata, L physical layers. No page walk,
    // charge construction, nested lock, policy callback or completion wait.
    auto placement = peer.request->try_read_placement();
    if (!placement.owns_lock())
      return true;
    bool movable = false;
    const auto &config = peer.request->config_;
    for (int layer = 0; layer < config.physical_layer_count(); ++layer) {
      if (config.is_fixed_cpu_layer(layer) || config.storage_layer(layer) != layer ||
          !peer.request->owns_physical_layer(layer))
        continue;
      movable = true;
      if (config.residency_for_layer(layer) == KvPageResidencyTier::Cpu)
        return true;
    }
    if (movable) {
      constexpr int required_next_token = 1;
      const auto end = std::max(peer.policy_token_end,
                                peer.request->planned_token_end_.load());
      const auto limit = std::min<std::int64_t>(
          std::int64_t(peer.request->execution_page_limit()) * config.tokens_per_page,
          std::numeric_limits<int>::max());
      required_ends.push_back(static_cast<int>(std::min<std::int64_t>(
          std::int64_t(end) + required_next_token, limit)));
    }
  }
  // An external policy is consulted without either metadata lease. Default
  // custom strategies remain eager; only declared capacity-only work skips.
  for (const auto end : required_ends)
    if (strategy.requires_eager_demotion(end))
      return true;
  // An empty/inactive set is not positive evidence for the active resident
  // shortcut. Preserve the ordinary no-active-owner/retirement cleanup path.
  return required_ends.empty() || !snapshot_current(revision);
}

// O(U) for an already ordered target, O(U*T) for a permuted target, plus copied
// Source regions and their packing inventory are captured together while the
// active-set collector still holds the selected owners' read leases. The
// subsequent trials use detached destination geometry only.
std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>
VulkanKvPlacementActiveSet::PlacementSnapshot::projected_layout(
    const QuiescentServiceGate::Work &work,
    const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry,
    std::span<const KvPhysicalPlacementDecision> target,
    std::span<const std::size_t> target_indices,
    std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle> *families) const {
  if (!registry || !work.binds(registry->maintenance_gate()) || !regions_ ||
      regions_->size() != units_.size() || target.size() != units_.size() ||
      (!target_indices.empty() && target_indices.size() != units_.size()))
    throw std::invalid_argument("KV target needs one complete captured source image and Work");
  if (families)
    families->clear();
  std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> result;
  for (std::size_t index = 0; index < regions_->size(); ++index) {
    const auto &source = regions_->at(index);
    if (source.registry != registry)
      continue;
    const auto target_index =
        target_indices.empty() ? index : target_indices[index];
    if (target_index >= target.size())
      throw std::invalid_argument(
          "KV target index is outside the captured inventory");
    const auto selected =
        target[target_index].identity == source.identity
            ? target.begin() + target_index
            : std::find_if(target.begin(), target.end(),
                           [&](const auto &entry) {
                             return entry.identity == source.identity;
                           });
    if (!target_indices.empty() && selected != target.begin() + target_index)
      throw std::invalid_argument(
          "KV target index no longer matches its captured identity");
    if (selected == target.end())
      throw std::invalid_argument("KV target omits a captured physical unit");
    auto region = source.region;
    const auto required = selected->domain == KvPageResidencyTier::Gpu
        ? std::max(source.retained_pages,
                   static_cast<std::size_t>(units_[index].charge.required_destination_pages()))
        : std::size_t{0};
    region.destination_extents = region.geometry.byte_extents(required);
    region.keys = {};
    region.values = {};
    if (families)
      families->push_back(source.family);
    result.push_back(std::move(region));
  }
  return result;
}

void VulkanKvPlacementActiveSet::PlacementSnapshot::capture_layouts(
    std::span<const LayoutInputs> inputs, const QuiescentServiceGate::Work *work,
    const VulkanKvPlacementActiveSet &scope) {
  layouts_.reserve(inputs.size());
  for (const auto &input : inputs) {
    if (!input.registry || !work || !work->binds(input.registry->maintenance_gate()) ||
        !regions_)
      process_fatal_invariant("active KV layout snapshot needs its registry Work");
    using Registry = VulkanKvFixedBufferRegistry;
    // The stopped packer can relocate retained GPU histories in this
    // service even when they have no tier decision. Charge their unchanged
    // destinations alongside the active targets, and credit only their own
    // source families. Foreign histories remain occupied obstacles.
    std::vector<Registry::AllocationAccountingHandle> families;
    auto observed = input.registry->compactor()->projected_layout(
        *work, {}, {}, &scope, &families);
    if (!observed)
      process_fatal_invariant("KV placement lost its observed registry inventory");
    std::set<std::pair<RequestId, int>> described;
    for (const auto &region : *regions_)
      if (region.registry == input.registry) {
        families.push_back(region.family);
        described.emplace(region.identity.request, region.identity.storage_layer);
      }
    auto pending = input.registry->capture_compaction_layers(input.pending_kv);
    for (auto &region : pending) {
      if (!region.source_ranges.empty())
        families.push_back(region.source_owner);
      described.emplace(region.logical_request, region.storage_layer);
      region = region.destination_region();
    }
    for (auto &region : *observed)
      if (!described.contains({region.logical_request, region.storage_layer}))
        pending.push_back(std::move(region));
    // Allocation families are immutable identities. The registry gathers the
    // live ranges of these families and its free ranges in one observation.
    // Do not compare prior copies of individual allocations with that ledger.
    auto capacity = input.registry->require_layout_projection(
        {}, false, input.pending_attention, families);
    layouts_.push_back({input.registry, std::move(capacity), std::move(pending)});
  }
}

bool VulkanKvPlacementActiveSet::PlacementSnapshot::layout_fits(
    const QuiescentServiceGate::Work &work,
    const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry,
    std::span<const KvPhysicalPlacementDecision> target,
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspaces,
    std::span<const std::size_t> target_indices,
    std::string *failure_diagnostic) const {
  const auto layout = std::ranges::find(layouts_, registry, &RegistryLayout::registry);
  if (layout == layouts_.end())
    process_fatal_invariant("active KV layout snapshot omitted its device");
  auto destinations = projected_layout(work, registry, target, target_indices);
  destinations.insert(destinations.end(), layout->pending.begin(), layout->pending.end());
  return layout->capacity.fits(std::move(destinations), workspaces, {}, {},
                               failure_diagnostic);
}

std::optional<VulkanKvPlacementActiveSet::PlacementSnapshot>
VulkanKvPlacementActiveSet::snapshot_placement(
    int headroom_tokens, std::optional<int> comparison_headroom_tokens,
    PlacementSnapshotObservation *observation,
    const QuiescentServiceGate::Work *region_work,
    std::span<const LayoutInputs> layout_inputs,
    std::span<const PreparingPlacementInput> preparing) {
  return collect_placement(headroom_tokens, comparison_headroom_tokens, nullptr,
                           region_work, observation, layout_inputs, preparing);
}

std::optional<VulkanKvPlacementActiveSet::PlacementSnapshot>
VulkanKvPlacementActiveSet::collect_placement(
    int headroom_tokens, std::optional<int> comparison_headroom_tokens,
    const QuiescentServiceGate::Exclusive *exclusive,
    const QuiescentServiceGate::Work *region_work,
    PlacementSnapshotObservation *observation,
    std::span<const LayoutInputs> layout_inputs,
    std::span<const PreparingPlacementInput> preparing) {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::KvPlacementInventory);
  if (observation)
    *observation = {};
  if (headroom_tokens < 0 ||
      (comparison_headroom_tokens && *comparison_headroom_tokens < 0))
    throw std::invalid_argument("KV placement headroom is negative");
  struct Borrowed {
    std::shared_ptr<VulkanKvRequestReservation> request;
    int policy_token_end = 0;
    int required_pages = 0;
    std::shared_lock<std::shared_mutex> placement;
    std::shared_lock<std::shared_mutex> growth_extent;
  };
  std::vector<Borrowed> peers;
  std::uint64_t revision;
  {
    // O(R) weak-owner scan for R registry entries, plus vector allocation and
    // provider-defined retirement if a released temporary is the final owner.
    // Those cleanup costs have no claimed latency bound. No placement/growth
    // lease or explicit transfer/GPU wait is acquired under this monitor.
    std::lock_guard lock(mutex_);
    revision = revision_.load(std::memory_order_acquire);
    peers.reserve(requests_.size());
    for (const auto &entry : requests_) {
      auto peer = entry.request.lock();
      if (peer && peer->placement_active_.load(std::memory_order_acquire) &&
          !peer->released_.load(std::memory_order_acquire)) {
        if (exclusive &&
            (!peer->fixed_buffers_ ||
             !exclusive->binds(peer->fixed_buffers_->maintenance_gate())))
          throw std::invalid_argument(
              "KV placement inventory requires every selected registry's "
              "exclusive gate");
        if (region_work &&
            (!peer->fixed_buffers_ ||
             !region_work->binds(peer->fixed_buffers_->maintenance_gate())))
          throw std::invalid_argument(
              "KV source capture needs every selected registry's covering Work");
        peers.push_back({std::move(peer), entry.policy_token_end, 0, {}, {}});
      }
    }
  }
  // Preparing requests contribute the same typed units as published ones,
  // without becoming active execution requests. The caller retains this
  // immutable preparing list. Merge canonical physical owners once; a reused
  // history must not be charged again as another peer. O(R + P) expected host
  // metadata for R captured owners and P preparations, outside the monitor.
  std::unordered_map<const VulkanKvRequestReservation *, std::size_t> peer_index;
  peer_index.reserve(peers.size() + preparing.size());
  for (std::size_t index = 0; index < peers.size(); ++index)
    peer_index.emplace(peers[index].request.get(), index);
  for (const auto &input : preparing) {
    if (!input.request || input.policy_token_end < 0 || input.required_pages < 0 ||
        (exclusive && (!input.request->fixed_buffers_ ||
         !exclusive->binds(input.request->fixed_buffers_->maintenance_gate()))) ||
        (region_work && (!input.request->fixed_buffers_ ||
         !region_work->binds(input.request->fixed_buffers_->maintenance_gate()))))
      throw std::invalid_argument("preparing KV placement has another authority");
    const auto [entry, inserted] =
        peer_index.emplace(input.request.get(), peers.size());
    if (inserted)
      peers.push_back({input.request, input.policy_token_end, input.required_pages, {}, {}});
    else {
      auto &peer = peers[entry->second];
      peer.policy_token_end = std::max(peer.policy_token_end, input.policy_token_end);
      peer.required_pages = std::max(peer.required_pages, input.required_pages);
    }
  }
  const auto unavailable =
      [&](const char *reason, std::uint64_t request = 0, std::size_t units = 0,
          std::uint64_t runtime = 0) -> std::optional<PlacementSnapshot> {
    if (observation)
      *observation = {reason,
                      request,
                      runtime,
                      revision,
                      revision_.load(std::memory_order_acquire),
                      peers.size(),
                      units};
    if (exclusive) {
      emit_diagnostic_printf(
          "KV placement inventory failure: last_observed_change_origin=%s\n",
          last_revision_change_origin_.load(std::memory_order_relaxed));
      const std::array context{
          ProcessFatalContextValue{"request_id", request},
          ProcessFatalContextValue{"runtime", runtime},
          ProcessFatalContextValue{"captured_revision", revision},
          ProcessFatalContextValue{"observed_revision",
                                   revision_.load(std::memory_order_acquire)},
          ProcessFatalContextValue{"active_peers", peers.size()},
          ProcessFatalContextValue{"placement_units", units},
          ProcessFatalContextValue{"headroom_tokens",
                                   static_cast<std::uint64_t>(headroom_tokens)},
          ProcessFatalContextValue{
              "comparison_headroom_tokens",
              static_cast<std::uint64_t>(
                  comparison_headroom_tokens.value_or(headroom_tokens))}};
      process_fatal_invariant_with_context(reason, context);
    }
    return std::nullopt;
  };
  if (peers.empty())
    return unavailable("KV placement inventory has no active requests");
  // The coordinator never waits for a peer planning lease. Its next ordinary
  // settlement event can retry the complete inventory if one is still busy.
  for (auto &peer : peers) {
    peer.placement =
        std::shared_lock(peer.request->placement_mutex_, std::try_to_lock);
    if (!peer.placement.owns_lock())
      return unavailable("KV placement inventory placement lease busy",
                         peer.request->config_.request.value, 0,
                         peer.request->runtime_->runtime_identity());
    peer.growth_extent = peer.request->try_lock_growth_extent();
    if (!peer.growth_extent.owns_lock())
      return unavailable("KV placement inventory growth extent lease busy",
                         peer.request->config_.request.value, 0,
                         peer.request->runtime_->runtime_identity());
  }
  std::optional<std::vector<PlacementSnapshot::SourceRegion>> regions;
  if (region_work)
    regions.emplace();
  PlacementCapacity available;
  std::set<
      std::pair<const VulkanRuntime *, const VulkanKvFixedBufferRegistry *>>
      sampled_owners;
  std::vector<KvPhysicalPlacementUnitSpec> units;
  for (const auto &peer : peers) {
    if (sampled_owners
            .emplace(peer.request->runtime_.get(),
                     peer.request->fixed_buffers_.get())
            .second) {
      PlacementCapacity owner_capacity;
      if (peer.request->fixed_buffers_) {
        std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle> movable;
        for (const auto &selected : peers)
          if (selected.request->fixed_buffers_ == peer.request->fixed_buffers_)
            movable.push_back(selected.request->storage_->allocation_accounting());
        for (const auto &budget :
             peer.request->fixed_buffers_->placement_budgets_for_movable_allocations(
                 movable))
          owner_capacity.emplace(budget.resource, budget.available_bytes);
      } else {
        owner_capacity = free_placement_capacity(peer.request->runtime_, {});
      }
      for (const auto &[resource, bytes] : owner_capacity) {
        const auto [found, inserted] = available.emplace(resource, bytes);
        if (!inserted)
          found->second = std::min(found->second, bytes);
      }
    }
    for (const auto &movement : peer.request->movements_) {
      if (!movement)
        continue;
      auto unit = movement->placement_unit();
      if (peer.request->config_.is_fixed_cpu_layer(unit.identity.storage_layer))
        continue;
      const auto retained = unit.charge.retained_page_count;
      const auto layer = unit.identity.storage_layer;
      auto projection_config = peer.request->storage_->config();
      if (!projection_config.physical_layer_residency.empty())
        projection_config.physical_layer_residency[layer] =
            KvPageResidencyTier::Gpu;
      VulkanKvPageStorage projection(peer.request->runtime_,
                                     std::move(projection_config), layer,
                                     peer.request->fixed_buffers_);
      const auto policy_end = std::max(peer.request->planned_token_end_.load(),
                                       peer.policy_token_end);
      // A placement forecast cannot extend beyond this admitted request's
      // context. Use the same clipped token end for either current tier.
      const auto token_limit = std::min<std::int64_t>(
          std::int64_t(peer.request->execution_page_limit()) * peer.request->config_.tokens_per_page,
          std::numeric_limits<int>::max());
      const auto declared_end = std::int64_t(peer.required_pages) *
          peer.request->config_.tokens_per_page;
      const auto projected_tokens = static_cast<int>(std::min<std::int64_t>(
          std::max(std::int64_t(policy_end) + headroom_tokens, declared_end), token_limit));
      const auto comparison_tokens = static_cast<int>(std::min<std::int64_t>(
          std::max(std::int64_t(policy_end) +
              std::max(headroom_tokens, comparison_headroom_tokens.value_or(headroom_tokens)),
              declared_end), token_limit));
      const auto comparison_pages = std::max(
          retained, projection.token_horizon_page_count(comparison_tokens, 0));
      unit.charge.destination_demand = projection.placement_destination_demand(
          layer, projected_tokens, comparison_tokens,
          peer.request->execution_page_limit());
      const auto pages = std::max(
          retained, projection.token_horizon_page_count(projected_tokens, 0));
      int projection_base = retained;
      if (kv_placement_checks_enabled() && peer.request->fixed_buffers_ &&
          unit.current_domain == KvPageResidencyTier::Gpu) {
        const auto provider = peer.request->layer_storage(layer);
        if (!provider || provider->allocation_accounting() !=
                             peer.request->storage_->allocation_accounting()) {
          const std::array detail{
              ProcessFatalContextValue{"request", unit.identity.request.value},
              ProcessFatalContextValue{"request_epoch", unit.identity.request_epoch},
              ProcessFatalContextValue{"layer", static_cast<std::uint64_t>(layer)},
              ProcessFatalContextValue{"generation", unit.identity.generation},
              ProcessFatalContextValue{"runtime", peer.request->runtime_->runtime_identity()}};
          process_fatal_invariant_with_context(
              "kv-placement provider lost its allocation accounting family", detail);
        }
      }
      if (unit.current_domain == KvPageResidencyTier::Gpu)
        projection_base = project_resident_placement(
            available, unit, peer.request->layer_storage(layer), layer,
            retained);
      else {
        unit.charge.resources =
            projection.placement_growth_charges(layer, 0, retained);
        for (auto &charge : unit.charge.resources) {
          charge.actual_allocator_charge_bytes =
              charge.projected_growth_charge_bytes;
          charge.projected_growth_charge_bytes = 0;
        }
      }
      // CPU selection must fund its destination runway before promotion;
      // an already resident GPU unit only needs its existing slots plus the
      // immediate required growth. Both are ranked at the same full horizon.
      const auto charged_pages = unit.current_domain == KvPageResidencyTier::Cpu
                                     ? comparison_pages : pages;
      set_projected_growth(unit, projection.placement_growth_charges(
                                     layer, projection_base, charged_pages));
      unit.charge.comparison_resources =
          projection.placement_growth_charges(layer, 0, comparison_pages);
      unit.charge.projected_page_count = pages;
      unit.charge.projected_token_count = projected_tokens;
      unit.charge.ordering_token_count = policy_end;
      if (regions) {
        PlacementSnapshot::SourceRegion source;
        source.identity = unit.identity;
        source.registry = peer.request->fixed_buffers_;
        source.family = peer.request->storage_->allocation_accounting();
        source.retained_pages = retained;
        source.region.storage_layer = layer;
        source.region.logical_request = unit.identity.request;
        source.region.geometry = projection.fixed_page_geometry(layer);
        if (unit.current_domain == KvPageResidencyTier::Gpu) {
          const auto provider = peer.request->layer_storage(layer);
          source.retained_pages = std::max(source.retained_pages,
              static_cast<std::size_t>(provider->published_extent(layer).references));
        }
        regions->push_back(std::move(source));
      }
      units.push_back(std::move(unit));
    }
  }
  if (units.empty())
    return unavailable("KV placement inventory has no movable units");
  if (revision_.load(std::memory_order_acquire) != revision)
    return unavailable("KV placement inventory revision changed", 0,
                       units.size());
  auto budgets = placement_budgets(units, available);
  if (observation)
    *observation = {"available",  0,           0, revision, revision,
                    peers.size(), units.size()};
  PlacementSnapshot snapshot(revision, std::move(units), std::move(budgets),
                             std::move(regions));
  snapshot.capture_layouts(layout_inputs, region_work, *this);
  return snapshot;
}

VulkanKvPlacementActiveSet::PlacementSnapshot
VulkanKvPlacementActiveSet::snapshot_stopped_placement(
    const QuiescentServiceGate::Exclusive &exclusive, int headroom_tokens,
    std::optional<int> comparison_headroom_tokens,
    std::span<const PreparingPlacementInput> preparing) {
  auto snapshot = collect_placement(headroom_tokens, comparison_headroom_tokens,
                                    &exclusive, nullptr, nullptr, {}, preparing);
  if (!snapshot)
    process_fatal_invariant("stopped KV placement inventory unavailable");
  return std::move(*snapshot);
}

} // namespace vulformer

#endif
