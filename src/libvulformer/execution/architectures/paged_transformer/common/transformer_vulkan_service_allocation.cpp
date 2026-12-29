#include "transformer_vulkan_service_allocation.hpp"

#ifdef VULFORMER_ENABLE_VULKAN
#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"
#include "execution/service_runtime/cached_token_capacity.hpp"
#include "execution/vulkan_provider/vulkan_model_capacity.hpp"
#include "model_utils.hpp"
#include "paged_transformer_service_limits.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace vulformer {
namespace {

bool has_qwen4_device_history(const Qwen4MoeModelPackage *qwen4,
                              std::size_t layer) {
  if (!qwen4)
    return false;
  const auto &parameters = qwen4->layers.at(layer);
  return parameters.ple || parameters.indexer;
}

RequestPagedKvConfig construction_geometry(RequestPagedKvConfig geometry) {
  // This inventory describes construction, not a live request. Preserve a
  // valid template identity in the retained geometry itself: native placement
  // also passes it to the physical page-capacity projector before allocation.
  constexpr std::uint64_t construction_template_id = 1;
  geometry.request = RequestId{construction_template_id};
  return geometry;
}
// Compose driver charges only; each lower owner supplies its own heap/layout.
void add_charge(std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &totals,
                const VulkanBufferAllocationRequirement &allocation) {
  if (allocation.heap_index >= totals.size())
    throw std::logic_error("service allocation plan has no physical heap");
  const auto sum =
      checked::try_add(totals[allocation.heap_index], allocation.bytes);
  if (!sum)
    throw std::length_error("service allocation heap charge overflows");
  totals[allocation.heap_index] = sum.value();
}
// This is observation of an owning allocation. Leases and aliases must never
// contribute another charge. No logging/string construction on a matching path.
void check_buffer(const std::shared_ptr<VulkanRuntime> &runtime,
                  std::string_view owner,
                  const VulkanBufferAllocationRequirement &planned,
                  const VulkanDeviceBuffer &actual) {
  if (actual.runtime() == runtime &&
      actual.allocation_heap_index() == planned.heap_index &&
      actual.allocation_size() == planned.bytes)
    return;
  throw std::logic_error(
      "capacity-plan mismatch: owner=" + std::string(owner) +
      " device=" + std::string(runtime->physical_device_name()) +
      " expected_heap=" + std::to_string(planned.heap_index) +
      " planned_bytes=" + std::to_string(planned.bytes) +
      " actual_heap=" + std::to_string(actual.allocation_heap_index()) +
      " actual_bytes=" + std::to_string(actual.allocation_size()) +
      " same_runtime=" + std::to_string(actual.runtime() == runtime));
}
void check_presence(const std::shared_ptr<VulkanRuntime> &runtime,
                    std::string_view owner, bool planned, bool actual) {
  if (planned != actual)
    throw std::logic_error(
        "capacity-plan resource mismatch: owner=" + std::string(owner) +
        " device=" + std::string(runtime->physical_device_name()) + " planned=" +
        std::to_string(planned) + " actual=" + std::to_string(actual));
}

void check_initialized_backing(
    const std::shared_ptr<VulkanRuntime> &runtime, std::string_view owner,
    const VulkanBufferAllocationRequirement &allocation,
    const VulkanInitializedBufferPool::BackingSpec &spec,
    const VulkanInitializedBufferPool &pool, std::size_t index) {
  const auto owned = pool.snapshot(index);
  const auto &buffer = pool.backing(index);
  if (owned.physical_allocations) {
    check_buffer(runtime, owner, allocation, buffer);
    return;
  }
  // An imported range borrows a larger allocation. Validate the exact
  // authorized extent and the backing's immutable physical properties.
  if (owned.free_bytes != spec.size || buffer.runtime() != runtime ||
      (buffer.usage() & spec.usage) != spec.usage ||
      (buffer.memory_properties() & spec.properties) != spec.properties)
    throw std::logic_error("capacity-plan borrowed range differs from plan: owner=" +
                           std::string(owner));
}

// Encoded status remains host-visible storage, independently of whether
// recurrent history borrows an already charged device-local range.
std::shared_ptr<VulkanInitializedBufferPool> create_encoded_status(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const std::optional<TransformerVulkanServiceAllocation::EncodedStatus> &selected,
    bool verify) {
  if (!selected)
    return {};
  auto pool = VulkanInitializedBufferPool::create(runtime, {&selected->backing, 1});
  if (verify)
    check_initialized_backing(runtime, "encoded_status", selected->allocation,
                              selected->backing, *pool, 0);
  return pool;
}
} // namespace

TransformerVulkanServiceAllocation::Dimensions
TransformerVulkanServiceAllocation::Dimensions::resolve(
    const TransformerExecutionConfig &config,
    const PagedTransformerMultiRequestLimits &limits, std::size_t prefill_rows,
    int tokens_per_page, const Qwen4MoeModelPackage *qwen4) {
  Dimensions result;
  result.active_requests = limits.max_active_requests;
  result.pending_requests = limits.max_pending_submissions;
  result.retained_histories = limits.retained_continuations.entries;
  // Qwen 4's sparse index can span the full context. Fund the live histories
  // at bootstrap and let dynamic slot growth add recurrent arenas. An idle
  // logical continuation retains a warm backing only while capacity permits.
  result.recurrent_states = qwen4 && limits.dynamic_execution_slots
      ? std::min(limits.max_active_requests, limits.max_completed_results)
      : limits.recurrent_state_capacity();
  result.maximum_cached_tokens =
      std::min(config.maximum_sequence_length,
               cached_input_token_count(limits.max_prompt_tokens,
                                        limits.max_generation_tokens));
  result.idle_eviction = limits.idle_gpu_kv_eviction;
  if (tokens_per_page > 0)
    result.maximum_pages = checked_cached_token_page_count(
        result.maximum_cached_tokens,
        static_cast<std::size_t>(tokens_per_page));
  result.attention_ranges =
      checked_mul(limits.max_active_requests,
                  checked_add(prefill_rows, config.layer_count));
  return result;
}

namespace {
std::optional<TransformerVulkanServiceAllocation::EncodedStatus>
plan_encoded_status(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const RequestPagedKvConfig &geometry, std::size_t slots) {
  if (!geometry.block_format)
    return {};
  const auto alignment = std::max<std::size_t>(
      sizeof(std::uint32_t),
      runtime->capability_snapshot().min_storage_buffer_offset_alignment);
  const auto stride = checked::try_align_up(sizeof(std::uint32_t), alignment);
  if (!stride)
    throw std::length_error("encoded GPU KV status stride overflows");
  const auto per_request =
      checked_mul(stride.value(),
                  static_cast<std::size_t>(geometry.physical_layer_count()));
  const auto bytes = checked_mul(per_request, slots);
  if (!bytes ||
      bytes > runtime->capability_snapshot().single_storage_buffer_limit())
    throw std::length_error(
        "encoded GPU KV status backing exceeds buffer range");
  VulkanInitializedBufferPool::BackingSpec backing{
      bytes, vk::BufferUsageFlagBits::eStorageBuffer,
      vk::MemoryPropertyFlagBits::eHostVisible |
          vk::MemoryPropertyFlagBits::eHostCoherent,
      VulkanBufferMappingMode::Persistent};
  return TransformerVulkanServiceAllocation::EncodedStatus{
      backing, runtime->buffer_allocation_requirement(
                   backing.size, backing.usage, backing.properties)};
}
} // namespace

std::optional<TransformerVulkanServiceAllocation::EncodedStatus>
TransformerVulkanServiceAllocation::resolve_encoded_status(
    const std::shared_ptr<VulkanRuntime> &runtime,
    const RequestPagedKvConfig &geometry,
    const PagedTransformerMultiRequestLimits &limits) {
  if (!geometry.block_format)
    return {};
  // Keep one publication overlap alongside retained and pending owners.
  constexpr std::size_t publication_status_slots = 1;
  const auto live = checked_add(
      checked_add(limits.max_active_requests, limits.max_pending_submissions),
      checked_add(limits.retained_continuations.entries,
                  publication_status_slots));
  return plan_encoded_status(runtime, geometry, live);
}

TransformerVulkanServiceAllocation::Selection
TransformerVulkanServiceAllocation::primary_selection(
    std::shared_ptr<VulkanRuntime> runtime, ModelInstanceAuthority model,
    const TransformerExecutionConfig &config, RequestPagedKvConfig geometry,
    std::span<const FixedWeightPlace> dense_places, KvMode mode,
    bool reloadable_weights, const Qwen4MoeModelPackage *qwen4) {
  Selection result;
  result.runtime = std::move(runtime);
  result.model_instance = model;
  result.geometry = construction_geometry(std::move(geometry));
  if (!config.paged_attention_layer_count())
    mode = KvMode::Cpu;
  result.kv_mode = mode;
  if (mode == KvMode::Cpu)
    result.geometry.tokens_per_page = 0;
  result.reloadable_weights = reloadable_weights;
  if (mode != KvMode::Cpu) {
    result.geometry.residency = KvPageResidencyTier::Gpu;
    result.geometry.backing = KvPageBackingKind::GpuMemory;
  }
  if (!dense_places.empty() && dense_places.size() != config.layer_count)
    throw std::invalid_argument("service allocation has incomplete primary placement");
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    if ((config.attention_kind(layer) == TransformerAttentionKind::GatedDelta ||
         has_qwen4_device_history(qwen4, layer)) &&
        (dense_places.empty() || dense_places[layer] == FixedWeightPlace::Gpu))
      result.recurrent_layers.push_back(layer);
  return result;
}

TransformerVulkanServiceAllocation::Selection
TransformerVulkanServiceAllocation::local_selection(
    std::shared_ptr<VulkanRuntime> runtime, ModelInstanceAuthority model,
    const TransformerExecutionConfig &config, RequestPagedKvConfig geometry,
    const LocalFixedWeightAssignment &assignment, LocalDeviceHandle device,
    KvMode mode, bool cpu_layers_use_gpu_attention,
    const Qwen4MoeModelPackage *qwen4) {
  Selection result;
  result.runtime = std::move(runtime);
  result.model_instance = model;
  result.geometry = construction_geometry(std::move(geometry));
  if (!config.paged_attention_layer_count())
    mode = KvMode::Cpu;
  result.kv_mode = mode;
  if (mode == KvMode::Cpu)
    result.geometry.tokens_per_page = 0;
  auto &kv = result.geometry;
  kv.residency = KvPageResidencyTier::Gpu;
  kv.backing = KvPageBackingKind::GpuMemory;
  kv.physical_layer_residency.assign(
      static_cast<std::size_t>(kv.physical_layer_count()),
      KvPageResidencyTier::Cpu);
  const auto places = assignment.dense_layer_places();
  if (places.size() != config.layer_count)
    throw std::invalid_argument(
        "service allocation has incomplete local placement");
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    if (config.attention_kind(layer) == TransformerAttentionKind::GatedDelta) {
      if (places[layer] == device)
        result.recurrent_layers.push_back(layer);
      continue;
    }
    if (places[layer] == device && has_qwen4_device_history(qwen4, layer))
      result.recurrent_layers.push_back(layer);
    if (mode == KvMode::Cpu)
      continue;
    const bool cpu = assignment.inventory().device(places[layer]).kind ==
                     LocalDeviceKind::Cpu;
    if (places[layer] != device &&
        !(cpu && cpu_layers_use_gpu_attention &&
          assignment.gpu_for_unit_or_preceding(layer + 1) == device))
      continue;
    const auto paged = config.paged_attention_index(layer);
    const auto storage = kv.storage_layer(static_cast<int>(*paged));
    kv.physical_layer_residency[static_cast<std::size_t>(storage)] =
        KvPageResidencyTier::Gpu;
  }
  return result;
}

TransformerVulkanServiceAllocation TransformerVulkanServiceAllocation::resolve(
    Selection selected, const TransformerExecutionConfig &config,
    const PagedTransformerMultiRequestLimits &limits,
    std::size_t prefill_rows, const Qwen4MoeModelPackage *qwen4) {
  if (!selected.runtime || !selected.model_instance.is_valid())
    throw std::invalid_argument(
        "service allocation selection has no runtime/model");
  TransformerVulkanServiceAllocation result;
  result.selection = std::move(selected);
  const auto &selection = result.selection;
  const auto &runtime = selection.runtime;
  const auto &geometry = selection.geometry;
  result.dimensions = Dimensions::resolve(config, limits, prefill_rows,
                                          geometry.tokens_per_page, qwen4);
  const auto verification_rows = qwen4 && (limits.mtp_draft_tokens || limits.qwen4_mtp_auto)
      ? std::min({limits.qwen4_mtp_auto ? kQwen4StartupVerificationRows
                                       : checked_add(limits.mtp_draft_tokens, std::size_t{1}),
                  limits.max_packed_rows, config.maximum_sequence_length})
      : 0;
  result.recurrent = TransformerVulkanRecurrentStorage::plan(
      runtime, config, selection.recurrent_layers,
      result.dimensions.recurrent_states, qwen4, result.dimensions.maximum_cached_tokens,
      verification_rows);
  if (selection.kv_mode == KvMode::Cpu || !geometry.layer_count)
    return result;
  if (geometry.tokens_per_page <= 0 || !result.dimensions.maximum_pages)
    throw std::invalid_argument("GPU service allocation has no page geometry");
  std::vector<std::uint8_t> owned(
      static_cast<std::size_t>(geometry.physical_layer_count()));
  for (int layer = 0; layer < geometry.physical_layer_count(); ++layer)
    owned[static_cast<std::size_t>(layer)] =
        geometry.storage_layer(layer) == layer &&
        geometry.residency_for_layer(layer) == KvPageResidencyTier::Gpu;
  if (std::none_of(owned.begin(), owned.end(),
                   [](auto value) { return value; }))
    return result;
  const bool adaptive = selection.kv_mode == KvMode::AdaptiveGpu;
  if (adaptive || limits.idle_gpu_kv_eviction || selection.reloadable_weights) {
    const auto window_tokens =
        std::max(VulkanKvMovementStagingPool::default_window_tokens,
                 geometry.tokens_per_page);
    result.movement = VulkanKvMovementStagingPool::plan(
        runtime, geometry, window_tokens, limits.max_active_requests, 0, owned);
    if (adaptive || limits.idle_gpu_kv_eviction ||
        limits.retained_continuations.entries) {
      const auto bytes =
          checked_mul(result.movement->window_bytes,
                      VulkanKvMovementStagingPool::maintenance_window_count);
      result.maintenance = VulkanKvMovementStagingPool::plan(
          runtime, geometry, window_tokens, 1, bytes, owned);
    }
  }
  result.encoded_status = resolve_encoded_status(runtime, geometry, limits);
  result.compaction = VulkanKvCompactionScratch::plan(
      runtime, geometry, limits.kv_defrag_scratch_bytes);
  result.compaction->mode = limits.relocation_plan;
  result.compaction->amplification = limits.relocation_amplification;
  return result;
}

TransformerVulkanServiceAllocation::KvResources
TransformerVulkanServiceAllocation::create_kv_resources() const {
  KvResources result;
  if (movement && maintenance) {
    auto [ordinary, exclusive] = VulkanKvMovementStagingPool::create_shared(*movement, *maintenance);
    result.movement = std::move(ordinary);
    result.maintenance = std::move(exclusive);
  } else if (movement) {
    result.movement = VulkanKvMovementStagingPool::create(*movement);
  } else if (maintenance) {
    result.maintenance = VulkanKvMovementStagingPool::create(*maintenance);
  }
  result.encoded_status = create_encoded_status(selection.runtime, encoded_status, false);
  check_kv_resources(result);
  return result;
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
TransformerVulkanServiceAllocation::AddedSlotPlan::charge_by_heap() const {
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> result{};
  if (encoded_status)
    add_charge(result, encoded_status->allocation);
  for (const auto &allocation : recurrent.allocations)
    add_charge(result, allocation);
  return result;
}

std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement>
TransformerVulkanServiceAllocation::AddedSlotPlan::recurrent_workspace_requirements(
    std::size_t first_slot, VulkanKvWorkspacePurpose purpose) const {
  std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement> result;
  result.reserve(recurrent.backings.size());
  for (std::size_t index = 0; index < recurrent.backings.size(); ++index) {
    // Each backing contains at least one history, so consecutive growth
    // groups cannot overlap these semantic indices. Float state alignment
    // is tightened by the registry's selected device-alignment geometry.
    const auto logical = checked_add(first_slot, index);
    result.push_back({recurrent.backings[index].size, alignof(float),
        VulkanKvFixedBufferRegistry::WorkspaceAddress::Stable,
        {{}, purpose, logical}});
  }
  return result;
}

TransformerVulkanServiceAllocation::AddedSlotPlan
TransformerVulkanServiceAllocation::plan_added_slot_resources(
    std::size_t slots) const {
  AddedSlotPlan result;
  const auto &runtime = selection.runtime;
  if (encoded_status) {
    result.encoded_status =
        plan_encoded_status(runtime, selection.geometry, slots);
    if (!result.encoded_status)
      throw std::logic_error("encoded GPU KV status growth lacks its format");
  }
  if (!recurrent.logical_layers.empty())
    result.recurrent = TransformerVulkanRecurrentStorage::resize(recurrent, slots);
  return result;
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
TransformerVulkanServiceAllocation::forecast_added_slot_charge(
    std::size_t slots) const {
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> result{};
  if (!slots)
    return result;
  result = plan_added_slot_resources(1).charge_by_heap();
  for (auto &bytes : result) {
    const auto total = checked::try_multiply(bytes, slots);
    if (!total)
      throw std::length_error("service slot forecast heap charge overflows");
    bytes = total.value();
  }
  return result;
}

TransformerVulkanServiceAllocation::AddedSlotResources
TransformerVulkanServiceAllocation::create_added_slot_resources(
    std::size_t slots) const {
  return create_added_slot_resources(plan_added_slot_resources(slots));
}

TransformerVulkanServiceAllocation::AddedSlotResources
TransformerVulkanServiceAllocation::create_added_slot_resources(AddedSlotPlan selected) const {
  AddedSlotResources result;
  const auto &runtime = selection.runtime;
  result.encoded_status = create_encoded_status(runtime, selected.encoded_status, true);
  if (!selected.recurrent.logical_layers.empty()) {
    result.recurrent = TransformerVulkanRecurrentStorage::create(
        std::move(selected.recurrent));
    const auto &plan = result.recurrent->storage_plan();
    for (std::size_t index = 0; index < plan.allocations.size(); ++index)
      check_initialized_backing(runtime, "added_recurrent_history",
                                plan.allocations[index], plan.backings[index],
                                *result.recurrent->pool(), index);
  }
  return result;
}

TransformerVulkanServiceAllocation::AddedSlotResources
TransformerVulkanServiceAllocation::create_added_slot_resources_from_ranges(
    AddedSlotPlan selected,
    std::span<const VulkanInitializedBufferPool::RetainedBackingSpec> recurrent_ranges) const {
  AddedSlotResources result;
  if (selected.recurrent.runtime && selected.recurrent.runtime != selection.runtime)
    throw std::invalid_argument("added recurrent plan belongs to another runtime");
  if (recurrent_ranges.size() != selected.recurrent.backings.size())
    throw std::invalid_argument("added recurrent grants differ from their plan");
  result.encoded_status = create_encoded_status(selection.runtime, selected.encoded_status, true);
  if (!selected.recurrent.logical_layers.empty())
    result.recurrent = TransformerVulkanRecurrentStorage::create_from_ranges(
        std::move(selected.recurrent), recurrent_ranges);
  return result;
}

void TransformerVulkanServiceAllocation::check_recurrent_storage(
    const TransformerVulkanRecurrentStorage &storage) const {
  if (!VulkanModelCapacity::checks_enabled())
    return;
  const auto &runtime = selection.runtime;
  const auto &pool = storage.pool();
  check_presence(runtime, "recurrent_history", !recurrent.backings.empty(),
                 bool(pool));
  if (!pool)
    return;
  if (pool->backing_count() != recurrent.allocations.size() ||
      storage.storage_plan().logical_layers != recurrent.logical_layers ||
      storage.storage_plan().layout != recurrent.layout ||
      storage.storage_plan().state_capacity != recurrent.state_capacity)
    throw std::logic_error(
        "capacity-plan recurrent inventory differs from construction");
  for (std::size_t index = 0; index < recurrent.allocations.size(); ++index)
    check_initialized_backing(runtime, "recurrent_history", recurrent.allocations[index],
                              recurrent.backings[index], *pool, index);
}

void TransformerVulkanServiceAllocation::check_kv_resources(
    const KvResources &resources) const {
  if (!VulkanModelCapacity::checks_enabled())
    return;
  const auto &runtime = selection.runtime;
  check_presence(runtime, "movement", movement.has_value(),
                 bool(resources.movement));
  check_presence(runtime, "maintenance", maintenance.has_value(),
                 bool(resources.maintenance));
  check_presence(runtime, "encoded_status", encoded_status.has_value(),
                 bool(resources.encoded_status));
  if (movement)
    check_buffer(runtime, "movement", movement->allocation,
                 resources.movement->backing());
  if (maintenance)
    check_buffer(runtime, "maintenance", maintenance->allocation,
                 resources.maintenance->backing());
  if (encoded_status)
    check_initialized_backing(runtime, "encoded_status", encoded_status->allocation,
                              encoded_status->backing, *resources.encoded_status, 0);
}

void TransformerVulkanServiceAllocation::check_registry(
    const VulkanKvFixedBufferRegistry &registry) const {
  if (!VulkanModelCapacity::checks_enabled())
    return;
  const auto &runtime = selection.runtime;
  const auto &scratch = registry.compaction_scratch();
  check_presence(runtime, "compaction_scratch", compaction.has_value(),
                 bool(scratch));
  if (compaction)
    check_buffer(runtime, "compaction_scratch", compaction->allocation,
                 scratch->buffer());
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
TransformerVulkanServiceAllocation::external_registry_charge_by_heap() const {
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> result{};
  for (const auto &allocation : recurrent.allocations)
    add_charge(result, allocation);
  if (movement)
    add_charge(result, movement->allocation);
  if (maintenance)
    add_charge(result, maintenance->allocation);
  if (encoded_status)
    add_charge(result, encoded_status->allocation);
  return result;
}

std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
TransformerVulkanServiceAllocation::fixed_charge_by_heap() const {
  auto result = external_registry_charge_by_heap();
  if (compaction)
    add_charge(result, compaction->allocation);
  return result;
}
} // namespace vulformer
#endif
