#include "execution/architectures/paged_transformer/common/local_vulkan_request_resource_group.hpp"

#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_capacity.hpp"
#include "vulkan_runtime.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {

std::vector<std::size_t> plan_local_vulkan_recurrent_layers(
    const TransformerExecutionConfig &config,
    const LocalFixedWeightAssignment &assignment, LocalDeviceHandle device) {
  if (assignment.dense_layer_places().size() != config.layer_count)
    throw std::invalid_argument("recurrent layer placement count differs");
  std::vector<std::size_t> result;
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    if (config.attention_kind(layer) == TransformerAttentionKind::GatedDelta &&
        assignment.dense_layer_places()[layer] == device)
      result.push_back(layer);
  return result;
}

LocalVulkanKvGeometryPlan
plan_local_vulkan_kv_geometry(const TransformerExecutionConfig &config,
                              const LocalFixedWeightAssignment &assignment,
                              LocalDeviceHandle device, int tokens_per_page) {
  assignment.validate_shared_kv_placement(config.layer_kv_storage);
  auto full = plan_dense_transformer_paged_kv_geometry(config);
  LocalVulkanKvGeometryPlan plan;
  auto &local = plan.config;
  auto &semantic_layers = plan.semantic_layers;
  auto &physical_owner_local_layers = plan.physical_owner_local_layers;
  // This geometry is a construction template, not a live request. Validation
  // still requires a nonzero identity; a service replaces it when binding a
  // request to the prepared backing.
  local.request = RequestId{1};
  local.tokens_per_page = tokens_per_page;
  local.residency = KvPageResidencyTier::Gpu;
  local.backing = KvPageBackingKind::GpuMemory;
  local.kv_head_count = full.kv_head_count;
  for (std::size_t layer = 0; layer < assignment.dense_layer_places().size();
       ++layer) {
    const auto paged_layer = config.paged_attention_index(layer);
    if (!paged_layer || assignment.dense_layer_places()[layer] != device)
      continue;
    if (semantic_layers.size() >=
        static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::overflow_error("local KV layer count overflows");
    // Placement and semantic_layers retain logical model indices; the KV
    // inventory contains only paged-attention layers of a hybrid schedule.
    auto geometry = full.layer(static_cast<int>(*paged_layer));
    const auto owner = config.layer_kv_storage.empty()
                           ? layer
                           : config.layer_kv_storage.at(layer);
    if (owner == layer) {
      geometry.storage_layer = static_cast<int>(semantic_layers.size());
      physical_owner_local_layers.push_back(geometry.storage_layer);
    } else {
      const auto found =
          std::find(semantic_layers.begin(), semantic_layers.end(), owner);
      if (found == semantic_layers.end())
        throw std::invalid_argument("shared KV owner is on another device");
      geometry.storage_layer =
          static_cast<int>(std::distance(semantic_layers.begin(), found));
    }
    local.key_head_dim = std::max(local.key_head_dim, geometry.key_row_width());
    local.value_head_dim =
        std::max(local.value_head_dim, geometry.value_row_width());
    local.layer_geometry.push_back(geometry);
    semantic_layers.push_back(layer);
  }
  local.layer_count = static_cast<int>(semantic_layers.size());
  if (!local.layer_count)
    return plan;
  local.validate();
  return plan;
}

LocalVulkanRequestResourceGroup LocalVulkanRequestResourceGroup::prepare(
    LocalPreparedVulkanWeightGroup weights,
    const LocalFixedWeightAssignment &assignment,
    std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
    std::span<const LocalVulkanKvDeviceLimit> budgets, int tokens_per_page,
    int pages_per_physical_layer, std::size_t request_slots) {
  if (!profile || tokens_per_page <= 0 || pages_per_physical_layer <= 0 ||
      !request_slots || budgets.size() != weights.entries().size() ||
      weights.inventory_owner() != assignment.inventory_owner() ||
      weights.manifest_owner() != assignment.manifest_owner() ||
      weights.profile_owner() != profile ||
      !std::equal(
          weights.source_places().begin(), weights.source_places().end(),
          assignment.source_places().begin(), assignment.source_places().end()))
    throw std::invalid_argument("local request resource plan is incomplete");
  LocalVulkanRequestResourceGroup result;
  result.weights_ = std::move(weights);
  result.entries_.reserve(budgets.size());
  for (const auto &budget : budgets) {
    const auto &weight = result.weights_.entry(budget.handle);
    const auto &runtime = weight.runtime;
    if (budget.selected_heap_budget_bytes >
            weight.memory_limit_bytes - weight.requirement.required_bytes ||
        std::any_of(
            result.entries_.begin(), result.entries_.end(),
            [&](const auto &entry) { return entry.handle == budget.handle; }))
      throw std::invalid_argument("local KV budget is invalid or duplicated");
    LocalVulkanRequestResourceEntry entry;
    entry.handle = budget.handle;
    auto geometry = plan_local_vulkan_kv_geometry(
        profile->config(), assignment, budget.handle, tokens_per_page);
    entry.local_kv_geometry = std::move(geometry.config);
    entry.semantic_layers = std::move(geometry.semantic_layers);
    entry.physical_owner_local_layers =
        std::move(geometry.physical_owner_local_layers);
    if (entry.semantic_layers.empty()) {
      result.entries_.push_back(std::move(entry));
      continue;
    }
    if (!budget.selected_heap_budget_bytes)
      throw std::invalid_argument("assigned GPU KV layers need a local budget");
    auto scratch =
        VulkanKvCompactionScratch::create(runtime, entry.local_kv_geometry);
    const auto selected_heap = runtime->selected_device_local_heap_index();
    const auto scratch_charge =
        scratch->buffer().allocation_heap_index() == selected_heap
            ? scratch->buffer().allocation_size()
            : 0;
    if (scratch_charge > budget.selected_heap_budget_bytes)
      throw std::length_error("local KV scratch exceeds device budget");
    auto available = runtime->available_device_heap_bytes();
    available[selected_heap] = std::min<std::uint64_t>(
        available[selected_heap],
        budget.selected_heap_budget_bytes - scratch_charge);
    entry.kv_registry = VulkanKvFixedBufferRegistry::create_for_kv(
        runtime, entry.local_kv_geometry, pages_per_physical_layer, {},
        std::move(scratch), available);
    const auto total = entry.kv_registry->charge_by_heap()[selected_heap];
    if (total > budget.selected_heap_budget_bytes)
      throw std::length_error("local KV pool exceeds device budget");
    entry.selected_heap_charge_bytes = total;
    entry.layer_storage.reserve(entry.physical_owner_local_layers.size());
    for (const auto local_layer : entry.physical_owner_local_layers)
      entry.layer_storage.push_back(std::make_unique<VulkanKvPageStorage>(
          runtime, entry.local_kv_geometry, local_layer, entry.kv_registry));
    result.entries_.push_back(std::move(entry));
  }
  return result;
}

const LocalVulkanRequestResourceEntry &
LocalVulkanRequestResourceGroup::entry(LocalDeviceHandle handle) const {
  (void)weights_.entry(handle);
  const auto found =
      std::find_if(entries_.begin(), entries_.end(),
                   [&](const auto &entry) { return entry.handle == handle; });
  if (found == entries_.end())
    throw std::invalid_argument("local request resource is absent");
  return *found;
}

} // namespace vulformer
