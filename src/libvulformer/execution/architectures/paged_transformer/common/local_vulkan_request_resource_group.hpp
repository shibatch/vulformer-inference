#pragma once

#include "execution/architectures/paged_transformer/common/local_prepared_vulkan_weight_group.hpp"
#include "execution/vulkan_provider/vulkan_kv_page_storage.hpp"

#include <memory>
#include <span>
#include <vector>

namespace vulformer {

struct LocalVulkanKvDeviceLimit {
  LocalDeviceHandle handle;
  std::size_t selected_heap_budget_bytes = 0;
};

struct LocalVulkanKvGeometryPlan {
  RequestPagedKvConfig config;
  std::vector<std::size_t> semantic_layers;
  std::vector<int> physical_owner_local_layers;
};

LocalVulkanKvGeometryPlan
plan_local_vulkan_kv_geometry(const TransformerExecutionConfig &config,
                              const LocalFixedWeightAssignment &assignment,
                              LocalDeviceHandle device, int tokens_per_page);

// Recurrent state follows the layer's mathematical provider, independently
// of the full-attention KV tier or the preceding GPU's attention provider.
std::vector<std::size_t> plan_local_vulkan_recurrent_layers(
    const TransformerExecutionConfig &config,
    const LocalFixedWeightAssignment &assignment, LocalDeviceHandle device);

struct LocalVulkanRequestResourceEntry {
  LocalDeviceHandle handle;
  RequestPagedKvConfig local_kv_geometry;
  std::vector<std::size_t> semantic_layers;
  std::vector<int> physical_owner_local_layers;
  std::shared_ptr<VulkanKvFixedBufferRegistry> kv_registry;
  std::vector<std::unique_ptr<VulkanKvPageStorage>> layer_storage;
  std::uint64_t selected_heap_charge_bytes = 0;
};

// The prepared weight owners already retain request workspaces, decode row
// pools and attention banks. This step adds only the disjoint per-device KV
// backing and page-table inventory, retaining weights for its whole lifetime.
class LocalVulkanRequestResourceGroup final {
public:
  static LocalVulkanRequestResourceGroup
  prepare(LocalPreparedVulkanWeightGroup weights,
          const LocalFixedWeightAssignment &assignment,
          std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
          std::span<const LocalVulkanKvDeviceLimit> budgets,
          int tokens_per_page, int pages_per_physical_layer,
          std::size_t request_slots);

  const LocalVulkanRequestResourceEntry &entry(LocalDeviceHandle handle) const;
  const LocalPreparedVulkanWeightGroup &weights() const noexcept {
    return weights_;
  }
  std::span<const LocalVulkanRequestResourceEntry> entries() const noexcept {
    return entries_;
  }

private:
  LocalPreparedVulkanWeightGroup weights_;
  std::vector<LocalVulkanRequestResourceEntry> entries_;
};

} // namespace vulformer
