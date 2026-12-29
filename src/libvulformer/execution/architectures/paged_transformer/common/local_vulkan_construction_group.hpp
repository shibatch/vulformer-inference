#pragma once

#include "execution/architectures/paged_transformer/common/local_vulkan_request_resource_group.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vulformer {

struct LocalHostResourceLimit {
  std::size_t maximum_rows = 0;
  std::size_t request_slots = 0;
  // Supplied by the CPU provider's model-specific workspace planner.
  std::size_t cpu_workspace_bytes = 0;
  std::size_t capacity_bytes = 0;
};

struct LocalHostResourcePlan {
  std::size_t activation_bank_bytes = 0;
  std::size_t activation_banks = 0;
  std::size_t cpu_workspace_offset_bytes = 0;
  std::size_t cpu_workspace_bytes = 0;
  std::size_t allocated_bytes = 0;

  static LocalHostResourcePlan make(const TransformerExecutionConfig &config,
                                    std::size_t gpu_count,
                                    LocalHostResourceLimit limit);
};

// Direct M20.2 construction boundary. The host arena is allocated before any
// immutable GPU upload; A and B retain all per-device owners until the whole
// group can be returned. A failure destroys the local owners before
// publication.
class LocalVulkanConstructionGroup final {
public:
  static LocalVulkanConstructionGroup
  prepare(std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
          const LocalFixedWeightAssignment &assignment,
          std::span<const LocalVulkanWeightDevice> devices,
          const TransformerVulkanBackendLimits &geometry,
          std::span<const LocalVulkanKvDeviceLimit> kv_budgets,
          int tokens_per_page, int pages_per_physical_layer,
          LocalHostResourceLimit host_limit,
          ComputationMode computation_mode = ComputationMode::Performance);

  const LocalHostResourcePlan &host_plan() const noexcept { return host_plan_; }
  std::span<std::byte> activation_bank(std::size_t index);
  std::shared_ptr<TensorStorage> activation_bank_storage(std::size_t index);
  std::span<std::byte> cpu_workspace();
  const LocalVulkanRequestResourceGroup &resources() const noexcept {
    return resources_;
  }

private:
  struct alignas(64) HostArenaLine {
    std::byte bytes[64];
  };
  LocalHostResourcePlan host_plan_;
  std::shared_ptr<std::vector<HostArenaLine>> host_lines_;
  LocalVulkanRequestResourceGroup resources_;
};

} // namespace vulformer
