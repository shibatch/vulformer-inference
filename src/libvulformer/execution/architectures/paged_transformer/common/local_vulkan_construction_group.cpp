#include "execution/architectures/paged_transformer/common/local_vulkan_construction_group.hpp"

#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_capacity.hpp"
#include "execution/cpu_provider/cpu_routed_workspace.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace vulformer {

LocalHostResourcePlan
LocalHostResourcePlan::make(const TransformerExecutionConfig &config,
                            std::size_t gpu_count,
                            LocalHostResourceLimit limit) {
  if (!gpu_count || !config.hidden_width || !limit.maximum_rows ||
      !limit.request_slots || !limit.capacity_bytes)
    throw std::invalid_argument("local host construction shape is incomplete");
  if (config.has_routed_experts()) {
    const auto routed = plan_dense_transformer_cpu_routed_workspace(
        config, limit.maximum_rows, config.activation_storage);
    if (limit.cpu_workspace_bytes < routed.bytes())
      throw std::length_error("local routed host workspace is insufficient");
  }
  const auto elements =
      checked::try_multiply(limit.maximum_rows, config.hidden_width);
  const auto bank = elements
                        ? checked::try_multiply(elements.value(), sizeof(float))
                        : checked::Result<std::size_t>::failure();
  const auto pairs = checked::try_multiply(gpu_count, std::size_t{2});
  const auto banks =
      pairs ? checked::try_multiply(pairs.value(), limit.request_slots)
            : checked::Result<std::size_t>::failure();
  const auto staging = bank && banks
                           ? checked::try_multiply(bank.value(), banks.value())
                           : checked::Result<std::size_t>::failure();
  const auto workspace_offset =
      staging ? checked::try_align_up(staging.value(), std::size_t{64})
              : checked::Result<std::size_t>::failure();
  const auto total = workspace_offset
                         ? checked::try_add(workspace_offset.value(),
                                            limit.cpu_workspace_bytes)
                         : checked::Result<std::size_t>::failure();
  const auto allocated =
      total ? checked::try_align_up(total.value(), std::size_t{64})
            : checked::Result<std::size_t>::failure();
  if (!allocated)
    throw std::overflow_error("local host construction size overflows");
  if (allocated.value() > limit.capacity_bytes)
    throw std::length_error("local host construction exceeds CPU memory limit");
  return {bank.value(), banks.value(), workspace_offset.value(),
          limit.cpu_workspace_bytes, allocated.value()};
}

LocalVulkanConstructionGroup LocalVulkanConstructionGroup::prepare(
    std::shared_ptr<const TransformerVulkanExecutionProfile> profile,
    const LocalFixedWeightAssignment &assignment,
    std::span<const LocalVulkanWeightDevice> devices,
    const TransformerVulkanBackendLimits &geometry,
    std::span<const LocalVulkanKvDeviceLimit> kv_budgets, int tokens_per_page,
    int pages_per_physical_layer, LocalHostResourceLimit host_limit,
    ComputationMode computation_mode) {
  if (!profile || host_limit.request_slots != geometry.request_slots ||
      host_limit.maximum_rows != geometry.maximum_rows ||
      devices.size() != assignment.gpu_handles().size() ||
      kv_budgets.size() != devices.size())
    throw std::invalid_argument("local construction owners disagree");
  if (!host_limit.cpu_workspace_bytes &&
      std::any_of(assignment.source_places().begin(),
                  assignment.source_places().end(),
                  [&](LocalDeviceHandle place) {
                    return assignment.inventory().device(place).kind ==
                           LocalDeviceKind::Cpu;
                  }))
    throw std::invalid_argument("CPU placement needs planned host workspace");
  LocalVulkanConstructionGroup result;
  result.host_plan_ = LocalHostResourcePlan::make(profile->config(),
                                                  devices.size(), host_limit);
  result.host_lines_ = std::make_shared<std::vector<HostArenaLine>>(
      result.host_plan_.allocated_bytes / 64);
  auto weights = LocalPreparedVulkanWeightGroup::prepare(
      profile, assignment, devices, geometry, computation_mode);
  result.resources_ = LocalVulkanRequestResourceGroup::prepare(
      std::move(weights), assignment, std::move(profile), kv_budgets,
      tokens_per_page, pages_per_physical_layer, host_limit.request_slots);
  return result;
}

std::span<std::byte>
LocalVulkanConstructionGroup::activation_bank(std::size_t index) {
  if (index >= host_plan_.activation_banks)
    throw std::out_of_range("local activation bank is absent");
  auto *bytes = reinterpret_cast<std::byte *>(host_lines_->data());
  return {bytes + index * host_plan_.activation_bank_bytes,
          host_plan_.activation_bank_bytes};
}

std::shared_ptr<TensorStorage>
LocalVulkanConstructionGroup::activation_bank_storage(std::size_t index) {
  auto bank = activation_bank(index);
  return TensorStorage::make_host_mutable_external_view(
      Place::local_cpu(), TensorMemoryKind::HostPageable, host_lines_,
      bank.data(), bank.size());
}

std::span<std::byte> LocalVulkanConstructionGroup::cpu_workspace() {
  auto *bytes = reinterpret_cast<std::byte *>(host_lines_->data());
  return {bytes + host_plan_.cpu_workspace_offset_bytes,
          host_plan_.cpu_workspace_bytes};
}

} // namespace vulformer
