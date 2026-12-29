#pragma once

#include "execution/placement/local_fixed_weight_assignment.hpp"
#include "execution/vulkan_provider/vulkan_expert_batch.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace vulformer {

struct LocalRoutedExpertDelivery {
  VulkanExpertBatchRowMap row;
  LocalDeviceHandle source;
  LocalDeviceHandle destination;
};

// Projects the existing physical expert row map through exact whole-expert
// ownership. This does not reroute or choose a different expert.
void plan_local_routed_expert_deliveries(
    const LocalFixedWeightAssignment &assignment, std::size_t layer,
    std::span<const VulkanExpertBatchRowMap> rows,
    std::span<LocalRoutedExpertDelivery> output);

// Publishes one independently arriving Float32 contribution into a caller's
// bounded row/selected-slot bank. The caller serializes publication and keeps
// all spans alive through the ordered merge.
void publish_local_routed_contribution(
    const LocalRoutedExpertDelivery &expected,
    const VulkanExpertBatchRowMap &completed,
    LocalDeviceHandle completed_device, std::span<const float> values,
    std::span<float> contribution_bank, std::span<std::uint8_t> arrived,
    std::size_t rows, std::size_t selected_per_row, std::size_t hidden_width);

void require_complete_local_routed_contributions(
    std::span<const std::uint8_t> arrived);

// Canonical Float32 row/selected-slot accumulation, shared with the existing
// routed backend. The caller owns complete-choice validation and zeroing the
// output bank before this additive merge.
void merge_ordered_float32_expert_contributions(
    std::size_t rows, std::size_t selected_per_row, std::size_t hidden_width,
    std::span<const float> weights, std::span<const float> contributions,
    std::span<float> merged);

} // namespace vulformer
