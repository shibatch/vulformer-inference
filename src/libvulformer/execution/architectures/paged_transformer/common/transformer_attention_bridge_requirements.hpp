#pragma once

#include "execution/physical_operation/physical_attention_bridge_layout.hpp"
#include "transformer_vulkan_execution_profile.hpp"

namespace vulformer {
// Resolve the native selected model's semantic widths and pool geometry.
// These queries allocate no storage and select no resource grant.
PhysicalAttentionBridgeWidths transformer_attention_bridge_layer_widths(
    const TransformerExecutionConfig &config, std::size_t layer);
PhysicalAttentionBridgePoolGeometry transformer_attention_bridge_geometry(
    const TransformerVulkanExecutionProfile &profile, std::size_t request_slots,
    std::size_t maximum_rows, std::size_t maximum_batch_members,
    std::size_t maximum_batch_rows, TensorDType activation_dtype);
PhysicalAttentionBridgePoolGeometry transformer_cpu_return_context_geometry(
    const TransformerVulkanExecutionProfile &profile, std::size_t request_slots,
    std::size_t maximum_rows, TensorDType activation_dtype);
} // namespace vulformer
