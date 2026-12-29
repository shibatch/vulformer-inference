#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "transformer_gated_delta_workspace.hpp"
#include "execution/vulkan_provider/vulkan_gated_delta.hpp"

#include <array>
#include <optional>
#include <span>

namespace vulformer {

// One core invocation borrows its caller's selected weights/history and exact
// scratch lease. It neither claims semantic progress nor owns a completion.
struct TransformerVulkanGatedDeltaCoreOperands {
  VulkanBufferSlice convolution_weight, time_bias, decay_log, norm_weight;
  VulkanBufferSlice convolution_history, recurrent_state;
  VulkanBufferSlice convolution_checkpoints, recurrent_checkpoints;
};

enum class TransformerVulkanGatedDeltaCoreStage {
  UnpackQuery, UnpackKey, UnpackValue, UnpackZ, UnpackB, UnpackA,
  PackQuery, PackKey, PackValue, Convolution,
  ActivateQuery, ActivateKey, ActivateValue,
  Gates, Recurrence, HeadNorm, OutputGate, Count
};

inline constexpr std::size_t kTransformerVulkanGatedDeltaCoreStages =
    static_cast<std::size_t>(TransformerVulkanGatedDeltaCoreStage::Count);
// Recurrence has the largest current operand frame in this composition.
inline constexpr std::size_t kTransformerVulkanGatedDeltaCoreArgumentBytes =
    SingleGpuFloat32GatedDeltaRuleSpec::argument_bytes;
using TransformerVulkanGatedDeltaCoreDispatches =
    std::array<std::optional<PreparedSingleGpuFloat32Dispatch>,
               kTransformerVulkanGatedDeltaCoreStages>;

// Prepare the ordered numerical core after source QKVZ/BA projection. Every
// stage consumes its own disjoint caller-owned BDA frame (and optional root).
// The ordinary retained command owner records/submits these typed bodies;
// request/layer ordering, initial-step choice and retirement stay with it.
// The gated result stays request-owned through its post projection; paged
// bridge packing can change width when a different member advances a layer.
TransformerVulkanGatedDeltaCoreDispatches
prepare_transformer_vulkan_gated_delta_core(
    const TransformerGatedDeltaGeometry &geometry, std::size_t rows,
    const TransformerGatedDeltaWorkspace &workspace,
    const TransformerVulkanGatedDeltaCoreOperands &operands, float epsilon,
    bool initialize_history, std::span<const VulkanBufferSlice> frames,
    VulkanDispatchCorrelation correlation = {},
    std::span<const VulkanBufferSlice> roots = {}, bool planar_input = false,
    bool separate_gates = false);

} // namespace vulformer
#endif
