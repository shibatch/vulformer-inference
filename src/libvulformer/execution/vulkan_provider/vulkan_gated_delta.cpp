#include "execution/vulkan_provider/vulkan_gated_delta.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "execution/protocol/causal_convolution.hpp"
#include "model_utils.hpp"
#include "tensor_handle.hpp"

#include "shaders/gated_delta_gates_fp32.spv.hpp"
#include "shaders/gated_delta_conv1d_fp32.spv.hpp"
#include "shaders/gated_delta_rule_fp32.spv.hpp"
#include "shaders/gated_delta_conv1d_checkpoint.spv.hpp"
#include "shaders/gated_delta_rule_checkpoint.spv.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {

// A tile partitions independent state columns/channels, never token order.
constexpr std::uint32_t kGatedDeltaWorkgroupSize = 64;

std::uint32_t dimension(std::size_t value) {
  const auto result = checked::try_narrow<std::uint32_t>(value);
  if (!result || !value)
    throw std::invalid_argument("gated delta shader dimension is not representable");
  return result.value();
}

// TensorDesc owns products/bytes; only the shader's actual word-index width
// is an additional bound. No model, alignment or fixture-size limit is used.
std::size_t float_bytes(std::initializer_list<std::size_t> shape) {
  std::vector<std::int64_t> dimensions;
  dimensions.reserve(shape.size());
  for (const auto value : shape)
    dimensions.push_back(dimension(value));
  const auto desc = TensorDesc::f32(std::move(dimensions));
  (void)dimension(desc.element_count);
  return desc.byte_size;
}

// Share role/range preparation across these three arithmetic bodies, then
// delegate command creation, BDA publication and retirement to the existing
// dispatch owner. Validation finishes before an invocation bank is written.
template <class Push>
PreparedSingleGpuFloat32Dispatch prepare(
    std::span<const VulkanBufferSlice> operands,
    std::span<const std::size_t> sizes,
    std::span<const std::size_t> inputs,
    std::span<const std::size_t> outputs, Push push,
    std::span<const std::uint32_t> shader, VulkanKernelId kernel,
    std::size_t independent_columns, VulkanDispatchCorrelation correlation,
    VulkanDeviceWorkload workload, const VulkanBufferSlice &arguments,
    const std::optional<VulkanBufferSlice> &root,
    VulkanComputePipelineVariant variant = VulkanComputePipelineVariant::Canonical) {
  if (!operands.front().buffer.is_valid())
    throw std::invalid_argument("gated delta requires a live Vulkan operand");
  const auto runtime = operands.front().buffer.runtime();
  for (std::size_t index = 0; index < operands.size(); ++index)
    validate_vulkan_operand_slice(operands[index], runtime->place(), sizes[index],
                                  sizeof(float),
                                  "invalid gated delta operand extent");
  for (const auto output : outputs)
    for (std::size_t other = 0; other < operands.size(); ++other) {
      if (output == other || operands[output].buffer.storage_identity() !=
                                 operands[other].buffer.storage_identity())
        continue;
      const auto left = bytes::try_size_byte_range(operands[output].offset_bytes,
                                                   sizes[output]);
      const auto right = bytes::try_size_byte_range(operands[other].offset_bytes,
                                                    sizes[other]);
      if (bytes::ranges_overlap(left.value(), right.value()))
        throw std::invalid_argument("gated delta writable operand aliases another operand");
    }
  SingleGpuFloat32DispatchObservation observation;
  for (const auto port : inputs) {
    observation.inputs.push_back(operands[port]);
    workload.input_bytes = checked_add(workload.input_bytes, sizes[port]);
  }
  for (const auto port : outputs) {
    observation.outputs.push_back(operands[port]);
    workload.output_bytes = checked_add(workload.output_bytes, sizes[port]);
  }
  std::vector<VulkanInvocationOperand> addresses;
  addresses.reserve(operands.size());
  for (const auto &operand : operands)
    addresses.push_back({operand, sizeof(float), {}});
  const auto groups = checked::try_ceil_div(
      independent_columns, std::size_t{kGatedDeltaWorkgroupSize});
  const detail::SingleGpuFloat32InternalShaderInvocation invocation{
      arguments, addresses, variant, shader,
      offsetof(Push, argument_address), root};
  return detail::prepare_single_gpu_float32_internal_shader(
      {runtime, shader, {operands.begin(), operands.end()},
       std::as_bytes(std::span(&push, 1)), kernel,
       {dimension(groups.value()), 1, 1}, correlation, workload,
       variant, std::move(observation)},
      &invocation);
}

// These push packets contain geometry and one current-frame root only.
// All numerical operand addresses live in the ordinary invocation frame.
struct GatesPush {
  std::uint32_t rows, heads;
  std::uint64_t argument_address = 0;
};
struct ConvolutionPush {
  std::uint32_t rows, channels, kernel, initialize_history = 0;
  std::uint32_t history_width, dilation;
  std::uint64_t argument_address = 0;
};
// The existing sixth word carries initialization and source head-order bits;
// BDA frame address/alignment and the 32-byte push ABI remain unchanged.
constexpr std::uint32_t kRuleInitializeState = 1u;
constexpr std::uint32_t kRuleTiledValueHeads = 2u;
struct RulePush {
  std::uint32_t rows, key_heads, value_heads, key_dim, value_dim, flags = 0;
  std::uint64_t argument_address = 0;
};
static_assert(sizeof(GatesPush) == 16 && sizeof(ConvolutionPush) == 32 &&
              sizeof(RulePush) == 32);

} // namespace

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_gated_delta_gates(
    const SingleGpuFloat32GatedDeltaGatesSpec &s,
    const VulkanBufferSlice &arguments) {
  const auto matrix = float_bytes({s.rows, s.heads});
  const auto vector = float_bytes({s.heads});
  const std::array operands{s.a, s.b, s.time_bias, s.decay_log, s.log_decay,
                            s.beta};
  const std::array sizes{matrix, matrix, vector, vector, matrix, matrix};
  const std::array<std::size_t, 4> inputs{0, 1, 2, 3};
  const std::array<std::size_t, 2> outputs{4, 5};
  return prepare(operands, sizes, inputs, outputs,
                 GatesPush{dimension(s.rows), dimension(s.heads)},
                 kGatedDeltaGatesFp32Spv, VulkanKernelId::Float32GatedDeltaGates,
                 matrix / sizeof(float), s.correlation,
                 {s.rows, 0, s.heads}, arguments, s.invocation_root);
}

PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_causal_depthwise_conv1d(
    const SingleGpuFloat32CausalDepthwiseConv1dSpec &s,
    const VulkanBufferSlice &arguments) {
  const auto matrix = float_bytes({s.rows, s.channels});
  const auto history_width = causal_convolution_history_width(s.kernel, s.dilation);
  const auto weights = float_bytes({s.channels, s.kernel});
  const auto history = float_bytes({s.channels, history_width});
  const bool checkpoints = s.prefix_checkpoints.buffer.is_valid();
  const auto checkpoint_bytes = checkpoints
      ? float_bytes({s.rows - 1, s.channels, history_width}) : 0;
  const std::array operands{s.input, s.weight, s.history, s.output, s.prefix_checkpoints};
  const std::array sizes{matrix, weights, history, matrix, checkpoint_bytes};
  const std::array<std::size_t, 3> inputs{0, 1, 2};
  const std::array<std::size_t, 3> outputs{2, 3, 4};
  const auto ports = operands.size() - !checkpoints;
  return prepare(std::span(operands).first(ports), std::span(sizes).first(ports),
                 inputs, std::span(outputs).first(outputs.size() - !checkpoints),
                 ConvolutionPush{dimension(s.rows), dimension(s.channels),
                                  dimension(s.kernel),
                                  std::uint32_t(s.initialize_history),
                                  dimension(history_width), dimension(s.dilation)},
                 checkpoints ? std::span<const std::uint32_t>(kGatedDeltaConv1dCheckpointSpv)
                             : std::span<const std::uint32_t>(kGatedDeltaConv1dFp32Spv),
                 VulkanKernelId::Float32CausalDepthwiseConv1d, s.channels,
                 s.correlation, {s.rows, s.kernel, s.channels}, arguments,
                 s.invocation_root,
                 checkpoints ? VulkanComputePipelineVariant::HistoryCheckpoint
                             : VulkanComputePipelineVariant::Canonical);
}

PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_gated_delta_rule(
    const SingleGpuFloat32GatedDeltaRuleSpec &s,
    const VulkanBufferSlice &arguments) {
  if (!s.key_heads || !s.value_heads || s.value_heads % s.key_heads)
    throw std::invalid_argument("gated delta value heads must group over key heads");
  const auto query = float_bytes({s.rows, s.key_heads, s.key_dim});
  const auto value = float_bytes({s.rows, s.value_heads, s.value_dim});
  const auto gates = float_bytes({s.rows, s.value_heads});
  const auto state = float_bytes({s.value_heads, s.key_dim, s.value_dim});
  const bool checkpoints = s.prefix_checkpoints.buffer.is_valid();
  const auto checkpoint_bytes = checkpoints
      ? float_bytes({s.rows - 1, s.value_heads, s.key_dim, s.value_dim}) : 0;
  const std::array operands{s.query, s.key, s.value, s.log_decay, s.beta, s.state,
                            s.output, s.prefix_checkpoints};
  const std::array sizes{query, query, value, gates, gates, state, value, checkpoint_bytes};
  const std::array<std::size_t, 6> inputs{0, 1, 2, 3, 4, 5};
  const std::array<std::size_t, 3> outputs{5, 6, 7};
  const auto ports = operands.size() - !checkpoints;
  return prepare(std::span(operands).first(ports), std::span(sizes).first(ports),
                 inputs, std::span(outputs).first(outputs.size() - !checkpoints),
                 RulePush{dimension(s.rows), dimension(s.key_heads),
                           dimension(s.value_heads), dimension(s.key_dim),
                           dimension(s.value_dim),
                           (s.initialize_state ? kRuleInitializeState : 0u) |
                               (s.head_order == GatedDeltaHeadOrder::TiledAcrossKeys
                                    ? kRuleTiledValueHeads : 0u)},
                 checkpoints ? std::span<const std::uint32_t>(kGatedDeltaRuleCheckpointSpv)
                             : std::span<const std::uint32_t>(kGatedDeltaRuleFp32Spv),
                 VulkanKernelId::Float32GatedDeltaRule,
                 value / sizeof(float) / s.rows, s.correlation,
                 {s.rows, s.key_dim, s.value_heads * s.value_dim}, arguments,
                 s.invocation_root,
                 checkpoints ? VulkanComputePipelineVariant::HistoryCheckpoint
                             : VulkanComputePipelineVariant::Canonical);
}

} // namespace vulformer
#endif
