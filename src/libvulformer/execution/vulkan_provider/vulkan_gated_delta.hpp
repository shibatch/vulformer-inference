#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/protocol/gated_delta_head_order.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"

#include <cstddef>
#include <optional>

namespace vulformer {

// Numerical operations borrow exact Float32 views from initialized storage.
// Mutable history is exclusive to this invocation; request ordering/commit and
// its lifetime remain with the common execution owner, not these kernels.
struct SingleGpuFloat32GatedDeltaGatesSpec {
  static constexpr std::size_t operand_count = 6;
  static constexpr std::size_t argument_bytes =
      operand_count * sizeof(VulkanBufferInvocationAddress);
  VulkanBufferSlice a, b, time_bias, decay_log, log_decay, beta;
  std::size_t rows = 0, heads = 0;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
};

// Input/output are [row, channel]. Weights use [channel, kernel] and
// history retains the latest (kernel - 1) * dilation + 1 inputs per channel,
// oldest first, across chunk boundaries.
struct SingleGpuFloat32CausalDepthwiseConv1dSpec {
  static constexpr std::size_t operand_count = 5;
  static constexpr std::size_t argument_bytes =
      operand_count * sizeof(VulkanBufferInvocationAddress);
  VulkanBufferSlice input, weight, history, output;
  std::size_t rows = 0, channels = 0, kernel = 0;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
  // Fresh request storage may contain retired bytes. Initialize it in this
  // first consuming command; continuation chunks leave the history intact.
  bool initialize_history = false;
  std::size_t dilation = 1;
  // One full history after each nonfinal candidate row.
  VulkanBufferSlice prefix_checkpoints;
};

// Q/K: [row,key_head,key_dim]; V/output: [row,value_head,value_dim];
// gates: [row,value_head]; state: [value_head,key_dim,value_dim]. Source head
// ordering selects Q/K pairing. Token order is sequential within each state.
struct SingleGpuFloat32GatedDeltaRuleSpec {
  static constexpr std::size_t operand_count = 8;
  static constexpr std::size_t argument_bytes =
      operand_count * sizeof(VulkanBufferInvocationAddress);
  VulkanBufferSlice query, key, value, log_decay, beta, state, output;
  std::size_t rows = 0, key_heads = 0, value_heads = 0;
  std::size_t key_dim = 0, value_dim = 0;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
  bool initialize_state = false;
  GatedDeltaHeadOrder head_order = GatedDeltaHeadOrder::GroupedByKey;
  // One full recurrent state after each nonfinal candidate row.
  VulkanBufferSlice prefix_checkpoints;
};

// Every operand, including weights and persistent state, is a current BDA
// frame entry. No descriptor set or direct-address command variant is created.
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_gated_delta_gates(
    const SingleGpuFloat32GatedDeltaGatesSpec &,
    const VulkanBufferSlice &invocation_arguments);
PreparedSingleGpuFloat32Dispatch
prepare_single_gpu_float32_causal_depthwise_conv1d(
    const SingleGpuFloat32CausalDepthwiseConv1dSpec &,
    const VulkanBufferSlice &invocation_arguments);
PreparedSingleGpuFloat32Dispatch prepare_single_gpu_float32_gated_delta_rule(
    const SingleGpuFloat32GatedDeltaRuleSpec &,
    const VulkanBufferSlice &invocation_arguments);

} // namespace vulformer
#endif
