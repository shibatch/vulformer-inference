#pragma once

#include "execution/protocol/gated_delta_head_order.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstddef>
#include <span>

namespace vulformer {

// Converts unpacked A/B projections and retained per-head parameters into the
// recurrence's log-decay and beta. The softplus linear threshold is the source
// numerical contract, independent of tensor layout and model identity.
class PreparedCpuFloat32GatedDeltaGates {
public:
  PreparedCpuFloat32GatedDeltaGates(ModelExecutionTensorBinding a,
                                    ModelExecutionTensorBinding b,
                                    ModelExecutionTensorBinding time_bias,
                                    ModelExecutionTensorBinding decay_log,
                                    ModelExecutionTensorBinding log_decay,
                                    ModelExecutionTensorBinding beta);
  void execute() const noexcept;

private:
  ModelExecutionTensorBinding a_, b_, time_bias_, decay_log_, log_decay_, beta_;
  std::size_t rows_, heads_;
};

// Causal, channel-independent convolution over projected token rows. History
// is [channel, (kernel-1)*dilation+1], oldest first, and includes the newest input after each
// step. Retained bindings keep all views alive; the caller supplies exclusive
// history/output storage. Activation is a separate common elementwise operation.
class PreparedCpuFloat32CausalDepthwiseConv1d {
public:
  PreparedCpuFloat32CausalDepthwiseConv1d(
      ModelExecutionTensorBinding input, ModelExecutionTensorBinding weight,
      ModelExecutionTensorBinding history, ModelExecutionTensorBinding output,
      std::size_t dilation = 1);
  void execute(std::span<float> prefix_checkpoints = {}) const noexcept;

private:
  ModelExecutionTensorBinding input_, weight_, history_, output_;
  std::size_t rows_, channels_, kernel_, dilation_, history_width_;
};

// L2-normalized gated delta recurrence, independent of model projection layout.
// Q/K are [row, key_head, key_dim], V/output [row, value_head, value_dim],
// log-decay/beta [row, value_head], and state [value_head, key_dim, value_dim].
// Source head ordering selects the shared Q/K head. State stays in that
// source value-head order and is updated in place;
// request commit/rollback and concurrency belong above this numerical owner.
class PreparedCpuFloat32GatedDeltaRule {
public:
  // This epsilon is the official Q/K sum-of-squares normalization constant,
  // separate from the layer's configurable RMSNorm epsilon.
  static constexpr float kQueryKeyL2Epsilon = 1.0e-6F;
  PreparedCpuFloat32GatedDeltaRule(
      ModelExecutionTensorBinding query, ModelExecutionTensorBinding key,
      ModelExecutionTensorBinding value, ModelExecutionTensorBinding log_decay,
      ModelExecutionTensorBinding beta, ModelExecutionTensorBinding state,
      ModelExecutionTensorBinding output,
      GatedDeltaHeadOrder head_order = GatedDeltaHeadOrder::GroupedByKey);
  void execute(std::span<float> prefix_checkpoints = {}) const noexcept;

private:
  GatedDeltaHeadOrder head_order_;
  ModelExecutionTensorBinding query_, key_, value_, log_decay_, beta_, state_,
      output_;
  std::size_t rows_, key_heads_, value_heads_, key_dim_, value_dim_;
};

} // namespace vulformer
