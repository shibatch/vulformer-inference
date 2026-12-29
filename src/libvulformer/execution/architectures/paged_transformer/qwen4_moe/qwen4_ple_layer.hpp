#pragma once

#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_gated_delta.hpp"

namespace vulformer {

struct Qwen4PleParameters {
  TransformerWeightParameter key;
  TransformerWeightParameter value;
  ModelExecutionTensorBinding key_norm;
  ModelExecutionTensorBinding query_norm;
  ModelExecutionTensorBinding convolution_norm;
  ModelExecutionTensorBinding convolution;
  RmsNormWeightKind normalization_kind;
};

struct Qwen4PleWorkspace {
  ModelExecutionTensorBinding key;
  ModelExecutionTensorBinding value;
  ModelExecutionTensorBinding normalized_query;
  ModelExecutionTensorBinding gated_value;
  ModelExecutionTensorBinding normalized_value;
  ModelExecutionTensorBinding convolved;
};

// The caller owns the gathered rows, all temporary storage, and the exclusive
// convolution history for this prepared request step.
class PreparedQwen4CpuPleLayer final {
public:
  PreparedQwen4CpuPleLayer(
      std::size_t streams, std::size_t dilation, float epsilon,
      ModelExecutionTensorBinding residual, ModelExecutionTensorBinding embedding,
      Qwen4PleParameters parameters, Qwen4PleWorkspace workspace,
      ModelExecutionTensorBinding history, ModelExecutionTensorBinding output);

  void execute(std::span<float> prefix_checkpoints = {}) const noexcept;

private:
  std::size_t streams_;
  ModelExecutionTensorBinding residual_;
  ModelExecutionTensorBinding output_;
  Qwen4PleWorkspace workspace_;
  PreparedCpuFloat32LinearProjection key_projection_, value_projection_;
  PreparedCpuFloat32RmsNorm key_norm_, query_norm_, convolution_norm_;
  PreparedCpuFloat32CausalDepthwiseConv1d convolution_;
};

} // namespace vulformer
