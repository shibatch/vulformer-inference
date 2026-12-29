#pragma once

#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

namespace vulformer {

struct Qwen4ResidualMixParameters {
  ModelExecutionTensorBinding normalization;
  TransformerWeightParameter down;
  TransformerWeightParameter up;
  std::optional<TransformerWeightParameter> injection;
  RmsNormWeightKind normalization_kind;
};

struct Qwen4ResidualMixWorkspace {
  ModelExecutionTensorBinding normalized;
  ModelExecutionTensorBinding low_rank;
  ModelExecutionTensorBinding mix_gates;
  std::optional<ModelExecutionTensorBinding> injection;
};

// Normalizes and combines the parallel streams into the input of one
// attention/MLP block or the final head. The intermediate rows belong to
// the caller, and preparation retains the source GEMM layouts.
class PreparedQwen4CpuResidualMix final {
public:
  PreparedQwen4CpuResidualMix(
      std::size_t streams, float epsilon, ModelExecutionTensorBinding residual,
      Qwen4ResidualMixParameters parameters, Qwen4ResidualMixWorkspace workspace,
      ModelExecutionTensorBinding mixed);

  void execute() const noexcept;

private:
  std::size_t streams_;
  Qwen4ResidualMixWorkspace workspace_;
  ModelExecutionTensorBinding mixed_;
  PreparedCpuFloat32RmsNorm normalize_;
  PreparedCpuFloat32LinearProjection down_;
  PreparedCpuFloat32LinearProjection up_;
  std::optional<PreparedCpuFloat32LinearProjection> inject_;
};

// The original residual survives the mix. Scatter the result of the block
// into its streams using the per-stream weights emitted by that same mix.
void apply_qwen4_cpu_residual_injection(
    std::size_t streams, const ModelExecutionTensorBinding &residual,
    const ModelExecutionTensorBinding &block_output,
    const ModelExecutionTensorBinding &injection,
    const ModelExecutionTensorBinding &result);

} // namespace vulformer
