#pragma once

#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

namespace vulformer {

struct Qwen4SplitMtpProjection {
  TransformerWeightParameter token;
  TransformerWeightParameter residual;
};

struct Qwen4MtpInputParameters {
  ModelExecutionTensorBinding token_norm;
  ModelExecutionTensorBinding residual_norm;
  // A joined source consumes [token | residual] within each stream.
  std::variant<Qwen4SplitMtpProjection, TransformerWeightParameter> projection;
  RmsNormWeightKind normalization_kind;
};

struct Qwen4MtpInputWorkspace {
  ModelExecutionTensorBinding normalized_token;
  ModelExecutionTensorBinding normalized_residual;
  std::optional<ModelExecutionTensorBinding> projected_token;
  std::optional<ModelExecutionTensorBinding> projected_residual;
  std::optional<ModelExecutionTensorBinding> joined_input;
};

// Forms the drafter's initial streams without replicating the token projection
// across its streams. Target and draft history ownership stays with the caller.
class PreparedQwen4CpuMtpInput final {
public:
  PreparedQwen4CpuMtpInput(
      std::size_t streams, float epsilon, ModelExecutionTensorBinding token,
      ModelExecutionTensorBinding residual, Qwen4MtpInputParameters parameters,
      Qwen4MtpInputWorkspace workspace, ModelExecutionTensorBinding output);

  void execute() const noexcept;

private:
  std::size_t streams_;
  Qwen4MtpInputWorkspace workspace_;
  ModelExecutionTensorBinding output_;
  PreparedCpuFloat32RmsNorm token_norm_, residual_norm_;
  std::optional<PreparedCpuFloat32LinearProjection> token_projection_;
  std::optional<PreparedCpuFloat32LinearProjection> residual_projection_;
  std::optional<PreparedCpuFloat32LinearProjection> joined_projection_;
};

} // namespace vulformer
