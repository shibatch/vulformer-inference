#pragma once

#include "execution/architectures/paged_transformer/common/cpu_float32_dense_ffn.hpp"
#include "execution/architectures/paged_transformer/common/cpu_float32_dense_self_attention.hpp"
#include "execution/cpu_provider/cpu_float32_gemma4_ple.hpp"
#include <memory>

namespace vulformer {

struct CpuFloat32Gemma4AttentionEnvelopeParameters {
  ModelExecutionTensorBinding input_norm_weight;
  CpuFloat32DenseSelfAttentionParameters attention;
  ModelExecutionTensorBinding post_attention_norm_weight;
  bool value_from_key_projection = false;
};

struct CpuFloat32Gemma4AttentionEnvelopeWorkspace {
  ModelExecutionTensorBinding attention_pre_norm;
  CpuFloat32DenseSelfAttentionWorkspace attention;
  ModelExecutionTensorBinding attention_output;
  ModelExecutionTensorBinding attention_post_norm;
};

class PreparedCpuFloat32Gemma4AttentionEnvelope {
public:
  PreparedCpuFloat32Gemma4AttentionEnvelope(
      CpuFloat32DenseSelfAttentionConfig attention_config,
      ModelExecutionTensorBinding input,
      CpuFloat32Gemma4AttentionEnvelopeParameters parameters,
      CpuFloat32Gemma4AttentionEnvelopeWorkspace workspace,
      ModelExecutionTensorBinding output, float epsilon);
  ~PreparedCpuFloat32Gemma4AttentionEnvelope();
  PreparedCpuFloat32Gemma4AttentionEnvelope(
      const PreparedCpuFloat32Gemma4AttentionEnvelope &) = delete;
  PreparedCpuFloat32Gemma4AttentionEnvelope &
  operator=(const PreparedCpuFloat32Gemma4AttentionEnvelope &) = delete;
  PreparedCpuFloat32Gemma4AttentionEnvelope(
      PreparedCpuFloat32Gemma4AttentionEnvelope &&) = delete;
  PreparedCpuFloat32Gemma4AttentionEnvelope &
  operator=(PreparedCpuFloat32Gemma4AttentionEnvelope &&) = delete;

  const ModelExecutionTensorBinding &input() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  std::size_t packed_rows() const noexcept;
  std::size_t hidden_width() const noexcept;

private:
  class Impl;
  friend class CpuFloat32Gemma4AttentionEnvelopeExecutor;
  std::unique_ptr<Impl> impl_;
};

class CpuFloat32Gemma4AttentionEnvelopeExecutor {
public:
  void execute(
      const PreparedCpuFloat32Gemma4AttentionEnvelope &prepared) const noexcept;
};

} // namespace vulformer
