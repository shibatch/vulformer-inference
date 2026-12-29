#pragma once

#include "execution/protocol/model_execution_tensor_binding.hpp"
#include <cstddef>
#include <memory>
#include <vector>

namespace vulformer {

struct CpuFloat32GptOssAttentionConfig {
  std::size_t hidden_width = 128;
  std::size_t query_head_count = 4;
  std::size_t kv_head_count = 1;
  std::size_t head_dimension = 32;
  std::size_t sliding_window = 0;
  float rope_theta = 150000.0f;
  float rope_factor = 4.0f;
  float rope_beta_fast = 32.0f;
  float rope_beta_slow = 1.0f;
  std::size_t original_context_length = 1024;
  bool rope_truncate = false;
  std::vector<float> rope_inverse_frequencies;
  float rope_magnitude = 0.0f;
};

struct GptOssRopeAuthority {
  std::vector<float> inverse_frequencies;
  float magnitude;
};

CpuFloat32GptOssAttentionConfig
validate_gpt_oss_attention_config(CpuFloat32GptOssAttentionConfig config);

GptOssRopeAuthority
resolve_gpt_oss_rope_authority(const CpuFloat32GptOssAttentionConfig &config);

struct CpuFloat32GptOssAttentionParameters {
  ModelExecutionTensorBinding query_weight, query_bias;
  ModelExecutionTensorBinding key_weight, key_bias;
  ModelExecutionTensorBinding value_weight, value_bias;
  ModelExecutionTensorBinding output_weight, output_bias;
  ModelExecutionTensorBinding sinks;
};

struct CpuFloat32GptOssAttentionWorkspace {
  ModelExecutionTensorBinding query_projected, key_projected, value_projected;
  ModelExecutionTensorBinding query_post_rope, key_post_rope;
  ModelExecutionTensorBinding raw_scores, scaled_scores, masked_scores;
  ModelExecutionTensorBinding probabilities, context, merged;
};

class PreparedCpuFloat32GptOssAttention {
public:
  PreparedCpuFloat32GptOssAttention(
      std::size_t rows, ModelExecutionTensorBinding input,
      CpuFloat32GptOssAttentionParameters parameters,
      CpuFloat32GptOssAttentionWorkspace workspace,
      ModelExecutionTensorBinding output);
  PreparedCpuFloat32GptOssAttention(
      CpuFloat32GptOssAttentionConfig config, std::size_t rows,
      ModelExecutionTensorBinding input,
      CpuFloat32GptOssAttentionParameters parameters,
      CpuFloat32GptOssAttentionWorkspace workspace,
      ModelExecutionTensorBinding output);
  ~PreparedCpuFloat32GptOssAttention();
  PreparedCpuFloat32GptOssAttention(const PreparedCpuFloat32GptOssAttention &) =
      delete;
  PreparedCpuFloat32GptOssAttention &
  operator=(const PreparedCpuFloat32GptOssAttention &) = delete;
  PreparedCpuFloat32GptOssAttention(PreparedCpuFloat32GptOssAttention &&) =
      delete;
  PreparedCpuFloat32GptOssAttention &
  operator=(PreparedCpuFloat32GptOssAttention &&) = delete;

  const ModelExecutionTensorBinding &input() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  const CpuFloat32GptOssAttentionParameters &parameters() const noexcept;
  const CpuFloat32GptOssAttentionWorkspace &workspace() const noexcept;

private:
  class Impl;
  friend class CpuFloat32GptOssAttentionExecutor;
  std::unique_ptr<Impl> impl_;
};

class CpuFloat32GptOssAttentionExecutor {
public:
  void execute(const PreparedCpuFloat32GptOssAttention &) const noexcept;
};

} // namespace vulformer
