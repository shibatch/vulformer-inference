#pragma once

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

enum class CpuFloat32DenseRotaryLayout {
  SplitHalfProportional,
};

enum class CpuFloat32DenseCausalVisibility {
  Full,
  Sliding,
};

class CpuFloat32DenseSelfAttentionConfig {
public:
  CpuFloat32DenseSelfAttentionConfig(
      std::size_t sequence_length, std::size_t hidden_width,
      std::size_t query_head_count, std::size_t kv_head_count,
      std::size_t head_dimension, float partial_rotary_factor, float rope_theta,
      float rms_norm_epsilon, float score_scale,
      CpuFloat32DenseRotaryLayout rotary_layout,
      CpuFloat32DenseCausalVisibility visibility =
          CpuFloat32DenseCausalVisibility::Full,
      std::size_t sliding_window = 0,
      std::vector<float> rope_inverse_frequencies = {});

  std::size_t sequence_length() const noexcept;
  std::size_t hidden_width() const noexcept;
  std::size_t query_head_count() const noexcept;
  std::size_t kv_head_count() const noexcept;
  std::size_t head_dimension() const noexcept;
  std::size_t rotary_dimension() const noexcept;
  float partial_rotary_factor() const noexcept;
  float rope_theta() const noexcept;
  std::span<const float> rope_inverse_frequencies() const noexcept;
  float rms_norm_epsilon() const noexcept;
  float score_scale() const noexcept;
  CpuFloat32DenseCausalVisibility visibility() const noexcept;
  std::size_t sliding_window() const noexcept;
  bool key_is_visible(std::size_t query_position,
                      std::size_t key_position) const noexcept;

private:
  std::size_t sequence_length_;
  std::size_t hidden_width_;
  std::size_t query_head_count_;
  std::size_t kv_head_count_;
  std::size_t head_dimension_;
  std::size_t rotary_dimension_;
  float partial_rotary_factor_;
  float rope_theta_;
  std::vector<float> rope_inverse_frequencies_;
  float rms_norm_epsilon_;
  float score_scale_;
  CpuFloat32DenseRotaryLayout rotary_layout_;
  CpuFloat32DenseCausalVisibility visibility_;
  std::size_t sliding_window_;
};

struct CpuFloat32DenseSelfAttentionParameters {
  TransformerWeightParameter query_weight;
  std::optional<ModelExecutionTensorBinding> query_bias;
  TransformerWeightParameter key_weight;
  std::optional<ModelExecutionTensorBinding> key_bias;
  TransformerWeightParameter value_weight;
  std::optional<ModelExecutionTensorBinding> value_bias;
  ModelExecutionTensorBinding query_norm_weight;
  ModelExecutionTensorBinding key_norm_weight;
  TransformerWeightParameter output_weight;
  std::optional<ModelExecutionTensorBinding> output_bias;
};

struct CpuFloat32DenseSelfAttentionWorkspace {
  ModelExecutionTensorBinding query_projected;
  ModelExecutionTensorBinding key_projected;
  ModelExecutionTensorBinding value_projected;
  ModelExecutionTensorBinding query_post_norm;
  ModelExecutionTensorBinding key_post_norm;
  ModelExecutionTensorBinding value_post_norm;
  ModelExecutionTensorBinding query_post_rope;
  ModelExecutionTensorBinding key_post_rope;
  ModelExecutionTensorBinding raw_scores;
  ModelExecutionTensorBinding scaled_scores;
  ModelExecutionTensorBinding masked_scores;
  ModelExecutionTensorBinding probabilities;
  ModelExecutionTensorBinding context;
};

class PreparedCpuFloat32DenseSelfAttention {
public:
  PreparedCpuFloat32DenseSelfAttention(
      CpuFloat32DenseSelfAttentionConfig config,
      ModelExecutionTensorBinding input,
      CpuFloat32DenseSelfAttentionParameters parameters,
      CpuFloat32DenseSelfAttentionWorkspace workspace,
      ModelExecutionTensorBinding output);
  ~PreparedCpuFloat32DenseSelfAttention();
  PreparedCpuFloat32DenseSelfAttention(
      const PreparedCpuFloat32DenseSelfAttention &) = delete;
  PreparedCpuFloat32DenseSelfAttention &
  operator=(const PreparedCpuFloat32DenseSelfAttention &) = delete;
  PreparedCpuFloat32DenseSelfAttention(
      PreparedCpuFloat32DenseSelfAttention &&) = delete;
  PreparedCpuFloat32DenseSelfAttention &
  operator=(PreparedCpuFloat32DenseSelfAttention &&) = delete;

  const CpuFloat32DenseSelfAttentionConfig &config() const noexcept;
  const ModelExecutionTensorBinding &input() const noexcept;
  const CpuFloat32DenseSelfAttentionParameters &parameters() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;

private:
  class Impl;
  friend class CpuFloat32DenseSelfAttentionExecutor;
  std::unique_ptr<Impl> impl_;
};

class CpuFloat32DenseSelfAttentionExecutor {
public:
  void
  execute(const PreparedCpuFloat32DenseSelfAttention &prepared) const noexcept;
};

} // namespace vulformer
