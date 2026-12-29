#pragma once

#include <cstddef>
#include <vector>

namespace vulformer {

enum class GptOssAttentionKind { Sliding, Full };

struct GptOssResolvedConfig {
  std::size_t hidden_width, layer_count, query_head_count, kv_head_count,
      head_dimension, maximum_sequence_length, sliding_window;
  std::vector<GptOssAttentionKind> layer_kinds;
  float rms_norm_epsilon, rope_theta, rope_factor, rope_beta_fast,
      rope_beta_slow;
  std::size_t original_context_length;
  bool rope_truncate, attention_bias;
  std::size_t expert_count, experts_per_token, intermediate_width;
  float swiglu_limit;
  std::size_t vocabulary_size = 0;
  bool tied_embeddings = false;
  std::vector<float> rope_inverse_frequencies;
  float rope_magnitude = 1.0f;
};

} // namespace vulformer
