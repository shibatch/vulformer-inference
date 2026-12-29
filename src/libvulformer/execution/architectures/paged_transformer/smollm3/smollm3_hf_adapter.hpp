#pragma once

#include "execution/architectures/paged_transformer/smollm3/smollm3_model_package.hpp"

#include <nlohmann/json_fwd.hpp>

namespace vulformer {

// Deliberately versioned: later Transformers releases assign semantics to
// fields that SmolLM3 4.53.0 treats as extra metadata.
struct Transformers453SmolLM3ResolvedConfig {
  std::string hidden_act;
  std::size_t hidden_size = 0;
  std::size_t intermediate_size = 0;
  std::size_t num_hidden_layers = 0;
  std::size_t num_attention_heads = 0;
  std::size_t num_key_value_heads = 0;
  std::size_t vocab_size = 0;
  std::size_t max_position_embeddings = 0;
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;
  bool tie_word_embeddings = false;
  bool attention_bias = false;
  bool use_sliding_window = false;
  std::optional<std::size_t> head_dim;
  bool has_rope_scaling = false;
  TransformerLayerSchedule uses_rope = TransformerLayerSchedule::all_rope(0);
};

Transformers453SmolLM3ResolvedConfig
resolve_transformers_4_53_0_smollm3_config(const nlohmann::json &source);
std::size_t
resolve_transformers_4_53_0_smollm3_layer_count(const nlohmann::json &source);
SmolLM3ResolvedConfig
resolve_hf_smollm3_dense_config(const nlohmann::json &source);

} // namespace vulformer
