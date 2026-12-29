#pragma once

#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/model_instance/model_source_identity.hpp"
#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

class HFTokenizer;
class Tokenizer;

namespace vulformer {

class DeepSeekV2Unsupported final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class DeepSeekV2Invalid final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct DeepSeekV2RopeConfig {
  float theta = 0.0f;
  float attention_factor = 0.0f;
  std::vector<float> inverse_frequencies;
  bool split_half = false;
};

enum class DeepSeekV2LayerKind { Dense, Moe };

struct DeepSeekV2ModelIdentity {
  std::string model_id;
  LoadedModelSourceIdentity source_identity;
  ModelInstanceAuthority model_instance;
};

struct DeepSeekV2ResolvedConfig {
  std::size_t vocabulary_size = 0;
  std::size_t tokenizer_size = 0;
  std::size_t hidden_width = 0;
  std::size_t layer_count = 0;
  std::size_t maximum_sequence_length = 0;
  std::size_t query_head_count = 0;
  std::size_t kv_head_count = 0;
  std::size_t query_key_nonrotary_width = 0;
  std::size_t query_key_rotary_width = 0;
  std::size_t value_head_width = 0;
  std::size_t kv_low_rank_width = 0;
  std::size_t query_low_rank_width = 0;
  float rms_norm_epsilon = 0.0f;
  DeepSeekV2RopeConfig rope;
  std::size_t dense_intermediate_width = 0;
  std::size_t first_moe_layer = 0;
  std::size_t routed_expert_count = 0;
  std::size_t selected_expert_count = 0;
  std::size_t routed_expert_intermediate_width = 0;
  std::size_t shared_expert_count = 0;
  std::size_t shared_expert_intermediate_width = 0;
  float routed_scaling_factor = 0.0f;
  bool normalize_selected_probabilities = false;
  bool tied_embeddings = false;
  // Absence preserves the HF default; an explicitly resolved zero is a value.
  std::optional<float> attention_scale;
};

struct DeepSeekV2MlpParameters {
  TransformerWeightParameter gate_weight;
  TransformerWeightParameter up_weight;
  TransformerWeightParameter down_weight;
};

struct DeepSeekV2ExpertParameters {
  TransformerWeightParameter gate_weight;
  TransformerWeightParameter up_weight;
  TransformerWeightParameter down_weight;
};

struct DeepSeekV2MoeParameters {
  TransformerWeightParameter router_weight;
  std::vector<DeepSeekV2ExpertParameters> routed_experts;
  DeepSeekV2MlpParameters shared_expert;
};

struct DeepSeekV2AttentionParameters {
  TransformerWeightParameter query_weight;
  TransformerWeightParameter kv_a_weight;
  ModelExecutionTensorBinding kv_a_norm_weight;
  TransformerWeightParameter kv_b_weight;
  TransformerWeightParameter output_weight;
  // Present only for the source-declared QA -> RMSNorm -> QB composition.
  std::optional<TransformerWeightParameter> query_ingress_weight;
  ModelExecutionTensorBinding query_latent_norm_weight;
};

struct DeepSeekV2LayerParameters {
  DeepSeekV2LayerKind kind = DeepSeekV2LayerKind::Dense;
  ModelExecutionTensorBinding input_norm_weight;
  DeepSeekV2AttentionParameters attention;
  ModelExecutionTensorBinding post_attention_norm_weight;
  std::optional<DeepSeekV2MlpParameters> dense_mlp;
  std::optional<DeepSeekV2MoeParameters> moe;
};

struct DeepSeekV2GlobalParameters {
  TransformerWeightParameter token_embedding;
  ModelExecutionTensorBinding final_norm_weight;
  TransformerWeightParameter output_weight;
};

struct DeepSeekV2ProductionAssets;

class DeepSeekV2ModelPackage {
public:
  ~DeepSeekV2ModelPackage();
  DeepSeekV2ModelPackage(const DeepSeekV2ModelPackage &) = delete;
  DeepSeekV2ModelPackage &operator=(const DeepSeekV2ModelPackage &) = delete;

  const DeepSeekV2ResolvedConfig &config() const noexcept;
  const DeepSeekV2ModelIdentity &identity() const noexcept;
  const DeepSeekV2GlobalParameters &global() const noexcept;
  const DeepSeekV2LayerParameters &layer(std::size_t index) const;
  const Tokenizer &tokenizer() const noexcept;
  std::shared_ptr<Tokenizer> tokenizer_owner() const noexcept;
  const std::shared_ptr<const PackedGgufModelPackage> &
  packed_source() const noexcept;
  // Returns the immutable retained-activation representation for this package.
  ActivationStorageMode activation_storage() const noexcept;

private:
  DeepSeekV2ModelPackage(
      DeepSeekV2ModelIdentity identity, DeepSeekV2ResolvedConfig config,
      DeepSeekV2GlobalParameters global,
      std::vector<DeepSeekV2LayerParameters> layers,
      std::shared_ptr<Tokenizer> tokenizer,
      ActivationStorageMode activation_storage = ActivationStorageMode::Float32,
      std::shared_ptr<const PackedGgufModelPackage> packed_source = {});
  class Impl;
  std::unique_ptr<Impl> impl_;
  friend DeepSeekV2ProductionAssets
  load_deepseek_v2_gguf_production_assets(const std::string &);
  friend std::shared_ptr<const DeepSeekV2ModelPackage>
  load_r10_1a_deepseek_v2_model_package(const std::string &model_directory);
  friend std::shared_ptr<const DeepSeekV2ModelPackage>
  make_deepseek_v2_activation_storage_package(const DeepSeekV2ModelPackage &,
                                              ActivationStorageMode);
};

std::shared_ptr<const DeepSeekV2ModelPackage>
load_r10_1a_deepseek_v2_model_package(const std::string &model_directory);

// Rebinds immutable V2 parameters to a fresh model instance and storage mode.
std::shared_ptr<const DeepSeekV2ModelPackage>
make_deepseek_v2_activation_storage_package(
    const DeepSeekV2ModelPackage &source, ActivationStorageMode mode);

class DenseTransformerExecutionModel;
struct TransformerExecutionConfig;

// Source-only geometry planning acquires no physical or absorbed-plane storage.
TransformerExecutionConfig
common_deepseek_v2_execution_config(const DeepSeekV2ModelPackage &package);

// Retains source roles and the canonical cold MLA projection inventory before
// any CPU/GPU execution owner is selected.
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_deepseek_v2_for_common_execution(
    std::shared_ptr<const DeepSeekV2ModelPackage> package);

struct DeepSeekV2ProductionAssets {
  std::shared_ptr<const DeepSeekV2ModelPackage> model;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

DeepSeekV2ProductionAssets
load_r10_1b_deepseek_v2_production_assets(const std::string &model_directory);

DeepSeekV2ProductionAssets
load_deepseek_v2_gguf_production_assets(const std::string &path);

} // namespace vulformer
