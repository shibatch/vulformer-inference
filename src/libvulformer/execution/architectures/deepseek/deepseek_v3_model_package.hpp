#pragma once

#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/model_instance/model_source_identity.hpp"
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

class DeepSeekV3Unsupported final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class DeepSeekV3Invalid final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct DeepSeekV3RopeConfig {
  float theta = 0.0f;
  float attention_factor = 1.0f;
  std::vector<float> inverse_frequencies;
};

enum class DeepSeekV3LayerKind { Dense, Moe };

enum class DeepSeekV3RouterScoreFunction { Sigmoid };

enum class DeepSeekV3RouterTopkMethod { CorrectionBiasGroupLimited };

struct DeepSeekV3ModelIdentity {
  std::string model_id;
  LoadedModelSourceIdentity source_identity;
  ModelInstanceAuthority model_instance;
};

struct DeepSeekV3ResolvedConfig {
  std::size_t vocabulary_size = 0;
  std::size_t tokenizer_size = 0;
  std::size_t hidden_width = 0;
  std::size_t layer_count = 0;
  std::size_t maximum_sequence_length = 0;
  std::size_t query_head_count = 0;
  std::size_t query_key_nonrotary_width = 0;
  std::size_t query_key_rotary_width = 0;
  std::size_t value_head_width = 0;
  std::size_t query_low_rank_width = 0;
  std::size_t kv_low_rank_width = 0;
  float rms_norm_epsilon = 0.0f;
  DeepSeekV3RopeConfig rope;
  std::size_t dense_intermediate_width = 0;
  std::size_t first_moe_layer = 0;
  std::size_t routed_expert_count = 0;
  std::size_t selected_expert_count = 0;
  std::size_t expert_group_count = 0;
  std::size_t selected_group_count = 0;
  std::size_t routed_expert_intermediate_width = 0;
  std::size_t shared_expert_count = 0;
  std::size_t shared_expert_intermediate_width = 0;
  DeepSeekV3RouterScoreFunction router_score_function =
      DeepSeekV3RouterScoreFunction::Sigmoid;
  DeepSeekV3RouterTopkMethod router_topk_method =
      DeepSeekV3RouterTopkMethod::CorrectionBiasGroupLimited;
  std::size_t moe_layer_frequency = 0;
  float routed_scaling_factor = 0.0f;
  bool normalize_selected_probabilities = false;
  bool tied_embeddings = false;
  bool rope_interleave = false;
  std::size_t mtp_layer_count = 0;
};

struct DeepSeekV3MlpParameters {
  ModelExecutionTensorBinding gate_weight;
  ModelExecutionTensorBinding up_weight;
  ModelExecutionTensorBinding down_weight;
};

struct DeepSeekV3ExpertParameters {
  ModelExecutionTensorBinding gate_weight;
  ModelExecutionTensorBinding up_weight;
  ModelExecutionTensorBinding down_weight;
};

struct DeepSeekV3MoeParameters {
  ModelExecutionTensorBinding router_weight;
  ModelExecutionTensorBinding correction_bias;
  std::vector<DeepSeekV3ExpertParameters> routed_experts;
  DeepSeekV3MlpParameters shared_expert;
};

struct DeepSeekV3AttentionParameters {
  ModelExecutionTensorBinding query_a_weight;
  ModelExecutionTensorBinding query_a_norm_weight;
  ModelExecutionTensorBinding query_b_weight;
  ModelExecutionTensorBinding kv_a_weight;
  ModelExecutionTensorBinding kv_a_norm_weight;
  ModelExecutionTensorBinding kv_b_weight;
  ModelExecutionTensorBinding output_weight;
};

struct DeepSeekV3LayerParameters {
  DeepSeekV3LayerKind kind = DeepSeekV3LayerKind::Dense;
  ModelExecutionTensorBinding input_norm_weight;
  DeepSeekV3AttentionParameters attention;
  ModelExecutionTensorBinding post_attention_norm_weight;
  std::optional<DeepSeekV3MlpParameters> dense_mlp;
  std::optional<DeepSeekV3MoeParameters> moe;
};

struct DeepSeekV3GlobalParameters {
  ModelExecutionTensorBinding token_embedding;
  ModelExecutionTensorBinding final_norm_weight;
  ModelExecutionTensorBinding output_weight;
};

class DeepSeekV3ModelPackage {
public:
  ~DeepSeekV3ModelPackage();
  DeepSeekV3ModelPackage(const DeepSeekV3ModelPackage &) = delete;
  DeepSeekV3ModelPackage &operator=(const DeepSeekV3ModelPackage &) = delete;

  const DeepSeekV3ResolvedConfig &config() const noexcept;
  const DeepSeekV3ModelIdentity &identity() const noexcept;
  const DeepSeekV3GlobalParameters &global() const noexcept;
  const DeepSeekV3LayerParameters &layer(std::size_t index) const;
  const HFTokenizer &tokenizer() const noexcept;
  std::shared_ptr<Tokenizer> tokenizer_owner() const noexcept;
  // Returns the immutable retained-activation representation for this package.
  ActivationStorageMode activation_storage() const noexcept;

private:
  DeepSeekV3ModelPackage(DeepSeekV3ModelIdentity identity,
                         DeepSeekV3ResolvedConfig config,
                         DeepSeekV3GlobalParameters global,
                         std::vector<DeepSeekV3LayerParameters> layers,
                         std::shared_ptr<HFTokenizer> tokenizer,
                         ActivationStorageMode activation_storage =
                             ActivationStorageMode::Float32);
  class Impl;
  std::unique_ptr<Impl> impl_;
  friend std::shared_ptr<const DeepSeekV3ModelPackage>
  load_r10_2a_deepseek_v3_model_package(const std::string &model_directory);
  friend std::shared_ptr<const DeepSeekV3ModelPackage>
  make_deepseek_v3_activation_storage_package(const DeepSeekV3ModelPackage &,
                                              ActivationStorageMode);
};

std::shared_ptr<const DeepSeekV3ModelPackage>
load_r10_2a_deepseek_v3_model_package(const std::string &model_directory);

// Rebinds immutable V3 parameters to a fresh model instance and storage mode.
std::shared_ptr<const DeepSeekV3ModelPackage>
make_deepseek_v3_activation_storage_package(
    const DeepSeekV3ModelPackage &source, ActivationStorageMode mode);

struct DeepSeekV3ProductionAssets {
  std::shared_ptr<const DeepSeekV3ModelPackage> model;
  std::shared_ptr<Tokenizer> tokenizer;
  LoadedModelSourceIdentity source_identity;
};

DeepSeekV3ProductionAssets
load_r10_2b_deepseek_v3_production_assets(const std::string &model_directory);

} // namespace vulformer
