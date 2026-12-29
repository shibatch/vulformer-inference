#pragma once

#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vulformer {

struct TransformerExecutionConfig;

class TransformerVulkanExecutionProfile;
#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
#endif

class Qwen3MoeUnsupported final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class Qwen3MoeInvalid final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct Qwen3MoeModelIdentity {
  std::string model_id;
  std::string revision;
  std::string source_identity;
  ModelInstanceAuthority model_instance;
};

struct Qwen3MoeYarnConfig {
  float theta = 0.0f;
  float factor = 0.0f;
  float attention_factor = 0.0f;
  std::vector<float> inverse_frequencies;
};

Qwen3MoeYarnConfig resolve_qwen3_moe_yarn_config(
    float theta, float factor, std::size_t original_sequence_length,
    float beta_fast, float beta_slow, float attention_factor,
    bool truncate_correction_range, std::size_t rotary_dimension);

struct Qwen3MoeResolvedConfig {
  std::size_t vocabulary_size = 0;
  std::size_t hidden_width = 0;
  std::size_t intermediate_width = 0;
  std::size_t shared_expert_intermediate_width = 0;
  std::size_t layer_count = 0;
  std::size_t maximum_sequence_length = 0;
  std::size_t query_head_count = 0;
  std::size_t kv_head_count = 0;
  std::size_t head_dimension = 0;
  float rms_norm_epsilon = 0.0f;
  Qwen3MoeYarnConfig yarn;
  std::size_t expert_count = 0;
  std::size_t active_expert_count = 0;
  std::size_t decoder_sparse_step = 1;
  std::vector<std::size_t> mlp_only_layers;
  bool normalize_topk_probabilities = false;
  bool attention_bias = false;
  bool tied_embeddings = false;
};

struct Qwen3MoeExpertParameters {
  ModelExecutionTensorBinding gate_weight;
  ModelExecutionTensorBinding down_weight;
  ModelExecutionTensorBinding up_weight;
};

struct Qwen3MoeLayerParameters {
  ModelExecutionTensorBinding input_norm_weight;
  ModelExecutionTensorBinding query_norm_weight;
  ModelExecutionTensorBinding key_norm_weight;
  ModelExecutionTensorBinding query_weight;
  ModelExecutionTensorBinding query_bias;
  ModelExecutionTensorBinding key_weight;
  ModelExecutionTensorBinding key_bias;
  ModelExecutionTensorBinding value_weight;
  ModelExecutionTensorBinding value_bias;
  ModelExecutionTensorBinding output_weight;
  ModelExecutionTensorBinding output_bias;
  ModelExecutionTensorBinding post_attention_norm_weight;
  ModelExecutionTensorBinding router_weight;
  std::vector<Qwen3MoeExpertParameters> experts;
};

struct Qwen3MoeGlobalParameters {
  ModelExecutionTensorBinding token_embedding;
  ModelExecutionTensorBinding final_norm_weight;
};

class Qwen3MoeModelPackage {
public:
  Qwen3MoeModelPackage(Qwen3MoeModelIdentity identity,
                       Qwen3MoeResolvedConfig config,
                       Qwen3MoeGlobalParameters global,
                       std::vector<Qwen3MoeLayerParameters> layers,
                       ActivationStorageMode activation_storage =
                           ActivationStorageMode::Float32);
  ~Qwen3MoeModelPackage();
  Qwen3MoeModelPackage(const Qwen3MoeModelPackage &) = delete;
  Qwen3MoeModelPackage &operator=(const Qwen3MoeModelPackage &) = delete;

  const Qwen3MoeModelIdentity &identity() const noexcept;
  const Qwen3MoeResolvedConfig &config() const noexcept;
  const Qwen3MoeGlobalParameters &global() const noexcept;
  const Qwen3MoeLayerParameters &layer(std::size_t index) const;
  // Returns the immutable CPU activation representation bound to this model.
  ActivationStorageMode activation_storage() const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Rebinds validated Qwen 3 MoE parameters to a private CPU activation mode
// while issuing a fresh model-instance authority for the rebuilt package.
std::shared_ptr<const Qwen3MoeModelPackage>
make_qwen3_moe_activation_storage_package(const Qwen3MoeModelPackage &source,
                                          ActivationStorageMode mode);

std::shared_ptr<const Qwen3MoeModelPackage>
load_r7_1_qwen3_moe_model_package(const std::string &model_directory);

// Shared semantic config for CPU capacity and Vulkan profile construction.
TransformerExecutionConfig
common_qwen3_moe_execution_config(const Qwen3MoeModelPackage &package);

// Source resolution is independent of the selected physical provider.
class DenseTransformerExecutionModel;
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_qwen3_moe_for_common_execution(
    std::shared_ptr<const Qwen3MoeModelPackage> package);

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_qwen3_moe_for_common_vulkan(
    std::shared_ptr<const Qwen3MoeModelPackage> package);

} // namespace vulformer
