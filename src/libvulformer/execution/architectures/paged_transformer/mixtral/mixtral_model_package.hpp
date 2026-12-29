#pragma once

#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vulformer {

struct TransformerExecutionConfig;

#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
#endif

class TransformerVulkanExecutionProfile;

struct MixtralModelIdentity {
  std::string model_id;
  std::string revision;
  std::string source_identity;
  ModelInstanceAuthority model_instance;
};

struct MixtralResolvedConfig {
  std::size_t vocabulary_size = 0;
  std::size_t hidden_width = 0;
  std::size_t intermediate_width = 0;
  std::size_t layer_count = 0;
  std::size_t maximum_sequence_length = 0;
  std::size_t query_head_count = 0;
  std::size_t kv_head_count = 0;
  std::size_t head_dimension = 0;
  float rms_norm_epsilon = 0.0f;
  float rope_theta = 0.0f;
  float rope_factor = 0.0f;
  float rope_low_frequency_factor = 0.0f;
  float rope_high_frequency_factor = 0.0f;
  std::size_t rope_original_sequence_length = 0;
  std::size_t expert_count = 0;
  std::size_t active_expert_count = 0;
  bool tied_embeddings = false;
  bool llama3_rope_scaling = false;
  bool split_half_rope = true;
};

struct MixtralExpertParameters {
  ModelExecutionTensorBinding gate_weight;
  ModelExecutionTensorBinding down_weight;
  ModelExecutionTensorBinding up_weight;
};

struct MixtralLayerParameters {
  ModelExecutionTensorBinding input_norm_weight;
  ModelExecutionTensorBinding query_weight;
  ModelExecutionTensorBinding key_weight;
  ModelExecutionTensorBinding value_weight;
  ModelExecutionTensorBinding output_weight;
  ModelExecutionTensorBinding post_attention_norm_weight;
  ModelExecutionTensorBinding router_weight;
  std::vector<MixtralExpertParameters> experts;
};

struct MixtralGlobalParameters {
  ModelExecutionTensorBinding token_embedding;
  ModelExecutionTensorBinding final_norm_weight;
  ModelExecutionTensorBinding output_weight;
};

class MixtralModelPackage {
public:
  MixtralModelPackage(MixtralModelIdentity identity,
                      MixtralResolvedConfig config,
                      MixtralGlobalParameters global,
                      std::vector<MixtralLayerParameters> layers,
                      ActivationStorageMode activation_storage =
                          ActivationStorageMode::Float32);
  ~MixtralModelPackage();
  MixtralModelPackage(const MixtralModelPackage &) = delete;
  MixtralModelPackage &operator=(const MixtralModelPackage &) = delete;

  const MixtralModelIdentity &identity() const noexcept;
  const MixtralResolvedConfig &config() const noexcept;
  const MixtralGlobalParameters &global() const noexcept;
  const MixtralLayerParameters &layer(std::size_t index) const;
  // Returns the immutable CPU activation representation bound to this model.
  ActivationStorageMode activation_storage() const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Rebinds validated Mixtral parameters to a private CPU activation mode while
// issuing a fresh model-instance authority for the rebuilt package.
std::shared_ptr<const MixtralModelPackage>
make_mixtral_activation_storage_package(const MixtralModelPackage &source,
                                        ActivationStorageMode mode);

std::shared_ptr<const MixtralModelPackage>
load_r6_3_mixtral_model_package(const std::string &model_directory);

std::shared_ptr<const MixtralModelPackage>
load_llama_moe_gguf_model_package(const std::string &gguf_path);

// Shared semantic config for CPU capacity and Vulkan profile construction.
TransformerExecutionConfig
common_mixtral_execution_config(const MixtralModelPackage &package);

// Source resolution is independent of the selected physical provider.
class DenseTransformerExecutionModel;
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_mixtral_for_common_execution(
    std::shared_ptr<const MixtralModelPackage> package);

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_mixtral_for_common_vulkan(
    std::shared_ptr<const MixtralModelPackage> package);

} // namespace vulformer
