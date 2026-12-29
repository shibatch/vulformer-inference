#pragma once

#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace vulformer {

class TransformerVulkanExecutionProfile;
struct TransformerExecutionConfig;
class DenseTransformerExecutionModel;
class PackedGgufModelPackage;

enum class Gemma4MoeAttentionKind { Sliding, Full };

struct Gemma4MoeResolvedConfig {
  std::size_t vocabulary_size = 0;
  std::size_t hidden_width = 0;
  std::size_t dense_intermediate_width = 0;
  std::size_t moe_intermediate_width = 0;
  std::size_t ple_width = 0;
  std::size_t layer_count = 0;
  std::size_t maximum_sequence_length = 0;
  std::size_t sliding_window = 0;
  std::size_t query_head_count = 0;
  std::size_t kv_head_count = 0;
  std::size_t head_dimension = 0;
  std::size_t expert_count = 0;
  std::size_t active_expert_count = 0;
  float rms_norm_epsilon = 0.0f;
  std::vector<Gemma4MoeAttentionKind> layer_kinds;
  std::size_t ple_vocabulary_size = 0;
  float query_pre_attention_scalar = 0.0f;
  float sliding_partial_rotary_factor = 1.0f;
  float partial_rotary_factor = 0.0f;
  float sliding_rope_theta = 0.0f;
  float full_rope_theta = 0.0f;
  bool tied_embeddings = false;
  std::vector<std::size_t> layer_kv_head_count;
  std::vector<std::size_t> layer_head_dimension;
  std::vector<std::size_t> layer_rotary_dimension;
  std::vector<std::uint8_t> layer_value_from_key_projection;

  std::size_t query_heads(std::size_t layer) const;
  std::size_t kv_heads(std::size_t layer) const;
  std::size_t attention_head_dimension(std::size_t layer) const;
  std::size_t rotary_dimension(std::size_t layer) const;
  bool value_from_key_projection(std::size_t layer) const;
  std::size_t widest_kv_projection() const;
  std::size_t widest_query_projection() const;
  // Actual projection operands, shared by planning and physical acquisition.
  std::size_t maximum_gemm_input_width() const;
  std::size_t maximum_gemm_output_width() const;
};

struct Gemma4MoeLayerParameters {
  ModelExecutionTensorBinding input_norm;
  ModelExecutionTensorBinding query;
  ModelExecutionTensorBinding key;
  ModelExecutionTensorBinding value;
  ModelExecutionTensorBinding query_norm;
  ModelExecutionTensorBinding key_norm;
  ModelExecutionTensorBinding attention_output;
  ModelExecutionTensorBinding post_attention_norm;
  ModelExecutionTensorBinding dense_pre_norm;
  ModelExecutionTensorBinding dense_gate;
  ModelExecutionTensorBinding dense_up;
  ModelExecutionTensorBinding dense_down;
  ModelExecutionTensorBinding dense_post_norm;
  ModelExecutionTensorBinding router_scale;
  ModelExecutionTensorBinding router_projection;
  ModelExecutionTensorBinding router_expert_scale;
  ModelExecutionTensorBinding expert_pre_norm;
  ModelExecutionTensorBinding expert_gate_up;
  ModelExecutionTensorBinding expert_down;
  ModelExecutionTensorBinding expert_post_norm;
  ModelExecutionTensorBinding hybrid_post_norm;
  ModelExecutionTensorBinding ple_gate;
  ModelExecutionTensorBinding ple_projection;
  ModelExecutionTensorBinding ple_post_norm;
  ModelExecutionTensorBinding layer_scalar;
};

struct Gemma4MoeGlobalParameters {
  ModelExecutionTensorBinding token_embedding;
  ModelExecutionTensorBinding ple_token_embedding;
  ModelExecutionTensorBinding ple_model_projection;
  ModelExecutionTensorBinding ple_projection_norm;
  ModelExecutionTensorBinding final_norm;
};

class Gemma4MoeModelPackage {
public:
  Gemma4MoeModelPackage(Gemma4MoeResolvedConfig config,
                        Gemma4MoeGlobalParameters global,
                        std::vector<Gemma4MoeLayerParameters> layers,
                        std::string source_identity = {},
                        std::string model_id = "gemma4_text",
                        ActivationStorageMode activation_storage =
                            ActivationStorageMode::Float32);
  ~Gemma4MoeModelPackage();
  Gemma4MoeModelPackage(const Gemma4MoeModelPackage &) = delete;
  Gemma4MoeModelPackage &operator=(const Gemma4MoeModelPackage &) = delete;

  const std::string &model_id() const noexcept;
  const std::string &revision() const noexcept;
  const std::string &source_identity() const noexcept;
  ModelInstanceAuthority model_instance() const noexcept;
  const Gemma4MoeResolvedConfig &config() const noexcept;
  const Gemma4MoeGlobalParameters &global() const noexcept;
  const Gemma4MoeLayerParameters &layer(std::size_t index) const;
  const std::shared_ptr<const PackedGgufModelPackage> &
  packed_source() const noexcept;
  // Returns the immutable CPU activation representation bound to this model.
  ActivationStorageMode activation_storage() const noexcept;

private:
  class Impl;
  Gemma4MoeModelPackage(
      Gemma4MoeResolvedConfig config,
      std::shared_ptr<const PackedGgufModelPackage> packed_source,
      std::string source_identity, std::string model_id,
      ActivationStorageMode activation_storage =
          ActivationStorageMode::Float32);
  friend std::shared_ptr<const Gemma4MoeModelPackage>
  load_gemma4_moe_gguf_model_package(const std::string &);
  friend std::shared_ptr<const Gemma4MoeModelPackage>
  make_gemma4_moe_activation_storage_package(const Gemma4MoeModelPackage &,
                                             ActivationStorageMode);
  std::unique_ptr<Impl> impl_;
};

// Rebinds validated Gemma 4 MoE parameters to a private CPU activation mode
// while retaining the original packed or unpacked parameter owner.
std::shared_ptr<const Gemma4MoeModelPackage>
make_gemma4_moe_activation_storage_package(const Gemma4MoeModelPackage &source,
                                           ActivationStorageMode mode);

std::shared_ptr<const Gemma4MoeModelPackage>
load_r8_1_gemma4_moe_model_package(const std::string &model_directory);

std::shared_ptr<const Gemma4MoeModelPackage>
load_gemma4_moe_gguf_model_package(const std::string &path);

// Resolve source geometry without acquiring tensors or execution resources.
TransformerExecutionConfig
common_gemma4_moe_execution_config(const Gemma4MoeModelPackage &package);

// Retain packed/scalar bindings and selected storage without a provider profile.
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_gemma4_moe_for_common_execution(
    std::shared_ptr<const Gemma4MoeModelPackage> package);

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_gemma4_moe_for_common_vulkan(
    std::shared_ptr<const Gemma4MoeModelPackage> package);

} // namespace vulformer
