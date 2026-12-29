#pragma once

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"
#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vulformer {

struct TransformerExecutionConfig;

class PackedGgufModelPackage;

struct Gemma3DenseModelIdentity {
  std::string model_id;
  std::string revision;
  std::string source_identity;
  ModelInstanceAuthority model_instance;
};

enum class Gemma3DenseAttentionKind { Sliding, Full };
enum class GemmaDenseArchitecture { Gemma2, Gemma3 };

struct Gemma3DenseResolvedConfig {
  GemmaDenseArchitecture architecture = GemmaDenseArchitecture::Gemma3;
  std::size_t vocabulary_size = 0;
  std::size_t hidden_width = 0;
  std::size_t intermediate_width = 0;
  std::size_t layer_count = 0;
  std::size_t maximum_sequence_length = 0;
  std::size_t query_head_count = 0;
  std::size_t kv_head_count = 0;
  std::size_t head_dimension = 0;
  float rms_norm_epsilon = 0.0f;
  float sliding_rope_theta = 0.0f;
  float full_rope_theta = 0.0f;
  float sliding_rope_scaling_factor = 1.0f;
  float full_rope_scaling_factor = 1.0f;
  float query_pre_attn_scalar = 0.0f;
  float attention_softcap = 0.0f;
  float final_logit_softcap = 0.0f;
  std::size_t sliding_window = 0;
  bool tied_embeddings = false;
  bool query_key_norm = true;
  bool one_plus_rms_norm = true;
  bool gelu_activation = true;
  bool split_half_rope = true;
  std::vector<Gemma3DenseAttentionKind> attention_kinds;

  std::size_t query_projection_width() const noexcept;
  std::size_t kv_projection_width() const noexcept;
  std::size_t maximum_physical_gemm_k() const noexcept;
  std::size_t maximum_physical_gemm_n() const noexcept;
};

struct Gemma3DenseLayerParameters {
  ModelExecutionTensorBinding input_norm_weight;
  std::optional<ModelExecutionTensorBinding> query_norm_weight;
  std::optional<ModelExecutionTensorBinding> key_norm_weight;
  TransformerWeightParameter query_weight;
  TransformerWeightParameter key_weight;
  TransformerWeightParameter value_weight;
  TransformerWeightParameter output_weight;
  ModelExecutionTensorBinding post_attention_norm_weight;
  ModelExecutionTensorBinding pre_feedforward_norm_weight;
  ModelExecutionTensorBinding post_feedforward_norm_weight;
  TransformerWeightParameter gate_weight;
  TransformerWeightParameter up_weight;
  TransformerWeightParameter down_weight;
};

struct Gemma3DenseGlobalParameters {
  TransformerWeightParameter token_embedding;
  ModelExecutionTensorBinding final_norm_weight;
};

class Gemma3DenseModelPackage {
public:
  Gemma3DenseModelPackage(
      Gemma3DenseModelIdentity identity, Gemma3DenseResolvedConfig config,
      Gemma3DenseGlobalParameters global,
      std::vector<Gemma3DenseLayerParameters> layers,
      std::shared_ptr<const PackedGgufModelPackage> packed_source = nullptr,
      ActivationStorageMode activation_storage =
          ActivationStorageMode::Float32);
  ~Gemma3DenseModelPackage();
  Gemma3DenseModelPackage(const Gemma3DenseModelPackage &) = delete;
  Gemma3DenseModelPackage &operator=(const Gemma3DenseModelPackage &) = delete;

  const Gemma3DenseModelIdentity &identity() const noexcept;
  const Gemma3DenseResolvedConfig &config() const noexcept;
  const Gemma3DenseGlobalParameters &global() const noexcept;
  const Gemma3DenseLayerParameters &layer(std::size_t index) const;
  const std::shared_ptr<const PackedGgufModelPackage> &
  packed_source() const noexcept;
  // Returns the immutable CPU activation representation bound to this package.
  ActivationStorageMode activation_storage() const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Rebinds an already validated dense-Gemma representation to one private CPU
// activation-storage mode while retaining every parameter and source owner.
std::shared_ptr<const Gemma3DenseModelPackage>
make_gemma3_dense_activation_storage_package(
    const Gemma3DenseModelPackage &source, ActivationStorageMode mode);

// Shared semantic config for CPU capacity and Vulkan profile construction.
TransformerExecutionConfig
common_gemma3_dense_execution_config(const Gemma3DenseModelPackage &package);

// Source resolution is independent of the selected physical provider.
class DenseTransformerExecutionModel;
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_gemma3_dense_for_common_execution(
    std::shared_ptr<const Gemma3DenseModelPackage> package);

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_gemma3_dense_for_common_vulkan(
    std::shared_ptr<const Gemma3DenseModelPackage> package);

std::shared_ptr<const Gemma3DenseModelPackage>
load_r6_1_gemma3_dense_model_package(const std::string &model_directory);

std::shared_ptr<const Gemma3DenseModelPackage>
load_gemma3_dense_gguf_model_package(const std::string &gguf_path);

std::shared_ptr<const Gemma3DenseModelPackage>
load_gemma2_dense_gguf_model_package(const std::string &gguf_path);

std::shared_ptr<const Gemma3DenseModelPackage>
load_gemma2_dense_hf_model_package(const std::string &model_directory);

} // namespace vulformer
