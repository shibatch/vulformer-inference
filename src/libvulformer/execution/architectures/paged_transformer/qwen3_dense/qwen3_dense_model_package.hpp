#pragma once

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/protocol/model_execution_protocol.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "kv/request_paged_kv_state.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#endif

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

namespace vulformer {

struct TransformerExecutionConfig;

class PackedGgufModelPackage;

struct Qwen3DenseModelIdentity {
  std::string model_id;
  std::string revision;
  ModelInstanceAuthority model_instance;
};

enum class DenseQwenArchitecture { Qwen2, Qwen3 };
enum class DenseQwenRotaryLayout { SplitHalf, Interleaved };

struct Qwen3DenseResolvedConfig {
  DenseQwenArchitecture architecture = DenseQwenArchitecture::Qwen3;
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
  bool tied_embeddings = false;
  bool query_key_value_bias = false;
  bool output_bias = false;
  std::size_t rotary_dimension = 0;
  float rope_scaling_factor = 0.0f;
  std::string rope_type;
  std::string activation;
  bool sliding_attention = false;
  bool mlp_bias = false;
  bool qk_norm = false;
  DenseQwenRotaryLayout rotary_layout = DenseQwenRotaryLayout::SplitHalf;
};

struct Qwen3DenseLayerParameters {
  ModelExecutionTensorBinding input_norm_weight;
  ModelExecutionTensorBinding query_norm_weight;
  ModelExecutionTensorBinding key_norm_weight;
  TransformerWeightParameter query_weight;
  ModelExecutionTensorBinding query_bias;
  TransformerWeightParameter key_weight;
  ModelExecutionTensorBinding key_bias;
  TransformerWeightParameter value_weight;
  ModelExecutionTensorBinding value_bias;
  TransformerWeightParameter output_weight;
  ModelExecutionTensorBinding output_bias;
  ModelExecutionTensorBinding post_attention_norm_weight;
  TransformerWeightParameter gate_weight;
  TransformerWeightParameter up_weight;
  TransformerWeightParameter down_weight;
};

struct Qwen3DenseGlobalParameters {
  TransformerWeightParameter token_embedding;
  ModelExecutionTensorBinding final_norm_weight;
  TransformerWeightParameter lm_head;
};

class Qwen3DenseModelPackage {
public:
  Qwen3DenseModelPackage(
      Qwen3DenseModelIdentity identity, Qwen3DenseResolvedConfig config,
      Qwen3DenseGlobalParameters global,
      std::vector<Qwen3DenseLayerParameters> layers,
      std::shared_ptr<const PackedGgufModelPackage> packed_source = nullptr,
      ActivationStorageMode activation_storage =
          ActivationStorageMode::Float32);
  ~Qwen3DenseModelPackage();
  Qwen3DenseModelPackage(const Qwen3DenseModelPackage &) = delete;
  Qwen3DenseModelPackage &operator=(const Qwen3DenseModelPackage &) = delete;

  const Qwen3DenseModelIdentity &identity() const noexcept;
  const Qwen3DenseResolvedConfig &config() const noexcept;
  const Qwen3DenseGlobalParameters &global() const noexcept;
  const Qwen3DenseLayerParameters &layer(std::size_t index) const;
  const std::shared_ptr<const PackedGgufModelPackage> &
  packed_source() const noexcept;
  // Returns the immutable CPU activation representation bound to this package.
  ActivationStorageMode activation_storage() const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Rebinds an already validated dense-Qwen representation to one private CPU
// activation-storage mode while retaining every parameter and source owner.
std::shared_ptr<const Qwen3DenseModelPackage>
make_qwen3_dense_activation_storage_package(
    const Qwen3DenseModelPackage &source, ActivationStorageMode mode);

// Shared semantic config for CPU capacity and Vulkan profile construction.
TransformerExecutionConfig
common_qwen3_dense_execution_config(const Qwen3DenseModelPackage &package);

// Source resolution is independent of the selected physical provider.
class DenseTransformerExecutionModel;
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_qwen3_dense_for_common_execution(
    std::shared_ptr<const Qwen3DenseModelPackage> package);

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_qwen3_dense_for_common_vulkan(
    std::shared_ptr<const Qwen3DenseModelPackage> package);

std::shared_ptr<const Qwen3DenseModelPackage>
load_r5_1_qwen3_dense_model_package(const std::string &model_directory);

} // namespace vulformer
