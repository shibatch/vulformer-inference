#pragma once

#include "execution/architectures/paged_transformer/common/cpu_float32_dense_ffn.hpp"
#include "execution/architectures/paged_transformer/common/cpu_float32_dense_self_attention.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_embedding_finalization.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_layer_regions.hpp"
#include "execution/cpu_provider/cpu_float32_gemma4_ple_conditioning.hpp"
#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "model.hpp"
#include <array>
#include <memory>
#include <optional>
#include <string>

namespace vulformer {

enum class Gemma4DenseAttentionKind { Sliding, Full };
enum class Gemma4DenseValueSource { IndependentProjection, KeyProjection };

struct Gemma4DenseLayerGeometry {
  Gemma4DenseAttentionKind kind = Gemma4DenseAttentionKind::Sliding;
  std::size_t query_head_count = 0;
  std::size_t kv_head_count = 0;
  std::size_t query_head_dimension = 0;
  std::size_t key_head_dimension = 0;
  std::size_t value_head_dimension = 0;
  std::size_t query_projection_width = 0;
  std::size_t key_projection_width = 0;
  std::size_t value_projection_width = 0;
  std::size_t output_projection_width = 0;
  std::size_t query_norm_width = 0;
  std::size_t key_norm_width = 0;
  std::size_t value_norm_width = 0;
  std::size_t rotary_dimension = 0;
  std::size_t feed_forward_width = 0;
  std::vector<float> rope_inverse_frequencies;
  CpuFloat32DenseRotaryLayout rotary_layout =
      CpuFloat32DenseRotaryLayout::SplitHalfProportional;
  float rope_theta = 0.0f;
  float attention_scale = 1.0f;
  std::size_t sliding_window = 0;
  Gemma4DenseValueSource value_source =
      Gemma4DenseValueSource::IndependentProjection;

  std::size_t key_row_width() const;
  std::size_t value_row_width() const;
};

struct Gemma4DenseModelIdentity {
  std::string model_id;
  std::string revision;
  std::string source_identity;
  ModelInstanceAuthority model_instance;
};

struct Gemma4DenseResolvedConfig {
  std::size_t vocabulary_size;
  std::size_t hidden_width;
  std::size_t intermediate_width;
  std::size_t layer_count;
  std::size_t maximum_sequence_length;
  std::size_t sliding_window;
  std::size_t query_head_count;
  std::size_t kv_head_count;
  std::size_t head_dimension;
  std::vector<Gemma4DenseAttentionKind> layer_kinds;
  std::vector<Gemma4DenseLayerGeometry> layer_geometry;
  std::vector<std::size_t> layer_intermediate_width;
  std::vector<std::size_t> layer_kv_storage;
  float rms_norm_epsilon;
  RmsNormWeightKind rms_norm_weight_kind;
  FfnActivationKind ffn_activation_kind;
  CpuFloat32DenseRotaryLayout rotary_layout;
  float attention_score_scale;
  float query_pre_attention_scalar;
  float sliding_partial_rotary_factor;
  float partial_rotary_factor;
  float sliding_rope_theta;
  float full_rope_theta;
  std::size_t ple_vocabulary_size;
  std::size_t ple_width;
  bool projection_bias;
  bool tied_embeddings;
  bool has_moe;
  float final_logit_softcap;
  bool ple_enabled = false;
  std::size_t physical_key_row_width = 0;
  std::size_t physical_value_row_width = 0;

  const Gemma4DenseLayerGeometry &attention(std::size_t layer) const;
  std::size_t feed_forward_width(std::size_t layer) const;
  std::size_t kv_storage_layer(std::size_t layer) const;
  std::size_t kv_storage_layer_count() const;
  std::size_t widest_query_projection() const;
  std::size_t widest_kv_projection() const;
};

Gemma4DenseLayerGeometry
resolve_gemma4_dense_layer_geometry(const Config &source, std::size_t layer);

std::size_t resolve_gemma4_dense_layer_feed_forward_width(const Config &source,
                                                          std::size_t layer);

RequestPagedKvConfig
gemma4_dense_paged_kv_config(const Gemma4DenseResolvedConfig &config,
                             RequestId request, int tokens_per_page);

struct Gemma4DenseLayerParameters {
  ModelExecutionTensorBinding input_norm_weight;
  TransformerWeightParameter query_weight;
  std::optional<ModelExecutionTensorBinding> query_bias;
  // Shared semantic layers omit K/V parameters and consume their mapped
  // physical owner's already published page instead.
  std::optional<TransformerWeightParameter> key_weight;
  std::optional<ModelExecutionTensorBinding> key_bias;
  std::optional<TransformerWeightParameter> value_weight;
  std::optional<ModelExecutionTensorBinding> value_bias;
  ModelExecutionTensorBinding query_norm_weight;
  std::optional<ModelExecutionTensorBinding> key_norm_weight;
  TransformerWeightParameter output_weight;
  std::optional<ModelExecutionTensorBinding> output_bias;
  ModelExecutionTensorBinding post_attention_norm_weight;
  ModelExecutionTensorBinding pre_ffn_norm_weight;
  TransformerWeightParameter ffn_gate_weight;
  std::optional<ModelExecutionTensorBinding> ffn_gate_bias;
  TransformerWeightParameter ffn_up_weight;
  std::optional<ModelExecutionTensorBinding> ffn_up_bias;
  TransformerWeightParameter ffn_down_weight;
  std::optional<ModelExecutionTensorBinding> ffn_down_bias;
  ModelExecutionTensorBinding post_ffn_norm_weight;
  ModelExecutionTensorBinding ple_gate_weight;
  ModelExecutionTensorBinding ple_projection_weight;
  ModelExecutionTensorBinding post_ple_norm_weight;
  ModelExecutionTensorBinding layer_scalar;
};

struct Gemma4DenseGlobalParameters {
  TransformerWeightParameter token_embedding;
  std::optional<TransformerWeightParameter> ple_token_embedding;
  ModelExecutionTensorBinding ple_model_projection;
  ModelExecutionTensorBinding ple_projection_norm;
  ModelExecutionTensorBinding final_norm_weight;
  TransformerWeightParameter lm_head;
};

class Gemma4DenseModelPackage {
public:
  Gemma4DenseModelPackage(Gemma4DenseModelIdentity identity,
                          const Config &config,
                          Gemma4DenseGlobalParameters global,
                          std::vector<Gemma4DenseLayerParameters> layers,
                          ActivationStorageMode activation_storage =
                              ActivationStorageMode::Float32);
  ~Gemma4DenseModelPackage();
  Gemma4DenseModelPackage(const Gemma4DenseModelPackage &) = delete;
  Gemma4DenseModelPackage &operator=(const Gemma4DenseModelPackage &) = delete;
  Gemma4DenseModelPackage(Gemma4DenseModelPackage &&) = delete;
  Gemma4DenseModelPackage &operator=(Gemma4DenseModelPackage &&) = delete;

  const Gemma4DenseModelIdentity &identity() const noexcept;
  const Gemma4DenseResolvedConfig &config() const noexcept;
  const Gemma4DenseGlobalParameters &global() const noexcept;
  const Gemma4DenseLayerParameters &layer(std::size_t index) const;
  // Returns the immutable CPU retained-activation representation.
  ActivationStorageMode activation_storage() const noexcept;

private:
  struct ValidatedResolvedConfig {};
  Gemma4DenseModelPackage(Gemma4DenseModelIdentity identity,
                          Gemma4DenseResolvedConfig config,
                          Gemma4DenseGlobalParameters global,
                          std::vector<Gemma4DenseLayerParameters> layers,
                          ActivationStorageMode activation_storage,
                          ValidatedResolvedConfig);
  friend std::shared_ptr<const Gemma4DenseModelPackage>
  make_gemma4_dense_activation_storage_package(const Gemma4DenseModelPackage &,
                                               ActivationStorageMode);
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Rebuilds a validated dense-Gemma4 package with one private CPU activation
// representation while retaining all immutable parameter owners.
std::shared_ptr<const Gemma4DenseModelPackage>
make_gemma4_dense_activation_storage_package(
    const Gemma4DenseModelPackage &source, ActivationStorageMode mode);

struct Gemma4DenseLayerTensorPlan {
  ModelExecutionTensorBinding output;
  ModelExecutionTensorBinding attention_pre_norm;
  CpuFloat32DenseSelfAttentionWorkspace attention;
  ModelExecutionTensorBinding attention_projection;
  ModelExecutionTensorBinding attention_post_norm;
  ModelExecutionTensorBinding attention_residual;
  CpuFloat32DenseFfnWorkspace ffn;
  ModelExecutionTensorBinding ffn_residual;
  CpuFloat32Gemma4PleWorkspace ple;
};

struct Gemma4DenseRequestTensors {
  ModelExecutionTensorBinding embedding_output;
  std::vector<Gemma4DenseLayerTensorPlan> layers;
  ModelExecutionTensorBinding ple_conditioning;
  CpuFloat32Gemma4PleConditioningWorkspace ple_conditioning_scratch;
  ModelExecutionTensorBinding final_norm;
  ModelExecutionTensorBinding logits;
};

// Reports retained activation storage separately from Float32 conversion
// scratch and terminal logits for one immutable dense-Gemma4 cached plan.
struct Gemma4DenseActivationStorageObservation {
  ActivationStorageMode mode = ActivationStorageMode::Float32;
  std::size_t retained_activation_elements = 0;
  std::size_t retained_activation_bytes = 0;
  std::size_t conversion_scratch_float_elements = 0;
  std::size_t final_logit_float_elements = 0;
};

// Derives the candidate K/V conversion storage required by one cached step.
std::size_t
gemma4_dense_conversion_scratch_bytes(const Gemma4DenseModelPackage &model,
                                      std::size_t packed_rows);

struct Gemma4DensePleConditioningSlice {
  TensorHandle tensor;
  std::size_t layer_index;
  std::size_t row_stride_bytes;
  std::size_t row_width_bytes;
};

class Gemma4DenseRequestTensorPlan {
public:
  Gemma4DenseRequestTensorPlan(
      std::shared_ptr<const Gemma4DenseModelPackage> model,
      std::size_t packed_rows, Gemma4DenseRequestTensors tensors);
  ~Gemma4DenseRequestTensorPlan();
  Gemma4DenseRequestTensorPlan(const Gemma4DenseRequestTensorPlan &) = delete;
  Gemma4DenseRequestTensorPlan &
  operator=(const Gemma4DenseRequestTensorPlan &) = delete;
  Gemma4DenseRequestTensorPlan(Gemma4DenseRequestTensorPlan &&) = delete;
  Gemma4DenseRequestTensorPlan &
  operator=(Gemma4DenseRequestTensorPlan &&) = delete;

  const Gemma4DenseModelPackage &model() const noexcept;
  std::size_t packed_rows() const noexcept;
  const Gemma4DenseRequestTensors &tensors() const noexcept;
  Gemma4DensePleConditioningSlice
  ple_conditioning_for_layer(std::size_t layer) const;
  ModelExecutionUnitTensorBindings
  unit_bindings(ModelExecutionRequestId request_id,
                std::size_t unit_index) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

std::unique_ptr<PreparedCpuFloat32DenseSelfAttention>
prepare_gemma4_dense_self_attention(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    const Gemma4DenseRequestTensorPlan &request, std::size_t layer_index);

CpuFloat32DenseSelfAttentionConfig
gemma4_dense_self_attention_config(const Gemma4DenseModelPackage &model,
                                   const Gemma4DenseRequestTensorPlan &request,
                                   std::size_t layer_index);

std::unique_ptr<PreparedCpuFloat32Gemma4PleConditioning>
prepare_gemma4_dense_ple_conditioning(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    const Gemma4DenseRequestTensorPlan &request,
    std::vector<std::int64_t> token_ids);

} // namespace vulformer
