#pragma once

#include "execution/protocol/transformer_output_demand.hpp"

#include "execution/model_instance/mxfp4_weight_binding.hpp"
#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "transformer_mla_geometry.hpp"
#include "transformer_gated_delta.hpp"
#include "execution/protocol/expert_contribution_order.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace vulformer {

class PackedGgufModelPackage;
struct Qwen4MoeModelPackage;

class TransformerLayerSchedule {
public:
  static TransformerLayerSchedule
  from_binary_values(std::vector<std::uint8_t> values,
                     std::size_t layer_count) {
    if (values.size() != layer_count ||
        std::any_of(values.begin(), values.end(),
                    [](std::uint8_t value) { return value > 1; }))
      throw std::invalid_argument("invalid Transformer layer schedule");
    return TransformerLayerSchedule(std::move(values));
  }

  static TransformerLayerSchedule all_rope(std::size_t layer_count) {
    return from_binary_values(std::vector<std::uint8_t>(layer_count, 1),
                              layer_count);
  }

  std::size_t size() const noexcept { return values_.size(); }
  std::uint8_t at(std::size_t layer) const { return values_.at(layer); }
  const std::vector<std::uint8_t> &values() const noexcept { return values_; }

  friend bool operator==(const TransformerLayerSchedule &,
                         const TransformerLayerSchedule &) = default;

private:
  explicit TransformerLayerSchedule(std::vector<std::uint8_t> values)
      : values_(std::move(values)) {}

  std::vector<std::uint8_t> values_;
};

enum class TransformerFeedForwardComposition : std::uint8_t {
  DenseOnly,
  RoutedExpertsOnly,
  DenseAndRoutedExperts,
};

// Immutable semantic schedule with cold-derived aggregate facts. Warm admission
// can query the union without scanning model layers or trusting caller caches.
class TransformerFeedForwardSchedule {
public:
  TransformerFeedForwardSchedule() = default;
  static TransformerFeedForwardSchedule
  from_compositions(std::vector<TransformerFeedForwardComposition> values);
  std::size_t size() const noexcept { return values_.size(); }
  bool empty() const noexcept { return values_.empty(); }
  TransformerFeedForwardComposition at(std::size_t layer) const {
    return values_.at(layer);
  }
  bool has_dense() const noexcept { return flags_ & (1 | 4); }
  bool has_routed() const noexcept { return flags_ & (2 | 4); }
  bool has_hybrid() const noexcept { return flags_ & 4; }
  bool has_routed_only() const noexcept { return flags_ & 2; }

private:
  std::vector<TransformerFeedForwardComposition> values_;
  std::uint8_t flags_ = 0;
};

enum class TransformerRoutedActivation : std::uint8_t {
  SiluMultiply = 0,
  ClippedSwiGlu = 1,
  GeluMultiply = 2,
};

enum class TransformerRoutingTransform : std::uint8_t {
  Direct,
  NormalizedResidualWithScales,
};

struct TransformerExecutionConfig {
  // Retains the package-selected activation representation for provider
  // preparation; weights, paged KV, and terminal logits remain independent.
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
  std::size_t vocabulary_size = 0;
  std::size_t hidden_width = 0;
  std::size_t parallel_residual_streams = 0;
  std::size_t residual_width() const;
  std::size_t intermediate_width = 0;
  std::size_t layer_count = 0;
  std::size_t maximum_sequence_length = 0;
  std::size_t query_head_count = 0;
  std::size_t kv_head_count = 0;
  std::size_t head_dimension = 0;
  float rms_norm_epsilon = 0.0f;
  float rope_theta = 0.0f;
  bool tied_embeddings = false;
  std::size_t rotary_dimension = 0;
  float rope_scaling_factor = 0.0f;
  std::string rope_type;
  std::string activation;
  bool sliding_attention = false;
  // The DiffusionGemma encoder overlays image blocks on both attention
  // masks. Other Gemma profiles apply the overlay only to sliding layers.
  bool full_attention_image_blocks = false;
  bool attention_bias = false;
  bool mlp_bias = false;
  bool split_half_rope = false;
  TransformerLayerSchedule uses_rope = TransformerLayerSchedule::all_rope(0);
  bool qk_norm = false;
  bool output_bias = false;
  // Typed family semantics consumed by the common execution owners. These are
  // resolved model authority, not fixture-selected backend switches.
  bool one_plus_rms_norm = false;
  bool gelu_activation = false;
  float embedding_scale = 1.0f;
  float attention_softcap = 0.0f;
  float final_logit_softcap = 0.0f;
  float attention_scale = 0.0f;
  std::vector<float> layer_rope_theta;
  std::vector<float> layer_rope_scaling_factor;
  bool post_attention_norm_before_residual = false;
  bool pre_feedforward_norm = false;
  bool post_feedforward_norm = false;
  std::size_t ple_vocabulary_size = 0;
  std::size_t ple_width = 0;
  bool ple_enabled = false;
  // Source conditioning either retains each activation intermediate or only
  // its final sum, consuming the original scaled embedding in Float32.
  bool ple_conditioning_final_store_only = false;
  bool layer_output_scalar = false;
  TransformerFeedForwardComposition feed_forward_composition =
      TransformerFeedForwardComposition::DenseOnly;
  std::size_t expert_count = 0;
  std::size_t active_expert_count = 0;
  bool normalize_topk_probabilities = true;
  // CPU rounding policy resolved from the existing source consumer. Vulkan
  // retains its own selected-slot merge; this field does not select GPU math.
  CpuExpertContributionOrder cpu_expert_contribution_order =
      CpuExpertContributionOrder::ExpertId;
  // Source-retained CPU arithmetic: norms, attention residual/merge and routed
  // intermediates can stay F32 while QKV and completed layer outputs narrow.
  bool cpu_float32_intermediates = false;
  // Softmax over selected raw logits preserves a different rounding boundary
  // from full softmax followed by selected-probability normalization.
  bool cpu_softmax_selected_logits = false;
  // Scalar expert sources can seed their dot product with bias; attention and
  // router projections retain the ordinary post-dot bias boundary.
  bool cpu_expert_bias_initial_accumulator = false;
  // Retained BF16/GGUF standard projections can preserve a source F32 cache's
  // post-dot bias without materializing that cache in the common provider.
  bool cpu_retained_standard_bias_after_dot = false;
  // Scales selected probabilities after normalization, before expert merge.
  // The shared expert is independent of this resolved model constant.
  float routed_scaling_factor = 1.0f;
  std::vector<float> rope_inverse_frequencies;
  // Optional immutable long-context table. Select it per exact request step
  // only when that step's sequence length exceeds this source threshold.
  std::vector<float> rope_long_inverse_frequencies;
  std::size_t rope_original_context_length = 0;
  // Explicit frequency-table use is independent of attention visibility.
  // An empty schedule preserves the existing full-attention default; adapters
  // such as GPT-OSS declare resolved frequencies for their sliding layers too.
  std::vector<std::uint8_t> layer_resolved_rope_frequencies;
  float rope_magnitude = 1.0f;
  TransformerRoutingTransform routing_transform =
      TransformerRoutingTransform::Direct;
  std::size_t dense_intermediate_width = 0;
  bool value_norm = false;
  std::vector<std::size_t> layer_rotary_dimension;
  std::vector<std::size_t> layer_query_head_count;
  std::vector<std::size_t> layer_kv_head_count;
  std::vector<std::size_t> layer_head_dimension;
  std::vector<std::size_t> layer_query_projection_width;
  std::vector<std::size_t> layer_kv_projection_width;
  // Exact dense FFN widths. The scalar intermediate_width remains the
  // maximum allocation/capacity width for dense-only profiles.
  std::vector<std::size_t> layer_intermediate_width;
  std::vector<std::uint8_t> layer_sliding_attention;
  std::vector<std::size_t> layer_sliding_window;
  std::vector<std::uint8_t> layer_value_from_key_projection;
  // Maps each semantic layer to the physical layer that owns its paged K/V.
  // Identity mappings are the ordinary projection-owning case.
  std::vector<std::size_t> layer_kv_storage;
  TransformerRoutedActivation routed_activation =
      TransformerRoutedActivation::SiluMultiply;
  float routed_activation_limit = 0.0f;
  bool routed_bias = false;
  // A finite immutable per-query-head score included in the softmax
  // denominator, without a corresponding value contribution.
  bool attention_sinks = false;
  // Direct shared/routed FFNs may scale the dense contribution by one
  // sigmoid gate projected from the shared normalized FFN input.
  bool shared_expert_gate = false;
  // A model may interleave dense, routed and shared/routed layers. The scalar
  // remains the default; the resolved schedule owns each layer's real work.
  TransformerFeedForwardSchedule layer_feed_forward_composition;
  // Presence selects compact latent attention operands, not ordinary GQA
  // dimensions manufactured to stand in for the absent independent V weight.
  std::optional<TransformerMlaAttentionGeometry> mla_attention;
  // Empty schedule means the historical all-paged profile. Hybrid profiles
  // select a real recurrence with separate state, not synthetic KV geometry.
  std::vector<TransformerAttentionKind> layer_attention;
  std::optional<TransformerGatedDeltaGeometry> gated_delta;
  // Full-attention Q projection contains per-head Q and a sigmoid output gate.
  bool attention_query_gate = false;
  // Zero preserves full-head half pairing. A partial-prefix source instead
  // declares that prefix width; the unrotated suffix remains untouched.
  std::size_t rotary_split_half_span = 0;
  TransformerAttentionKind attention_kind(std::size_t layer) const;
  std::size_t query_weight_width(std::size_t layer) const;
  std::size_t paged_attention_layer_count() const noexcept;
  std::optional<std::size_t> paged_attention_index(std::size_t layer) const;

  bool has_dense_feed_forward() const noexcept;
  bool has_routed_experts() const noexcept;
  bool combines_dense_and_routed_experts() const noexcept;
  bool uses_direct_shared_experts() const noexcept;
  bool has_routed_only_layers() const noexcept;
  TransformerFeedForwardComposition feed_forward_at(std::size_t layer) const;
  bool has_dense_feed_forward(std::size_t layer) const;
  bool has_routed_experts(std::size_t layer) const;
  bool combines_dense_and_routed_experts(std::size_t layer) const;
  // Expand source defaults without binding parameters or allocating workspace.
  void resolve_layer_geometry();
  std::size_t query_heads(std::size_t layer) const;
  std::size_t kv_heads(std::size_t layer) const;
  std::size_t attention_head_dimension(std::size_t layer) const;
  std::size_t query_projection_width(std::size_t layer) const;
  std::size_t kv_projection_width(std::size_t layer) const;
  // Reader summaries are latent-dimensional for MLA, while its physical
  // second page operand stores only the rotated shared key tail.
  std::size_t attention_reader_dimension(std::size_t layer) const;
  std::size_t kv_storage_value_dimension(std::size_t layer) const;
  // Width at the attention provider boundary, before compact MLA expansion.
  std::size_t attention_context_width(std::size_t layer) const;
  std::size_t attention_output_width(std::size_t layer) const;
  std::size_t value_projection_width(std::size_t layer) const;
  std::size_t dense_feed_forward_width(std::size_t layer) const;
  std::size_t rotary_width(std::size_t layer) const;
  float layer_theta(std::size_t layer) const;
  float layer_rope_factor(std::size_t layer) const;
  bool layer_is_sliding(std::size_t layer) const;
  bool uses_resolved_rope_frequencies(std::size_t layer) const;
  std::span<const float> resolved_rope_frequencies_for_sequence(
      std::size_t sequence_length) const noexcept;
  std::size_t attention_sliding_window(std::size_t layer) const;
  bool value_from_key_projection(std::size_t layer) const;
  // Reports whether a semantic layer reuses an earlier physical KV owner.
  bool uses_resident_kv(std::size_t layer) const;
  std::size_t widest_query_projection() const;
  std::size_t widest_query_weight() const;
  std::size_t widest_attention_projection() const;
  std::size_t widest_kv_projection() const;
  std::size_t widest_head_dimension() const;
  std::size_t widest_dense_feed_forward() const;
  std::size_t widest_shared_feed_forward() const;
};

// Cold-derived head matrix views retain only the two actual expansion planes.
// Norms and optional query ingress retain their original package values; no
// full KV-B device cache or expanded token history belongs to this description.
struct TransformerMlaLayerParameters {
  ModelExecutionTensorBinding latent_norm_weight;
  TransformerMlaProjectionWeights projection_weights;
  std::optional<TransformerWeightParameter> query_ingress_weight;
  ModelExecutionTensorBinding query_latent_norm_weight;
};

struct TransformerLayerParameters {
  ModelExecutionTensorBinding input_norm_weight;
  TransformerWeightParameter query_weight;
  TransformerWeightParameter key_weight;
  std::optional<TransformerWeightParameter> value_weight;
  TransformerWeightParameter output_weight;
  ModelExecutionTensorBinding post_attention_norm_weight;
  TransformerWeightParameter gate_weight;
  TransformerWeightParameter up_weight;
  TransformerWeightParameter down_weight;
  ModelExecutionTensorBinding query_norm_weight;
  ModelExecutionTensorBinding key_norm_weight;
  ModelExecutionTensorBinding query_bias;
  ModelExecutionTensorBinding key_bias;
  ModelExecutionTensorBinding value_bias;
  ModelExecutionTensorBinding output_bias;
  ModelExecutionTensorBinding pre_feedforward_norm_weight;
  ModelExecutionTensorBinding post_feedforward_norm_weight;
  ModelExecutionTensorBinding ple_gate_weight;
  ModelExecutionTensorBinding ple_projection_weight;
  ModelExecutionTensorBinding post_ple_norm_weight;
  ModelExecutionTensorBinding layer_scalar;
  ModelExecutionTensorBinding gate_bias;
  ModelExecutionTensorBinding up_bias;
  ModelExecutionTensorBinding down_bias;
  ModelExecutionTensorBinding ple_conditioning_projection_weight;
  ModelExecutionTensorBinding router_weight;
  ModelExecutionTensorBinding router_bias;
  ModelExecutionTensorBinding routed_gate_weight;
  ModelExecutionTensorBinding routed_up_weight;
  ModelExecutionTensorBinding routed_down_weight;
  ModelExecutionTensorBinding router_scale;
  ModelExecutionTensorBinding router_expert_scale;
  ModelExecutionTensorBinding expert_pre_norm_weight;
  ModelExecutionTensorBinding expert_post_norm_weight;
  ModelExecutionTensorBinding hybrid_post_norm_weight;
  ModelExecutionTensorBinding value_norm_weight;
  // Optional immutable packed biases; absent bindings preserve caller uploads.
  // Each row belongs to one expert, with interleaved gate/up in the first.
  ModelExecutionTensorBinding packed_gate_up_bias;
  ModelExecutionTensorBinding packed_down_bias;
  ModelExecutionTensorBinding attention_sinks;
  ModelExecutionTensorBinding shared_expert_gate_weight;
  std::optional<TransformerMlaLayerParameters> mla_attention;
  std::optional<TransformerGatedDeltaLayerParameters> gated_delta;
};

struct TransformerGlobalParameters {
  TransformerWeightParameter token_embedding;
  ModelExecutionTensorBinding final_norm_weight;
  TransformerWeightParameter lm_head;
  std::optional<TransformerWeightParameter> ple_token_embedding;
  ModelExecutionTensorBinding ple_model_projection;
  ModelExecutionTensorBinding ple_projection_norm;
};

struct TransformerPackedExpertLayerView {
  std::span<const Mxfp4WeightBinding> mlp1;
  std::span<const Mxfp4WeightBinding> mlp2;
  std::span<const TransformerWeightParameter> gguf_mlp1;
  std::span<const TransformerWeightParameter> gguf_mlp2;
  // Resolved by the representation owner; activation consumes these rows
  // directly and must not infer layout from the arithmetic or model name.
  bool gate_up_interleaved = false;
  // When present, gguf_mlp1 contains gate columns and this span contains up
  // columns. The grouped atlas joins their immutable offsets, not payloads.
  std::span<const TransformerWeightParameter> gguf_up;
};

class TransformerPackedExpertAuthority {
public:
  virtual ~TransformerPackedExpertAuthority() = default;
  virtual TransformerPackedExpertLayerView
  expert_layer(std::size_t index) const = 0;
};

// Retains canonical packed, Float32 or BF16 expert views without changing
// their source format or copying payloads, for combined or split gate/up.
// Family adapters supply semantic layout; consumers receive immutable spans
// whose lifetime is the retained model authority, without joining payloads.
class TransformerRetainedExpertAuthority final
    : public TransformerPackedExpertAuthority {
public:
  struct Layer {
    std::vector<TransformerWeightParameter> gate_up;
    std::vector<TransformerWeightParameter> down;
    std::vector<TransformerWeightParameter> up;
    bool gate_up_interleaved = false;
  };

  explicit TransformerRetainedExpertAuthority(std::vector<Layer> layers)
      : layers_(std::move(layers)) {}

  TransformerPackedExpertLayerView
  expert_layer(std::size_t index) const override {
    const auto &layer = layers_.at(index);
    return {{},      {}, layer.gate_up, layer.down, layer.gate_up_interleaved,
            layer.up};
  }

private:
  std::vector<Layer> layers_;
};

// One cold-validated semantic and retained-source inventory for CPU and Vulkan.
// Bindings own their source storage; no provider, execution policy or unrelated
// package root is required. Validation preserves the existing admitted subset
// and historical diagnostics; this extraction does not widen model support.
class TransformerExecutionDescription final {
public:
  TransformerExecutionDescription(
      ModelInstanceAuthority model_instance, TransformerExecutionConfig config,
      TransformerGlobalParameters global,
      std::vector<TransformerLayerParameters> layers,
      std::shared_ptr<const PackedGgufModelPackage> packed_source = {},
      std::shared_ptr<const TransformerPackedExpertAuthority>
          packed_expert_authority = {},
      const Qwen4MoeModelPackage *qwen4 = nullptr);
  ~TransformerExecutionDescription();
  TransformerExecutionDescription(const TransformerExecutionDescription &) =
      delete;
  TransformerExecutionDescription &
  operator=(const TransformerExecutionDescription &) = delete;

  ModelInstanceAuthority model_instance() const noexcept;
  const TransformerExecutionConfig &config() const noexcept;
  // Cold layer compilation consumes its resolved topology, while aggregate
  // planning consumes config()'s union. Uniform models borrow the same value.
  const TransformerExecutionConfig &layer_config(std::size_t layer) const;
  const TransformerGlobalParameters &global() const noexcept;
  const TransformerLayerParameters &layer(std::size_t index) const;
  bool has_packed_weights() const noexcept;
  // Distinguishes ordinary packed projections from expert-only packed
  // authority when providers derive their selected operation inventory.
  bool has_packed_projection_weights() const noexcept;
  bool has_bf16_weights() const noexcept;
  const std::shared_ptr<const PackedGgufModelPackage> &
  packed_source() const noexcept;
  const std::shared_ptr<const TransformerPackedExpertAuthority> &
  packed_expert_authority() const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer
