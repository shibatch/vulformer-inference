#include "execution/architectures/paged_transformer/common/transformer_execution_description.hpp"
#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"
#include "execution/model_instance/packed_gguf_model_package.hpp"
#include "model_utils.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace vulformer {

std::size_t TransformerExecutionConfig::residual_width() const {
  return parallel_residual_streams
      ? checked_mul(hidden_width, parallel_residual_streams)
      : hidden_width;
}

namespace {

template <class T>
const T &layer_value(const std::vector<T> &values, std::size_t layer,
                     const char *name) {
  if (layer >= values.size())
    throw std::out_of_range(std::string("dense layer ") + name + " index");
  return values[layer];
}

void require_parameter(const ModelExecutionTensorBinding &binding,
                       const std::vector<std::int64_t> &shape) {
  binding.validate();
  const auto &tensor = binding.tensor();
  if (binding.role() != ModelExecutionTensorBindingRole::Parameter ||
      tensor.desc() != TensorDesc::f32(shape) ||
      tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !tensor.storage()->is_host_visible() ||
      !static_cast<const TensorStorage &>(*tensor.storage()).host_ptr())
    throw std::runtime_error("invalid immutable Transformer parameter");
}

void require_weight(const TransformerWeightParameter &weight, std::size_t n,
                    std::size_t k) {
  if (weight.logical_n() != n || weight.logical_k() != k)
    throw std::runtime_error("invalid Transformer projection geometry");
  if (const auto *binding = weight.float32_binding_if())
    require_parameter(*binding, {to_int64_checked(n), to_int64_checked(k)});
}

} // namespace
TransformerAttentionKind
TransformerExecutionConfig::attention_kind(std::size_t layer) const {
  if (layer >= layer_count)
    throw std::out_of_range("Transformer attention layer index");
  return layer_attention.empty() ? TransformerAttentionKind::PagedSoftmax
                                 : layer_attention.at(layer);
}

std::size_t
TransformerExecutionConfig::paged_attention_layer_count() const noexcept {
  return layer_attention.empty()
             ? layer_count
             : static_cast<std::size_t>(
                   std::count(layer_attention.begin(), layer_attention.end(),
                              TransformerAttentionKind::PagedSoftmax));
}

std::optional<std::size_t>
TransformerExecutionConfig::paged_attention_index(std::size_t layer) const {
  if (attention_kind(layer) != TransformerAttentionKind::PagedSoftmax)
    return std::nullopt;
  return layer_attention.empty()
             ? layer
             : static_cast<std::size_t>(std::count(
                   layer_attention.begin(), layer_attention.begin() + layer,
                   TransformerAttentionKind::PagedSoftmax));
}

std::size_t TransformerExecutionConfig::query_weight_width(std::size_t layer) const {
  constexpr std::size_t kQueryAndGatePlanes = 2;
  if (layer >= layer_count)
    throw std::out_of_range("Transformer query projection layer index");
  const auto width = layer_query_projection_width.empty()
      ? checked_mul(layer_query_head_count.empty() ? query_head_count : query_heads(layer),
                    layer_head_dimension.empty() ? head_dimension : attention_head_dimension(layer))
      : query_projection_width(layer);
  return attention_query_gate ? checked_mul(width, kQueryAndGatePlanes) : width;
}

void TransformerExecutionConfig::resolve_layer_geometry() {
  auto &config = *this;
  const auto normalize_size = [&](auto &values, auto value) {
    if (values.empty())
      values.assign(config.layer_count, value);
  };
  normalize_size(config.layer_query_head_count, config.query_head_count);
  normalize_size(config.layer_kv_head_count, config.kv_head_count);
  normalize_size(config.layer_head_dimension, config.head_dimension);
  const auto default_query_projection =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  const auto default_kv_projection =
      config.mla_attention
          ? checked::try_add(config.mla_attention->projection().latent_width,
                             config.mla_attention->rotary_width())
          : checked::try_multiply(config.kv_head_count, config.head_dimension);
  normalize_size(config.layer_query_projection_width,
                 default_query_projection ? default_query_projection.value()
                                          : std::size_t{0});
  normalize_size(config.layer_kv_projection_width,
                 default_kv_projection ? default_kv_projection.value()
                                       : std::size_t{0});
  if (config.layer_intermediate_width.empty() &&
      (config.layer_feed_forward_composition.empty() ||
       config.layer_feed_forward_composition.size() == config.layer_count)) {
    config.layer_intermediate_width.reserve(config.layer_count);
    for (std::size_t layer = 0; layer < config.layer_count; ++layer)
      config.layer_intermediate_width.push_back(
          config.combines_dense_and_routed_experts(layer)
              ? config.dense_intermediate_width
              : config.intermediate_width);
  }
  normalize_size(config.layer_rotary_dimension, config.rotary_dimension);
  normalize_size(config.layer_rope_theta, config.rope_theta);
  normalize_size(config.layer_sliding_attention,
                 static_cast<std::uint8_t>(config.sliding_attention));
  normalize_size(config.layer_sliding_window, std::size_t{0});
  if (config.layer_resolved_rope_frequencies.empty()) {
    config.layer_resolved_rope_frequencies.reserve(config.layer_count);
    for (std::size_t layer = 0; layer < config.layer_count; ++layer)
      config.layer_resolved_rope_frequencies.push_back(
          !config.rope_inverse_frequencies.empty() &&
          !config.layer_is_sliding(layer));
  }
  normalize_size(config.layer_value_from_key_projection, std::uint8_t{0});
  if (config.layer_kv_storage.empty()) {
    config.layer_kv_storage.reserve(config.layer_count);
    for (std::size_t layer = 0; layer < config.layer_count; ++layer)
      config.layer_kv_storage.push_back(layer);
  }
}

std::size_t TransformerExecutionConfig::query_heads(std::size_t layer) const {
  return layer_value(layer_query_head_count, layer, "query-head");
}
std::size_t TransformerExecutionConfig::kv_heads(std::size_t layer) const {
  return layer_value(layer_kv_head_count, layer, "KV-head");
}
std::size_t
TransformerExecutionConfig::attention_head_dimension(std::size_t layer) const {
  return layer_value(layer_head_dimension, layer, "head-dimension");
}
std::size_t
TransformerExecutionConfig::query_projection_width(std::size_t layer) const {
  return layer_value(layer_query_projection_width, layer, "query-width");
}
std::size_t
TransformerExecutionConfig::kv_projection_width(std::size_t layer) const {
  return layer_value(layer_kv_projection_width, layer, "KV-width");
}
std::size_t TransformerExecutionConfig::attention_reader_dimension(
    std::size_t layer) const {
  return mla_attention ? mla_attention->projection().latent_width
                       : attention_head_dimension(layer);
}

std::size_t TransformerExecutionConfig::kv_storage_value_dimension(
    std::size_t layer) const {
  return mla_attention ? mla_attention->rotary_width()
                       : attention_head_dimension(layer);
}

std::size_t
TransformerExecutionConfig::attention_context_width(std::size_t layer) const {
  if (attention_kind(layer) == TransformerAttentionKind::GatedDelta)
    return gated_delta->value_width();
  return mla_attention ? mla_attention->latent_query_width()
                       : query_projection_width(layer);
}

std::size_t
TransformerExecutionConfig::attention_output_width(std::size_t layer) const {
  if (attention_kind(layer) == TransformerAttentionKind::GatedDelta)
    return gated_delta->value_width();
  return mla_attention ? mla_attention->output_width()
                       : query_projection_width(layer);
}
std::size_t
TransformerExecutionConfig::value_projection_width(std::size_t layer) const {
  return mla_attention ? mla_attention->rotary_width()
                       : kv_projection_width(layer);
}
std::size_t
TransformerExecutionConfig::dense_feed_forward_width(std::size_t layer) const {
  // The resolved width describes this layer's dense contribution, including
  // the shared branch of a hybrid. Routed projection width is separate.
  return layer_value(layer_intermediate_width, layer, "dense-FFN-width");
}
std::size_t TransformerExecutionConfig::rotary_width(std::size_t layer) const {
  return layer_value(layer_rotary_dimension, layer, "rotary-width");
}
float TransformerExecutionConfig::layer_theta(std::size_t layer) const {
  return layer_value(layer_rope_theta, layer, "RoPE-theta");
}
float TransformerExecutionConfig::layer_rope_factor(std::size_t layer) const {
  return layer_rope_scaling_factor.empty()
             ? rope_scaling_factor
             : layer_rope_scaling_factor.at(layer);
}
bool TransformerExecutionConfig::layer_is_sliding(std::size_t layer) const {
  return layer_value(layer_sliding_attention, layer, "sliding-attention") != 0;
}
bool TransformerExecutionConfig::uses_resolved_rope_frequencies(
    std::size_t layer) const {
  return !rope_inverse_frequencies.empty() &&
         layer_value(layer_resolved_rope_frequencies, layer, "resolved-RoPE") !=
             0;
}
std::span<const float>
TransformerExecutionConfig::resolved_rope_frequencies_for_sequence(
    std::size_t sequence_length) const noexcept {
  return !rope_long_inverse_frequencies.empty() &&
                 sequence_length > rope_original_context_length
             ? std::span<const float>(rope_long_inverse_frequencies)
             : std::span<const float>(rope_inverse_frequencies);
}
std::size_t
TransformerExecutionConfig::attention_sliding_window(std::size_t layer) const {
  return layer_value(layer_sliding_window, layer, "sliding-window");
}
bool TransformerExecutionConfig::value_from_key_projection(
    std::size_t layer) const {
  return layer_value(layer_value_from_key_projection, layer, "value-source") !=
         0;
}
bool TransformerExecutionConfig::uses_resident_kv(std::size_t layer) const {
  return layer_kv_storage.at(layer) != layer;
}
// Charge the actual fused projection width, rather than its compact Q output.
std::size_t TransformerExecutionConfig::widest_query_weight() const {
  std::size_t width = 0;
  for (std::size_t layer = 0; layer < layer_count; ++layer)
    width = std::max(width, query_weight_width(layer));
  return width;
}
// Physical packing covers the actual source projections. Recurrent layers
// have fused QKVZ/BA matrices rather than an ordinary query matrix.
std::size_t TransformerExecutionConfig::widest_attention_projection() const {
  std::size_t width = 0;
  for (std::size_t layer = 0; layer < layer_count; ++layer)
    width = std::max(width,
        attention_kind(layer) == TransformerAttentionKind::GatedDelta
            ? std::max(gated_delta->qkvz_width(), gated_delta->beta_decay_width())
            : query_weight_width(layer));
  return width;
}
std::size_t TransformerExecutionConfig::widest_query_projection() const {
  return *std::max_element(layer_query_projection_width.begin(),
                           layer_query_projection_width.end());
}
std::size_t TransformerExecutionConfig::widest_kv_projection() const {
  return *std::max_element(layer_kv_projection_width.begin(),
                           layer_kv_projection_width.end());
}
std::size_t TransformerExecutionConfig::widest_head_dimension() const {
  return *std::max_element(layer_head_dimension.begin(),
                           layer_head_dimension.end());
}
// Cold planning sizes dense banks only from consuming layers. Routed-only
// widths describe another projection inventory and cannot enlarge these banks.
std::size_t TransformerExecutionConfig::widest_dense_feed_forward() const {
  std::size_t width = 0;
  for (std::size_t layer = 0; layer < layer_count; ++layer)
    if (has_dense_feed_forward(layer))
      width = std::max(width, dense_feed_forward_width(layer));
  return width;
}

// Routed scratch serves only the shared branch of hybrid layers. A leading
// dense FFN has a different owner and must not enlarge this inventory.
std::size_t TransformerExecutionConfig::widest_shared_feed_forward() const {
  if (layer_intermediate_width.empty())
    return combines_dense_and_routed_experts() ? dense_intermediate_width : 0;
  std::size_t width = 0;
  for (std::size_t layer = 0; layer < layer_count; ++layer)
    if (combines_dense_and_routed_experts(layer))
      width = std::max(width, dense_feed_forward_width(layer));
  return width;
}

// Validate semantic kinds and derive their union once; callers cannot publish
// a schedule whose cached aggregate disagrees with its immutable layer values.
TransformerFeedForwardSchedule
TransformerFeedForwardSchedule::from_compositions(
    std::vector<TransformerFeedForwardComposition> values) {
  TransformerFeedForwardSchedule schedule;
  for (auto kind : values) {
    switch (kind) {
    case TransformerFeedForwardComposition::DenseOnly:
      schedule.flags_ |= 1;
      break;
    case TransformerFeedForwardComposition::RoutedExpertsOnly:
      schedule.flags_ |= 2;
      break;
    case TransformerFeedForwardComposition::DenseAndRoutedExperts:
      schedule.flags_ |= 4;
      break;
    default:
      throw std::invalid_argument(
          "invalid Transformer feed-forward composition");
    }
  }
  schedule.values_ = std::move(values);
  return schedule;
}

bool TransformerExecutionConfig::has_dense_feed_forward() const noexcept {
  return layer_feed_forward_composition.empty()
             ? feed_forward_composition !=
                   TransformerFeedForwardComposition::RoutedExpertsOnly
             : layer_feed_forward_composition.has_dense();
}

bool TransformerExecutionConfig::has_routed_experts() const noexcept {
  return layer_feed_forward_composition.empty()
             ? feed_forward_composition !=
                   TransformerFeedForwardComposition::DenseOnly
             : layer_feed_forward_composition.has_routed();
}

bool TransformerExecutionConfig::combines_dense_and_routed_experts()
    const noexcept {
  return layer_feed_forward_composition.empty()
             ? feed_forward_composition ==
                   TransformerFeedForwardComposition::DenseAndRoutedExperts
             : layer_feed_forward_composition.has_hybrid();
}

bool TransformerExecutionConfig::has_routed_only_layers() const noexcept {
  return layer_feed_forward_composition.empty()
             ? feed_forward_composition ==
                   TransformerFeedForwardComposition::RoutedExpertsOnly
             : layer_feed_forward_composition.has_routed_only();
}

bool TransformerExecutionConfig::uses_direct_shared_experts() const noexcept {
  return combines_dense_and_routed_experts() &&
         routing_transform == TransformerRoutingTransform::Direct;
}

TransformerFeedForwardComposition
TransformerExecutionConfig::feed_forward_at(std::size_t layer) const {
  if (layer >= layer_count)
    throw std::out_of_range("Transformer feed-forward layer index");
  return layer_feed_forward_composition.empty()
             ? feed_forward_composition
             : layer_feed_forward_composition.at(layer);
}

bool TransformerExecutionConfig::has_dense_feed_forward(
    std::size_t layer) const {
  return feed_forward_at(layer) !=
         TransformerFeedForwardComposition::RoutedExpertsOnly;
}

bool TransformerExecutionConfig::has_routed_experts(std::size_t layer) const {
  return feed_forward_at(layer) != TransformerFeedForwardComposition::DenseOnly;
}

bool TransformerExecutionConfig::combines_dense_and_routed_experts(
    std::size_t layer) const {
  return feed_forward_at(layer) ==
         TransformerFeedForwardComposition::DenseAndRoutedExperts;
}

// Retains validated source views and derives immutable selected-layer facts.
// Only consuming operands contribute representation presence; no execution
// workspace, provider completion or device capability belongs to this state.
class TransformerExecutionDescription::Impl {
public:
  Impl(ModelInstanceAuthority model_instance, TransformerExecutionConfig config,
       TransformerGlobalParameters global,
       std::vector<TransformerLayerParameters> layers,
       std::shared_ptr<const PackedGgufModelPackage> packed_source,
       std::shared_ptr<const TransformerPackedExpertAuthority>
           packed_expert_authority,
       const Qwen4MoeModelPackage *qwen4)
      : model_instance(model_instance), config(std::move(config)),
        global(std::move(global)), layers(std::move(layers)),
        packed_source(std::move(packed_source)),
        packed_expert_authority(std::move(packed_expert_authority)) {
    // Borrow one aggregate value when it already describes every layer. Only
    // heterogeneous schedules or shared widths need cold-owned selected views.
    bool uniform = true;
    for (std::size_t index = 0; index < this->config.layer_count; ++index)
      uniform &= this->config.feed_forward_at(index) ==
                     this->config.feed_forward_composition &&
                 (!this->config.combines_dense_and_routed_experts(index) ||
                  this->config.dense_feed_forward_width(index) ==
                      this->config.dense_intermediate_width);
    if (!uniform) {
      layer_configs.reserve(this->config.layer_count);
      for (std::size_t index = 0; index < this->config.layer_count; ++index) {
        auto selected = this->config;
        selected.feed_forward_composition = this->config.feed_forward_at(index);
        selected.layer_feed_forward_composition = {};
        selected.dense_intermediate_width =
            this->config.dense_feed_forward_width(index);
        selected.shared_expert_gate =
            selected.shared_expert_gate &&
            selected.combines_dense_and_routed_experts();
        layer_configs.push_back(std::move(selected));
      }
    }
    has_packed_projection_weights = this->global.token_embedding.is_packed() ||
                                    this->global.lm_head.is_packed();
    has_bf16_weights = this->global.token_embedding.is_bf16() ||
                       this->global.lm_head.is_bf16();
    for (std::size_t index = 0; index < this->layers.size(); ++index) {
      const auto &layer = this->layers[index];
      if (layer.gated_delta) {
        for (const auto &[role, source] : layer.gated_delta->projections()) {
          if (!source) continue;
          has_packed_projection_weights |= source->is_packed();
          has_bf16_weights |= source->is_bf16();
        }
      }
      has_packed_projection_weights =
          has_packed_projection_weights || layer.query_weight.is_packed() ||
          (layer.mla_attention && layer.mla_attention->query_ingress_weight &&
           layer.mla_attention->query_ingress_weight->is_packed()) ||
          (!this->config.uses_resident_kv(index) &&
           (layer.key_weight.is_packed() ||
            (layer.value_weight && layer.value_weight->is_packed()))) ||
          layer.output_weight.is_packed() ||
          (this->config.has_dense_feed_forward(index) &&
           (layer.gate_weight.is_packed() || layer.up_weight.is_packed() ||
            layer.down_weight.is_packed()));
    }
    if (qwen4) {
      const auto include = [&](auto, auto, const auto &weight) {
        has_packed_projection_weights |= weight.is_packed();
        has_bf16_weights |= weight.is_bf16();
      };
      const auto ignore = [](auto, auto, const auto &) {};
      qwen4->visit_auxiliary_head(include, ignore);
      for (std::size_t layer = 0; layer < this->layers.size(); ++layer)
        qwen4->visit_auxiliary_layer(layer, include, ignore);
    }
    has_packed_weights = has_packed_projection_weights;
    // An expert authority owns source lifetime, not a source-codec guarantee.
    // Only selected expert values may select packed/BF16 provider resources.
    if (this->packed_expert_authority)
      for (std::size_t index = 0; index < this->config.layer_count; ++index) {
        if (!this->config.has_routed_experts(index))
          continue;
        const auto experts = this->packed_expert_authority->expert_layer(index);
        has_packed_weights |= !experts.mlp1.empty() || !experts.mlp2.empty();
        for (const auto weights :
             {experts.gguf_mlp1, experts.gguf_up, experts.gguf_mlp2})
          for (const auto &weight : weights) {
            has_packed_weights |= weight.is_packed();
            has_bf16_weights |= weight.is_bf16();
          }
      }
    for (std::size_t index = 0; index < this->layers.size(); ++index) {
      const auto &layer = this->layers[index];
      has_bf16_weights =
          has_bf16_weights || layer.query_weight.is_bf16() ||
          (layer.mla_attention && layer.mla_attention->query_ingress_weight &&
           layer.mla_attention->query_ingress_weight->is_bf16()) ||
          (!this->config.uses_resident_kv(index) &&
           (layer.key_weight.is_bf16() ||
            (layer.value_weight && layer.value_weight->is_bf16()))) ||
          layer.output_weight.is_bf16() ||
          (this->config.has_dense_feed_forward(index) &&
           (layer.gate_weight.is_bf16() || layer.up_weight.is_bf16() ||
            layer.down_weight.is_bf16()));
    }
  }

  ModelInstanceAuthority model_instance;
  TransformerExecutionConfig config;
  std::vector<TransformerExecutionConfig> layer_configs;
  TransformerGlobalParameters global;
  std::vector<TransformerLayerParameters> layers;
  std::shared_ptr<const PackedGgufModelPackage> packed_source;
  std::shared_ptr<const TransformerPackedExpertAuthority>
      packed_expert_authority;
  bool has_packed_weights = false;
  bool has_packed_projection_weights = false;
  bool has_bf16_weights = false;
};

// Normalize source geometry, validate semantic roles, then publish one immutable
// inventory. No provider policy participates. Historical diagnostic strings
// intentionally remain stable for existing model/profile callers.
TransformerExecutionDescription::TransformerExecutionDescription(
    ModelInstanceAuthority model_instance, TransformerExecutionConfig config,
    TransformerGlobalParameters global,
    std::vector<TransformerLayerParameters> layers,
    std::shared_ptr<const PackedGgufModelPackage> packed_source,
    std::shared_ptr<const TransformerPackedExpertAuthority>
        packed_expert_authority,
    const Qwen4MoeModelPackage *qwen4) {
  if (!model_instance.is_valid())
    throw std::invalid_argument(
        "Transformer Vulkan profile model authority is absent");
  if (!valid_activation_storage_mode(config.activation_storage))
    throw std::invalid_argument(
        "Transformer Vulkan profile activation storage is invalid");
  config.resolve_layer_geometry();
  if ((!config.layer_attention.empty() &&
       config.layer_attention.size() != config.layer_count) ||
      std::any_of(config.layer_attention.begin(), config.layer_attention.end(),
                  [](auto kind) {
                    return kind != TransformerAttentionKind::PagedSoftmax &&
                           kind != TransformerAttentionKind::GatedDelta;
                  }))
    throw std::invalid_argument("invalid Transformer attention schedule");
  const bool has_gated_delta = std::any_of(
      config.layer_attention.begin(), config.layer_attention.end(),
      [](auto kind) { return kind == TransformerAttentionKind::GatedDelta; });
  if (has_gated_delta != config.gated_delta.has_value() ||
      (has_gated_delta && config.mla_attention))
    throw std::invalid_argument("Transformer recurrence geometry does not match schedule");
  const auto default_query_projection =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  const auto default_kv_projection =
      config.mla_attention
          ? checked::try_add(config.mla_attention->projection().latent_width,
                             config.mla_attention->rotary_width())
          : checked::try_multiply(config.kv_head_count, config.head_dimension);
  const auto int64_max =
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  const bool tensor_geometry_representable =
      config.head_dimension != 0 && config.vocabulary_size <= int64_max &&
      config.residual_width() <= int64_max &&
      config.intermediate_width <= int64_max && default_query_projection &&
      default_kv_projection && default_kv_projection.value() <= int64_max;
  const bool per_layer_geometry =
      config.layer_query_head_count.size() == config.layer_count &&
      config.layer_kv_head_count.size() == config.layer_count &&
      config.layer_head_dimension.size() == config.layer_count &&
      config.layer_query_projection_width.size() == config.layer_count &&
      config.layer_kv_projection_width.size() == config.layer_count &&
      config.layer_intermediate_width.size() == config.layer_count &&
      (config.layer_feed_forward_composition.empty() ||
       config.layer_feed_forward_composition.size() == config.layer_count) &&
      config.layer_rotary_dimension.size() == config.layer_count &&
      config.layer_rope_theta.size() == config.layer_count &&
      (config.layer_rope_scaling_factor.empty() ||
       config.layer_rope_scaling_factor.size() == config.layer_count) &&
      config.layer_sliding_attention.size() == config.layer_count &&
      config.layer_sliding_window.size() == config.layer_count &&
      config.layer_resolved_rope_frequencies.size() == config.layer_count &&
      config.layer_value_from_key_projection.size() == config.layer_count &&
      config.layer_kv_storage.size() == config.layer_count && [&] {
        for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
          const auto qh = config.layer_query_head_count[layer];
          const auto kh = config.layer_kv_head_count[layer];
          const auto hd = config.layer_head_dimension[layer];
          const auto rotary = config.layer_rotary_dimension[layer];
          const auto intermediate = config.layer_intermediate_width[layer];
          const bool uses_rope = config.uses_rope.at(layer) != 0;
          if (config.attention_kind(layer) == TransformerAttentionKind::GatedDelta) {
            if (uses_rope || !config.gated_delta || !intermediate)
              return false;
            continue;
          }
          const auto query_projection = checked::try_multiply(qh, hd);
          const auto kv_projection =
              config.mla_attention
                  ? checked::try_add(
                        config.mla_attention->projection().latent_width,
                        config.mla_attention->rotary_width())
                  : checked::try_multiply(kh, hd);
          if (!qh || !kh || !hd || !intermediate || qh < kh || qh % kh ||
              !query_projection || !kv_projection ||
              query_projection.value() > int64_max ||
              kv_projection.value() > int64_max ||
              config.layer_query_projection_width[layer] !=
                  query_projection.value() ||
              config.layer_kv_projection_width[layer] !=
                  kv_projection.value() ||
              (config.mla_attention &&
               (qh != config.mla_attention->projection().heads || kh != 1 ||
                hd != config.mla_attention->raw_query_head_width() ||
                rotary != config.mla_attention->rotary_width() ||
                config.layer_value_from_key_projection[layer] != 0 ||
                config.layer_kv_storage[layer] != layer)) ||
              (uses_rope && config.rotary_split_half_span &&
               (config.rotary_split_half_span < rotary ||
                config.rotary_split_half_span > hd ||
                config.rotary_split_half_span % 2)) ||
              rotary > hd || (uses_rope && (!rotary || rotary % 2)) ||
              !std::isfinite(config.layer_rope_theta[layer]) ||
              config.layer_rope_theta[layer] <= 0.0f ||
              !std::isfinite(config.layer_rope_factor(layer)) ||
              config.layer_rope_factor(layer) < 1.0f ||
              config.layer_resolved_rope_frequencies[layer] > 1 ||
              (config.layer_resolved_rope_frequencies[layer] &&
               config.rope_inverse_frequencies.size() < rotary / 2) ||
              config.layer_sliding_attention[layer] > 1 ||
              (config.layer_sliding_attention[layer] != 0 &&
               config.layer_sliding_window[layer] == 0) ||
              (config.layer_sliding_attention[layer] == 0 &&
               config.layer_sliding_window[layer] != 0) ||
              config.layer_value_from_key_projection[layer] > 1 ||
              config.layer_kv_storage[layer] > layer ||
              config.layer_kv_storage[config.layer_kv_storage[layer]] !=
                  config.layer_kv_storage[layer])
            return false;
        }
        return true;
      }();
  const bool extended_family = config.pre_feedforward_norm &&
                               config.post_feedforward_norm &&
                               config.post_attention_norm_before_residual;
  const bool canonical_default_rope_frequencies =
      config.head_dimension != 0 && config.head_dimension % 2 == 0 &&
      config.rope_inverse_frequencies.size() == config.head_dimension / 2 &&
      [&] {
        for (std::size_t pair = 0;
             pair < config.rope_inverse_frequencies.size(); ++pair) {
          const auto expected = std::pow(
              config.rope_theta, -static_cast<float>(pair * 2) /
                                     static_cast<float>(config.head_dimension));
          if (config.rope_inverse_frequencies[pair] != expected)
            return false;
        }
        return true;
      }();
  const auto query_width =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  const bool feed_forward_composition_valid =
      config.feed_forward_composition ==
          TransformerFeedForwardComposition::DenseOnly ||
      config.feed_forward_composition ==
          TransformerFeedForwardComposition::RoutedExpertsOnly ||
      config.feed_forward_composition ==
          TransformerFeedForwardComposition::DenseAndRoutedExperts;
  const bool routed_activation_valid =
      config.routed_activation == TransformerRoutedActivation::SiluMultiply ||
      config.routed_activation == TransformerRoutedActivation::GeluMultiply ||
      config.routed_activation == TransformerRoutedActivation::ClippedSwiGlu;
  const bool routing_transform_valid =
      config.routing_transform == TransformerRoutingTransform::Direct ||
      config.routing_transform ==
          TransformerRoutingTransform::NormalizedResidualWithScales;
  const bool structurally_supported =
      config.vocabulary_size != 0 && config.hidden_width != 0 &&
      config.intermediate_width != 0 && config.layer_count != 0 &&
      config.maximum_sequence_length != 0 && config.query_head_count != 0 &&
      config.kv_head_count != 0 && config.head_dimension != 0 &&
      config.query_head_count >= config.kv_head_count &&
      config.query_head_count % config.kv_head_count == 0 && query_width &&
      query_width.value() <= int64_max &&
      std::isfinite(config.rms_norm_epsilon) &&
      config.rms_norm_epsilon > 0.0f && std::isfinite(config.rope_theta) &&
      config.rope_theta > 0.0f &&
      config.rotary_dimension <= config.head_dimension &&
      ((config.rope_scaling_factor == 1.0f && config.rope_type == "default" &&
        (config.rope_inverse_frequencies.empty() ||
         canonical_default_rope_frequencies)) ||
       (!config.rope_inverse_frequencies.empty() &&
        config.rope_scaling_factor >= 1.0f &&
        (config.rope_type == "linear" || config.rope_type == "llama3" ||
         config.rope_type == "yarn" || config.rope_type == "materialized"))) &&
      (config.activation == "silu" ||
       (extended_family && !has_gated_delta && config.activation == "gelu_pytorch_tanh")) &&
      (!config.sliding_attention || extended_family) &&
      (!config.mlp_bias || config.ple_enabled) &&
      tensor_geometry_representable && feed_forward_composition_valid &&
      routed_activation_valid && routing_transform_valid &&
      (config.cpu_expert_contribution_order ==
           CpuExpertContributionOrder::ExpertId ||
       config.cpu_expert_contribution_order ==
           CpuExpertContributionOrder::SelectedSlot) &&
      config.uses_rope.size() == config.layer_count && per_layer_geometry &&
      (!config.has_routed_experts() ||
       (config.expert_count != 0 && config.active_expert_count != 0 &&
        config.active_expert_count <= config.expert_count &&
        std::isfinite(config.routed_scaling_factor) &&
        config.routed_scaling_factor > 0.0f)) &&
      (!config.combines_dense_and_routed_experts() ||
       config.dense_intermediate_width != 0) &&
      (!config.shared_expert_gate ||
       (config.combines_dense_and_routed_experts() &&
        config.routing_transform == TransformerRoutingTransform::Direct)) &&
      (config.routing_transform == TransformerRoutingTransform::Direct ||
       config.combines_dense_and_routed_experts()) &&
      (config.routed_activation == TransformerRoutedActivation::SiluMultiply ||
       config.has_routed_experts()) &&
      (config.routed_activation != TransformerRoutedActivation::ClippedSwiGlu ||
       (config.has_routed_experts() && config.routed_bias &&
        std::isfinite(config.routed_activation_limit) &&
        config.routed_activation_limit > 0.0f)) &&
      std::isfinite(config.rope_magnitude) && config.rope_magnitude > 0.0f &&
      // Each consuming layer's rotary width is checked above. A materialized
      // table need not match the default head width in a variable-head model.
      (config.rope_inverse_frequencies.empty() ||
       std::all_of(config.rope_inverse_frequencies.begin(),
                   config.rope_inverse_frequencies.end(),
                   [](float value) {
                     return std::isfinite(value) && value >= 0.0f;
                   })) &&
      (config.rope_long_inverse_frequencies.empty()
           ? config.rope_original_context_length == 0
           : config.rope_original_context_length != 0 &&
                 config.rope_long_inverse_frequencies.size() ==
                     config.rope_inverse_frequencies.size() &&
                 std::all_of(config.rope_long_inverse_frequencies.begin(),
                             config.rope_long_inverse_frequencies.end(),
                             [](float value) {
                               return std::isfinite(value) && value >= 0.0f;
                             }));
  const bool packed =
      packed_source &&
      config.vocabulary_size == packed_source->model_config().vocabulary_size &&
      config.hidden_width == packed_source->model_config().embedding_length &&
      config.intermediate_width ==
          (packed_source->model_config().expert_feed_forward_length
               ? packed_source->model_config().expert_feed_forward_length
               : packed_source->model_config().feed_forward_length) &&
      (!config.combines_dense_and_routed_experts() ||
       config.dense_intermediate_width ==
           (packed_source->model_config().shared_expert_feed_forward_length
                ? packed_source->model_config()
                      .shared_expert_feed_forward_length
                : packed_source->model_config().feed_forward_length)) &&
      config.layer_count == packed_source->model_config().layer_count &&
      config.maximum_sequence_length ==
          packed_source->model_config().context_length &&
      config.query_head_count == packed_source->model_config().head_count &&
      config.rms_norm_epsilon ==
          packed_source->model_config().rms_norm_epsilon &&
      config.rope_theta == packed_source->model_config().rope_frequency_base &&
      config.rope_scaling_factor ==
          packed_source->model_config().rope_scaling_factor &&
      config.rope_type == packed_source->model_config().rope_type &&
      config.rope_inverse_frequencies ==
          packed_source->model_config().rope_inverse_frequencies &&
      (!config.has_routed_experts() ||
       (config.expert_count == packed_source->model_config().expert_count &&
        config.active_expert_count ==
            packed_source->model_config().active_expert_count &&
        config.routed_scaling_factor ==
            packed_source->model_config().routed_scaling_factor));
  const auto matches_source_if_present = [](const auto &resolved,
                                            const auto &source) {
    return source.empty() || resolved == source;
  };
  const bool packed_mla_geometry =
      !packed_source ||
      (config.mla_attention
           ? packed_source->model_config().mla &&
                 config.mla_attention->query_low_rank_width() ==
                     packed_source->model_config().mla->query_low_rank_width &&
                 config.mla_attention->projection().latent_width ==
                     packed_source->model_config().mla->kv_low_rank_width &&
                 config.mla_attention->rotary_width() ==
                     packed_source->model_config().mla->rotary_width &&
                 config.mla_attention->projection().nonrotary_width ==
                     packed_source->model_config().mla->key_nonrotary_width &&
                 config.mla_attention->projection().value_width ==
                     packed_source->model_config().mla->value_head_width
           : !packed_source->model_config().mla);
  const bool packed_layer_geometry =
      !packed_source ||
      (matches_source_if_present(
           config.layer_intermediate_width,
           packed_source->model_config().layer_feed_forward_length) &&
       (config.mla_attention ||
        matches_source_if_present(
            config.layer_kv_head_count,
            packed_source->model_config().layer_kv_head_count)) &&
       matches_source_if_present(
           config.layer_head_dimension,
           packed_source->model_config().layer_head_dimension) &&
       matches_source_if_present(
           config.layer_rotary_dimension,
           packed_source->model_config().layer_rotary_dimension) &&
       matches_source_if_present(
           config.layer_rope_theta,
           packed_source->model_config().layer_rope_theta) &&
       matches_source_if_present(
           config.layer_rope_scaling_factor,
           packed_source->model_config().layer_rope_scaling_factor) &&
       matches_source_if_present(
           config.layer_sliding_attention,
           packed_source->model_config().layer_sliding_attention));
  const bool packed_recurrent_geometry = [&] {
    if (!packed_source) return true;
    const auto &source = packed_source->model_config().gated_delta;
    if (!source) return !config.gated_delta;
    const bool has_recurrence = std::any_of(source->recurrent_layers.begin(),
        source->recurrent_layers.end(), [](auto value) { return value != 0; });
    if (has_recurrence != config.gated_delta.has_value() ||
        !config.attention_query_gate || config.one_plus_rms_norm)
      return false;
    if (config.gated_delta) {
      const auto &g = *config.gated_delta;
      if (g.key_heads() != source->key_heads || g.value_heads() != source->value_heads ||
          g.key_dim() != source->key_dimension || g.value_dim() != source->value_dimension ||
          g.convolution_kernel() != source->convolution_kernel)
        return false;
    }
    for (std::size_t layer = 0; layer < config.layer_count; ++layer)
      if ((config.attention_kind(layer) == TransformerAttentionKind::GatedDelta) !=
          (source->recurrent_layers[layer] != 0)) return false;
    return true;
  }();
  const bool packed_schedule =
      !packed_source ||
      config.uses_rope.values() == packed_source->model_config().uses_rope;
  const bool representation_layout =
      !packed_source ||
      config.split_half_rope == packed_source->model_config().split_half_rope;
  if (!structurally_supported || !representation_layout ||
      (packed_source && (!packed || !packed_schedule || !packed_mla_geometry ||
                         !packed_layer_geometry || !packed_recurrent_geometry)) ||
      layers.size() != config.layer_count)
    throw std::runtime_error(
        "unsupported Transformer Vulkan profile configuration");
  require_weight(global.token_embedding, config.vocabulary_size,
                 config.hidden_width);
  require_weight(global.lm_head, config.vocabulary_size, config.hidden_width);
  const auto present = [](const ModelExecutionTensorBinding &binding) {
    return binding.tensor().is_valid();
  };
  const auto require_residual_norm = [&](const ModelExecutionTensorBinding &weight) {
    if (!config.parallel_residual_streams)
      require_parameter(weight, {to_int64_checked(config.hidden_width)});
    else if (present(weight))
      throw std::runtime_error("parallel residual stream mixer has an ordinary residual norm");
  };
  require_residual_norm(global.final_norm_weight);
  if (config.ple_enabled) {
    if (config.ple_vocabulary_size != config.vocabulary_size ||
        config.ple_width == 0)
      throw std::runtime_error("invalid dense PLE configuration");
    if (!global.ple_token_embedding)
      throw std::runtime_error("missing dense PLE token embedding");
    require_weight(*global.ple_token_embedding, config.ple_vocabulary_size,
                   config.layer_count * config.ple_width);
    require_parameter(
        global.ple_model_projection,
        {static_cast<std::int64_t>(config.layer_count * config.ple_width),
         static_cast<std::int64_t>(config.hidden_width)});
    require_parameter(global.ple_projection_norm,
                      {static_cast<std::int64_t>(config.ple_width)});
  } else if (global.ple_token_embedding ||
             present(global.ple_model_projection) ||
             present(global.ple_projection_norm)) {
    throw std::runtime_error("unexpected dense PLE global parameter");
  }
  const bool same_embedding =
      global.token_embedding.is_packed()
          ? global.lm_head.is_packed() &&
                global.token_embedding.packed_binding().tensor_identity() ==
                    global.lm_head.packed_binding().tensor_identity()
      : global.token_embedding.is_bf16()
          ? global.lm_head.is_bf16() &&
                global.token_embedding.bf16_binding().owner() ==
                    global.lm_head.bf16_binding().owner() &&
                global.token_embedding.bf16_binding().payload_data() ==
                    global.lm_head.bf16_binding().payload_data()
          : !global.lm_head.is_packed() && !global.lm_head.is_bf16() &&
                same_model_execution_tensor_view(
                    global.token_embedding.float32_binding().tensor(),
                    global.lm_head.float32_binding().tensor());
  if (same_embedding != config.tied_embeddings)
    throw std::runtime_error("Transformer output embedding ownership mismatch");
  for (std::size_t layer_index = 0; layer_index < layers.size();
       ++layer_index) {
    const auto &layer = layers[layer_index];
    // Residency is optional, not an additional packed-model admission rule.
    // Provided biases must describe the same expert geometry as their weights.
    if (present(layer.packed_gate_up_bias) || present(layer.packed_down_bias)) {
      if (!packed_expert_authority || !config.has_routed_experts(layer_index) ||
          !config.routed_bias)
        throw std::runtime_error("unexpected immutable packed expert bias");
      if (present(layer.packed_gate_up_bias))
        require_parameter(layer.packed_gate_up_bias,
                          {to_int64_checked(config.expert_count),
                           to_int64_checked(checked_mul(
                               config.intermediate_width, std::size_t{2}))});
      if (present(layer.packed_down_bias))
        require_parameter(layer.packed_down_bias,
                          {to_int64_checked(config.expert_count),
                           to_int64_checked(config.hidden_width)});
    }
    const auto kv_width = config.kv_projection_width(layer_index);
    const auto head_width = config.attention_head_dimension(layer_index);
    require_residual_norm(layer.input_norm_weight);
    const bool recurrent = config.attention_kind(layer_index) ==
                           TransformerAttentionKind::GatedDelta;
    if (recurrent) {
      if (!layer.gated_delta)
        throw std::runtime_error("missing gated delta layer operands");
      const auto &geometry = *config.gated_delta;
      const auto &parameters = *layer.gated_delta;
      require_weight(parameters.input_projection_weight,
                     parameters.z_projection_weight ? geometry.convolution_width() : geometry.qkvz_width(),
                     config.hidden_width);
      if (parameters.z_projection_weight)
        require_weight(*parameters.z_projection_weight, geometry.value_width(), config.hidden_width);
      require_weight(parameters.gate_projection_weight,
                     parameters.decay_projection_weight ? geometry.value_heads() : geometry.beta_decay_width(),
                     config.hidden_width);
      if (parameters.decay_projection_weight)
        require_weight(*parameters.decay_projection_weight, geometry.value_heads(), config.hidden_width);
      require_parameter(parameters.convolution_weight,
                        {to_int64_checked(geometry.convolution_width()), 1,
                         to_int64_checked(geometry.convolution_kernel())});
      require_parameter(parameters.decay_log_weight, {to_int64_checked(geometry.value_heads())});
      require_parameter(parameters.time_bias, {to_int64_checked(geometry.value_heads())});
      require_parameter(parameters.gated_norm_weight, {to_int64_checked(geometry.value_dim())});
      require_weight(layer.output_weight, config.hidden_width, geometry.value_width());
    } else {
      if (layer.gated_delta)
        throw std::runtime_error("unexpected gated delta layer operands");
      const auto query_input_width =
          config.mla_attention && config.mla_attention->query_low_rank_width()
              ? config.mla_attention->query_low_rank_width()
              : config.hidden_width;
      require_weight(layer.query_weight,
                     config.query_weight_width(layer_index),
                     query_input_width);
      if (!config.uses_resident_kv(layer_index)) {
        require_weight(layer.key_weight, kv_width, config.hidden_width);
        if (config.mla_attention) {
          if (layer.value_weight)
            throw std::runtime_error("unexpected independent MLA value weight");
        } else if (config.value_from_key_projection(layer_index)) {
          if (layer.value_weight)
            throw std::runtime_error("unexpected K-derived dense value weight");
        } else {
          if (!layer.value_weight)
            throw std::runtime_error("missing independent dense value weight");
          require_weight(*layer.value_weight, kv_width, config.hidden_width);
        }
      }
      require_weight(layer.output_weight, config.hidden_width,
                     config.attention_output_width(layer_index));
      if (config.mla_attention) {
        if (!layer.mla_attention)
          throw std::runtime_error("missing MLA layer operands");
        const auto &mla = *layer.mla_attention;
        const auto &geometry = *config.mla_attention;
        const auto &projection = geometry.projection();
        require_parameter(mla.latent_norm_weight,
                          {to_int64_checked(projection.latent_width)});
        if (mla.projection_weights.key_transpose.size() != projection.heads ||
            mla.projection_weights.value.size() != projection.heads)
          throw std::runtime_error("invalid MLA head matrix inventory");
        for (std::size_t head = 0; head < projection.heads; ++head) {
          require_weight(mla.projection_weights.key_transpose[head],
                         projection.latent_width, projection.nonrotary_width);
          require_weight(mla.projection_weights.value[head],
                         projection.value_width, projection.latent_width);
        }
        if (geometry.query_low_rank_width()) {
          if (!mla.query_ingress_weight)
            throw std::runtime_error("missing MLA query ingress weight");
          require_weight(*mla.query_ingress_weight,
                         geometry.query_low_rank_width(), config.hidden_width);
          require_parameter(mla.query_latent_norm_weight,
                            {to_int64_checked(geometry.query_low_rank_width())});
        } else if (mla.query_ingress_weight ||
                   present(mla.query_latent_norm_weight)) {
          throw std::runtime_error("unexpected MLA query ingress operands");
        }
      } else if (layer.mla_attention) {
        throw std::runtime_error("unexpected MLA layer operands");
      }
    }
    require_residual_norm(layer.post_attention_norm_weight);
    if (config.has_dense_feed_forward(layer_index)) {
      const auto dense_width = config.dense_feed_forward_width(layer_index);
      require_weight(layer.gate_weight, dense_width, config.hidden_width);
      require_weight(layer.up_weight, dense_width, config.hidden_width);
      require_weight(layer.down_weight, config.hidden_width, dense_width);
    }
    if (!recurrent && config.qk_norm) {
      require_parameter(layer.query_norm_weight,
                        {static_cast<std::int64_t>(head_width)});
      if (!config.uses_resident_kv(layer_index))
        require_parameter(layer.key_norm_weight,
                          {static_cast<std::int64_t>(head_width)});
    } else if (present(layer.query_norm_weight) ||
               present(layer.key_norm_weight)) {
      throw std::runtime_error("unexpected dense attention norm parameter");
    }
    if (config.value_norm && !config.uses_resident_kv(layer_index))
      require_parameter(layer.value_norm_weight,
                        {static_cast<std::int64_t>(head_width)});
    if (!recurrent && config.attention_bias) {
      require_parameter(layer.query_bias,
                        {to_int64_checked(config.query_weight_width(layer_index))});
      if (!config.uses_resident_kv(layer_index)) {
        require_parameter(layer.key_bias,
                          {static_cast<std::int64_t>(kv_width)});
        require_parameter(layer.value_bias,
                          {static_cast<std::int64_t>(kv_width)});
      }
    } else if (present(layer.query_bias) || present(layer.key_bias) ||
               present(layer.value_bias)) {
      throw std::runtime_error("unexpected dense attention projection bias");
    }
    if (!recurrent && config.output_bias)
      require_parameter(layer.output_bias,
                        {static_cast<std::int64_t>(config.hidden_width)});
    else if (present(layer.output_bias))
      throw std::runtime_error("unexpected dense attention output bias");
    if (config.attention_sinks)
      require_parameter(layer.attention_sinks,
                        {static_cast<std::int64_t>(config.query_head_count)});
    else if (present(layer.attention_sinks))
      throw std::runtime_error("unexpected attention sinks");
    if (config.shared_expert_gate &&
        config.combines_dense_and_routed_experts(layer_index))
      require_parameter(layer.shared_expert_gate_weight,
                        {static_cast<std::int64_t>(config.hidden_width)});
    else if (present(layer.shared_expert_gate_weight))
      throw std::runtime_error("unexpected shared expert gate");
    if (config.pre_feedforward_norm)
      require_parameter(layer.pre_feedforward_norm_weight,
                        {static_cast<std::int64_t>(config.hidden_width)});
    else if (present(layer.pre_feedforward_norm_weight))
      throw std::runtime_error("unexpected pre-feedforward norm parameter");
    if (config.post_feedforward_norm)
      require_parameter(layer.post_feedforward_norm_weight,
                        {static_cast<std::int64_t>(config.hidden_width)});
    else if (present(layer.post_feedforward_norm_weight))
      throw std::runtime_error("unexpected post-feedforward norm parameter");
    if (config.ple_enabled) {
      require_parameter(layer.ple_gate_weight,
                        {static_cast<std::int64_t>(config.ple_width),
                         static_cast<std::int64_t>(config.hidden_width)});
      require_parameter(layer.ple_projection_weight,
                        {static_cast<std::int64_t>(config.hidden_width),
                         static_cast<std::int64_t>(config.ple_width)});
      require_parameter(layer.post_ple_norm_weight,
                        {static_cast<std::int64_t>(config.hidden_width)});
      require_parameter(layer.ple_conditioning_projection_weight,
                        {static_cast<std::int64_t>(config.ple_width),
                         static_cast<std::int64_t>(config.hidden_width)});
    } else if (present(layer.ple_gate_weight) ||
               present(layer.ple_projection_weight) ||
               present(layer.post_ple_norm_weight) ||
               present(layer.ple_conditioning_projection_weight)) {
      throw std::runtime_error("unexpected dense PLE layer parameter");
    }
    if (config.layer_output_scalar)
      require_parameter(layer.layer_scalar, {1});
    else if (present(layer.layer_scalar))
      throw std::runtime_error("unexpected dense layer output scalar");
    if (config.has_routed_experts(layer_index)) {
      require_parameter(layer.router_weight,
                        {static_cast<std::int64_t>(config.expert_count),
                         static_cast<std::int64_t>(config.hidden_width)});
      if (!packed_expert_authority) {
        require_parameter(layer.routed_gate_weight,
                          {static_cast<std::int64_t>(config.expert_count),
                           static_cast<std::int64_t>(config.intermediate_width),
                           static_cast<std::int64_t>(config.hidden_width)});
        require_parameter(layer.routed_up_weight,
                          {static_cast<std::int64_t>(config.expert_count),
                           static_cast<std::int64_t>(config.intermediate_width),
                           static_cast<std::int64_t>(config.hidden_width)});
        require_parameter(
            layer.routed_down_weight,
            {static_cast<std::int64_t>(config.expert_count),
             static_cast<std::int64_t>(config.hidden_width),
             static_cast<std::int64_t>(config.intermediate_width)});
      } else if (present(layer.routed_gate_weight) ||
                 present(layer.routed_up_weight) ||
                 present(layer.routed_down_weight)) {
        throw std::runtime_error(
            "packed expert authority must not retain Float32 expert weights");
      }
      if (config.routed_bias) {
        require_parameter(layer.router_bias,
                          {static_cast<std::int64_t>(config.expert_count)});
        if (!packed_expert_authority) {
          for (const auto *bias : {&layer.gate_bias, &layer.up_bias})
            require_parameter(
                *bias, {static_cast<std::int64_t>(config.expert_count),
                        static_cast<std::int64_t>(config.intermediate_width)});
          require_parameter(layer.down_bias,
                            {static_cast<std::int64_t>(config.expert_count),
                             static_cast<std::int64_t>(config.hidden_width)});
        }
      } else if (present(layer.router_bias)) {
        throw std::runtime_error("unexpected routed MoE bias parameter");
      }
      if (config.routing_transform ==
          TransformerRoutingTransform::NormalizedResidualWithScales) {
        require_parameter(layer.router_scale,
                          {static_cast<std::int64_t>(config.hidden_width)});
        require_parameter(layer.router_expert_scale,
                          {static_cast<std::int64_t>(config.expert_count)});
        require_parameter(layer.expert_pre_norm_weight,
                          {static_cast<std::int64_t>(config.hidden_width)});
        require_parameter(layer.expert_post_norm_weight,
                          {static_cast<std::int64_t>(config.hidden_width)});
        require_parameter(layer.hybrid_post_norm_weight,
                          {static_cast<std::int64_t>(config.hidden_width)});
      }
    } else if (present(layer.router_weight) ||
               present(layer.routed_gate_weight) ||
               present(layer.routed_up_weight) ||
               present(layer.routed_down_weight)) {
      throw std::runtime_error("unexpected routed MoE layer parameter");
    }
  }
  impl_ = std::make_unique<Impl>(
      model_instance, std::move(config), std::move(global), std::move(layers),
      std::move(packed_source), std::move(packed_expert_authority), qwen4);
}

TransformerExecutionDescription::~TransformerExecutionDescription() =
    default;

ModelInstanceAuthority
TransformerExecutionDescription::model_instance() const noexcept {
  return impl_->model_instance;
}

const TransformerExecutionConfig &
TransformerExecutionDescription::config() const noexcept {
  return impl_->config;
}

const TransformerExecutionConfig &
TransformerExecutionDescription::layer_config(std::size_t layer) const {
  if (layer >= impl_->config.layer_count)
    throw std::out_of_range("Transformer execution layer index");
  return impl_->layer_configs.empty() ? impl_->config
                                      : impl_->layer_configs.at(layer);
}

const TransformerGlobalParameters &
TransformerExecutionDescription::global() const noexcept {
  return impl_->global;
}

const TransformerLayerParameters &
TransformerExecutionDescription::layer(std::size_t index) const {
  if (index >= impl_->layers.size())
    throw std::out_of_range("Transformer Vulkan profile layer index");
  return impl_->layers[index];
}

bool TransformerExecutionDescription::has_packed_weights() const noexcept {
  return impl_->has_packed_weights;
}

bool TransformerExecutionDescription::has_packed_projection_weights()
    const noexcept {
  return impl_->has_packed_projection_weights;
}

bool TransformerExecutionDescription::has_bf16_weights() const noexcept {
  return impl_->has_bf16_weights;
}

const std::shared_ptr<const PackedGgufModelPackage> &
TransformerExecutionDescription::packed_source() const noexcept {
  return impl_->packed_source;
}

const std::shared_ptr<const TransformerPackedExpertAuthority> &
TransformerExecutionDescription::packed_expert_authority() const noexcept {
  return impl_->packed_expert_authority;
}

} // namespace vulformer
