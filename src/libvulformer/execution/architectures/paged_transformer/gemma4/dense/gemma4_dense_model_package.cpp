#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_model_package.hpp"
#include "core/checked/checked.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vulformer {
namespace {
std::size_t positive(int value, const char *name) {
  if (value <= 0)
    throw std::runtime_error(std::string(name) + " must be positive");
  return static_cast<std::size_t>(value);
}

std::size_t checked_product(std::initializer_list<std::size_t> values) {
  std::size_t result = 1;
  for (const auto value : values) {
    const auto product = checked::try_multiply(result, value);
    if (!product)
      throw std::runtime_error("Gemma 4 tensor shape overflow");
    result = product.value();
  }
  return result;
}

void require_binding(const ModelExecutionTensorBinding &binding,
                     ModelExecutionTensorBindingRole role,
                     const std::vector<int64_t> &shape, const char *name,
                     TensorDType dtype = TensorDType::Float32) {
  binding.validate();
  const auto &tensor = binding.tensor();
  if (binding.role() != role || tensor.desc().dtype != dtype ||
      tensor.desc().shape != shape || !tensor.storage()->is_host_storage() ||
      !tensor.storage()->is_host_visible() ||
      tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      tensor.offset_bytes() % alignof(float) != 0 ||
      tensor.accessible_size_bytes() < tensor.desc().byte_size)
    throw std::runtime_error(std::string("invalid ") + name + " binding");
}

void require_weight(const TransformerWeightParameter &weight, std::size_t n,
                    std::size_t k, const char *name) {
  if (weight.logical_n() != n || weight.logical_k() != k)
    throw std::runtime_error(std::string("invalid ") + name + " geometry");
  if (const auto *binding = weight.float32_binding_if())
    require_binding(
        *binding, ModelExecutionTensorBindingRole::Parameter,
        {static_cast<std::int64_t>(n), static_cast<std::int64_t>(k)}, name);
}

void add_float_weight(std::vector<const ModelExecutionTensorBinding *> &result,
                      const TransformerWeightParameter &weight) {
  if (const auto *binding = weight.float32_binding_if())
    result.push_back(binding);
}

struct Range {
  const TensorStorage *storage;
  std::size_t begin;
  std::size_t end;
};

Range range(const ModelExecutionTensorBinding &binding) {
  const auto &tensor = binding.tensor();
  const auto end =
      checked::try_add(tensor.offset_bytes(), tensor.desc().byte_size);
  if (!end)
    throw std::runtime_error("Gemma 4 tensor range overflow");
  return {tensor.storage().get(), tensor.offset_bytes(), end.value()};
}

bool overlaps(const Range &left, const Range &right) {
  return left.storage == right.storage && left.begin < right.end &&
         right.begin < left.end;
}

bool exact(const Range &left, const Range &right) {
  return left.storage == right.storage && left.begin == right.begin &&
         left.end == right.end;
}

void reject_overlap(const ModelExecutionTensorBinding &left,
                    const ModelExecutionTensorBinding &right,
                    bool allow_exact = false) {
  const auto l = range(left), r = range(right);
  if (overlaps(l, r) && !(allow_exact && exact(l, r)))
    throw std::runtime_error("forbidden Gemma 4 tensor overlap");
}

std::vector<const ModelExecutionTensorBinding *>
layer_parameters(const Gemma4DenseLayerParameters &layer) {
  std::vector<const ModelExecutionTensorBinding *> result{
      &layer.input_norm_weight,
      &layer.query_norm_weight,
      &layer.post_attention_norm_weight,
      &layer.pre_ffn_norm_weight,
      &layer.post_ffn_norm_weight,
      &layer.ple_gate_weight,
      &layer.ple_projection_weight,
      &layer.post_ple_norm_weight,
      &layer.layer_scalar};
  for (const auto *weight :
       {&layer.query_weight, &layer.output_weight, &layer.ffn_gate_weight,
        &layer.ffn_up_weight, &layer.ffn_down_weight})
    add_float_weight(result, *weight);
  if (layer.key_weight)
    add_float_weight(result, *layer.key_weight);
  if (layer.value_weight)
    add_float_weight(result, *layer.value_weight);
  if (layer.key_norm_weight)
    result.push_back(&*layer.key_norm_weight);
  return result;
}

std::vector<const ModelExecutionTensorBinding *>
writable_layer_views(const Gemma4DenseLayerTensorPlan &layer) {
  return {&layer.output,
          &layer.attention_pre_norm,
          &layer.attention.query_projected,
          &layer.attention.key_projected,
          &layer.attention.value_projected,
          &layer.attention.query_post_norm,
          &layer.attention.key_post_norm,
          &layer.attention.value_post_norm,
          &layer.attention.query_post_rope,
          &layer.attention.key_post_rope,
          &layer.attention.raw_scores,
          &layer.attention.scaled_scores,
          &layer.attention.masked_scores,
          &layer.attention.probabilities,
          &layer.attention.context,
          &layer.attention_projection,
          &layer.attention_post_norm,
          &layer.attention_residual,
          &layer.ffn.pre_norm,
          &layer.ffn.gate,
          &layer.ffn.up,
          &layer.ffn.activated_gate,
          &layer.ffn.gated_product,
          &layer.ffn.down,
          &layer.ffn.post_norm,
          &layer.ffn_residual,
          &layer.ple.gate,
          &layer.ple.activated_gate,
          &layer.ple.gated_input,
          &layer.ple.projected,
          &layer.ple.post_norm,
          &layer.ple.residual_sum};
}
} // namespace

std::size_t Gemma4DenseLayerGeometry::key_row_width() const {
  return checked_product({kv_head_count, key_head_dimension});
}

std::size_t Gemma4DenseLayerGeometry::value_row_width() const {
  return checked_product({kv_head_count, value_head_dimension});
}

const Gemma4DenseLayerGeometry &
Gemma4DenseResolvedConfig::attention(std::size_t layer) const {
  return layer_geometry.at(layer);
}

std::size_t
Gemma4DenseResolvedConfig::feed_forward_width(std::size_t layer) const {
  return layer_intermediate_width.at(layer);
}

std::size_t
Gemma4DenseResolvedConfig::kv_storage_layer(std::size_t layer) const {
  return layer_kv_storage.at(layer);
}

std::size_t Gemma4DenseResolvedConfig::kv_storage_layer_count() const {
  if (layer_kv_storage.empty())
    return 0;
  return *std::max_element(layer_kv_storage.begin(), layer_kv_storage.end()) +
         1;
}

std::size_t Gemma4DenseResolvedConfig::widest_query_projection() const {
  std::size_t result = 0;
  for (const auto &geometry : layer_geometry)
    result = std::max(result, geometry.query_projection_width);
  return result;
}

std::size_t Gemma4DenseResolvedConfig::widest_kv_projection() const {
  std::size_t result = 0;
  for (const auto &geometry : layer_geometry)
    result = std::max(result, std::max(geometry.key_projection_width,
                                       geometry.value_projection_width));
  return result;
}

std::size_t resolve_gemma4_dense_layer_feed_forward_width(const Config &source,
                                                          std::size_t layer) {
  if (source.n_layers <= 0 ||
      layer >= static_cast<std::size_t>(source.n_layers))
    throw std::runtime_error("invalid Gemma 4 layer FFN geometry index");
  if (source.layer_hidden_dimensions.empty())
    return positive(source.hidden_dim, "intermediate width");
  if (source.layer_hidden_dimensions.size() !=
      static_cast<std::size_t>(source.n_layers))
    throw std::runtime_error(
        "inconsistent Gemma 4 per-layer FFN geometry inventory");
  return positive(source.layer_hidden_dimensions[layer],
                  "per-layer intermediate width");
}

Gemma4DenseLayerGeometry
resolve_gemma4_dense_layer_geometry(const Config &source, std::size_t layer) {
  if (source.n_layers <= 0 ||
      layer >= static_cast<std::size_t>(source.n_layers) ||
      source.layer_types.size() != static_cast<std::size_t>(source.n_layers) ||
      (!source.layer_value_from_key_projection.empty() &&
       source.layer_value_from_key_projection.size() !=
           static_cast<std::size_t>(source.n_layers)))
    throw std::runtime_error("invalid Gemma 4 layer geometry index");
  const auto &kind = source.layer_types[layer];
  if (kind != "full_attention" && kind != "sliding_attention")
    throw std::runtime_error("unsupported Gemma 4 layer kind");
  const bool full = kind == "full_attention";
  const auto query_heads = positive(source.n_heads, "query head count");
  const auto local_kv_heads = positive(source.n_kv_heads, "KV head count");
  const auto local_head = positive(source.head_size, "head dimension");
  const auto global_head =
      positive(source.global_head_dim, "global head dimension");
  const auto global_kv_heads =
      source.num_global_key_value_heads > 0
          ? positive(source.num_global_key_value_heads, "global KV head count")
          : local_kv_heads;
  const bool has_per_layer_geometry = !source.layer_head_dimensions.empty() ||
                                      !source.layer_key_value_heads.empty();
  const bool per_layer_geometry =
      source.layer_head_dimensions.size() ==
          static_cast<std::size_t>(source.n_layers) &&
      source.layer_key_value_heads.size() ==
          static_cast<std::size_t>(source.n_layers);
  if (has_per_layer_geometry && !per_layer_geometry)
    throw std::runtime_error(
        "inconsistent Gemma 4 per-layer attention geometry inventory");
  const bool has_per_layer_rotary = !source.layer_rotary_dimensions.empty();
  const bool per_layer_rotary = source.layer_rotary_dimensions.size() ==
                                static_cast<std::size_t>(source.n_layers);
  if (has_per_layer_rotary && !per_layer_rotary)
    throw std::runtime_error(
        "inconsistent Gemma 4 per-layer rotary geometry inventory");
  const auto head = per_layer_geometry
                        ? positive(source.layer_head_dimensions[layer],
                                   "per-layer head dimension")
                        : (full ? global_head : local_head);
  const auto kv_heads =
      per_layer_geometry ? positive(source.layer_key_value_heads[layer],
                                    "per-layer KV head count")
                         : (full && source.attention_k_eq_v ? global_kv_heads
                                                            : local_kv_heads);
  if (query_heads < kv_heads || query_heads % kv_heads != 0 || head % 2 != 0)
    throw std::runtime_error(
        "inconsistent Gemma 4 per-layer attention geometry");
  Gemma4DenseLayerGeometry geometry;
  geometry.kind =
      full ? Gemma4DenseAttentionKind::Full : Gemma4DenseAttentionKind::Sliding;
  geometry.query_head_count = query_heads;
  geometry.kv_head_count = kv_heads;
  geometry.query_head_dimension = head;
  geometry.key_head_dimension = head;
  geometry.value_head_dimension = head;
  geometry.query_projection_width = checked_product({query_heads, head});
  geometry.key_projection_width = checked_product({kv_heads, head});
  geometry.value_projection_width = geometry.key_projection_width;
  geometry.output_projection_width = geometry.query_projection_width;
  geometry.query_norm_width = head;
  geometry.key_norm_width = head;
  geometry.value_norm_width = head;
  if (per_layer_rotary) {
    geometry.rotary_dimension = static_cast<std::size_t>(positive(
        source.layer_rotary_dimensions[layer], "per-layer rotary dimension"));
  } else {
    const auto factor = full ? source.partial_rotary_factor : 1.0f;
    if (!std::isfinite(factor) || factor <= 0.0f || factor > 1.0f)
      throw std::runtime_error("inconsistent Gemma 4 rotary factor");
    geometry.rotary_dimension =
        static_cast<std::size_t>(static_cast<float>(head) * factor);
  }
  if (!geometry.rotary_dimension || geometry.rotary_dimension % 2 != 0 ||
      geometry.rotary_dimension > head)
    throw std::runtime_error("inconsistent Gemma 4 rotary geometry");
  if (full && !source.full_rope_inverse_frequencies.empty()) {
    if (source.full_rope_inverse_frequencies.size() !=
            geometry.rotary_dimension / 2 ||
        std::any_of(
            source.full_rope_inverse_frequencies.begin(),
            source.full_rope_inverse_frequencies.end(),
            [](float value) { return !std::isfinite(value) || value <= 0.0F; }))
      throw std::runtime_error(
          "inconsistent Gemma 4 materialized RoPE frequencies");
    geometry.rope_inverse_frequencies = source.full_rope_inverse_frequencies;
  }
  geometry.rotary_layout = CpuFloat32DenseRotaryLayout::SplitHalfProportional;
  geometry.rope_theta =
      full ? source.rope_theta_full : source.rope_theta_sliding;
  geometry.attention_scale = 1.0f;
  geometry.sliding_window =
      full ? 0 : positive(source.sliding_window, "sliding window");
  const bool value_from_key =
      source.layer_value_from_key_projection.empty()
          ? full && source.attention_k_eq_v
          : source.layer_value_from_key_projection.at(layer) != 0;
  geometry.value_source = value_from_key
                              ? Gemma4DenseValueSource::KeyProjection
                              : Gemma4DenseValueSource::IndependentProjection;
  geometry.feed_forward_width =
      resolve_gemma4_dense_layer_feed_forward_width(source, layer);
  return geometry;
}

RequestPagedKvConfig
gemma4_dense_paged_kv_config(const Gemma4DenseResolvedConfig &config,
                             RequestId request, int tokens_per_page) {
  if (config.layer_geometry.size() != config.layer_count ||
      config.physical_key_row_width == 0 ||
      config.physical_value_row_width == 0 ||
      config.physical_key_row_width >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      config.physical_value_row_width >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      config.layer_count >
          static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("dense Gemma 4 paged KV geometry is invalid");
  RequestPagedKvConfig result{request,
                              static_cast<int>(config.layer_count),
                              tokens_per_page,
                              1,
                              static_cast<int>(config.physical_key_row_width),
                              static_cast<int>(config.physical_value_row_width),
                              KvPageResidencyTier::Cpu,
                              KvPageBackingKind::CpuRam};
  result.layer_geometry.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_geometry.size(); ++layer) {
    const auto &geometry = config.layer_geometry[layer];
    if (geometry.kv_head_count >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        geometry.key_head_dimension >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        geometry.value_head_dimension >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error("dense Gemma 4 paged KV layer overflows");
    result.layer_geometry.push_back(
        {static_cast<int>(geometry.kv_head_count),
         static_cast<int>(geometry.key_head_dimension),
         static_cast<int>(geometry.value_head_dimension),
         static_cast<int>(config.kv_storage_layer(layer))});
  }
  result.validate();
  return result;
}

class Gemma4DenseModelPackage::Impl {
public:
  Impl(Gemma4DenseModelIdentity identity, Gemma4DenseResolvedConfig config,
       Gemma4DenseGlobalParameters global,
       std::vector<Gemma4DenseLayerParameters> layers,
       ActivationStorageMode activation_storage)
      : identity(std::move(identity)), config(std::move(config)),
        global(std::move(global)), layers(std::move(layers)),
        activation_storage(activation_storage) {}
  Gemma4DenseModelIdentity identity;
  Gemma4DenseResolvedConfig config;
  Gemma4DenseGlobalParameters global;
  std::vector<Gemma4DenseLayerParameters> layers;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
};

Gemma4DenseModelPackage::Gemma4DenseModelPackage(
    Gemma4DenseModelIdentity identity, const Config &source,
    Gemma4DenseGlobalParameters global,
    std::vector<Gemma4DenseLayerParameters> layers,
    ActivationStorageMode activation_storage) {
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument(
        "invalid dense Gemma 4 activation storage mode");
  if (!identity.model_instance.is_valid())
    identity.model_instance = issue_model_instance_authority();
  if (!source.is_gemma4_text || source.enable_moe_block ||
      source.n_experts != 0 || source.n_experts_active != 0 ||
      source.rms_norm_weight_kind != RmsNormWeightKind::Direct ||
      source.ffn_activation_kind != FfnActivationKind::GeluPytorchTanh ||
      source.has_qkv_bias || source.attn_softcap != 0.0f ||
      source.num_kv_shared_layers < 0 || !std::isfinite(source.final_softcap) ||
      source.final_softcap < 0.0f || !source.use_split_half_rope ||
      !source.tie_word_embeddings || source.n_layers <= 0 ||
      source.layer_types.size() != static_cast<std::size_t>(source.n_layers) ||
      layers.size() != static_cast<std::size_t>(source.n_layers))
    throw std::runtime_error(
        "unsupported dense Gemma 4 model identity/configuration");
  Gemma4DenseResolvedConfig config{};
  config.vocabulary_size = positive(source.vocab_size, "vocabulary size");
  config.hidden_width = positive(source.dim, "hidden width");
  config.intermediate_width = positive(source.hidden_dim, "intermediate width");
  config.layer_count = positive(source.n_layers, "layer count");
  config.maximum_sequence_length =
      positive(source.seq_len, "maximum sequence length");
  config.sliding_window = positive(source.sliding_window, "sliding window");
  config.query_head_count = positive(source.n_heads, "query head count");
  config.kv_head_count = positive(source.n_kv_heads, "KV head count");
  config.head_dimension = positive(source.head_size, "head dimension");
  config.rms_norm_epsilon = source.rms_norm_eps;
  config.rms_norm_weight_kind = source.rms_norm_weight_kind;
  config.ffn_activation_kind = source.ffn_activation_kind;
  config.rotary_layout = CpuFloat32DenseRotaryLayout::SplitHalfProportional;
  config.attention_score_scale = 1.0f;
  config.query_pre_attention_scalar = source.query_pre_attn_scalar;
  config.sliding_partial_rotary_factor = 1.0f;
  config.partial_rotary_factor = source.partial_rotary_factor;
  config.sliding_rope_theta = source.rope_theta_sliding;
  config.full_rope_theta = source.rope_theta_full;
  config.ple_enabled = source.hidden_size_per_layer_input > 0;
  config.ple_vocabulary_size =
      config.ple_enabled
          ? positive(source.vocab_size_per_layer_input, "PLE vocabulary size")
          : 0;
  config.ple_width =
      config.ple_enabled
          ? positive(source.hidden_size_per_layer_input, "PLE width")
          : 0;
  config.projection_bias = source.has_qkv_bias;
  config.tied_embeddings = source.tie_word_embeddings;
  config.has_moe = false;
  config.final_logit_softcap = source.final_softcap;
  if (config.query_head_count % config.kv_head_count != 0 ||
      (config.ple_enabled &&
       config.ple_vocabulary_size != config.vocabulary_size) ||
      config.query_head_count < config.kv_head_count ||
      !std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0 ||
      !std::isfinite(config.query_pre_attention_scalar) ||
      config.query_pre_attention_scalar <= 0 ||
      !std::isfinite(config.partial_rotary_factor) ||
      config.partial_rotary_factor <= 0 || config.partial_rotary_factor > 1 ||
      !std::isfinite(config.sliding_rope_theta) ||
      config.sliding_rope_theta <= 0 ||
      !std::isfinite(config.full_rope_theta) || config.full_rope_theta <= 0)
    throw std::runtime_error("inconsistent dense Gemma 4 configuration");
  config.layer_kinds.reserve(config.layer_count);
  config.layer_geometry.reserve(config.layer_count);
  config.layer_intermediate_width.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    auto geometry = resolve_gemma4_dense_layer_geometry(source, layer);
    config.layer_kinds.push_back(geometry.kind);
    config.layer_intermediate_width.push_back(geometry.feed_forward_width);
    config.layer_geometry.push_back(geometry);
  }
  const auto shared_layers =
      static_cast<std::size_t>(source.num_kv_shared_layers);
  if (shared_layers > config.layer_count)
    throw std::runtime_error("dense Gemma 4 shared KV layer count is invalid");
  const auto shared_begin = config.layer_count - shared_layers;
  std::optional<std::size_t> last_sliding;
  std::optional<std::size_t> last_full;
  config.layer_kv_storage.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    auto &last = config.layer_kinds[layer] == Gemma4DenseAttentionKind::Sliding
                     ? last_sliding
                     : last_full;
    if (layer < shared_begin) {
      config.layer_kv_storage.push_back(layer);
      last = layer;
      continue;
    }
    if (!last)
      throw std::runtime_error("dense Gemma 4 shared KV source is unavailable");
    const auto &source_geometry = config.layer_geometry[*last];
    const auto &layer_geometry = config.layer_geometry[layer];
    if (source_geometry.kv_head_count != layer_geometry.kv_head_count ||
        source_geometry.key_head_dimension !=
            layer_geometry.key_head_dimension ||
        source_geometry.value_head_dimension !=
            layer_geometry.value_head_dimension)
      throw std::runtime_error(
          "dense Gemma 4 shared KV source geometry differs");
    config.layer_kv_storage.push_back(*last);
  }
  if (*std::max_element(config.layer_intermediate_width.begin(),
                        config.layer_intermediate_width.end()) !=
      config.intermediate_width)
    throw std::runtime_error(
        "Gemma 4 scalar FFN width is not the layer maximum");
  for (const auto &geometry : config.layer_geometry) {
    config.physical_key_row_width =
        std::max(config.physical_key_row_width, geometry.key_row_width());
    config.physical_value_row_width =
        std::max(config.physical_value_row_width, geometry.value_row_width());
  }
  const auto h = static_cast<int64_t>(config.hidden_width);
  const auto p = static_cast<int64_t>(config.ple_width);
  require_weight(global.token_embedding, config.vocabulary_size,
                 config.hidden_width, "token embedding");
  if (config.ple_enabled) {
    if (!global.ple_token_embedding)
      throw std::runtime_error("dense Gemma 4 PLE token embedding is absent");
    require_weight(*global.ple_token_embedding, config.vocabulary_size,
                   config.layer_count * config.ple_width,
                   "PLE token embedding");
    require_binding(global.ple_model_projection,
                    ModelExecutionTensorBindingRole::Parameter,
                    {static_cast<int64_t>(config.layer_count) * p, h},
                    "PLE model projection");
    require_binding(global.ple_projection_norm,
                    ModelExecutionTensorBindingRole::Parameter, {p},
                    "PLE projection norm");
  } else if (global.ple_token_embedding ||
             global.ple_model_projection.tensor().is_valid() ||
             global.ple_projection_norm.tensor().is_valid()) {
    throw std::runtime_error("dense Gemma 4 absent PLE has global tensors");
  }
  require_binding(global.final_norm_weight,
                  ModelExecutionTensorBindingRole::Parameter, {h},
                  "final norm");
  require_weight(global.lm_head, config.vocabulary_size, config.hidden_width,
                 "LM head");
  const bool tied =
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
  if (!tied)
    throw std::runtime_error("dense Gemma 4 requires tied embedding/LM head");
  std::vector<const ModelExecutionTensorBinding *> parameters{
      &global.final_norm_weight};
  add_float_weight(parameters, global.token_embedding);
  add_float_weight(parameters, global.lm_head);
  if (config.ple_enabled) {
    add_float_weight(parameters, *global.ple_token_embedding);
    parameters.insert(parameters.end(), {&global.ple_model_projection,
                                         &global.ple_projection_norm});
  }
  for (std::size_t layer_index = 0; layer_index < layers.size();
       ++layer_index) {
    auto &layer = layers[layer_index];
    const auto &geometry = config.attention(layer_index);
    const auto intermediate = config.feed_forward_width(layer_index);
    const bool owns_kv = config.kv_storage_layer(layer_index) == layer_index;
    if (layer.query_bias || layer.key_bias || layer.value_bias ||
        layer.output_bias || layer.ffn_gate_bias || layer.ffn_up_bias ||
        layer.ffn_down_bias)
      throw std::runtime_error(
          "dense Gemma 4 projection biases must be absent");
    const auto head = static_cast<std::int64_t>(geometry.query_norm_width);
    const std::array<
        std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>, 6>
        shapes{{{&layer.input_norm_weight, {h}},
                {&layer.query_norm_weight, {head}},
                {&layer.post_attention_norm_weight, {h}},
                {&layer.pre_ffn_norm_weight, {h}},
                {&layer.post_ffn_norm_weight, {h}},
                {&layer.layer_scalar, {1}}}};
    for (const auto &[binding, shape] : shapes)
      require_binding(*binding, ModelExecutionTensorBindingRole::Parameter,
                      shape, "layer parameter");
    require_weight(layer.query_weight, geometry.query_projection_width,
                   config.hidden_width, "query projection");
    if (owns_kv) {
      if (!layer.key_weight || !layer.key_norm_weight)
        throw std::runtime_error(
            "dense Gemma 4 KV owner parameters are missing");
      require_weight(*layer.key_weight, geometry.key_projection_width,
                     config.hidden_width, "key projection");
      require_binding(
          *layer.key_norm_weight, ModelExecutionTensorBindingRole::Parameter,
          {static_cast<std::int64_t>(geometry.key_norm_width)}, "key norm");
    } else if (layer.key_weight || layer.value_weight ||
               layer.key_norm_weight || layer.key_bias || layer.value_bias) {
      throw std::runtime_error(
          "dense Gemma 4 shared KV layer has local KV parameters");
    }
    require_weight(layer.output_weight, config.hidden_width,
                   geometry.output_projection_width, "output projection");
    require_weight(layer.ffn_gate_weight, intermediate, config.hidden_width,
                   "FFN gate projection");
    require_weight(layer.ffn_up_weight, intermediate, config.hidden_width,
                   "FFN up projection");
    require_weight(layer.ffn_down_weight, config.hidden_width, intermediate,
                   "FFN down projection");
    if (owns_kv && geometry.value_source ==
                       Gemma4DenseValueSource::IndependentProjection) {
      if (!layer.value_weight)
        throw std::runtime_error("dense Gemma 4 value projection is missing");
      require_weight(*layer.value_weight, geometry.value_projection_width,
                     config.hidden_width, "value projection");
    } else if (owns_kv && layer.value_weight) {
      throw std::runtime_error("dense Gemma 4 K-derived V has a V projection");
    }
    if (config.ple_enabled) {
      require_binding(layer.ple_gate_weight,
                      ModelExecutionTensorBindingRole::Parameter, {p, h},
                      "PLE gate");
      require_binding(layer.ple_projection_weight,
                      ModelExecutionTensorBindingRole::Parameter, {h, p},
                      "PLE projection");
      require_binding(layer.post_ple_norm_weight,
                      ModelExecutionTensorBindingRole::Parameter, {h},
                      "post-PLE norm");
    } else if (layer.ple_gate_weight.tensor().is_valid() ||
               layer.ple_projection_weight.tensor().is_valid() ||
               layer.post_ple_norm_weight.tensor().is_valid()) {
      throw std::runtime_error("dense Gemma 4 absent PLE has layer tensors");
    }
    const auto named = layer_parameters(layer);
    parameters.insert(parameters.end(), named.begin(), named.end());
  }
  for (std::size_t left = 0; left < parameters.size(); ++left)
    for (std::size_t right = left + 1; right < parameters.size(); ++right) {
      const bool tied_pair =
          !global.token_embedding.is_packed() &&
          !global.token_embedding.is_bf16() &&
          ((parameters[left] == &global.token_embedding.float32_binding() &&
            parameters[right] == &global.lm_head.float32_binding()) ||
           (parameters[right] == &global.token_embedding.float32_binding() &&
            parameters[left] == &global.lm_head.float32_binding()));
      reject_overlap(*parameters[left], *parameters[right], tied_pair);
    }
  impl_ = std::make_unique<Impl>(std::move(identity), std::move(config),
                                 std::move(global), std::move(layers),
                                 activation_storage);
}

Gemma4DenseModelPackage::Gemma4DenseModelPackage(
    Gemma4DenseModelIdentity identity, Gemma4DenseResolvedConfig config,
    Gemma4DenseGlobalParameters global,
    std::vector<Gemma4DenseLayerParameters> layers,
    ActivationStorageMode activation_storage, ValidatedResolvedConfig)
    : impl_(std::make_unique<Impl>(std::move(identity), std::move(config),
                                   std::move(global), std::move(layers),
                                   activation_storage)) {}

Gemma4DenseModelPackage::~Gemma4DenseModelPackage() = default;
const Gemma4DenseModelIdentity &
Gemma4DenseModelPackage::identity() const noexcept {
  return impl_->identity;
}
const Gemma4DenseResolvedConfig &
Gemma4DenseModelPackage::config() const noexcept {
  return impl_->config;
}
const Gemma4DenseGlobalParameters &
Gemma4DenseModelPackage::global() const noexcept {
  return impl_->global;
}
const Gemma4DenseLayerParameters &
Gemma4DenseModelPackage::layer(std::size_t index) const {
  if (index >= impl_->layers.size())
    throw std::out_of_range("Gemma 4 layer index");
  return impl_->layers[index];
}

ActivationStorageMode
Gemma4DenseModelPackage::activation_storage() const noexcept {
  return impl_->activation_storage;
}

std::shared_ptr<const Gemma4DenseModelPackage>
make_gemma4_dense_activation_storage_package(
    const Gemma4DenseModelPackage &source, ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument(
        "invalid dense Gemma 4 activation storage mode");
  auto identity = source.identity();
  identity.model_instance = issue_model_instance_authority();
  std::vector<Gemma4DenseLayerParameters> layers;
  layers.reserve(source.config().layer_count);
  for (std::size_t layer = 0; layer < source.config().layer_count; ++layer)
    layers.push_back(source.layer(layer));
  return std::shared_ptr<const Gemma4DenseModelPackage>(
      new Gemma4DenseModelPackage(
          std::move(identity), source.config(), source.global(),
          std::move(layers), mode,
          Gemma4DenseModelPackage::ValidatedResolvedConfig{}));
}

class Gemma4DenseRequestTensorPlan::Impl {
public:
  Impl(std::shared_ptr<const Gemma4DenseModelPackage> model, std::size_t rows,
       Gemma4DenseRequestTensors tensors)
      : model(std::move(model)), rows(rows), tensors(std::move(tensors)) {}
  std::shared_ptr<const Gemma4DenseModelPackage> model;
  std::size_t rows;
  Gemma4DenseRequestTensors tensors;
};

Gemma4DenseRequestTensorPlan::Gemma4DenseRequestTensorPlan(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    std::size_t packed_rows, Gemma4DenseRequestTensors tensors) {
  if (!model || packed_rows == 0 ||
      packed_rows > model->config().maximum_sequence_length)
    throw std::runtime_error("invalid Gemma 4 request shape/model");
  if (model->activation_storage() != ActivationStorageMode::Float32)
    throw std::invalid_argument("reduced activation storage requires Gemma 4 "
                                "cached physical execution");
  checked_product({packed_rows, model->config().vocabulary_size});
  const auto rows = static_cast<int64_t>(packed_rows);
  const auto hidden = static_cast<int64_t>(model->config().hidden_width);
  const auto ple = static_cast<int64_t>(model->config().ple_width);
  const auto vocab = static_cast<int64_t>(model->config().vocabulary_size);
  require_binding(tensors.embedding_output,
                  ModelExecutionTensorBindingRole::Output, {rows, hidden},
                  "embedding output");
  require_binding(
      tensors.ple_conditioning, ModelExecutionTensorBindingRole::Output,
      {rows, static_cast<int64_t>(model->config().layer_count), ple},
      "PLE conditioning");
  require_binding(
      tensors.ple_conditioning_scratch.token_identity_scaled,
      ModelExecutionTensorBindingRole::Output,
      {rows, static_cast<int64_t>(model->config().layer_count), ple},
      "PLE token identity scratch");
  require_binding(
      tensors.ple_conditioning_scratch.context_projection_raw,
      ModelExecutionTensorBindingRole::Output,
      {rows, static_cast<int64_t>(model->config().layer_count) * ple},
      "PLE raw projection scratch");
  require_binding(
      tensors.ple_conditioning_scratch.context_projection_scaled,
      ModelExecutionTensorBindingRole::Output,
      {rows, static_cast<int64_t>(model->config().layer_count) * ple},
      "PLE scaled projection scratch");
  require_binding(
      tensors.ple_conditioning_scratch.context_projection_normalized,
      ModelExecutionTensorBindingRole::Output,
      {rows, static_cast<int64_t>(model->config().layer_count), ple},
      "PLE normalized projection scratch");
  require_binding(tensors.final_norm, ModelExecutionTensorBindingRole::Output,
                  {rows, hidden}, "final norm");
  require_binding(tensors.logits, ModelExecutionTensorBindingRole::Output,
                  {rows, vocab}, "logits");
  reject_overlap(tensors.embedding_output, tensors.ple_conditioning);
  const ModelExecutionTensorBinding *prior = &tensors.embedding_output;
  std::vector<const ModelExecutionTensorBinding *> writable{
      &tensors.embedding_output,
      &tensors.ple_conditioning,
      &tensors.ple_conditioning_scratch.token_identity_scaled,
      &tensors.ple_conditioning_scratch.context_projection_raw,
      &tensors.ple_conditioning_scratch.context_projection_scaled,
      &tensors.ple_conditioning_scratch.context_projection_normalized,
      &tensors.final_norm,
      &tensors.logits};
  for (std::size_t left = 0; left < writable.size(); ++left)
    for (std::size_t right = left + 1; right < writable.size(); ++right)
      reject_overlap(*writable[left], *writable[right]);
  if (tensors.layers.size() != model->config().layer_count)
    throw std::runtime_error("Gemma 4 request layer count mismatch");
  for (std::size_t layer_index = 0; layer_index < tensors.layers.size();
       ++layer_index) {
    auto &layer = tensors.layers[layer_index];
    const auto &geometry = model->config().attention(layer_index);
    const auto q = static_cast<std::int64_t>(geometry.query_projection_width);
    const auto kv = static_cast<std::int64_t>(geometry.key_projection_width);
    const auto query_heads =
        static_cast<std::int64_t>(geometry.query_head_count);
    const auto intermediate = static_cast<std::int64_t>(
        model->config().feed_forward_width(layer_index));
    const std::array<
        std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>, 32>
        shapes{{{&layer.output, {rows, hidden}},
                {&layer.attention_pre_norm, {rows, hidden}},
                {&layer.attention.query_projected, {rows, q}},
                {&layer.attention.key_projected, {rows, kv}},
                {&layer.attention.value_projected, {rows, kv}},
                {&layer.attention.query_post_norm, {rows, q}},
                {&layer.attention.key_post_norm, {rows, kv}},
                {&layer.attention.value_post_norm, {rows, kv}},
                {&layer.attention.query_post_rope, {rows, q}},
                {&layer.attention.key_post_rope, {rows, kv}},
                {&layer.attention.raw_scores, {rows * query_heads, rows}},
                {&layer.attention.scaled_scores, {rows * query_heads, rows}},
                {&layer.attention.masked_scores, {rows * query_heads, rows}},
                {&layer.attention.probabilities, {rows * query_heads, rows}},
                {&layer.attention.context, {rows, q}},
                {&layer.attention_projection, {rows, hidden}},
                {&layer.attention_post_norm, {rows, hidden}},
                {&layer.attention_residual, {rows, hidden}},
                {&layer.ffn.pre_norm, {rows, hidden}},
                {&layer.ffn.gate, {rows, intermediate}},
                {&layer.ffn.up, {rows, intermediate}},
                {&layer.ffn.activated_gate, {rows, intermediate}},
                {&layer.ffn.gated_product, {rows, intermediate}},
                {&layer.ffn.down, {rows, hidden}},
                {&layer.ffn.post_norm, {rows, hidden}},
                {&layer.ffn_residual, {rows, hidden}},
                {&layer.ple.gate, {rows, ple}},
                {&layer.ple.activated_gate, {rows, ple}},
                {&layer.ple.gated_input, {rows, ple}},
                {&layer.ple.projected, {rows, hidden}},
                {&layer.ple.post_norm, {rows, hidden}},
                {&layer.ple.residual_sum, {rows, hidden}}}};
    for (const auto &[binding, shape] : shapes)
      require_binding(*binding, ModelExecutionTensorBindingRole::Output, shape,
                      "request layer tensor");
    reject_overlap(*prior, layer.output);
    const auto views = writable_layer_views(layer);
    for (std::size_t left = 0; left < views.size(); ++left) {
      reject_overlap(*prior, *views[left]);
      reject_overlap(*views[left], tensors.ple_conditioning);
      for (std::size_t right = left + 1; right < views.size(); ++right)
        reject_overlap(*views[left], *views[right]);
    }
    writable.insert(writable.end(), views.begin(), views.end());
    prior = &layer.output;
  }
  reject_overlap(*prior, tensors.final_norm);
  reject_overlap(*prior, tensors.logits);
  reject_overlap(tensors.final_norm, tensors.logits);
  std::vector<const ModelExecutionTensorBinding *> parameters{
      &model->global().final_norm_weight};
  add_float_weight(parameters, model->global().token_embedding);
  add_float_weight(parameters, model->global().lm_head);
  if (model->config().ple_enabled) {
    add_float_weight(parameters, *model->global().ple_token_embedding);
    parameters.insert(parameters.end(), {&model->global().ple_model_projection,
                                         &model->global().ple_projection_norm});
  }
  for (std::size_t index = 0; index < model->config().layer_count; ++index) {
    const auto named = layer_parameters(model->layer(index));
    parameters.insert(parameters.end(), named.begin(), named.end());
  }
  for (const auto *write : writable)
    for (const auto *parameter : parameters)
      reject_overlap(*write, *parameter);
  impl_ =
      std::make_unique<Impl>(std::move(model), packed_rows, std::move(tensors));
}

std::size_t
gemma4_dense_conversion_scratch_bytes(const Gemma4DenseModelPackage &model,
                                      std::size_t packed_rows) {
  if (!packed_rows || packed_rows > model.config().maximum_sequence_length)
    throw std::invalid_argument("invalid Gemma 4 conversion scratch rows");
  if (model.activation_storage() == ActivationStorageMode::Float32)
    return 0;
  std::size_t per_row = 0;
  for (std::size_t layer = 0; layer < model.config().layer_count; ++layer) {
    const auto &geometry = model.config().attention(layer);
    const auto keys_and_values = checked::try_add(
        geometry.key_projection_width, geometry.value_projection_width);
    const auto layer_width =
        keys_and_values ? checked::try_add(per_row, keys_and_values.value())
                        : checked::Result<std::size_t>::failure();
    if (!layer_width)
      throw std::overflow_error("Gemma 4 conversion scratch width overflow");
    per_row = layer_width.value();
  }
  const auto elements = checked::try_multiply(packed_rows, per_row);
  const auto bytes =
      elements ? checked::try_multiply(elements.value(), sizeof(float))
               : checked::Result<std::size_t>::failure();
  if (!bytes)
    throw std::overflow_error("Gemma 4 conversion scratch capacity overflow");
  return bytes.value();
}

Gemma4DenseRequestTensorPlan::~Gemma4DenseRequestTensorPlan() = default;
const Gemma4DenseModelPackage &
Gemma4DenseRequestTensorPlan::model() const noexcept {
  return *impl_->model;
}
std::size_t Gemma4DenseRequestTensorPlan::packed_rows() const noexcept {
  return impl_->rows;
}
const Gemma4DenseRequestTensors &
Gemma4DenseRequestTensorPlan::tensors() const noexcept {
  return impl_->tensors;
}

Gemma4DensePleConditioningSlice
Gemma4DenseRequestTensorPlan::ple_conditioning_for_layer(
    std::size_t layer) const {
  if (layer >= impl_->model->config().layer_count)
    throw std::out_of_range("Gemma 4 PLE layer index");
  const auto &base = impl_->tensors.ple_conditioning.tensor();
  const auto row_width = checked_product(
      {impl_->model->config().ple_width,
       activation_storage_size(impl_->model->activation_storage())});
  return {
      base, layer,
      checked_product(
          {impl_->model->config().layer_count, impl_->model->config().ple_width,
           activation_storage_size(impl_->model->activation_storage())}),
      row_width};
}

ModelExecutionUnitTensorBindings
Gemma4DenseRequestTensorPlan::unit_bindings(ModelExecutionRequestId request_id,
                                            std::size_t unit_index) const {
  const auto layer_count = impl_->model->config().layer_count;
  if (unit_index >= layer_count + 2)
    throw std::out_of_range("Gemma 4 unit index");
  if (!request_id.is_valid())
    throw std::runtime_error("invalid request identity");
  ModelExecutionUnitIdentity identity{request_id, unit_index};
  if (unit_index == 0)
    return {identity, std::nullopt, impl_->tensors.embedding_output};
  if (unit_index <= layer_count) {
    const auto &input = unit_index == 1
                            ? impl_->tensors.embedding_output
                            : impl_->tensors.layers[unit_index - 2].output;
    return {identity, ModelExecutionTensorBinding::input(input.tensor()),
            impl_->tensors.layers[unit_index - 1].output};
  }
  return {identity,
          ModelExecutionTensorBinding::input(
              impl_->tensors.layers[layer_count - 1].output.tensor()),
          impl_->tensors.logits};
}

std::unique_ptr<PreparedCpuFloat32DenseSelfAttention>
prepare_gemma4_dense_self_attention(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    const Gemma4DenseRequestTensorPlan &request, std::size_t layer_index) {
  if (!model || &request.model() != model.get())
    throw std::runtime_error("Gemma 4 attention model mismatch");
  if (layer_index >= model->config().layer_count)
    throw std::out_of_range("Gemma 4 attention layer index");
  const auto &parameters = model->layer(layer_index);
  if (model->config().kv_storage_layer(layer_index) != layer_index ||
      !parameters.key_weight || !parameters.key_norm_weight)
    throw std::runtime_error(
        "uncached Gemma 4 attention cannot consume shared KV state");
  const auto &layer = request.tensors().layers[layer_index];
  return std::make_unique<PreparedCpuFloat32DenseSelfAttention>(
      gemma4_dense_self_attention_config(*model, request, layer_index),
      ModelExecutionTensorBinding::input(layer.attention_pre_norm.tensor()),
      CpuFloat32DenseSelfAttentionParameters{
          parameters.query_weight, parameters.query_bias,
          *parameters.key_weight, parameters.key_bias,
          parameters.value_weight ? *parameters.value_weight
                                  : *parameters.key_weight,
          parameters.value_bias, parameters.query_norm_weight,
          *parameters.key_norm_weight, parameters.output_weight,
          parameters.output_bias},
      layer.attention, layer.attention_projection);
}

CpuFloat32DenseSelfAttentionConfig
gemma4_dense_self_attention_config(const Gemma4DenseModelPackage &model,
                                   const Gemma4DenseRequestTensorPlan &request,
                                   std::size_t layer_index) {
  if (&request.model() != &model)
    throw std::runtime_error("Gemma 4 attention model mismatch");
  const auto &config = model.config();
  if (layer_index >= config.layer_count)
    throw std::out_of_range("Gemma 4 attention layer index");
  const auto &geometry = config.attention(layer_index);
  return CpuFloat32DenseSelfAttentionConfig(
      request.packed_rows(), config.hidden_width, geometry.query_head_count,
      geometry.kv_head_count, geometry.query_head_dimension,
      static_cast<float>(geometry.rotary_dimension) /
          static_cast<float>(geometry.query_head_dimension),
      geometry.rope_theta, config.rms_norm_epsilon, geometry.attention_scale,
      geometry.rotary_layout,
      geometry.kind == Gemma4DenseAttentionKind::Sliding
          ? CpuFloat32DenseCausalVisibility::Sliding
          : CpuFloat32DenseCausalVisibility::Full,
      geometry.sliding_window, geometry.rope_inverse_frequencies);
}

std::unique_ptr<PreparedCpuFloat32Gemma4PleConditioning>
prepare_gemma4_dense_ple_conditioning(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    const Gemma4DenseRequestTensorPlan &request,
    std::vector<std::int64_t> token_ids) {
  if (!model || &request.model() != model.get())
    throw std::runtime_error("Gemma 4 PLE model mismatch");
  if (token_ids.size() != request.packed_rows())
    throw std::runtime_error("Gemma 4 PLE token count mismatch");
  const auto &config = model->config();
  if (config.rms_norm_weight_kind != RmsNormWeightKind::Direct)
    throw std::runtime_error("Gemma 4 PLE configuration mismatch");
  const auto &global = model->global();
  return std::make_unique<PreparedCpuFloat32Gemma4PleConditioning>(
      std::move(token_ids),
      ModelExecutionTensorBinding::input(
          request.tensors().embedding_output.tensor()),
      *global.ple_token_embedding, global.ple_model_projection,
      global.ple_projection_norm, request.tensors().ple_conditioning_scratch,
      request.tensors().ple_conditioning, config.layer_count,
      config.hidden_width, config.ple_width, config.ple_vocabulary_size,
      config.rms_norm_epsilon);
}

} // namespace vulformer
