#include "execution/cpu_provider/gguf_weight_parameter_adapter.hpp"
#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_model_package.hpp"
#include "core/checked/checked.hpp"

#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#include "execution/model_instance/packed_gguf_model_package.hpp"

#include "model/hf/hf_config_utils.hpp"
#include "model/hf/hf_model.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

namespace vulformer {
namespace {

void require_binding(const ModelExecutionTensorBinding &binding,
                     const std::vector<std::int64_t> &shape) {
  binding.validate();
  if (binding.role() != ModelExecutionTensorBindingRole::Parameter ||
      binding.tensor().place() != Place::local_cpu() ||
      binding.tensor().memory_kind() != TensorMemoryKind::HostPageable ||
      !binding.tensor().storage()->is_host_visible() ||
      binding.tensor().desc() != TensorDesc::f32(shape))
    throw std::runtime_error("invalid immutable Gemma 4 MoE parameter");
}

ModelExecutionTensorBinding parameter(HFModel &reader, const std::string &name,
                                      std::vector<std::int64_t> shape) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw std::runtime_error("missing Gemma 4 MoE tensor: " + name);
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (info.shape != expected ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16"))
    throw std::runtime_error("unsupported Gemma 4 MoE tensor shape or dtype: " +
                             name);
  std::vector<std::uint8_t> bytes;
  if (!reader.read_tensor_data(name, bytes))
    throw std::runtime_error("unreadable Gemma 4 MoE tensor: " + name);
  const auto values = HFModel::to_float32(bytes, info.dtype);
  const auto desc = TensorDesc::f32(std::move(shape));
  if (values.size() != desc.element_count)
    throw std::runtime_error("Gemma 4 MoE tensor byte extent mismatch: " +
                             name);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), values.data(), desc.byte_size);
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

Gemma4MoeLayerParameters load_layer(HFModel &reader, std::size_t layer,
                                    const Gemma4MoeResolvedConfig &config) {
  const auto p = "model.layers." + std::to_string(layer) + ".";
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto dense = static_cast<std::int64_t>(config.dense_intermediate_width);
  const auto moe = static_cast<std::int64_t>(config.moe_intermediate_width);
  const auto q = static_cast<std::int64_t>(config.query_head_count *
                                           config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto d = static_cast<std::int64_t>(config.head_dimension);
  const auto e = static_cast<std::int64_t>(config.expert_count);
  const auto ple = static_cast<std::int64_t>(config.ple_width);
  return {parameter(reader, p + "input_layernorm.weight", {h}),
          parameter(reader, p + "self_attn.q_proj.weight", {q, h}),
          parameter(reader, p + "self_attn.k_proj.weight", {kv, h}),
          parameter(reader, p + "self_attn.v_proj.weight", {kv, h}),
          parameter(reader, p + "self_attn.q_norm.weight", {d}),
          parameter(reader, p + "self_attn.k_norm.weight", {d}),
          parameter(reader, p + "self_attn.o_proj.weight", {h, q}),
          parameter(reader, p + "post_attention_layernorm.weight", {h}),
          parameter(reader, p + "pre_feedforward_layernorm.weight", {h}),
          parameter(reader, p + "mlp.gate_proj.weight", {dense, h}),
          parameter(reader, p + "mlp.up_proj.weight", {dense, h}),
          parameter(reader, p + "mlp.down_proj.weight", {h, dense}),
          parameter(reader, p + "post_feedforward_layernorm_1.weight", {h}),
          parameter(reader, p + "router.scale", {h}),
          parameter(reader, p + "router.proj.weight", {e, h}),
          parameter(reader, p + "router.per_expert_scale", {e}),
          parameter(reader, p + "pre_feedforward_layernorm_2.weight", {h}),
          parameter(reader, p + "experts.gate_up_proj", {e, 2 * moe, h}),
          parameter(reader, p + "experts.down_proj", {e, h, moe}),
          parameter(reader, p + "post_feedforward_layernorm_2.weight", {h}),
          parameter(reader, p + "post_feedforward_layernorm.weight", {h}),
          parameter(reader, p + "per_layer_input_gate.weight", {ple, h}),
          parameter(reader, p + "per_layer_projection.weight", {h, ple}),
          parameter(reader, p + "post_per_layer_input_norm.weight", {h}),
          parameter(reader, p + "layer_scalar", {1})};
}

} // namespace

class Gemma4MoeModelPackage::Impl {
public:
  Impl(Gemma4MoeResolvedConfig config, Gemma4MoeGlobalParameters global,
       std::vector<Gemma4MoeLayerParameters> layers,
       std::string source_identity, std::string model_id,
       ActivationStorageMode activation_storage)
      : model_id(std::move(model_id)),
        source_identity(std::move(source_identity)),
        model_instance(issue_model_instance_authority()),
        config(std::move(config)), global(std::move(global)),
        layers(std::move(layers)), activation_storage(activation_storage) {}
  std::string model_id;
  std::string revision;
  std::string source_identity;
  ModelInstanceAuthority model_instance;
  Gemma4MoeResolvedConfig config;
  Gemma4MoeGlobalParameters global;
  std::vector<Gemma4MoeLayerParameters> layers;
  std::shared_ptr<const PackedGgufModelPackage> packed_source;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
};

std::size_t Gemma4MoeResolvedConfig::query_heads(std::size_t layer) const {
  if (layer >= layer_count)
    throw std::out_of_range("Gemma 4 MoE query-head layer index");
  return query_head_count;
}

std::size_t Gemma4MoeResolvedConfig::kv_heads(std::size_t layer) const {
  if (layer >= layer_count)
    throw std::out_of_range("Gemma 4 MoE KV-head layer index");
  return layer_kv_head_count.empty() ? kv_head_count
                                     : layer_kv_head_count.at(layer);
}

std::size_t
Gemma4MoeResolvedConfig::attention_head_dimension(std::size_t layer) const {
  if (layer >= layer_count)
    throw std::out_of_range("Gemma 4 MoE head-dimension layer index");
  return layer_head_dimension.empty() ? head_dimension
                                      : layer_head_dimension.at(layer);
}

std::size_t Gemma4MoeResolvedConfig::rotary_dimension(std::size_t layer) const {
  if (layer >= layer_count)
    throw std::out_of_range("Gemma 4 MoE rotary layer index");
  if (!layer_rotary_dimension.empty())
    return layer_rotary_dimension.at(layer);
  const bool full = layer_kinds.at(layer) == Gemma4MoeAttentionKind::Full;
  return static_cast<std::size_t>(
      static_cast<float>(attention_head_dimension(layer)) *
      (full ? partial_rotary_factor : sliding_partial_rotary_factor));
}

bool Gemma4MoeResolvedConfig::value_from_key_projection(
    std::size_t layer) const {
  if (layer >= layer_count)
    throw std::out_of_range("Gemma 4 MoE value-source layer index");
  return !layer_value_from_key_projection.empty() &&
         layer_value_from_key_projection.at(layer) != 0;
}

std::size_t Gemma4MoeResolvedConfig::widest_kv_projection() const {
  std::size_t result = 0;
  for (std::size_t layer = 0; layer < layer_count; ++layer) {
    const auto width =
        checked::try_multiply(kv_heads(layer), attention_head_dimension(layer));
    if (!width)
      throw std::overflow_error("Gemma 4 MoE KV projection overflows");
    result = std::max(result, width.value());
  }
  return result;
}

std::size_t Gemma4MoeResolvedConfig::widest_query_projection() const {
  std::size_t result = 0;
  for (std::size_t layer = 0; layer < layer_count; ++layer) {
    const auto width = checked::try_multiply(query_heads(layer),
                                             attention_head_dimension(layer));
    if (!width)
      throw std::overflow_error("Gemma 4 MoE query projection overflows");
    result = std::max(result, width.value());
  }
  return result;
}

std::size_t Gemma4MoeResolvedConfig::maximum_gemm_input_width() const {
  return std::max({hidden_width, dense_intermediate_width,
                   moe_intermediate_width, ple_width,
                   widest_query_projection()});
}

std::size_t Gemma4MoeResolvedConfig::maximum_gemm_output_width() const {
  return std::max({vocabulary_size, hidden_width, dense_intermediate_width,
                   moe_intermediate_width, ple_width, expert_count,
                   widest_query_projection(), widest_kv_projection()});
}

Gemma4MoeModelPackage::Gemma4MoeModelPackage(
    Gemma4MoeResolvedConfig config, Gemma4MoeGlobalParameters global,
    std::vector<Gemma4MoeLayerParameters> layers, std::string source_identity,
    std::string model_id, ActivationStorageMode activation_storage) {
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument("invalid Gemma 4 MoE activation storage mode");
  const auto int64_max =
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  const auto query_width =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  if (!config.vocabulary_size || !config.hidden_width ||
      !config.dense_intermediate_width || !config.moe_intermediate_width ||
      !config.ple_width || !config.layer_count ||
      !config.maximum_sequence_length || !config.query_head_count ||
      !config.kv_head_count || !config.head_dimension ||
      config.head_dimension % 2 || !config.expert_count ||
      !config.active_expert_count ||
      config.active_expert_count > config.expert_count ||
      config.query_head_count < config.kv_head_count ||
      config.query_head_count % config.kv_head_count || !query_width ||
      query_width.value() != config.hidden_width ||
      config.vocabulary_size > int64_max || config.hidden_width > int64_max ||
      config.dense_intermediate_width > int64_max ||
      config.moe_intermediate_width > int64_max ||
      config.layer_kinds.size() != config.layer_count ||
      config.ple_vocabulary_size != config.vocabulary_size ||
      !std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0 ||
      !std::isfinite(config.query_pre_attention_scalar) ||
      config.query_pre_attention_scalar <= 0 ||
      !std::isfinite(config.partial_rotary_factor) ||
      config.partial_rotary_factor <= 0 || config.partial_rotary_factor > 1 ||
      !std::isfinite(config.sliding_rope_theta) ||
      config.sliding_rope_theta <= 0 ||
      !std::isfinite(config.full_rope_theta) || config.full_rope_theta <= 0 ||
      !config.tied_embeddings || layers.size() != config.layer_count)
    throw std::runtime_error("unsupported Gemma 4 MoE configuration");
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto dense = static_cast<std::int64_t>(config.dense_intermediate_width);
  const auto moe = static_cast<std::int64_t>(config.moe_intermediate_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  const auto l = static_cast<std::int64_t>(config.layer_count);
  const auto ple = static_cast<std::int64_t>(config.ple_width);
  const auto q = static_cast<std::int64_t>(config.query_head_count *
                                           config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto d = static_cast<std::int64_t>(config.head_dimension);
  const auto e = static_cast<std::int64_t>(config.expert_count);
  require_binding(global.token_embedding, {v, h});
  require_binding(global.ple_token_embedding, {v, l * ple});
  require_binding(global.ple_model_projection, {l * ple, h});
  require_binding(global.ple_projection_norm, {ple});
  require_binding(global.final_norm, {h});
  for (const auto &layer : layers) {
    require_binding(layer.input_norm, {h});
    require_binding(layer.query, {q, h});
    require_binding(layer.key, {kv, h});
    require_binding(layer.value, {kv, h});
    require_binding(layer.query_norm, {d});
    require_binding(layer.key_norm, {d});
    require_binding(layer.attention_output, {h, q});
    require_binding(layer.post_attention_norm, {h});
    require_binding(layer.dense_pre_norm, {h});
    require_binding(layer.dense_gate, {dense, h});
    require_binding(layer.dense_up, {dense, h});
    require_binding(layer.dense_down, {h, dense});
    require_binding(layer.dense_post_norm, {h});
    require_binding(layer.router_scale, {h});
    require_binding(layer.router_projection, {e, h});
    require_binding(layer.router_expert_scale, {e});
    require_binding(layer.expert_pre_norm, {h});
    require_binding(layer.expert_gate_up, {e, 2 * moe, h});
    require_binding(layer.expert_down, {e, h, moe});
    require_binding(layer.expert_post_norm, {h});
    require_binding(layer.hybrid_post_norm, {h});
    require_binding(layer.ple_gate, {ple, h});
    require_binding(layer.ple_projection, {h, ple});
    require_binding(layer.ple_post_norm, {h});
    require_binding(layer.layer_scalar, {1});
  }
  impl_ = std::make_unique<Impl>(std::move(config), std::move(global),
                                 std::move(layers), std::move(source_identity),
                                 std::move(model_id), activation_storage);
}

Gemma4MoeModelPackage::~Gemma4MoeModelPackage() = default;

Gemma4MoeModelPackage::Gemma4MoeModelPackage(
    Gemma4MoeResolvedConfig config,
    std::shared_ptr<const PackedGgufModelPackage> packed_source,
    std::string source_identity, std::string model_id,
    ActivationStorageMode activation_storage) {
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument("invalid Gemma 4 MoE activation storage mode");
  const bool complete_layer_geometry =
      config.layer_kv_head_count.size() == config.layer_count &&
      config.layer_head_dimension.size() == config.layer_count &&
      config.layer_rotary_dimension.size() == config.layer_count &&
      config.layer_value_from_key_projection.size() == config.layer_count;
  if (!packed_source || !config.vocabulary_size || !config.hidden_width ||
      !config.dense_intermediate_width || !config.moe_intermediate_width ||
      !config.layer_count || !config.maximum_sequence_length ||
      !config.query_head_count || !config.expert_count ||
      !config.active_expert_count ||
      config.active_expert_count > config.expert_count ||
      config.layer_kinds.size() != config.layer_count ||
      !complete_layer_geometry ||
      (config.ple_width == 0) != (config.ple_vocabulary_size == 0) ||
      (config.ple_width &&
       config.ple_vocabulary_size != config.vocabulary_size) ||
      !config.tied_embeddings ||
      !std::isfinite(config.rms_norm_epsilon) ||
      config.rms_norm_epsilon <= 0.0f)
    throw std::runtime_error("unsupported packed Gemma 4 MoE configuration");
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    const auto heads = config.query_heads(layer);
    const auto kv_heads = config.kv_heads(layer);
    const auto head = config.attention_head_dimension(layer);
    const auto rotary = config.rotary_dimension(layer);
    if (!heads || !kv_heads || !head || head % 2 || heads < kv_heads ||
        heads % kv_heads || !rotary || rotary > head || rotary % 2)
      throw std::runtime_error(
          "unsupported packed Gemma 4 MoE attention geometry");
  }
  impl_ = std::make_unique<Impl>(std::move(config), Gemma4MoeGlobalParameters{},
                                 std::vector<Gemma4MoeLayerParameters>{},
                                 std::move(source_identity),
                                 std::move(model_id), activation_storage);
  impl_->packed_source = std::move(packed_source);
}
const std::string &Gemma4MoeModelPackage::model_id() const noexcept {
  return impl_->model_id;
}
const std::string &Gemma4MoeModelPackage::revision() const noexcept {
  return impl_->revision;
}
const std::string &Gemma4MoeModelPackage::source_identity() const noexcept {
  return impl_->source_identity;
}

ModelInstanceAuthority Gemma4MoeModelPackage::model_instance() const noexcept {
  return impl_->model_instance;
}
const Gemma4MoeResolvedConfig &Gemma4MoeModelPackage::config() const noexcept {
  return impl_->config;
}
const Gemma4MoeGlobalParameters &
Gemma4MoeModelPackage::global() const noexcept {
  return impl_->global;
}
const Gemma4MoeLayerParameters &
Gemma4MoeModelPackage::layer(std::size_t index) const {
  if (index >= impl_->layers.size())
    throw std::out_of_range("Gemma 4 MoE layer index");
  return impl_->layers[index];
}

const std::shared_ptr<const PackedGgufModelPackage> &
Gemma4MoeModelPackage::packed_source() const noexcept {
  return impl_->packed_source;
}

ActivationStorageMode
Gemma4MoeModelPackage::activation_storage() const noexcept {
  return impl_->activation_storage;
}

std::shared_ptr<const Gemma4MoeModelPackage>
make_gemma4_moe_activation_storage_package(const Gemma4MoeModelPackage &source,
                                           ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument("invalid Gemma 4 MoE activation storage mode");
  if (source.packed_source())
    return std::shared_ptr<const Gemma4MoeModelPackage>(
        new Gemma4MoeModelPackage(source.config(), source.packed_source(),
                                  source.source_identity(), source.model_id(),
                                  mode));
  std::vector<Gemma4MoeLayerParameters> layers;
  layers.reserve(source.config().layer_count);
  for (std::size_t layer = 0; layer < source.config().layer_count; ++layer)
    layers.push_back(source.layer(layer));
  return std::make_shared<const Gemma4MoeModelPackage>(
      source.config(), source.global(), std::move(layers),
      source.source_identity(), source.model_id(), mode);
}

std::shared_ptr<const Gemma4MoeModelPackage>
load_r8_1_gemma4_moe_model_package(const std::string &model_directory) {
  HFModel reader;
  if (!reader.load_config(model_directory) ||
      !reader.load_tensor_metadata(model_directory))
    throw std::runtime_error("Gemma 4 MoE model is incomplete");
  const auto &source = reader.get_config();
  const auto parsed = parse_hf_config(source);
  if (!parsed.is_gemma4_text || !parsed.enable_moe_block ||
      parsed.ffn_activation_kind != FfnActivationKind::GeluPytorchTanh ||
      parsed.rms_norm_weight_kind != RmsNormWeightKind::Direct ||
      parsed.has_qkv_bias || parsed.attn_softcap != 0.0f ||
      parsed.final_softcap != 0.0f || !parsed.use_split_half_rope ||
      parsed.dim <= 0 || parsed.hidden_dim <= 0 ||
      parsed.moe_intermediate_size <= 0 ||
      parsed.hidden_size_per_layer_input <= 0 || parsed.n_layers <= 0 ||
      parsed.seq_len <= 0 || parsed.sliding_window <= 0 ||
      parsed.n_heads <= 0 || parsed.n_kv_heads <= 0 || parsed.head_size <= 0 ||
      parsed.vocab_size <= 0 || parsed.n_experts <= 0 ||
      parsed.n_experts_active <= 0 || !parsed.tie_word_embeddings ||
      source.value("num_global_key_value_heads", parsed.n_kv_heads) !=
          parsed.n_kv_heads)
    throw std::runtime_error("unsupported Gemma 4 MoE configuration");
  Gemma4MoeResolvedConfig config{
      static_cast<std::size_t>(parsed.vocab_size),
      static_cast<std::size_t>(parsed.dim),
      static_cast<std::size_t>(parsed.hidden_dim),
      static_cast<std::size_t>(parsed.moe_intermediate_size),
      static_cast<std::size_t>(parsed.hidden_size_per_layer_input),
      static_cast<std::size_t>(parsed.n_layers),
      static_cast<std::size_t>(parsed.seq_len),
      static_cast<std::size_t>(parsed.sliding_window),
      static_cast<std::size_t>(parsed.n_heads),
      static_cast<std::size_t>(parsed.n_kv_heads),
      static_cast<std::size_t>(parsed.head_size),
      static_cast<std::size_t>(parsed.n_experts),
      static_cast<std::size_t>(parsed.n_experts_active),
      parsed.rms_norm_eps,
      {},
      static_cast<std::size_t>(parsed.vocab_size_per_layer_input),
      parsed.query_pre_attn_scalar,
      1.0f,
      parsed.partial_rotary_factor,
      parsed.rope_theta_sliding,
      parsed.rope_theta_full,
      parsed.tie_word_embeddings};
  config.layer_kinds.reserve(config.layer_count);
  for (const auto &kind : parsed.layer_types)
    config.layer_kinds.push_back(kind == "full_attention"
                                     ? Gemma4MoeAttentionKind::Full
                                     : Gemma4MoeAttentionKind::Sliding);
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  const auto l = static_cast<std::int64_t>(config.layer_count);
  const auto ple = static_cast<std::int64_t>(config.ple_width);
  Gemma4MoeGlobalParameters global{
      parameter(reader, "model.embed_tokens.weight", {v, h}),
      parameter(reader, "model.embed_tokens_per_layer.weight", {v, l * ple}),
      parameter(reader, "model.per_layer_model_projection.weight",
                {l * ple, h}),
      parameter(reader, "model.per_layer_projection_norm.weight", {ple}),
      parameter(reader, "model.norm.weight", {h})};
  std::vector<Gemma4MoeLayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    layers.push_back(load_layer(reader, layer, config));
  return std::make_shared<const Gemma4MoeModelPackage>(
      std::move(config), std::move(global), std::move(layers),
      reader.loaded_source_identity(),
      source.value("_name_or_path",
                   source.value("model_type", std::string("gemma4_text"))));
}

namespace {

TransformerWeightParameter packed_gemma4_weight(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const std::string &name, PackedGgufTensorRole role) {
  const auto &tensor = package->tensor(name);
  return make_transformer_packed_gguf_weight_parameter(package, tensor, role);
}

ModelExecutionTensorBinding retained_gemma4_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const std::string &name) {
  return make_transformer_retained_gguf_parameter(package,
                                                  package->tensor(name));
}

std::shared_ptr<const DenseTransformerExecutionModel>
adapt_packed_gemma4_moe_for_common_execution(
    const std::shared_ptr<const Gemma4MoeModelPackage> &package) {
  const auto &packed = package->packed_source();
  const auto &source = package->config();
  if (!packed)
    throw std::invalid_argument("packed Gemma 4 MoE source is absent");

  auto config = common_gemma4_moe_execution_config(*package);

  const auto ones = [](std::size_t width) {
    auto storage = TensorStorage::make_host(Place::local_cpu(),
                                            TensorMemoryKind::HostPageable,
                                            width * sizeof(float));
    std::fill_n(reinterpret_cast<float *>(storage->host_ptr()), width, 1.0f);
    return ModelExecutionTensorBinding::generated_parameter(
        TensorHandle(TensorDesc::f32({static_cast<std::int64_t>(width)}),
                     std::move(storage)));
  };

  // The packed PLE model projection has one contiguous Float32 slice per
  // layer; each layer binding retains the same immutable storage owner.
  const auto ple_projection = source.ple_width
      ? make_transformer_materialized_gguf_parameter(
            packed, packed->tensor("per_layer_model_proj.weight"))
      : ModelExecutionTensorBinding{};
  const auto ple_projection_elements =
      checked::try_multiply(source.ple_width, source.hidden_width);
  const auto ple_projection_bytes = ple_projection_elements
      ? checked::try_multiply(ple_projection_elements.value(), sizeof(float))
      : checked::Result<std::size_t>::failure();
  if (!ple_projection_bytes)
    throw std::overflow_error("Gemma 4 PLE layer bytes overflow");
  const auto ple_projection_layer_bytes = ple_projection_bytes.value();

  std::vector<TransformerLayerParameters> layers;
  std::vector<TransformerRetainedExpertAuthority::Layer> expert_layers;
  layers.reserve(source.layer_count);
  expert_layers.reserve(source.layer_count);
  for (std::size_t layer = 0; layer < source.layer_count; ++layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    const bool independent_value = !source.value_from_key_projection(layer);
    layers.push_back({
        .input_norm_weight =
            retained_gemma4_parameter(packed, prefix + "attn_norm.weight"),
        .query_weight =
            packed_gemma4_weight(packed, prefix + "attn_q.weight",
                                 PackedGgufTensorRole::AttentionProjection),
        .key_weight =
            packed_gemma4_weight(packed, prefix + "attn_k.weight",
                                 PackedGgufTensorRole::AttentionProjection),
        .value_weight =
            independent_value
                ? std::optional<TransformerWeightParameter>(
                      packed_gemma4_weight(
                          packed, prefix + "attn_v.weight",
                          PackedGgufTensorRole::AttentionProjection))
                : std::nullopt,
        .output_weight =
            packed_gemma4_weight(packed, prefix + "attn_output.weight",
                                 PackedGgufTensorRole::AttentionProjection),
        .post_attention_norm_weight = retained_gemma4_parameter(
            packed, prefix + "post_attention_norm.weight"),
        .gate_weight =
            packed_gemma4_weight(packed, prefix + "ffn_gate.weight",
                                 PackedGgufTensorRole::FfnProjection),
        .up_weight = packed_gemma4_weight(packed, prefix + "ffn_up.weight",
                                          PackedGgufTensorRole::FfnProjection),
        .down_weight =
            packed_gemma4_weight(packed, prefix + "ffn_down.weight",
                                 PackedGgufTensorRole::FfnProjection),
        .query_norm_weight =
            retained_gemma4_parameter(packed, prefix + "attn_q_norm.weight"),
        .key_norm_weight =
            retained_gemma4_parameter(packed, prefix + "attn_k_norm.weight"),
        .pre_feedforward_norm_weight =
            retained_gemma4_parameter(packed, prefix + "ffn_norm.weight"),
        .post_feedforward_norm_weight = retained_gemma4_parameter(
            packed, prefix + "post_ffw_norm_1.weight"),
        .ple_gate_weight = source.ple_width
            ? make_transformer_materialized_gguf_parameter(
                  packed, packed->tensor(prefix + "inp_gate.weight"))
            : ModelExecutionTensorBinding{},
        .ple_projection_weight = source.ple_width
            ? make_transformer_materialized_gguf_parameter(
                  packed, packed->tensor(prefix + "proj.weight"))
            : ModelExecutionTensorBinding{},
        .post_ple_norm_weight = source.ple_width
            ? retained_gemma4_parameter(packed, prefix + "post_norm.weight")
            : ModelExecutionTensorBinding{},
        .layer_scalar = retained_gemma4_parameter(
            packed, prefix + "layer_output_scale.weight"),
        .ple_conditioning_projection_weight = source.ple_width
            ? ModelExecutionTensorBinding::parameter(TensorHandle(
                  TensorDesc::f32({static_cast<std::int64_t>(source.ple_width),
                                   static_cast<std::int64_t>(source.hidden_width)}),
                  ple_projection.tensor().storage(),
                  ple_projection.tensor().offset_bytes() +
                      layer * ple_projection_layer_bytes,
                  ple_projection_layer_bytes),
                  std::string(ple_projection.source_name()))
            : ModelExecutionTensorBinding{},
        .router_weight =
            retained_gemma4_parameter(packed, prefix + "ffn_gate_inp.weight"),
        .router_scale =
            retained_gemma4_parameter(packed, prefix + "ffn_gate_inp.scale"),
        .router_expert_scale =
            retained_gemma4_parameter(packed, prefix + "ffn_down_exps.scale"),
        .expert_pre_norm_weight =
            retained_gemma4_parameter(packed, prefix + "pre_ffw_norm_2.weight"),
        .expert_post_norm_weight = retained_gemma4_parameter(
            packed, prefix + "post_ffw_norm_2.weight"),
        .hybrid_post_norm_weight =
            retained_gemma4_parameter(packed, prefix + "post_ffw_norm.weight"),
        .value_norm_weight = ones(source.attention_head_dimension(layer)),
    });
    TransformerRetainedExpertAuthority::Layer experts;
    experts.gate_up.reserve(source.expert_count);
    experts.down.reserve(source.expert_count);
    const auto &gate_up = packed->tensor(prefix + "ffn_gate_up_exps.weight");
    const auto &down = packed->tensor(prefix + "ffn_down_exps.weight");
    for (std::size_t expert = 0; expert < source.expert_count; ++expert) {
      experts.gate_up.push_back(make_transformer_gguf_expert_weight_parameter(
          packed, gate_up, PackedGgufTensorRole::FfnProjection, expert));
      experts.down.push_back(make_transformer_gguf_expert_weight_parameter(
          packed, down, PackedGgufTensorRole::FfnProjection, expert));
    }
    expert_layers.push_back(std::move(experts));
  }
  auto expert_authority =
      std::make_shared<const TransformerRetainedExpertAuthority>(
          std::move(expert_layers));
  const auto token_embedding = packed_gemma4_weight(
      packed, "token_embd.weight", PackedGgufTensorRole::TokenEmbedding);
  return std::make_shared<const DenseTransformerExecutionModel>(
      package->model_instance(), std::move(config),
      TransformerGlobalParameters{
          token_embedding,
          retained_gemma4_parameter(packed, "output_norm.weight"),
          token_embedding,
          source.ple_width
              ? std::optional<TransformerWeightParameter>(
                    packed_gemma4_weight(packed, "per_layer_token_embd.weight",
                                         PackedGgufTensorRole::TokenEmbedding))
              : std::nullopt,
          ple_projection,
          source.ple_width
              ? retained_gemma4_parameter(packed, "per_layer_proj_norm.weight")
              : ModelExecutionTensorBinding{}},
      std::move(layers), packed,
      std::shared_ptr<const void>(package, package.get()),
      std::move(expert_authority), package->activation_storage());
}

} // namespace

std::shared_ptr<const Gemma4MoeModelPackage>
load_gemma4_moe_gguf_model_package(const std::string &path) {
  auto packed = load_q1_2_packed_gguf_model_package(path);
  const auto &source = packed->model_config();
  if (source.architecture != "gemma4" || !source.expert_count ||
      !source.active_expert_count || !source.expert_feed_forward_length ||
      source.kv_shared_layers != 0 ||
      !source.attention_k_eq_v ||
      source.layer_kv_head_count.size() != source.layer_count ||
      source.layer_head_dimension.size() != source.layer_count ||
      source.layer_rotary_dimension.size() != source.layer_count ||
      source.layer_rope_theta.size() != source.layer_count ||
      source.layer_sliding_attention.size() != source.layer_count)
    throw std::runtime_error("invalid packed Gemma 4 MoE configuration");
  Gemma4MoeResolvedConfig config;
  config.vocabulary_size = source.vocabulary_size;
  config.hidden_width = source.embedding_length;
  config.dense_intermediate_width = source.feed_forward_length;
  config.moe_intermediate_width = source.expert_feed_forward_length;
  config.layer_count = source.layer_count;
  config.maximum_sequence_length = source.context_length;
  config.sliding_window = source.sliding_window;
  config.query_head_count = source.head_count;
  config.kv_head_count = *std::max_element(source.layer_kv_head_count.begin(),
                                           source.layer_kv_head_count.end());
  config.head_dimension = *std::max_element(source.layer_head_dimension.begin(),
                                            source.layer_head_dimension.end());
  config.expert_count = source.expert_count;
  config.active_expert_count = source.active_expert_count;
  config.rms_norm_epsilon = source.rms_norm_epsilon;
  config.query_pre_attention_scalar = 1.0f;
  config.sliding_partial_rotary_factor = 1.0f;
  config.partial_rotary_factor = 1.0f;
  config.tied_embeddings = source.tied_embeddings;
  config.ple_width = source.ple_width;
  config.ple_vocabulary_size = source.ple_width ? source.vocabulary_size : 0;
  config.layer_kv_head_count = source.layer_kv_head_count;
  config.layer_head_dimension = source.layer_head_dimension;
  config.layer_rotary_dimension = source.layer_rotary_dimension;
  config.layer_value_from_key_projection.reserve(source.layer_count);
  config.layer_kinds.reserve(source.layer_count);
  for (std::size_t layer = 0; layer < source.layer_count; ++layer) {
    const bool sliding = source.layer_sliding_attention[layer] != 0;
    config.layer_kinds.push_back(sliding ? Gemma4MoeAttentionKind::Sliding
                                         : Gemma4MoeAttentionKind::Full);
    // V follows the GGUF tensor inventory: a full-attention layer may still
    // own an independent attn_v projection.
    config.layer_value_from_key_projection.push_back(
        source.layer_value_from_key_projection.at(layer));
    if (sliding)
      config.sliding_rope_theta = source.layer_rope_theta[layer];
    else
      config.full_rope_theta = source.layer_rope_theta[layer];
  }
  const auto source_identity = packed->capability().source_identity;
  const auto model_id = packed->capability().model_id;
  return std::shared_ptr<const Gemma4MoeModelPackage>(new Gemma4MoeModelPackage(
      std::move(config), std::move(packed), source_identity, model_id));
}

// Source-only geometry serves native capacity planning and both selected
// providers. Resolving it acquires no tensor, expert or backend workspace.
TransformerExecutionConfig
common_gemma4_moe_execution_config(const Gemma4MoeModelPackage &package) {
  const auto &source = package.config();
  const auto &packed = package.packed_source();
  TransformerExecutionConfig config;
  config.activation_storage = package.activation_storage();
  config.vocabulary_size = source.vocabulary_size;
  config.hidden_width = source.hidden_width;
  config.intermediate_width = source.moe_intermediate_width;
  config.dense_intermediate_width = source.dense_intermediate_width;
  config.layer_count = source.layer_count;
  config.maximum_sequence_length = source.maximum_sequence_length;
  config.query_head_count = source.query_head_count;
  config.kv_head_count = source.kv_head_count;
  config.head_dimension = source.head_dimension;
  config.rms_norm_epsilon = source.rms_norm_epsilon;
  config.rope_theta = source.full_rope_theta;
  config.tied_embeddings = packed ? true : source.tied_embeddings;
  config.rotary_dimension = source.head_dimension;
  config.rope_scaling_factor =
      packed ? packed->model_config().rope_scaling_factor : 1.0f;
  config.rope_type = packed ? packed->model_config().rope_type : "default";
  if (packed)
    config.rope_inverse_frequencies =
        packed->model_config().rope_inverse_frequencies;
  config.activation = "gelu_pytorch_tanh";
  config.sliding_attention = true;
  config.split_half_rope =
      packed ? packed->model_config().split_half_rope : true;
  std::vector<std::uint8_t> uses_rope;
  uses_rope.reserve(source.layer_count);
  config.qk_norm = true;
  config.value_norm = true;
  config.gelu_activation = true;
  config.embedding_scale = std::sqrt(static_cast<float>(source.hidden_width));
  config.attention_scale = 1.0f;
  config.final_logit_softcap =
      packed ? packed->model_config().final_logit_softcap : 0.0f;
  config.post_attention_norm_before_residual = true;
  config.pre_feedforward_norm = true;
  config.post_feedforward_norm = true;
  config.ple_vocabulary_size = source.ple_vocabulary_size;
  config.ple_width = source.ple_width;
  config.ple_enabled = packed ? source.ple_width != 0 : true;
  config.ple_conditioning_final_store_only = true;
  config.layer_output_scalar = true;
  config.feed_forward_composition =
      TransformerFeedForwardComposition::DenseAndRoutedExperts;
  config.routed_activation = TransformerRoutedActivation::GeluMultiply;
  config.routing_transform =
      TransformerRoutingTransform::NormalizedResidualWithScales;
  config.expert_count = source.expert_count;
  config.active_expert_count = source.active_expert_count;
  config.normalize_topk_probabilities = true;
  config.cpu_expert_contribution_order =
      CpuExpertContributionOrder::SelectedSlot;
  config.layer_rope_theta.reserve(source.layer_count);
  if (packed)
    config.layer_rope_scaling_factor =
        packed->model_config().layer_rope_scaling_factor;
  config.layer_rotary_dimension.reserve(source.layer_count);
  config.layer_query_head_count.reserve(source.layer_count);
  config.layer_kv_head_count.reserve(source.layer_count);
  config.layer_head_dimension.reserve(source.layer_count);
  config.layer_query_projection_width.reserve(source.layer_count);
  config.layer_kv_projection_width.reserve(source.layer_count);
  config.layer_sliding_attention.reserve(source.layer_count);
  config.layer_sliding_window.reserve(source.layer_count);
  if (packed)
    config.layer_value_from_key_projection.reserve(source.layer_count);
  for (std::size_t layer = 0; layer < source.layer_count; ++layer) {
    const auto full = source.layer_kinds[layer] == Gemma4MoeAttentionKind::Full;
    const auto head = source.attention_head_dimension(layer);
    const auto query_heads = source.query_heads(layer);
    const auto kv_heads = source.kv_heads(layer);
    config.layer_rope_theta.push_back(full ? source.full_rope_theta
                                           : source.sliding_rope_theta);
    const auto rotary = packed ? source.rotary_dimension(layer)
                               : 2 * (source.rotary_dimension(layer) / 2);
    config.layer_rotary_dimension.push_back(rotary);
    uses_rope.push_back(static_cast<std::uint8_t>(packed || rotary != 0));
    if (packed) {
      config.layer_query_head_count.push_back(query_heads);
      config.layer_kv_head_count.push_back(kv_heads);
      config.layer_head_dimension.push_back(head);
      config.layer_query_projection_width.push_back(query_heads * head);
      config.layer_kv_projection_width.push_back(kv_heads * head);
    }
    config.layer_sliding_attention.push_back(static_cast<std::uint8_t>(!full));
    config.layer_sliding_window.push_back(full ? 0 : source.sliding_window);
    if (packed)
      config.layer_value_from_key_projection.push_back(
          static_cast<std::uint8_t>(source.value_from_key_projection(layer)));
  }

  config.uses_rope = TransformerLayerSchedule::from_binary_values(
      uses_rope, source.layer_count);
  config.resolve_layer_geometry();
  return config;
}

std::shared_ptr<const DenseTransformerExecutionModel>
adapt_gemma4_moe_for_common_execution(
    std::shared_ptr<const Gemma4MoeModelPackage> package) {
  if (!package)
    throw std::invalid_argument("Gemma4 MoE execution adapter package is null");
  if (package->packed_source())
    return adapt_packed_gemma4_moe_for_common_execution(package);
  const auto &source = package->config();
  auto config = common_gemma4_moe_execution_config(*package);

  auto ones_storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable,
      source.head_dimension * sizeof(float));
  std::fill_n(reinterpret_cast<float *>(ones_storage->host_ptr()),
              source.head_dimension, 1.0f);
  const auto ones = [&] {
    return ModelExecutionTensorBinding::generated_parameter(TensorHandle(
        TensorDesc::f32({static_cast<std::int64_t>(source.head_dimension)}),
        ones_storage));
  };
  const auto &global = package->global();
  const auto projection_layer_bytes =
      source.ple_width * source.hidden_width * sizeof(float);
  std::vector<TransformerRetainedExpertAuthority::Layer> expert_layers;
  expert_layers.reserve(source.layer_count);
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(source.layer_count);
  for (std::size_t index = 0; index < source.layer_count; ++index) {
    const auto &layer = package->layer(index);
    // Fused expert-major source views keep the original package allocation.
    // The common retained owner supplies the same residency and complete
    // program as packed experts, without materializing separate gate/up planes.
    TransformerRetainedExpertAuthority::Layer experts;
    experts.gate_up.reserve(source.expert_count);
    experts.down.reserve(source.expert_count);
    for (std::size_t expert = 0; expert < source.expert_count; ++expert) {
      experts.gate_up.push_back(
          bind_transformer_float32_expert_plane(layer.expert_gate_up, expert));
      experts.down.push_back(
          bind_transformer_float32_expert_plane(layer.expert_down, expert));
    }
    expert_layers.push_back(std::move(experts));
    auto conditioning = ModelExecutionTensorBinding::parameter(TensorHandle(
        TensorDesc::f32({static_cast<std::int64_t>(source.ple_width),
                         static_cast<std::int64_t>(source.hidden_width)}),
        global.ple_model_projection.tensor().storage(),
        global.ple_model_projection.tensor().offset_bytes() +
            index * projection_layer_bytes,
        projection_layer_bytes),
        std::string(global.ple_model_projection.source_name()));
    layers.push_back({
        .input_norm_weight = layer.input_norm,
        .query_weight = TransformerWeightParameter(layer.query),
        .key_weight = TransformerWeightParameter(layer.key),
        .value_weight = TransformerWeightParameter(layer.value),
        .output_weight = TransformerWeightParameter(layer.attention_output),
        .post_attention_norm_weight = layer.post_attention_norm,
        .gate_weight = TransformerWeightParameter(layer.dense_gate),
        .up_weight = TransformerWeightParameter(layer.dense_up),
        .down_weight = TransformerWeightParameter(layer.dense_down),
        .query_norm_weight = layer.query_norm,
        .key_norm_weight = layer.key_norm,
        .pre_feedforward_norm_weight = layer.dense_pre_norm,
        .post_feedforward_norm_weight = layer.dense_post_norm,
        .ple_gate_weight = layer.ple_gate,
        .ple_projection_weight = layer.ple_projection,
        .post_ple_norm_weight = layer.ple_post_norm,
        .layer_scalar = layer.layer_scalar,
        .ple_conditioning_projection_weight = std::move(conditioning),
        .router_weight = layer.router_projection,
        .router_scale = layer.router_scale,
        .router_expert_scale = layer.router_expert_scale,
        .expert_pre_norm_weight = layer.expert_pre_norm,
        .expert_post_norm_weight = layer.expert_post_norm,
        .hybrid_post_norm_weight = layer.hybrid_post_norm,
        .value_norm_weight = ones(),
    });
  }
  auto expert_authority =
      std::make_shared<const TransformerRetainedExpertAuthority>(
          std::move(expert_layers));
  return std::make_shared<const DenseTransformerExecutionModel>(
      package->model_instance(), std::move(config),
      TransformerGlobalParameters{
          TransformerWeightParameter(global.token_embedding), global.final_norm,
          TransformerWeightParameter(global.token_embedding),
          std::optional<TransformerWeightParameter>(
              TransformerWeightParameter(global.ple_token_embedding)),
          global.ple_model_projection, global.ple_projection_norm},
      std::move(layers), nullptr,
      std::shared_ptr<const void>(package, package.get()),
      std::move(expert_authority), package->activation_storage());
}

// Provider selection adds policy to the same immutable source mapping used by
// CPU preparation. Keep the original package as the backend lifetime identity.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_gemma4_moe_for_common_vulkan(
    std::shared_ptr<const Gemma4MoeModelPackage> package) {
  auto model = adapt_gemma4_moe_for_common_execution(package);
  return adapt_dense_transformer_execution_for_common_vulkan(
      std::move(model), std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

} // namespace vulformer
