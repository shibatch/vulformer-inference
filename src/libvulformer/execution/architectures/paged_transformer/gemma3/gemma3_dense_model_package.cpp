#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#include "execution/cpu_provider/gguf_weight_parameter_adapter.hpp"
#include "execution/architectures/paged_transformer/gemma3/gemma3_dense_model_package.hpp"
#include "core/checked/checked.hpp"

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"
#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"
#include "execution/model_instance/packed_gguf_model_package.hpp"
#include "gguf_model.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "model/hf/hf_config_utils.hpp"
#include "model/hf/hf_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace vulformer {
namespace {

void require_parameter(const ModelExecutionTensorBinding &binding,
                       const std::vector<std::int64_t> &shape) {
  binding.validate();
  const auto &tensor = binding.tensor();
  const auto &storage = std::as_const(*tensor.storage());
  if (binding.role() != ModelExecutionTensorBindingRole::Parameter ||
      tensor.desc() != TensorDesc::f32(shape) ||
      tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !storage.is_host_visible() || !storage.host_ptr())
    throw std::runtime_error("invalid immutable dense Gemma 3 parameter");
}

void require_weight(const TransformerWeightParameter &weight, std::size_t n,
                    std::size_t k) {
  if (weight.logical_n() != n || weight.logical_k() != k)
    throw std::runtime_error("invalid dense Gemma 3 projection geometry");
  if (const auto *binding = weight.float32_binding_if())
    require_parameter(
        *binding, {static_cast<std::int64_t>(n), static_cast<std::int64_t>(k)});
}

ModelExecutionTensorBinding parameter(HFModel &reader, const std::string &name,
                                      const std::vector<std::int64_t> &shape) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw std::runtime_error("missing dense Gemma 3 tensor: " + name);
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (info.shape != expected ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16"))
    throw std::runtime_error(
        "unsupported dense Gemma 3 tensor shape or dtype: " + name);
  std::size_t elements = 1;
  for (const auto dimension : expected) {
    const auto product = checked::try_multiply(elements, dimension);
    if (!dimension || !product)
      throw std::runtime_error("dense Gemma 3 tensor shape overflows: " + name);
    elements = product.value();
  }
  std::vector<std::uint8_t> raw;
  if (!reader.read_tensor_data(name, raw))
    throw std::runtime_error("unreadable dense Gemma 3 tensor: " + name);
  const auto bytes_per_element = info.dtype == "F32" ? 4U : 2U;
  const auto expected_bytes = checked::try_multiply(
      elements, static_cast<std::size_t>(bytes_per_element));
  if (!expected_bytes || raw.size() != expected_bytes.value())
    throw std::runtime_error("dense Gemma 3 tensor byte extent mismatch: " +
                             name);
  const auto values = HFModel::to_float32(raw, info.dtype);
  if (values.size() != elements)
    throw std::runtime_error("dense Gemma 3 tensor conversion failed: " + name);
  const auto desc = TensorDesc::f32(shape);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), values.data(), desc.byte_size);
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

TransformerWeightParameter
weight_parameter(HFModel &reader, const std::string &name,
                 const std::vector<std::int64_t> &shape) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw std::runtime_error("missing dense Gemma 3 tensor: " + name);
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (expected.size() != 2 || info.shape != expected ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16"))
    throw std::runtime_error(
        "unsupported dense Gemma 3 tensor shape or dtype: " + name);
  const auto elements = checked::try_multiply(expected[0], expected[1]);
  if (!expected[0] || !expected[1] || !elements)
    throw std::runtime_error("dense Gemma 3 tensor shape overflows: " + name);
  std::vector<std::uint8_t> raw;
  if (!reader.read_tensor_data(name, raw))
    throw std::runtime_error("unreadable dense Gemma 3 tensor: " + name);
  const auto bytes_per_element = info.dtype == "F32" ? 4U : 2U;
  const auto expected_bytes = checked::try_multiply(
      elements.value(), static_cast<std::size_t>(bytes_per_element));
  if (!expected_bytes || raw.size() != expected_bytes.value())
    throw std::runtime_error("dense Gemma 3 tensor byte extent mismatch: " +
                             name);
  if (info.dtype == "BF16")
    return TransformerWeightParameter(TransformerBf16WeightBinding(
        std::make_shared<const std::vector<std::uint8_t>>(std::move(raw)), name,
        expected[0], expected[1]));
  const auto values = HFModel::to_float32(raw, info.dtype);
  if (values.size() != elements.value())
    throw std::runtime_error("dense Gemma 3 tensor conversion failed: " + name);
  const auto desc = TensorDesc::f32(shape);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), values.data(), desc.byte_size);
  return TransformerWeightParameter(ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name));
}

Gemma3DenseLayerParameters load_layer(HFModel &reader, std::size_t layer,
                                      const Gemma3DenseResolvedConfig &config) {
  const auto prefix = "model.layers." + std::to_string(layer) + ".";
  const auto hidden = static_cast<std::int64_t>(config.hidden_width);
  const auto intermediate =
      static_cast<std::int64_t>(config.intermediate_width);
  const auto query = static_cast<std::int64_t>(config.query_head_count *
                                               config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto head = static_cast<std::int64_t>(config.head_dimension);
  return {
      parameter(reader, prefix + "input_layernorm.weight", {hidden}),
      parameter(reader, prefix + "self_attn.q_norm.weight", {head}),
      parameter(reader, prefix + "self_attn.k_norm.weight", {head}),
      weight_parameter(reader, prefix + "self_attn.q_proj.weight",
                       {query, hidden}),
      weight_parameter(reader, prefix + "self_attn.k_proj.weight",
                       {kv, hidden}),
      weight_parameter(reader, prefix + "self_attn.v_proj.weight",
                       {kv, hidden}),
      weight_parameter(reader, prefix + "self_attn.o_proj.weight",
                       {hidden, query}),
      parameter(reader, prefix + "post_attention_layernorm.weight", {hidden}),
      parameter(reader, prefix + "pre_feedforward_layernorm.weight", {hidden}),
      parameter(reader, prefix + "post_feedforward_layernorm.weight", {hidden}),
      weight_parameter(reader, prefix + "mlp.gate_proj.weight",
                       {intermediate, hidden}),
      weight_parameter(reader, prefix + "mlp.up_proj.weight",
                       {intermediate, hidden}),
      weight_parameter(reader, prefix + "mlp.down_proj.weight",
                       {hidden, intermediate})};
}

} // namespace

std::size_t Gemma3DenseResolvedConfig::query_projection_width() const noexcept {
  return query_head_count * head_dimension;
}

std::size_t Gemma3DenseResolvedConfig::kv_projection_width() const noexcept {
  return kv_head_count * head_dimension;
}

std::size_t
Gemma3DenseResolvedConfig::maximum_physical_gemm_k() const noexcept {
  return std::max({hidden_width, intermediate_width, query_projection_width()});
}

std::size_t
Gemma3DenseResolvedConfig::maximum_physical_gemm_n() const noexcept {
  return std::max({vocabulary_size, hidden_width, intermediate_width,
                   query_projection_width(), kv_projection_width()});
}

class Gemma3DenseModelPackage::Impl {
public:
  Impl(Gemma3DenseModelIdentity identity, Gemma3DenseResolvedConfig config,
       Gemma3DenseGlobalParameters global,
       std::vector<Gemma3DenseLayerParameters> layers,
       std::shared_ptr<const PackedGgufModelPackage> packed_source,
       ActivationStorageMode activation_storage)
      : identity(std::move(identity)), config(config),
        global(std::move(global)), layers(std::move(layers)),
        packed_source(std::move(packed_source)),
        activation_storage(activation_storage) {}
  Gemma3DenseModelIdentity identity;
  Gemma3DenseResolvedConfig config;
  Gemma3DenseGlobalParameters global;
  std::vector<Gemma3DenseLayerParameters> layers;
  std::shared_ptr<const PackedGgufModelPackage> packed_source;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
};

Gemma3DenseModelPackage::Gemma3DenseModelPackage(
    Gemma3DenseModelIdentity identity, Gemma3DenseResolvedConfig config,
    Gemma3DenseGlobalParameters global,
    std::vector<Gemma3DenseLayerParameters> layers,
    std::shared_ptr<const PackedGgufModelPackage> packed_source,
    ActivationStorageMode activation_storage) {
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument("invalid dense Gemma activation storage mode");
  if (!identity.model_instance.is_valid())
    identity.model_instance = issue_model_instance_authority();
  const auto int64_max =
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  const auto query_width =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  const auto kv_width =
      checked::try_multiply(config.kv_head_count, config.head_dimension);
  if (!config.vocabulary_size || !config.hidden_width ||
      !config.intermediate_width || !config.layer_count ||
      !config.maximum_sequence_length || !config.query_head_count ||
      !config.kv_head_count || !config.head_dimension ||
      config.head_dimension % 2 ||
      config.query_head_count < config.kv_head_count ||
      config.query_head_count % config.kv_head_count || !query_width ||
      !kv_width || config.vocabulary_size > int64_max ||
      config.hidden_width > int64_max ||
      config.intermediate_width > int64_max || kv_width.value() > int64_max ||
      !std::isfinite(config.rms_norm_epsilon) ||
      config.rms_norm_epsilon <= 0.0f ||
      !std::isfinite(config.sliding_rope_theta) ||
      config.sliding_rope_theta <= 0.0f ||
      !std::isfinite(config.full_rope_theta) ||
      config.full_rope_theta <= 0.0f ||
      !std::isfinite(config.sliding_rope_scaling_factor) ||
      config.sliding_rope_scaling_factor < 1.0f ||
      !std::isfinite(config.full_rope_scaling_factor) ||
      config.full_rope_scaling_factor < 1.0f ||
      !std::isfinite(config.query_pre_attn_scalar) ||
      config.query_pre_attn_scalar <= 0.0f ||
      !std::isfinite(config.attention_softcap) ||
      config.attention_softcap < 0.0F ||
      !std::isfinite(config.final_logit_softcap) ||
      config.final_logit_softcap < 0.0F || !config.sliding_window ||
      !config.tied_embeddings || layers.size() != config.layer_count ||
      config.attention_kinds.size() != config.layer_count)
    throw std::runtime_error(
        "unsupported dense Gemma 3 identity/configuration");
  const auto hidden = static_cast<std::int64_t>(config.hidden_width);
  const auto query = static_cast<std::int64_t>(config.query_head_count *
                                               config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto head = static_cast<std::int64_t>(config.head_dimension);
  require_weight(global.token_embedding, config.vocabulary_size,
                 config.hidden_width);
  require_parameter(global.final_norm_weight, {hidden});
  for (const auto &layer : layers) {
    require_parameter(layer.input_norm_weight, {hidden});
    if (config.query_key_norm) {
      if (!layer.query_norm_weight || !layer.key_norm_weight)
        throw std::runtime_error("dense Gemma query/key norms are missing");
      require_parameter(*layer.query_norm_weight, {head});
      require_parameter(*layer.key_norm_weight, {head});
    } else if (layer.query_norm_weight || layer.key_norm_weight) {
      throw std::runtime_error("dense Gemma query/key norm ownership mismatch");
    }
    require_weight(layer.query_weight, static_cast<std::size_t>(query),
                   config.hidden_width);
    require_weight(layer.key_weight, static_cast<std::size_t>(kv),
                   config.hidden_width);
    require_weight(layer.value_weight, static_cast<std::size_t>(kv),
                   config.hidden_width);
    require_weight(layer.output_weight, config.hidden_width,
                   static_cast<std::size_t>(query));
    require_parameter(layer.post_attention_norm_weight, {hidden});
    require_parameter(layer.pre_feedforward_norm_weight, {hidden});
    require_parameter(layer.post_feedforward_norm_weight, {hidden});
    require_weight(layer.gate_weight, config.intermediate_width,
                   config.hidden_width);
    require_weight(layer.up_weight, config.intermediate_width,
                   config.hidden_width);
    require_weight(layer.down_weight, config.hidden_width,
                   config.intermediate_width);
  }
  if (packed_source && packed_source->model_config().architecture != "gemma3")
    throw std::runtime_error("dense Gemma 3 packed source mismatch");
  impl_ = std::make_unique<Impl>(std::move(identity), config, std::move(global),
                                 std::move(layers), std::move(packed_source),
                                 activation_storage);
}

Gemma3DenseModelPackage::~Gemma3DenseModelPackage() = default;
const Gemma3DenseModelIdentity &
Gemma3DenseModelPackage::identity() const noexcept {
  return impl_->identity;
}
const Gemma3DenseResolvedConfig &
Gemma3DenseModelPackage::config() const noexcept {
  return impl_->config;
}
const Gemma3DenseGlobalParameters &
Gemma3DenseModelPackage::global() const noexcept {
  return impl_->global;
}
const Gemma3DenseLayerParameters &
Gemma3DenseModelPackage::layer(std::size_t index) const {
  if (index >= impl_->layers.size())
    throw std::out_of_range("dense Gemma 3 layer index");
  return impl_->layers[index];
}
const std::shared_ptr<const PackedGgufModelPackage> &
Gemma3DenseModelPackage::packed_source() const noexcept {
  return impl_->packed_source;
}
ActivationStorageMode
Gemma3DenseModelPackage::activation_storage() const noexcept {
  return impl_->activation_storage;
}

std::shared_ptr<const Gemma3DenseModelPackage>
make_gemma3_dense_activation_storage_package(
    const Gemma3DenseModelPackage &source, ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument("invalid dense Gemma activation storage mode");
  std::vector<Gemma3DenseLayerParameters> layers;
  layers.reserve(source.config().layer_count);
  for (std::size_t layer = 0; layer < source.config().layer_count; ++layer)
    layers.push_back(source.layer(layer));
  auto identity = source.identity();
  identity.model_instance = issue_model_instance_authority();
  return std::make_shared<const Gemma3DenseModelPackage>(
      std::move(identity), source.config(), source.global(), std::move(layers),
      source.packed_source(), mode);
}

TransformerExecutionConfig
common_gemma3_dense_execution_config(const Gemma3DenseModelPackage &package) {
  const auto &source = package.config();
  TransformerExecutionConfig config;
  config.activation_storage = package.activation_storage();
  config.vocabulary_size = source.vocabulary_size;
  config.hidden_width = source.hidden_width;
  config.intermediate_width = source.intermediate_width;
  config.layer_count = source.layer_count;
  config.maximum_sequence_length = source.maximum_sequence_length;
  config.query_head_count = source.query_head_count;
  config.kv_head_count = source.kv_head_count;
  config.head_dimension = source.head_dimension;
  config.rms_norm_epsilon = source.rms_norm_epsilon;
  config.rope_theta = source.full_rope_theta;
  config.tied_embeddings = source.tied_embeddings;
  config.rotary_dimension = source.head_dimension;
  config.rope_scaling_factor = source.full_rope_scaling_factor;
  config.rope_type =
      source.full_rope_scaling_factor == 1.0f ? "default" : "linear";
  if (source.full_rope_scaling_factor != 1.0F) {
    config.rope_inverse_frequencies.resize(source.head_dimension / 2);
    for (std::size_t pair = 0; pair < source.head_dimension / 2; ++pair)
      config.rope_inverse_frequencies[pair] =
          std::pow(source.full_rope_theta,
                   -static_cast<float>(pair * 2) /
                       static_cast<float>(source.head_dimension)) /
          source.full_rope_scaling_factor;
  }
  if (const auto &packed = package.packed_source(); packed)
    config.rope_inverse_frequencies =
        packed->model_config().rope_inverse_frequencies;
  config.activation = source.gelu_activation ? "gelu_pytorch_tanh" : "silu";
  config.sliding_attention = std::any_of(
      source.attention_kinds.begin(), source.attention_kinds.end(),
      [](auto kind) { return kind == Gemma3DenseAttentionKind::Sliding; });
  config.split_half_rope = source.split_half_rope;
  config.uses_rope = TransformerLayerSchedule::all_rope(source.layer_count);
  config.qk_norm = source.query_key_norm;
  config.one_plus_rms_norm = source.one_plus_rms_norm;
  config.gelu_activation = source.gelu_activation;
  config.embedding_scale = std::sqrt(static_cast<float>(source.hidden_width));
  config.attention_scale = 1.0f / std::sqrt(source.query_pre_attn_scalar);
  config.attention_softcap = source.attention_softcap;
  config.final_logit_softcap = source.final_logit_softcap;
  config.post_attention_norm_before_residual = true;
  config.pre_feedforward_norm = true;
  config.post_feedforward_norm = true;
  config.layer_rope_theta.reserve(source.layer_count);
  config.layer_rope_scaling_factor.reserve(source.layer_count);
  config.layer_sliding_attention.reserve(source.layer_count);
  config.layer_sliding_window.reserve(source.layer_count);
  for (const auto kind : source.attention_kinds) {
    const bool sliding = kind == Gemma3DenseAttentionKind::Sliding;
    config.layer_rope_theta.push_back(sliding ? source.sliding_rope_theta
                                              : source.full_rope_theta);
    config.layer_rope_scaling_factor.push_back(
        sliding ? source.sliding_rope_scaling_factor
                : source.full_rope_scaling_factor);
    config.layer_sliding_attention.push_back(
        static_cast<std::uint8_t>(sliding));
    config.layer_sliding_window.push_back(sliding ? source.sliding_window : 0);
  }

  return config;
}

std::shared_ptr<const DenseTransformerExecutionModel>
adapt_gemma3_dense_for_common_execution(
    std::shared_ptr<const Gemma3DenseModelPackage> package) {
  if (!package)
    throw std::invalid_argument("dense Gemma execution adapter package is absent");
  const auto &source = package->config();
  auto config = common_gemma3_dense_execution_config(*package);
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(source.layer_count);
  for (std::size_t index = 0; index < source.layer_count; ++index) {
    const auto &layer = package->layer(index);
    layers.push_back(TransformerLayerParameters{
        layer.input_norm_weight,
        layer.query_weight,
        layer.key_weight,
        layer.value_weight,
        layer.output_weight,
        layer.post_attention_norm_weight,
        layer.gate_weight,
        layer.up_weight,
        layer.down_weight,
        source.query_key_norm ? *layer.query_norm_weight
                              : ModelExecutionTensorBinding{},
        source.query_key_norm ? *layer.key_norm_weight
                              : ModelExecutionTensorBinding{},
        {},
        {},
        {},
        {},
        layer.pre_feedforward_norm_weight,
        layer.post_feedforward_norm_weight});
  }
  const auto &global = package->global();
  return std::make_shared<const DenseTransformerExecutionModel>(
      package->identity().model_instance, std::move(config),
      TransformerGlobalParameters{global.token_embedding,
                                  global.final_norm_weight,
                                  global.token_embedding},
      std::move(layers), package->packed_source(),
      std::shared_ptr<const void>(package, package.get()),
      std::shared_ptr<const TransformerPackedExpertAuthority>{},
      package->activation_storage());
}

// Provider selection adds physical policy to the same immutable source model.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_gemma3_dense_for_common_vulkan(
    std::shared_ptr<const Gemma3DenseModelPackage> package) {
  auto model = adapt_gemma3_dense_for_common_execution(package);
  return adapt_dense_transformer_execution_for_common_vulkan(
      std::move(model), std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

std::shared_ptr<const Gemma3DenseModelPackage>
load_r6_1_gemma3_dense_model_package(const std::string &model_directory) {
  HFModel reader;
  if (!reader.load_config(model_directory) ||
      !reader.load_tensor_metadata(model_directory))
    throw std::runtime_error("dense Gemma 3 model is incomplete");
  const auto &source = reader.get_config();
  const auto parsed = parse_hf_config(source);
  if (!parsed.is_gemma3_text ||
      parsed.ffn_activation_kind != FfnActivationKind::GeluPytorchTanh ||
      parsed.has_qkv_bias || parsed.attn_softcap != 0.0f ||
      parsed.final_softcap != 0.0f ||
      !source.value("tie_word_embeddings", false) || parsed.n_experts != 0 ||
      parsed.n_experts_active != 0 || parsed.vocab_size <= 0 ||
      parsed.dim <= 0 || parsed.hidden_dim <= 0 || parsed.n_layers <= 0 ||
      parsed.seq_len <= 0 || parsed.n_heads <= 0 || parsed.n_kv_heads <= 0 ||
      parsed.head_size <= 0 || parsed.sliding_window <= 0)
    throw std::runtime_error("unsupported dense Gemma 3 configuration");
  Gemma3DenseResolvedConfig config{
      GemmaDenseArchitecture::Gemma3,
      static_cast<std::size_t>(parsed.vocab_size),
      static_cast<std::size_t>(parsed.dim),
      static_cast<std::size_t>(parsed.hidden_dim),
      static_cast<std::size_t>(parsed.n_layers),
      static_cast<std::size_t>(parsed.seq_len),
      static_cast<std::size_t>(parsed.n_heads),
      static_cast<std::size_t>(parsed.n_kv_heads),
      static_cast<std::size_t>(parsed.head_size),
      parsed.rms_norm_eps,
      parsed.rope_theta_sliding,
      parsed.rope_theta_full,
      parsed.rope_scaling_factor_sliding,
      parsed.rope_scaling_factor_full,
      parsed.query_pre_attn_scalar,
      0.0F,
      0.0F,
      static_cast<std::size_t>(parsed.sliding_window),
      source.value("tie_word_embeddings", false),
      true,
      true,
      true,
      true,
      {}};
  config.attention_kinds.reserve(parsed.layer_types.size());
  for (const auto &kind : parsed.layer_types)
    config.attention_kinds.push_back(kind == "full_attention"
                                         ? Gemma3DenseAttentionKind::Full
                                         : Gemma3DenseAttentionKind::Sliding);
  const auto hidden = static_cast<std::int64_t>(config.hidden_width);
  const auto vocabulary = static_cast<std::int64_t>(config.vocabulary_size);
  Gemma3DenseGlobalParameters global{
      weight_parameter(reader, "model.embed_tokens.weight",
                       {vocabulary, hidden}),
      parameter(reader, "model.norm.weight", {hidden})};
  std::vector<Gemma3DenseLayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    layers.push_back(load_layer(reader, layer, config));
  return std::make_shared<const Gemma3DenseModelPackage>(
      Gemma3DenseModelIdentity{
          source.value("_name_or_path",
                       source.value("model_type", std::string("gemma3_text"))),
          {},
          reader.loaded_source_identity()},
      std::move(config), std::move(global), std::move(layers));
}

std::shared_ptr<const Gemma3DenseModelPackage>
load_gemma3_dense_gguf_model_package(const std::string &gguf_path) {
  auto source = load_q1_2_packed_gguf_model_package(gguf_path);
  const auto &parsed = source->model_config();
  if (parsed.architecture != "gemma3" || !parsed.tied_embeddings ||
      !parsed.qk_norm || parsed.query_key_value_bias || parsed.output_bias ||
      parsed.sliding_window == 0 ||
      parsed.layer_sliding_attention.size() != parsed.layer_count ||
      parsed.layer_rope_theta.size() != parsed.layer_count ||
      parsed.layer_rope_scaling_factor.size() != parsed.layer_count ||
      !(parsed.query_pre_attn_scalar > 0.0F))
    throw std::runtime_error("unsupported dense Gemma 3 GGUF configuration");
  const auto retained_one_plus = [&](const std::string &name) {
    const auto &tensor = source->tensor(name);
    auto folded = make_transformer_retained_gguf_parameter(source, tensor);
    const auto &descriptor = folded.tensor().desc();
    auto storage = TensorStorage::make_host(Place::local_cpu(),
                                            TensorMemoryKind::HostPageable,
                                            descriptor.byte_size);
    const auto *input = reinterpret_cast<const float *>(
        std::as_const(*folded.tensor().storage()).host_ptr() +
        folded.tensor().offset_bytes());
    auto *output = reinterpret_cast<float *>(storage->host_ptr());
    for (std::size_t index = 0; index < descriptor.element_count; ++index)
      output[index] = input[index] - 1.0F;
    return ModelExecutionTensorBinding::parameter(
        TensorHandle(descriptor, std::move(storage), 0, descriptor.byte_size),
        std::string(folded.source_name()));
  };
  const auto weight = [&](const std::string &name, PackedGgufTensorRole role) {
    return make_transformer_packed_gguf_weight_parameter(
        source, source->tensor(name), role);
  };

  Gemma3DenseResolvedConfig config;
  config.architecture = GemmaDenseArchitecture::Gemma3;
  config.vocabulary_size = parsed.vocabulary_size;
  config.hidden_width = parsed.embedding_length;
  config.intermediate_width = parsed.feed_forward_length;
  config.layer_count = parsed.layer_count;
  config.maximum_sequence_length = parsed.context_length;
  config.query_head_count = parsed.head_count;
  config.kv_head_count = parsed.kv_head_count;
  config.head_dimension = parsed.head_dimension;
  config.rms_norm_epsilon = parsed.rms_norm_epsilon;
  config.query_pre_attn_scalar = parsed.query_pre_attn_scalar;
  config.attention_softcap = parsed.attention_softcap;
  config.final_logit_softcap = parsed.final_logit_softcap;
  config.sliding_window = parsed.sliding_window;
  config.tied_embeddings = true;
  config.query_key_norm = true;
  config.one_plus_rms_norm = true;
  config.gelu_activation = true;
  // llama.cpp's canonical Gemma 3 GGUF graph selects NEOX RoPE and its
  // converter does not permute Q/K rows, so the retained weights use the
  // same split-half coordinates as the source Gemma 3 text model.
  config.split_half_rope = true;
  config.sliding_rope_scaling_factor = 1.0F;
  config.full_rope_scaling_factor = parsed.rope_scaling_factor;
  config.attention_kinds.reserve(parsed.layer_count);
  bool saw_sliding = false;
  bool saw_full = false;
  for (std::size_t layer = 0; layer < parsed.layer_count; ++layer) {
    const bool sliding = parsed.layer_sliding_attention[layer] != 0;
    config.attention_kinds.push_back(sliding ? Gemma3DenseAttentionKind::Sliding
                                             : Gemma3DenseAttentionKind::Full);
    if (sliding) {
      if (!saw_sliding)
        config.sliding_rope_theta = parsed.layer_rope_theta[layer];
      else if (config.sliding_rope_theta != parsed.layer_rope_theta[layer])
        throw std::runtime_error(
            "Gemma 3 GGUF sliding RoPE authority is inconsistent");
      saw_sliding = true;
    } else {
      if (!saw_full)
        config.full_rope_theta = parsed.layer_rope_theta[layer];
      else if (config.full_rope_theta != parsed.layer_rope_theta[layer])
        throw std::runtime_error(
            "Gemma 3 GGUF full RoPE authority is inconsistent");
      saw_full = true;
    }
  }
  if (!saw_sliding || !saw_full)
    throw std::runtime_error("Gemma 3 GGUF layer schedule is incomplete");

  Gemma3DenseGlobalParameters global{
      weight("token_embd.weight", PackedGgufTensorRole::TokenEmbedding),
      retained_one_plus("output_norm.weight")};
  std::vector<Gemma3DenseLayerParameters> layers;
  layers.reserve(parsed.layer_count);
  for (std::size_t layer = 0; layer < parsed.layer_count; ++layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    layers.push_back(
        {retained_one_plus(prefix + "attn_norm.weight"),
         retained_one_plus(prefix + "attn_q_norm.weight"),
         retained_one_plus(prefix + "attn_k_norm.weight"),
         weight(prefix + "attn_q.weight",
                PackedGgufTensorRole::AttentionProjection),
         weight(prefix + "attn_k.weight",
                PackedGgufTensorRole::AttentionProjection),
         weight(prefix + "attn_v.weight",
                PackedGgufTensorRole::AttentionProjection),
         weight(prefix + "attn_output.weight",
                PackedGgufTensorRole::AttentionProjection),
         retained_one_plus(prefix + "post_attention_norm.weight"),
         retained_one_plus(prefix + "ffn_norm.weight"),
         retained_one_plus(prefix + "post_ffw_norm.weight"),
         weight(prefix + "ffn_gate.weight",
                PackedGgufTensorRole::FfnProjection),
         weight(prefix + "ffn_up.weight", PackedGgufTensorRole::FfnProjection),
         weight(prefix + "ffn_down.weight",
                PackedGgufTensorRole::FfnProjection)});
  }
  return std::make_shared<const Gemma3DenseModelPackage>(
      Gemma3DenseModelIdentity{source->capability().model_id,
                               source->capability().source_identity,
                               source->capability().source_identity},
      std::move(config), std::move(global), std::move(layers), source);
}

std::shared_ptr<const Gemma3DenseModelPackage>
load_gemma2_dense_gguf_model_package(const std::string &gguf_path) {
  auto source = load_q1_2_packed_gguf_model_package(gguf_path);
  const auto &parsed = source->model_config();
  if (parsed.architecture != "gemma2" || !parsed.tied_embeddings ||
      parsed.qk_norm || parsed.query_key_value_bias || parsed.output_bias ||
      parsed.sliding_window == 0 || parsed.attention_softcap <= 0.0F ||
      parsed.final_logit_softcap <= 0.0F)
    throw std::runtime_error("unsupported dense Gemma 2 GGUF configuration");
  const auto parameter = [&](const std::string &name) {
    const auto &tensor = source->tensor(name);
    if (tensor.classification != PackedGgufTensorClass::RetainedFloating)
      throw std::runtime_error(
          "dense Gemma 2 GGUF parameter must be floating: " + name);
    return make_transformer_retained_gguf_parameter(source, tensor);
  };
  Gemma3DenseResolvedConfig config{GemmaDenseArchitecture::Gemma2,
                                   parsed.vocabulary_size,
                                   parsed.embedding_length,
                                   parsed.feed_forward_length,
                                   parsed.layer_count,
                                   parsed.context_length,
                                   parsed.head_count,
                                   parsed.kv_head_count,
                                   parsed.head_dimension,
                                   parsed.rms_norm_epsilon,
                                   parsed.rope_frequency_base,
                                   parsed.rope_frequency_base,
                                   1.0F,
                                   1.0F,
                                   256.0F,
                                   parsed.attention_softcap,
                                   parsed.final_logit_softcap,
                                   parsed.sliding_window,
                                   true,
                                   false,
                                   false,
                                   true,
                                   true, // GGUF keeps split-half Q/K coordinates.
                                   {}};
  config.attention_kinds.reserve(parsed.layer_count);
  for (std::size_t layer = 0; layer < parsed.layer_count; ++layer)
    config.attention_kinds.push_back((layer + 1) % 2 == 0
                                         ? Gemma3DenseAttentionKind::Full
                                         : Gemma3DenseAttentionKind::Sliding);
  Gemma3DenseGlobalParameters global{parameter("token_embd.weight"),
                                     parameter("output_norm.weight")};
  std::vector<Gemma3DenseLayerParameters> layers;
  layers.reserve(parsed.layer_count);
  for (std::size_t layer = 0; layer < parsed.layer_count; ++layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    layers.push_back({parameter(prefix + "attn_norm.weight"), std::nullopt,
                      std::nullopt, parameter(prefix + "attn_q.weight"),
                      parameter(prefix + "attn_k.weight"),
                      parameter(prefix + "attn_v.weight"),
                      parameter(prefix + "attn_output.weight"),
                      parameter(prefix + "post_attention_norm.weight"),
                      parameter(prefix + "ffn_norm.weight"),
                      parameter(prefix + "post_ffw_norm.weight"),
                      parameter(prefix + "ffn_gate.weight"),
                      parameter(prefix + "ffn_up.weight"),
                      parameter(prefix + "ffn_down.weight")});
  }
  return std::make_shared<const Gemma3DenseModelPackage>(
      Gemma3DenseModelIdentity{source->capability().model_id,
                               source->capability().source_identity,
                               source->capability().source_identity},
      std::move(config), std::move(global), std::move(layers));
}

std::shared_ptr<const Gemma3DenseModelPackage>
load_gemma2_dense_hf_model_package(const std::string &model_directory) {
  HFModel reader;
  if (!reader.load_config(model_directory) ||
      !reader.load_tensor_metadata(model_directory))
    throw std::runtime_error("dense Gemma 2 model is incomplete");
  const auto &source = reader.get_config();
  const auto parsed = parse_hf_config(source);
  if (!parsed.is_gemma2 || parsed.has_qkv_bias || parsed.n_experts != 0 ||
      parsed.n_experts_active != 0 || parsed.vocab_size <= 0 ||
      parsed.dim <= 0 || parsed.hidden_dim <= 0 || parsed.n_layers <= 0 ||
      parsed.seq_len <= 0 || parsed.n_heads <= 0 || parsed.n_kv_heads <= 0 ||
      parsed.head_size <= 0 || parsed.sliding_window <= 0 ||
      parsed.query_pre_attn_scalar <= 0.0F ||
      parsed.ffn_activation_kind != FfnActivationKind::GeluPytorchTanh ||
      parsed.rms_norm_weight_kind != RmsNormWeightKind::OnePlusWeight ||
      parsed.layer_types.size() != static_cast<std::size_t>(parsed.n_layers) ||
      parsed.attn_softcap <= 0.0F || parsed.final_softcap <= 0.0F ||
      !parsed.tie_word_embeddings)
    throw std::runtime_error("unsupported dense Gemma 2 configuration");
  Gemma3DenseResolvedConfig config{
      GemmaDenseArchitecture::Gemma2,
      static_cast<std::size_t>(parsed.vocab_size),
      static_cast<std::size_t>(parsed.dim),
      static_cast<std::size_t>(parsed.hidden_dim),
      static_cast<std::size_t>(parsed.n_layers),
      static_cast<std::size_t>(parsed.seq_len),
      static_cast<std::size_t>(parsed.n_heads),
      static_cast<std::size_t>(parsed.n_kv_heads),
      static_cast<std::size_t>(parsed.head_size),
      parsed.rms_norm_eps,
      parsed.rope_freq_base,
      parsed.rope_freq_base,
      1.0F,
      1.0F,
      parsed.query_pre_attn_scalar,
      parsed.attn_softcap,
      parsed.final_softcap,
      static_cast<std::size_t>(parsed.sliding_window),
      true,
      false,
      true,
      true,
      true,
      {}};
  config.attention_kinds.reserve(parsed.layer_types.size());
  for (const auto &kind : parsed.layer_types)
    config.attention_kinds.push_back(kind == "full_attention"
                                         ? Gemma3DenseAttentionKind::Full
                                         : Gemma3DenseAttentionKind::Sliding);
  const auto hidden = static_cast<std::int64_t>(config.hidden_width);
  const auto intermediate =
      static_cast<std::int64_t>(config.intermediate_width);
  const auto query = static_cast<std::int64_t>(config.query_head_count *
                                               config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto vocabulary = static_cast<std::int64_t>(config.vocabulary_size);
  Gemma3DenseGlobalParameters global{
      weight_parameter(reader, "model.embed_tokens.weight",
                       {vocabulary, hidden}),
      parameter(reader, "model.norm.weight", {hidden})};
  std::vector<Gemma3DenseLayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    const auto prefix = "model.layers." + std::to_string(layer) + ".";
    layers.push_back(
        {parameter(reader, prefix + "input_layernorm.weight", {hidden}),
         std::nullopt, std::nullopt,
         weight_parameter(reader, prefix + "self_attn.q_proj.weight",
                          {query, hidden}),
         weight_parameter(reader, prefix + "self_attn.k_proj.weight",
                          {kv, hidden}),
         weight_parameter(reader, prefix + "self_attn.v_proj.weight",
                          {kv, hidden}),
         weight_parameter(reader, prefix + "self_attn.o_proj.weight",
                          {hidden, query}),
         parameter(reader, prefix + "post_attention_layernorm.weight",
                   {hidden}),
         parameter(reader, prefix + "pre_feedforward_layernorm.weight",
                   {hidden}),
         parameter(reader, prefix + "post_feedforward_layernorm.weight",
                   {hidden}),
         weight_parameter(reader, prefix + "mlp.gate_proj.weight",
                          {intermediate, hidden}),
         weight_parameter(reader, prefix + "mlp.up_proj.weight",
                          {intermediate, hidden}),
         weight_parameter(reader, prefix + "mlp.down_proj.weight",
                          {hidden, intermediate})});
  }
  return std::make_shared<const Gemma3DenseModelPackage>(
      Gemma3DenseModelIdentity{
          source.value("_name_or_path", std::string("gemma2")),
          {},
          reader.loaded_source_identity()},
      std::move(config), std::move(global), std::move(layers));
}

} // namespace vulformer
