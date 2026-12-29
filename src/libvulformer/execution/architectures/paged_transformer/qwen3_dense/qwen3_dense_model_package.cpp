#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#include "execution/architectures/paged_transformer/qwen3_dense/qwen3_dense_model_package.hpp"
#include "core/checked/checked.hpp"
#include "execution/model_instance/model_source_identity.hpp"
#include "execution/model_instance/packed_gguf_model_package.hpp"

#include "model/hf/hf_model.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace vulformer {
namespace {

void require_parameter(const ModelExecutionTensorBinding &binding,
                       const std::vector<std::int64_t> &shape,
                       const char *semantic_role) {
  binding.validate();
  const auto &tensor = binding.tensor();
  const auto fail = [&](const char *condition) {
    throw std::runtime_error(std::string("invalid dense Qwen parameter (") +
                             semantic_role + "): " + condition);
  };
  if (binding.role() != ModelExecutionTensorBindingRole::Parameter)
    fail("role");
  if (tensor.desc() != TensorDesc::f32(shape))
    fail("shape or dtype");
  if (tensor.place() != Place::local_cpu())
    fail("place");
  if (tensor.memory_kind() != TensorMemoryKind::HostPageable)
    fail("memory kind");
  if (!tensor.storage()->is_host_visible() ||
      !static_cast<const TensorStorage &>(*tensor.storage()).host_ptr())
    fail("host visibility");
}

void require_weight(const TransformerWeightParameter &weight, std::size_t n,
                    std::size_t k) {
  if (weight.logical_n() != n || weight.logical_k() != k)
    throw std::runtime_error("invalid dense Qwen projection geometry");
  if (!weight.is_packed() && !weight.is_bf16())
    require_parameter(
        weight.float32_binding(),
        {static_cast<std::int64_t>(n), static_cast<std::int64_t>(k)},
        "projection weight");
}

} // namespace

class Qwen3DenseModelPackage::Impl {
public:
  Impl(Qwen3DenseModelIdentity identity, Qwen3DenseResolvedConfig config,
       Qwen3DenseGlobalParameters global,
       std::vector<Qwen3DenseLayerParameters> layers,
       std::shared_ptr<const PackedGgufModelPackage> packed_source,
       ActivationStorageMode activation_storage)
      : identity(std::move(identity)), config(config),
        global(std::move(global)), layers(std::move(layers)),
        packed_source(std::move(packed_source)),
        activation_storage(activation_storage) {}
  Qwen3DenseModelIdentity identity;
  Qwen3DenseResolvedConfig config;
  Qwen3DenseGlobalParameters global;
  std::vector<Qwen3DenseLayerParameters> layers;
  std::shared_ptr<const PackedGgufModelPackage> packed_source;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
};

Qwen3DenseModelPackage::Qwen3DenseModelPackage(
    Qwen3DenseModelIdentity identity, Qwen3DenseResolvedConfig config,
    Qwen3DenseGlobalParameters global,
    std::vector<Qwen3DenseLayerParameters> layers,
    std::shared_ptr<const PackedGgufModelPackage> packed_source,
    ActivationStorageMode activation_storage) {
  const auto query_width_size =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  const auto kv_width_size =
      checked::try_multiply(config.kv_head_count, config.head_dimension);
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument("invalid dense Qwen activation storage mode");
  if (!identity.model_instance.is_valid())
    identity.model_instance = issue_model_instance_authority();
  if (config.vocabulary_size == 0 || config.hidden_width == 0 ||
      config.intermediate_width == 0 || config.layer_count == 0 ||
      config.maximum_sequence_length == 0 || config.query_head_count == 0 ||
      config.kv_head_count == 0 || config.head_dimension == 0 ||
      config.head_dimension % 2 != 0 ||
      config.query_head_count < config.kv_head_count ||
      config.query_head_count % config.kv_head_count != 0 ||
      !query_width_size || !kv_width_size ||
      !std::isfinite(config.rms_norm_epsilon) ||
      config.rms_norm_epsilon <= 0.0f || !std::isfinite(config.rope_theta) ||
      config.rope_theta <= 0.0f ||
      config.rotary_dimension != config.head_dimension ||
      config.rope_scaling_factor != 1.0f || config.rope_type != "default" ||
      config.activation != "silu" || config.sliding_attention ||
      config.mlp_bias ||
      (config.architecture == DenseQwenArchitecture::Qwen2
           ? (config.qk_norm || !config.query_key_value_bias ||
              config.output_bias)
           : !config.qk_norm) ||
      layers.size() != config.layer_count)
    throw std::runtime_error("unsupported dense Qwen identity/configuration");
  const auto hidden = static_cast<std::int64_t>(config.hidden_width);
  const auto query_width = static_cast<std::int64_t>(query_width_size.value());
  const auto kv_width = static_cast<std::int64_t>(kv_width_size.value());
  const auto head = static_cast<std::int64_t>(config.head_dimension);
  require_weight(global.token_embedding, config.vocabulary_size,
                 config.hidden_width);
  require_parameter(global.final_norm_weight, {hidden}, "final norm");
  require_weight(global.lm_head, config.vocabulary_size, config.hidden_width);
  const bool same_embedding =
      global.token_embedding.same_source(global.lm_head);
  if (same_embedding != config.tied_embeddings)
    throw std::runtime_error("dense Qwen output embedding ownership mismatch");
  const auto require_bias = [&](const ModelExecutionTensorBinding &binding,
                                std::vector<std::int64_t> shape, bool present) {
    if (present)
      require_parameter(binding, shape, "attention bias");
    else if (binding.tensor().is_valid())
      throw std::runtime_error("unexpected dense Qwen attention bias");
  };
  for (const auto &layer : layers) {
    require_parameter(layer.input_norm_weight, {hidden}, "input norm");
    if (config.qk_norm) {
      require_parameter(layer.query_norm_weight, {head}, "query norm");
      require_parameter(layer.key_norm_weight, {head}, "key norm");
    } else if (layer.query_norm_weight.tensor().is_valid() ||
               layer.key_norm_weight.tensor().is_valid()) {
      throw std::runtime_error("unexpected dense Qwen query/key norm");
    }
    require_weight(layer.query_weight, static_cast<std::size_t>(query_width),
                   config.hidden_width);
    require_bias(layer.query_bias, {query_width}, config.query_key_value_bias);
    require_weight(layer.key_weight, static_cast<std::size_t>(kv_width),
                   config.hidden_width);
    require_bias(layer.key_bias, {kv_width}, config.query_key_value_bias);
    require_weight(layer.value_weight, static_cast<std::size_t>(kv_width),
                   config.hidden_width);
    require_bias(layer.value_bias, {kv_width}, config.query_key_value_bias);
    require_weight(layer.output_weight, config.hidden_width,
                   static_cast<std::size_t>(query_width));
    require_bias(layer.output_bias, {hidden}, config.output_bias);
    require_parameter(layer.post_attention_norm_weight, {hidden},
                      "post-attention norm");
    require_weight(layer.gate_weight, config.intermediate_width,
                   config.hidden_width);
    require_weight(layer.up_weight, config.intermediate_width,
                   config.hidden_width);
    require_weight(layer.down_weight, config.hidden_width,
                   config.intermediate_width);
  }
  impl_ = std::make_unique<Impl>(std::move(identity), config, std::move(global),
                                 std::move(layers), std::move(packed_source),
                                 activation_storage);
}

Qwen3DenseModelPackage::~Qwen3DenseModelPackage() = default;
const Qwen3DenseModelIdentity &
Qwen3DenseModelPackage::identity() const noexcept {
  return impl_->identity;
}
const Qwen3DenseResolvedConfig &
Qwen3DenseModelPackage::config() const noexcept {
  return impl_->config;
}
const Qwen3DenseGlobalParameters &
Qwen3DenseModelPackage::global() const noexcept {
  return impl_->global;
}
const Qwen3DenseLayerParameters &
Qwen3DenseModelPackage::layer(std::size_t index) const {
  if (index >= impl_->layers.size())
    throw std::out_of_range("dense Qwen layer index");
  return impl_->layers[index];
}
const std::shared_ptr<const PackedGgufModelPackage> &
Qwen3DenseModelPackage::packed_source() const noexcept {
  return impl_->packed_source;
}
ActivationStorageMode
Qwen3DenseModelPackage::activation_storage() const noexcept {
  return impl_->activation_storage;
}

std::shared_ptr<const Qwen3DenseModelPackage>
make_qwen3_dense_activation_storage_package(
    const Qwen3DenseModelPackage &source, ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument("invalid dense Qwen activation storage mode");
  std::vector<Qwen3DenseLayerParameters> layers;
  layers.reserve(source.config().layer_count);
  for (std::size_t layer = 0; layer < source.config().layer_count; ++layer)
    layers.push_back(source.layer(layer));
  auto identity = source.identity();
  identity.model_instance = issue_model_instance_authority();
  return std::make_shared<const Qwen3DenseModelPackage>(
      std::move(identity), source.config(), source.global(), std::move(layers),
      source.packed_source(), mode);
}

TransformerExecutionConfig
common_qwen3_dense_execution_config(const Qwen3DenseModelPackage &package) {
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
  config.rope_theta = source.rope_theta;
  config.tied_embeddings = source.tied_embeddings;
  config.rotary_dimension = source.rotary_dimension;
  config.rope_scaling_factor = source.rope_scaling_factor;
  config.rope_type = source.rope_type;
  config.activation = source.activation;
  config.sliding_attention = source.sliding_attention;
  config.attention_bias = source.query_key_value_bias;
  config.mlp_bias = source.mlp_bias;
  config.split_half_rope =
      source.rotary_layout == DenseQwenRotaryLayout::SplitHalf;
  config.uses_rope = TransformerLayerSchedule::all_rope(source.layer_count);
  config.qk_norm = source.qk_norm;
  config.output_bias = source.output_bias;
  return config;
}

std::shared_ptr<const DenseTransformerExecutionModel>
adapt_qwen3_dense_for_common_execution(
    std::shared_ptr<const Qwen3DenseModelPackage> package) {
  if (!package)
    throw std::invalid_argument("dense Qwen execution adapter package is absent");
  const auto &source = package->config();
  auto config = common_qwen3_dense_execution_config(*package);
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(source.layer_count);
  for (std::size_t index = 0; index < source.layer_count; ++index) {
    const auto &layer = package->layer(index);
    layers.push_back({layer.input_norm_weight, layer.query_weight,
                      layer.key_weight, layer.value_weight, layer.output_weight,
                      layer.post_attention_norm_weight, layer.gate_weight,
                      layer.up_weight, layer.down_weight,
                      layer.query_norm_weight, layer.key_norm_weight,
                      layer.query_bias, layer.key_bias, layer.value_bias,
                      layer.output_bias});
  }
  const auto &global = package->global();
  return std::make_shared<const DenseTransformerExecutionModel>(
      package->identity().model_instance, std::move(config),
      TransformerGlobalParameters{global.token_embedding,
                                  global.final_norm_weight, global.lm_head},
      std::move(layers), package->packed_source(),
      std::shared_ptr<const void>(package, package.get()),
      std::shared_ptr<const TransformerPackedExpertAuthority>{},
      package->activation_storage());
}

// Provider selection adds physical policy to the same immutable source model.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_qwen3_dense_for_common_vulkan(
    std::shared_ptr<const Qwen3DenseModelPackage> package) {
  auto model = adapt_qwen3_dense_for_common_execution(package);
  return adapt_dense_transformer_execution_for_common_vulkan(
      std::move(model), std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

namespace {

std::size_t resolved_size(const nlohmann::json &config, const char *key) {
  if (!config.contains(key) || !config.at(key).is_number_integer())
    throw std::runtime_error(
        std::string("dense Qwen config field is invalid: ") + key);
  const auto &value = config.at(key);
  std::uint64_t resolved = 0;
  if (value.is_number_unsigned()) {
    resolved = value.get<std::uint64_t>();
  } else {
    const auto signed_value = value.get<std::int64_t>();
    if (signed_value <= 0)
      throw std::runtime_error(
          std::string("dense Qwen config field is unsupported: ") + key);
    resolved = static_cast<std::uint64_t>(signed_value);
  }
  const auto narrowed = checked::try_narrow<std::size_t>(resolved);
  if (!resolved || !narrowed)
    throw std::runtime_error(
        std::string("dense Qwen config field is unsupported: ") + key);
  return narrowed.value();
}

ModelExecutionTensorBinding hf_parameter(HFModel &reader,
                                         const std::string &name,
                                         const std::vector<std::int64_t> &shape,
                                         bool optional = false) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info)) {
    if (optional)
      return {};
    throw std::runtime_error("missing dense Qwen tensor: " + name);
  }
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (info.shape != expected ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16"))
    throw std::runtime_error("unsupported dense Qwen tensor shape or dtype: " +
                             name);
  std::size_t elements = 1;
  for (const auto dimension : expected) {
    const auto product = checked::try_multiply(elements, dimension);
    if (!dimension || !product)
      throw std::runtime_error("dense Qwen tensor shape overflows: " + name);
    elements = product.value();
  }
  std::vector<std::uint8_t> raw;
  if (!reader.read_tensor_data(name, raw))
    throw std::runtime_error("unreadable dense Qwen tensor: " + name);
  const auto bytes_per_element = info.dtype == "F32" ? 4U : 2U;
  const auto expected_bytes = checked::try_multiply(
      elements, static_cast<std::size_t>(bytes_per_element));
  if (!expected_bytes || raw.size() != expected_bytes.value())
    throw std::runtime_error("dense Qwen tensor byte extent mismatch: " + name);
  const auto values = HFModel::to_float32(raw, info.dtype);
  if (values.size() != elements)
    throw std::runtime_error("dense Qwen tensor conversion failed: " + name);
  const auto desc = TensorDesc::f32(shape);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), values.data(), desc.byte_size);
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

TransformerWeightParameter hf_weight(HFModel &reader, const std::string &name,
                                     const std::vector<std::int64_t> &shape) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw std::runtime_error("missing dense Qwen tensor: " + name);
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (expected.size() != 2 || info.shape != expected ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16"))
    throw std::runtime_error("unsupported dense Qwen tensor shape or dtype: " +
                             name);
  const auto elements = checked::try_multiply(expected[0], expected[1]);
  if (!expected[0] || !expected[1] || !elements)
    throw std::runtime_error("dense Qwen tensor shape overflows: " + name);
  std::vector<std::uint8_t> raw;
  if (!reader.read_tensor_data(name, raw))
    throw std::runtime_error("unreadable dense Qwen tensor: " + name);
  const auto bytes_per_element = info.dtype == "F32" ? 4U : 2U;
  const auto expected_bytes = checked::try_multiply(
      elements.value(), static_cast<std::size_t>(bytes_per_element));
  if (!expected_bytes || raw.size() != expected_bytes.value())
    throw std::runtime_error("dense Qwen tensor byte extent mismatch: " + name);
  if (info.dtype == "BF16")
    return TransformerWeightParameter(TransformerBf16WeightBinding(
        std::make_shared<const std::vector<std::uint8_t>>(std::move(raw)), name,
        expected[0], expected[1]));
  const auto values = HFModel::to_float32(raw, info.dtype);
  if (values.size() != elements.value())
    throw std::runtime_error("dense Qwen tensor conversion failed: " + name);
  const auto desc = TensorDesc::f32(shape);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), values.data(), desc.byte_size);
  return TransformerWeightParameter(ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name));
}

Qwen3DenseLayerParameters
load_hf_layer(HFModel &reader, std::size_t layer,
              const Qwen3DenseResolvedConfig &config,
              const std::string &body_root) {
  const auto prefix = body_root + "layers." + std::to_string(layer) + ".";
  const auto hidden = static_cast<std::int64_t>(config.hidden_width);
  const auto intermediate =
      static_cast<std::int64_t>(config.intermediate_width);
  const auto query = static_cast<std::int64_t>(config.query_head_count *
                                               config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto head = static_cast<std::int64_t>(config.head_dimension);
  return {
      hf_parameter(reader, prefix + "input_layernorm.weight", {hidden}),
      hf_parameter(reader, prefix + "self_attn.q_norm.weight", {head},
                   !config.qk_norm),
      hf_parameter(reader, prefix + "self_attn.k_norm.weight", {head},
                   !config.qk_norm),
      hf_weight(reader, prefix + "self_attn.q_proj.weight", {query, hidden}),
      hf_parameter(reader, prefix + "self_attn.q_proj.bias", {query},
                   !config.query_key_value_bias),
      hf_weight(reader, prefix + "self_attn.k_proj.weight", {kv, hidden}),
      hf_parameter(reader, prefix + "self_attn.k_proj.bias", {kv},
                   !config.query_key_value_bias),
      hf_weight(reader, prefix + "self_attn.v_proj.weight", {kv, hidden}),
      hf_parameter(reader, prefix + "self_attn.v_proj.bias", {kv},
                   !config.query_key_value_bias),
      hf_weight(reader, prefix + "self_attn.o_proj.weight", {hidden, query}),
      hf_parameter(reader, prefix + "self_attn.o_proj.bias", {hidden},
                   !config.output_bias),
      hf_parameter(reader, prefix + "post_attention_layernorm.weight",
                   {hidden}),
      hf_weight(reader, prefix + "mlp.gate_proj.weight",
                {intermediate, hidden}),
      hf_weight(reader, prefix + "mlp.up_proj.weight", {intermediate, hidden}),
      hf_weight(reader, prefix + "mlp.down_proj.weight",
                {hidden, intermediate})};
}

} // namespace

std::shared_ptr<const Qwen3DenseModelPackage>
load_r5_1_qwen3_dense_model_package(const std::string &model_directory) {
  HFModel reader;
  reader.load_config(model_directory);
  reader.load_tensor_metadata(model_directory);
  const auto &source = reader.get_config();
  if (source.contains("rope_parameters") &&
      !source.at("rope_parameters").is_null() &&
      !source.at("rope_parameters").is_object())
    throw std::runtime_error("unsupported dense Qwen 3 RoPE parameters");
  const auto rope = source.contains("rope_parameters") &&
                            source.at("rope_parameters").is_object()
                        ? source.at("rope_parameters")
                        : nlohmann::json::object();
  const auto rope_type = rope.value("rope_type", std::string("default"));
  const auto model_type = source.value("model_type", std::string());
  const auto architecture = model_type == "qwen2"
                                ? DenseQwenArchitecture::Qwen2
                                : DenseQwenArchitecture::Qwen3;
  if ((model_type != "qwen2" && model_type != "qwen3") ||
      source.value("hidden_act", "") != "silu" ||
      source.value("use_sliding_window", false) || rope_type != "default" ||
      rope.value("factor", 1.0F) != 1.0F ||
      (source.contains("rope_scaling") && !source.at("rope_scaling").is_null()))
    throw std::runtime_error("unsupported dense Qwen configuration");
  Qwen3DenseResolvedConfig config;
  config.architecture = architecture;
  config.vocabulary_size = resolved_size(source, "vocab_size");
  config.hidden_width = resolved_size(source, "hidden_size");
  config.intermediate_width = resolved_size(source, "intermediate_size");
  config.layer_count = resolved_size(source, "num_hidden_layers");
  config.maximum_sequence_length =
      resolved_size(source, "max_position_embeddings");
  config.query_head_count = resolved_size(source, "num_attention_heads");
  config.kv_head_count = resolved_size(source, "num_key_value_heads");
  if (source.contains("head_dim"))
    config.head_dimension = resolved_size(source, "head_dim");
  else {
    if (config.hidden_width % config.query_head_count != 0)
      throw std::runtime_error("unsupported dense Qwen attention geometry");
    config.head_dimension = config.hidden_width / config.query_head_count;
  }
  config.rms_norm_epsilon = source.value("rms_norm_eps", 0.0F);
  config.rope_theta =
      rope.value("rope_theta", source.value("rope_theta", 0.0F));
  config.tied_embeddings = source.value("tie_word_embeddings", false);
  config.query_key_value_bias = source.value("attention_bias", false);
  config.output_bias = architecture == DenseQwenArchitecture::Qwen3
                           ? config.query_key_value_bias
                           : false;
  config.rotary_dimension = config.head_dimension;
  config.rope_scaling_factor = 1.0F;
  config.rope_type = "default";
  config.activation = "silu";
  config.sliding_attention = false;
  config.mlp_bias = source.value("mlp_bias", false);
  config.qk_norm = architecture == DenseQwenArchitecture::Qwen3;
  config.rotary_layout = DenseQwenRotaryLayout::SplitHalf;
  if (config.query_head_count < config.kv_head_count ||
      config.query_head_count % config.kv_head_count != 0)
    throw std::runtime_error("unsupported dense Qwen 3 attention geometry");
  const auto hidden = static_cast<std::int64_t>(config.hidden_width);
  const auto vocabulary = static_cast<std::int64_t>(config.vocabulary_size);
  // AutoModel exports the body at the archive root; AutoModelForCausalLM
  // retains the model. namespace. Select one complete body schema once,
  // rather than searching aliases independently for each parameter.
  HFModel::TensorInfo embedding_info;
  const std::string body_root = reader.get_tensor_info("model.embed_tokens.weight", embedding_info)
                                    ? "model." : "";
  auto token = hf_weight(reader, body_root + "embed_tokens.weight", {vocabulary, hidden});
  auto final_norm = hf_parameter(reader, body_root + "norm.weight", {hidden});
  auto lm_head = config.tied_embeddings ? token
                                        : hf_weight(reader, "lm_head.weight",
                                                    {vocabulary, hidden});
  Qwen3DenseGlobalParameters global{std::move(token), std::move(final_norm),
                                    std::move(lm_head)};
  std::vector<Qwen3DenseLayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    layers.push_back(load_hf_layer(reader, layer, config, body_root));
  return std::make_shared<const Qwen3DenseModelPackage>(
      Qwen3DenseModelIdentity{source.value("_name_or_path", model_type),
                              reader.loaded_source_identity()},
      config, std::move(global), std::move(layers));
}

} // namespace vulformer
