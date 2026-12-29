#include "execution/architectures/paged_transformer/qwen3_moe/qwen3_moe_model_package.hpp"
#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"

#include "model/hf/hf_config_utils.hpp"
#include "model/hf/hf_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace vulformer {
namespace {

constexpr double two_pi = 6.283185307179586476925286766559;

const nlohmann::json *selected_rope_parameters(const nlohmann::json &source) {
  for (const auto *key : {"rope_parameters", "rope_scaling"}) {
    const auto found = source.find(key);
    if (found == source.end() || found->is_null())
      continue;
    if (!found->is_object())
      throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
    return &*found;
  }
  return nullptr;
}

void validate_qwen3_moe_yarn_source(const nlohmann::json &source) {
  const auto *rope = selected_rope_parameters(source);
  if (!rope)
    return;
  const auto type = rope->find("rope_type");
  const auto legacy_type = rope->find("type");
  const auto *selected_type =
      type != rope->end()
          ? &*type
          : (legacy_type != rope->end() ? &*legacy_type : nullptr);
  if (!selected_type)
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  if (!selected_type->is_string())
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  if (selected_type->get_ref<const std::string &>() != "yarn")
    return;

  const auto require_number = [&](const char *key) {
    const auto found = rope->find(key);
    if (found == rope->end() || found->is_null() || !found->is_number())
      throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  };
  require_number("factor");
  const auto original = rope->find("original_max_position_embeddings");
  if (original == rope->end() || original->is_null() ||
      (!original->is_number_integer() && !original->is_number_unsigned()))
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  try {
    const auto value = original->get<std::int64_t>();
    if (value <= 0 || value > std::numeric_limits<int>::max())
      throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  } catch (const Qwen3MoeInvalid &) {
    throw;
  } catch (const std::exception &) {
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  }

  const auto validate_optional_number = [&](const char *key) {
    const auto found = rope->find(key);
    if (found != rope->end() && !found->is_null() && !found->is_number())
      throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  };
  for (const auto *key : {"attention_factor", "beta_fast", "beta_slow",
                          "mscale", "mscale_all_dim"})
    validate_optional_number(key);

  const auto top_level_theta = source.find("rope_theta");
  if (top_level_theta != source.end() &&
      (top_level_theta->is_null() || !top_level_theta->is_number()))
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  const auto nested_theta = rope->find("rope_theta");
  if (nested_theta != rope->end() &&
      (nested_theta->is_null() || !nested_theta->is_number()))
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  const auto truncate = rope->find("truncate");
  if (truncate != rope->end() && !truncate->is_boolean())
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
}

void require_parameter(const ModelExecutionTensorBinding &binding,
                       const std::vector<std::int64_t> &shape) {
  binding.validate();
  const auto &tensor = binding.tensor();
  if (binding.role() != ModelExecutionTensorBindingRole::Parameter ||
      tensor.desc() != TensorDesc::f32(shape) ||
      tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !tensor.storage()->is_host_visible() || !tensor.storage()->host_ptr())
    throw std::runtime_error("invalid immutable Qwen3 MoE parameter");
}

ModelExecutionTensorBinding parameter(HFModel &reader, const std::string &name,
                                      std::vector<std::int64_t> shape) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw std::runtime_error("missing Qwen3 MoE tensor: " + name);
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (info.shape != expected ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16"))
    throw std::runtime_error("unsupported Qwen3 MoE tensor shape or dtype: " +
                             name);
  std::vector<std::uint8_t> bytes;
  if (!reader.read_tensor_data(name, bytes))
    throw std::runtime_error("unreadable Qwen3 MoE tensor: " + name);
  const auto values = HFModel::to_float32(bytes, info.dtype);
  const auto desc = TensorDesc::f32(std::move(shape));
  if (values.size() != desc.element_count)
    throw std::runtime_error("Qwen3 MoE tensor byte extent mismatch: " + name);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::memcpy(storage->host_ptr(), values.data(), desc.byte_size);
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

Qwen3MoeLayerParameters load_layer(HFModel &reader, std::size_t layer,
                                   const Qwen3MoeResolvedConfig &config) {
  const auto prefix = "model.layers." + std::to_string(layer) + ".";
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto f = static_cast<std::int64_t>(config.intermediate_width);
  const auto q = static_cast<std::int64_t>(config.query_head_count *
                                           config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto d = static_cast<std::int64_t>(config.head_dimension);
  const auto e = static_cast<std::int64_t>(config.expert_count);
  Qwen3MoeLayerParameters result{
      parameter(reader, prefix + "input_layernorm.weight", {h}),
      parameter(reader, prefix + "self_attn.q_norm.weight", {d}),
      parameter(reader, prefix + "self_attn.k_norm.weight", {d}),
      parameter(reader, prefix + "self_attn.q_proj.weight", {q, h}),
      parameter(reader, prefix + "self_attn.q_proj.bias", {q}),
      parameter(reader, prefix + "self_attn.k_proj.weight", {kv, h}),
      parameter(reader, prefix + "self_attn.k_proj.bias", {kv}),
      parameter(reader, prefix + "self_attn.v_proj.weight", {kv, h}),
      parameter(reader, prefix + "self_attn.v_proj.bias", {kv}),
      parameter(reader, prefix + "self_attn.o_proj.weight", {h, q}),
      parameter(reader, prefix + "self_attn.o_proj.bias", {h}),
      parameter(reader, prefix + "post_attention_layernorm.weight", {h}),
      parameter(reader, prefix + "mlp.gate.weight", {e, h}),
      {}};
  result.experts.reserve(config.expert_count);
  for (std::size_t expert = 0; expert < config.expert_count; ++expert) {
    const auto p = prefix + "mlp.experts." + std::to_string(expert) + ".";
    result.experts.push_back({parameter(reader, p + "gate_proj.weight", {f, h}),
                              parameter(reader, p + "down_proj.weight", {h, f}),
                              parameter(reader, p + "up_proj.weight", {f, h})});
  }
  return result;
}

} // namespace

Qwen3MoeYarnConfig resolve_qwen3_moe_yarn_config(
    float theta, float factor, std::size_t original_sequence_length,
    float beta_fast, float beta_slow, float attention_factor,
    bool truncate_correction_range, std::size_t rotary_dimension) {
  if (!std::isfinite(theta) || theta <= 0.0f || theta == 1.0f ||
      !std::isfinite(factor) || factor <= 0.0f || !original_sequence_length ||
      !std::isfinite(beta_fast) || beta_fast <= 0.0f ||
      !std::isfinite(beta_slow) || beta_slow <= 0.0f ||
      !std::isfinite(attention_factor) || attention_factor <= 0.0f ||
      !rotary_dimension || rotary_dimension % 2)
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");

  const double dimension = static_cast<double>(rotary_dimension);
  const auto correction_dimension = [&](float rotations) {
    const double ratio = static_cast<double>(original_sequence_length) /
                         (static_cast<double>(rotations) * two_pi);
    if (!(ratio > 0.0))
      throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN correction range");
    return dimension * std::log(ratio) /
           (2.0 * std::log(static_cast<double>(theta)));
  };
  double low = correction_dimension(beta_fast);
  double high = correction_dimension(beta_slow);
  if (truncate_correction_range) {
    low = std::floor(low);
    high = std::ceil(high);
  }
  low = std::max(low, 0.0);
  high = std::min(high, dimension - 1.0);
  if (low == high)
    high += 0.001;
  if (!std::isfinite(low) || !std::isfinite(high))
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN correction range");

  Qwen3MoeYarnConfig result{theta, factor, attention_factor, {}};
  result.inverse_frequencies.reserve(rotary_dimension / 2);
  for (std::size_t pair = 0; pair < rotary_dimension / 2; ++pair) {
    const double extrapolated = std::pow(
        static_cast<double>(theta), -static_cast<double>(pair * 2) / dimension);
    const double ramp =
        std::clamp((static_cast<double>(pair) - low) / (high - low), 0.0, 1.0);
    const double frequency =
        extrapolated * (1.0 - ramp) + (extrapolated / factor) * ramp;
    if (!std::isfinite(frequency) || !(frequency > 0.0))
      throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN frequency");
    result.inverse_frequencies.push_back(static_cast<float>(frequency));
  }
  return result;
}

class Qwen3MoeModelPackage::Impl {
public:
  Impl(Qwen3MoeModelIdentity identity, Qwen3MoeResolvedConfig config,
       Qwen3MoeGlobalParameters global,
       std::vector<Qwen3MoeLayerParameters> layers,
       ActivationStorageMode activation_storage)
      : identity(std::move(identity)), config(config),
        global(std::move(global)), layers(std::move(layers)),
        activation_storage(activation_storage) {}
  Qwen3MoeModelIdentity identity;
  Qwen3MoeResolvedConfig config;
  Qwen3MoeGlobalParameters global;
  std::vector<Qwen3MoeLayerParameters> layers;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
};

Qwen3MoeModelPackage::Qwen3MoeModelPackage(
    Qwen3MoeModelIdentity identity, Qwen3MoeResolvedConfig config,
    Qwen3MoeGlobalParameters global,
    std::vector<Qwen3MoeLayerParameters> layers,
    ActivationStorageMode activation_storage) {
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument("invalid Qwen3 MoE activation storage mode");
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
      config.intermediate_width > int64_max || !config.expert_count ||
      !config.active_expert_count ||
      config.active_expert_count > config.expert_count ||
      config.shared_expert_intermediate_width ||
      config.decoder_sparse_step != 1 || !config.mlp_only_layers.empty() ||
      !std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0 ||
      config.yarn.inverse_frequencies.size() != config.head_dimension / 2 ||
      !std::isfinite(config.yarn.theta) || config.yarn.theta <= 0.0f ||
      !std::isfinite(config.yarn.factor) || config.yarn.factor < 1.0f ||
      !std::isfinite(config.yarn.attention_factor) ||
      config.yarn.attention_factor <= 0 ||
      !std::all_of(
          config.yarn.inverse_frequencies.begin(),
          config.yarn.inverse_frequencies.end(),
          [](float value) { return std::isfinite(value) && value > 0.0f; }) ||
      !config.attention_bias || !config.tied_embeddings ||
      layers.size() != config.layer_count)
    throw std::runtime_error("unsupported Qwen3 MoE identity/configuration");
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto f = static_cast<std::int64_t>(config.intermediate_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  const auto q = static_cast<std::int64_t>(config.query_head_count *
                                           config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto d = static_cast<std::int64_t>(config.head_dimension);
  require_parameter(global.token_embedding, {v, h});
  require_parameter(global.final_norm_weight, {h});
  for (const auto &layer : layers) {
    require_parameter(layer.input_norm_weight, {h});
    require_parameter(layer.query_norm_weight, {d});
    require_parameter(layer.key_norm_weight, {d});
    require_parameter(layer.query_weight, {q, h});
    require_parameter(layer.query_bias, {q});
    require_parameter(layer.key_weight, {kv, h});
    require_parameter(layer.key_bias, {kv});
    require_parameter(layer.value_weight, {kv, h});
    require_parameter(layer.value_bias, {kv});
    require_parameter(layer.output_weight, {h, q});
    require_parameter(layer.output_bias, {h});
    require_parameter(layer.post_attention_norm_weight, {h});
    require_parameter(layer.router_weight,
                      {static_cast<std::int64_t>(config.expert_count), h});
    if (layer.experts.size() != config.expert_count)
      throw std::runtime_error("Qwen3 MoE expert inventory mismatch");
    for (const auto &expert : layer.experts) {
      require_parameter(expert.gate_weight, {f, h});
      require_parameter(expert.down_weight, {h, f});
      require_parameter(expert.up_weight, {f, h});
    }
  }
  impl_ = std::make_unique<Impl>(std::move(identity), config, std::move(global),
                                 std::move(layers), activation_storage);
}

Qwen3MoeModelPackage::~Qwen3MoeModelPackage() = default;
const Qwen3MoeModelIdentity &Qwen3MoeModelPackage::identity() const noexcept {
  return impl_->identity;
}
const Qwen3MoeResolvedConfig &Qwen3MoeModelPackage::config() const noexcept {
  return impl_->config;
}
const Qwen3MoeGlobalParameters &Qwen3MoeModelPackage::global() const noexcept {
  return impl_->global;
}
const Qwen3MoeLayerParameters &
Qwen3MoeModelPackage::layer(std::size_t index) const {
  if (index >= impl_->layers.size())
    throw std::out_of_range("Qwen3 MoE layer index");
  return impl_->layers[index];
}
ActivationStorageMode
Qwen3MoeModelPackage::activation_storage() const noexcept {
  return impl_->activation_storage;
}

std::shared_ptr<const Qwen3MoeModelPackage>
make_qwen3_moe_activation_storage_package(const Qwen3MoeModelPackage &source,
                                          ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument("invalid Qwen3 MoE activation storage mode");
  auto identity = source.identity();
  identity.model_instance = issue_model_instance_authority();
  std::vector<Qwen3MoeLayerParameters> layers;
  layers.reserve(source.config().layer_count);
  for (std::size_t layer = 0; layer < source.config().layer_count; ++layer)
    layers.push_back(source.layer(layer));
  return std::make_shared<const Qwen3MoeModelPackage>(
      std::move(identity), source.config(), source.global(), std::move(layers),
      mode);
}

std::shared_ptr<const Qwen3MoeModelPackage>
load_r7_1_qwen3_moe_model_package(const std::string &model_directory) {
  HFModel reader;
  if (!reader.load_config(model_directory) ||
      !reader.load_tensor_metadata(model_directory))
    throw std::runtime_error("Qwen3 MoE model is incomplete");
  const auto &source = reader.get_config();
  validate_qwen3_moe_yarn_source(source);
  const auto parsed = parse_hf_config(source);
  if (!parsed.is_qwen3_moe ||
      parsed.ffn_activation_kind != FfnActivationKind::Silu ||
      !parsed.has_qkv_bias || parsed.attn_softcap != 0.0f ||
      parsed.final_softcap != 0.0f || parsed.rope_scaling_type != "yarn" ||
      parsed.dim <= 0 || parsed.hidden_dim <= 0 || parsed.n_layers <= 0 ||
      parsed.seq_len <= 0 || parsed.n_heads <= 0 || parsed.n_kv_heads <= 0 ||
      parsed.head_size <= 0 || parsed.vocab_size <= 0 ||
      parsed.n_experts <= 0 || parsed.n_experts_active <= 0 ||
      parsed.shared_expert_intermediate_dim < 0 || !parsed.tie_word_embeddings)
    throw std::runtime_error("unsupported Qwen3 MoE configuration");
  if (parsed.rope_scaling_orig_max_pos <= 0)
    throw Qwen3MoeInvalid("invalid Qwen3 MoE YaRN configuration");
  std::size_t decoder_sparse_step = 1;
  if (source.contains("decoder_sparse_step")) {
    const auto &value = source.at("decoder_sparse_step");
    if ((!value.is_number_unsigned() && !value.is_number_integer()) ||
        value.get<std::int64_t>() <= 0)
      throw std::runtime_error("invalid Qwen3 MoE decoder_sparse_step");
    decoder_sparse_step = value.get<std::size_t>();
  }
  std::vector<std::size_t> mlp_only_layers;
  if (source.contains("mlp_only_layers")) {
    const auto &value = source.at("mlp_only_layers");
    if (!value.is_array())
      throw std::runtime_error("invalid Qwen3 MoE mlp_only_layers");
    for (const auto &item : value) {
      if (!item.is_number_unsigned() ||
          item.get<std::size_t>() >= static_cast<std::size_t>(parsed.n_layers))
        throw std::runtime_error("invalid Qwen3 MoE mlp_only_layers");
      mlp_only_layers.push_back(item.get<std::size_t>());
    }
  }
  if (decoder_sparse_step != 1)
    throw Qwen3MoeUnsupported(
        "Qwen3 MoE decoder_sparse_step other than 1 is unsupported");
  if (!mlp_only_layers.empty())
    throw Qwen3MoeUnsupported("Qwen3 MoE mlp_only_layers are unsupported");
  for (std::size_t layer = 0; layer < static_cast<std::size_t>(parsed.n_layers);
       ++layer) {
    const auto prefix =
        "model.layers." + std::to_string(layer) + ".mlp.shared_expert";
    if (reader.contains_tensor_prefix(prefix))
      throw Qwen3MoeUnsupported(
          "Qwen3 MoE shared-expert tensors are unsupported");
  }
  Qwen3MoeResolvedConfig config;
  config.vocabulary_size = static_cast<std::size_t>(parsed.vocab_size);
  config.hidden_width = static_cast<std::size_t>(parsed.dim);
  config.intermediate_width = static_cast<std::size_t>(parsed.hidden_dim);
  config.shared_expert_intermediate_width = 0;
  config.layer_count = static_cast<std::size_t>(parsed.n_layers);
  config.maximum_sequence_length = static_cast<std::size_t>(parsed.seq_len);
  config.query_head_count = static_cast<std::size_t>(parsed.n_heads);
  config.kv_head_count = static_cast<std::size_t>(parsed.n_kv_heads);
  config.head_dimension = static_cast<std::size_t>(parsed.head_size);
  config.rms_norm_epsilon = parsed.rms_norm_eps;
  config.yarn = resolve_qwen3_moe_yarn_config(
      parsed.rope_freq_base, parsed.rope_scaling_factor,
      static_cast<std::size_t>(parsed.rope_scaling_orig_max_pos),
      parsed.rope_scaling_beta_fast, parsed.rope_scaling_beta_slow,
      parsed.rope_scaling_mscale, parsed.rope_scaling_truncate,
      config.head_dimension);
  config.expert_count = static_cast<std::size_t>(parsed.n_experts);
  config.active_expert_count =
      static_cast<std::size_t>(parsed.n_experts_active);
  config.decoder_sparse_step = decoder_sparse_step;
  config.mlp_only_layers = std::move(mlp_only_layers);
  config.normalize_topk_probabilities = parsed.norm_topk_prob;
  config.attention_bias = parsed.has_qkv_bias;
  config.tied_embeddings = parsed.tie_word_embeddings;
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  Qwen3MoeGlobalParameters global{
      parameter(reader, "model.embed_tokens.weight", {v, h}),
      parameter(reader, "model.norm.weight", {h})};
  std::vector<Qwen3MoeLayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    layers.push_back(load_layer(reader, layer, config));
  return std::make_shared<const Qwen3MoeModelPackage>(
      Qwen3MoeModelIdentity{
          source.value("_name_or_path",
                       source.value("model_type", std::string("qwen3_moe"))),
          {},
          reader.loaded_source_identity()},
      std::move(config), std::move(global), std::move(layers));
}

TransformerExecutionConfig
common_qwen3_moe_execution_config(const Qwen3MoeModelPackage &package) {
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
  config.rope_theta = source.yarn.theta;
  config.rotary_dimension = source.head_dimension;
  config.rope_scaling_factor = source.yarn.factor;
  config.rope_type = "yarn";
  config.activation = "silu";
  config.attention_bias = source.attention_bias;
  config.output_bias = true;
  config.tied_embeddings = source.tied_embeddings;
  config.split_half_rope = true;
  config.uses_rope = TransformerLayerSchedule::all_rope(source.layer_count);
  config.qk_norm = true;
  config.feed_forward_composition =
      TransformerFeedForwardComposition::RoutedExpertsOnly;
  config.expert_count = source.expert_count;
  config.active_expert_count = source.active_expert_count;
  config.normalize_topk_probabilities = source.normalize_topk_probabilities;
  config.cpu_expert_contribution_order =
      CpuExpertContributionOrder::SelectedSlot;
  config.rope_inverse_frequencies = source.yarn.inverse_frequencies;
  config.rope_magnitude = source.yarn.attention_factor;

  return config;
}

std::shared_ptr<const DenseTransformerExecutionModel>
adapt_qwen3_moe_for_common_execution(
    std::shared_ptr<const Qwen3MoeModelPackage> package) {
  if (!package)
    throw std::invalid_argument("Qwen3 MoE execution adapter package is null");
  const auto &source = package->config();
  auto config = common_qwen3_moe_execution_config(*package);
  // The package owns each original expert matrix. Retain those immutable
  // views through the common inventory instead of joining full F32 payloads.
  std::vector<TransformerRetainedExpertAuthority::Layer> experts;
  experts.reserve(source.layer_count);
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(source.layer_count);
  for (std::size_t index = 0; index < source.layer_count; ++index) {
    const auto &layer = package->layer(index);
    TransformerRetainedExpertAuthority::Layer matrices;
    matrices.gate_up.reserve(source.expert_count);
    matrices.up.reserve(source.expert_count);
    matrices.down.reserve(source.expert_count);
    for (const auto &expert : layer.experts) {
      matrices.gate_up.emplace_back(expert.gate_weight);
      matrices.up.emplace_back(expert.up_weight);
      matrices.down.emplace_back(expert.down_weight);
    }
    experts.push_back(std::move(matrices));
    layers.push_back({
        .input_norm_weight = layer.input_norm_weight,
        .query_weight = TransformerWeightParameter(layer.query_weight),
        .key_weight = TransformerWeightParameter(layer.key_weight),
        .value_weight = TransformerWeightParameter(layer.value_weight),
        .output_weight = TransformerWeightParameter(layer.output_weight),
        .post_attention_norm_weight = layer.post_attention_norm_weight,
        .gate_weight = TransformerWeightParameter(layer.query_weight),
        .up_weight = TransformerWeightParameter(layer.query_weight),
        .down_weight = TransformerWeightParameter(layer.query_weight),
        .query_norm_weight = layer.query_norm_weight,
        .key_norm_weight = layer.key_norm_weight,
        .query_bias = layer.query_bias,
        .key_bias = layer.key_bias,
        .value_bias = layer.value_bias,
        .output_bias = layer.output_bias,
        .router_weight = layer.router_weight,
    });
  }
  const auto &global = package->global();
  return std::make_shared<const DenseTransformerExecutionModel>(
      package->identity().model_instance, std::move(config),
      TransformerGlobalParameters{
          TransformerWeightParameter(global.token_embedding),
          global.final_norm_weight,
          TransformerWeightParameter(global.token_embedding)},
      std::move(layers), nullptr,
      std::shared_ptr<const void>(package, package.get()),
      std::make_shared<const TransformerRetainedExpertAuthority>(
          std::move(experts)),
      package->activation_storage());
}

// Provider selection adds physical policy to the same immutable source model.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_qwen3_moe_for_common_vulkan(
    std::shared_ptr<const Qwen3MoeModelPackage> package) {
  auto model = adapt_qwen3_moe_for_common_execution(package);
  return adapt_dense_transformer_execution_for_common_vulkan(
      std::move(model), std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

} // namespace vulformer
