#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_model_package.hpp"
#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_packed_cpu_model_package.hpp"
#include "io/file/file_io.hpp"
#include "model/hf/hf_model.hpp"
#include "model/rotary/yarn_frequencies.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace vulformer {

GptOssPhysicalGemmGeometry
gpt_oss_physical_gemm_geometry(const GptOssResolvedConfig &config) {
  const auto query =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  const auto gate_up =
      checked::try_multiply(config.intermediate_width, std::size_t{2});
  if (!query || !gate_up)
    throw std::overflow_error("GPT-OSS physical GEMM geometry overflows");
  const auto k =
      std::max({config.hidden_width, config.intermediate_width, query.value()});
  const auto n = std::max({config.vocabulary_size, config.hidden_width,
                           gate_up.value(), query.value()});
  const auto workspace = checked::try_add(k, n);
  if (!workspace)
    throw std::overflow_error("GPT-OSS physical GEMM workspace overflows");
  return {k, n, workspace.value()};
}

CpuFloat32GptOssAttentionConfig
validate_gpt_oss_attention_config(CpuFloat32GptOssAttentionConfig config) {
  if (!config.hidden_width || !config.query_head_count ||
      !config.kv_head_count || !config.head_dimension ||
      config.head_dimension % 2 ||
      config.query_head_count % config.kv_head_count ||
      config.hidden_width > static_cast<std::size_t>(INT64_MAX) ||
      config.query_head_count > static_cast<std::size_t>(INT64_MAX) ||
      config.kv_head_count > static_cast<std::size_t>(INT64_MAX) ||
      config.head_dimension > static_cast<std::size_t>(INT64_MAX) ||
      config.query_head_count >
          static_cast<std::size_t>(INT64_MAX) / config.head_dimension ||
      config.kv_head_count >
          static_cast<std::size_t>(INT64_MAX) / config.head_dimension ||
      !std::isfinite(config.rope_theta) || config.rope_theta <= 0.0f ||
      !std::isfinite(config.rope_factor) || config.rope_factor < 1.0f ||
      !std::isfinite(config.rope_beta_fast) ||
      !std::isfinite(config.rope_beta_slow) ||
      config.rope_beta_fast <= config.rope_beta_slow ||
      config.rope_beta_slow <= 0.0f || !config.original_context_length)
    throw std::runtime_error("invalid GPT-OSS attention configuration");
  return config;
}

GptOssRopeAuthority
resolve_gpt_oss_rope_authority(const CpuFloat32GptOssAttentionConfig &input) {
  const auto config = validate_gpt_oss_attention_config(input);
  if (!config.rope_inverse_frequencies.empty()) {
    if (config.rope_inverse_frequencies.size() != config.head_dimension / 2 ||
        !std::isfinite(config.rope_magnitude) ||
        config.rope_magnitude <= 0.0f ||
        std::any_of(config.rope_inverse_frequencies.begin(),
                    config.rope_inverse_frequencies.end(), [](float value) {
                      return !std::isfinite(value) || value <= 0.0f;
                    }))
      throw std::runtime_error("invalid resolved GPT-OSS RoPE authority");
    return {config.rope_inverse_frequencies, config.rope_magnitude};
  }
  GptOssRopeAuthority authority;
  authority.inverse_frequencies = resolve_yarn_frequencies_float64(
      {config.head_dimension, config.rope_theta, config.rope_factor,
       config.original_context_length, config.rope_beta_fast,
       config.rope_beta_slow, config.rope_truncate});
  authority.magnitude = static_cast<float>(
      0.1 * std::log(static_cast<double>(config.rope_factor)) + 1.0);
  return authority;
}

namespace {
std::string read_required(const std::filesystem::path &path) {
  if (!std::filesystem::is_regular_file(path))
    throw std::runtime_error("GPT-OSS asset is missing: " +
                             path.filename().string());
  auto payload = file_io::read_binary_until_stream_stop(path);
  if (!payload)
    throw std::runtime_error("unreadable GPT-OSS asset");
  return std::move(payload).value();
}

ModelExecutionTensorBinding
load_parameter(HFModel &reader, const std::string &name,
               const std::vector<std::int64_t> &shape) {
  HFModel::TensorInfo info;
  std::vector<std::uint8_t> bytes;
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (!reader.get_tensor_info(name, info) || info.dtype != "F32" ||
      info.shape != expected || !reader.read_tensor_data(name, bytes))
    throw std::runtime_error("invalid loaded GPT-OSS tensor: " + name);
  const auto desc = TensorDesc::f32(shape);
  if (bytes.size() != desc.byte_size)
    throw std::runtime_error("truncated loaded GPT-OSS tensor: " + name);
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, bytes.size());
  std::memcpy(storage->host_ptr(), bytes.data(), bytes.size());
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

CpuFloat32GptOssAttentionParameters
load_attention(HFModel &reader, std::size_t layer,
               const GptOssResolvedConfig &config) {
  const auto prefix = "model.layers." + std::to_string(layer) + ".self_attn.";
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto q = static_cast<std::int64_t>(config.query_head_count *
                                           config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto heads = static_cast<std::int64_t>(config.query_head_count);
  return {load_parameter(reader, prefix + "q_proj.weight", {q, h}),
          load_parameter(reader, prefix + "q_proj.bias", {q}),
          load_parameter(reader, prefix + "k_proj.weight", {kv, h}),
          load_parameter(reader, prefix + "k_proj.bias", {kv}),
          load_parameter(reader, prefix + "v_proj.weight", {kv, h}),
          load_parameter(reader, prefix + "v_proj.bias", {kv}),
          load_parameter(reader, prefix + "o_proj.weight", {h, q}),
          load_parameter(reader, prefix + "o_proj.bias", {h}),
          load_parameter(reader, prefix + "sinks", {heads})};
}

CpuFloat32RoutedExpertsParameters load_mlp(HFModel &reader, std::size_t layer,
                                           const GptOssResolvedConfig &config) {
  const auto prefix = "model.layers." + std::to_string(layer) + ".mlp.";
  const auto e = static_cast<std::int64_t>(config.expert_count);
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto i = static_cast<std::int64_t>(config.intermediate_width);
  return {
      load_parameter(reader, prefix + "router.weight", {e, h}),
      load_parameter(reader, prefix + "router.bias", {e}),
      load_parameter(reader, prefix + "experts.gate_up_proj", {e, h, 2 * i}),
      load_parameter(reader, prefix + "experts.gate_up_proj_bias", {e, 2 * i}),
      load_parameter(reader, prefix + "experts.down_proj", {e, i, h}),
      load_parameter(reader, prefix + "experts.down_proj_bias", {e, h})};
}

GptOssLayerParameters load_complete_layer(HFModel &reader, std::size_t layer,
                                          const GptOssResolvedConfig &config) {
  const auto prefix = "model.layers." + std::to_string(layer) + ".";
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  return {
      load_parameter(reader, prefix + "input_layernorm.weight", {h}),
      load_parameter(reader, prefix + "post_attention_layernorm.weight", {h}),
      load_attention(reader, layer, config), load_mlp(reader, layer, config)};
}
void require_parameter(const ModelExecutionTensorBinding &binding,
                       std::vector<int64_t> shape, const char *name) {
  binding.validate();
  const auto &tensor = binding.tensor();
  if (binding.role() != ModelExecutionTensorBindingRole::Parameter ||
      tensor.desc() != TensorDesc::f32(std::move(shape)) ||
      tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !tensor.storage()->is_host_visible() || !tensor.storage()->host_ptr() ||
      tensor.offset_bytes() % alignof(float) ||
      tensor.accessible_size_bytes() < tensor.desc().byte_size)
    throw std::runtime_error(std::string("invalid GPT-OSS ") + name);
}
bool overlaps(const ModelExecutionTensorBinding &a,
              const ModelExecutionTensorBinding &b) {
  const auto &x = a.tensor(), &y = b.tensor();
  const auto x_end = checked::try_add(x.offset_bytes(), x.desc().byte_size);
  const auto y_end = checked::try_add(y.offset_bytes(), y.desc().byte_size);
  if (!x_end || !y_end)
    throw std::runtime_error("GPT-OSS parameter range overflow");
  return x.storage() == y.storage() && x.offset_bytes() < y_end.value() &&
         y.offset_bytes() < x_end.value();
}
void validate_attention_parameters(
    CpuFloat32GptOssAttentionParameters &parameters,
    const GptOssResolvedConfig &config, const char *name) {
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto q = static_cast<std::int64_t>(config.query_head_count *
                                           config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  std::vector<std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
      shapes{{&parameters.query_weight, {q, h}},
             {&parameters.query_bias, {q}},
             {&parameters.key_weight, {kv, h}},
             {&parameters.key_bias, {kv}},
             {&parameters.value_weight, {kv, h}},
             {&parameters.value_bias, {kv}},
             {&parameters.output_weight, {h, q}},
             {&parameters.output_bias, {h}},
             {&parameters.sinks,
              {static_cast<std::int64_t>(config.query_head_count)}}};
  for (const auto &[binding, shape] : shapes)
    require_parameter(*binding, shape, name);
  for (std::size_t i = 0; i < shapes.size(); ++i)
    for (std::size_t j = i + 1; j < shapes.size(); ++j)
      if (overlaps(*shapes[i].first, *shapes[j].first))
        throw std::runtime_error("GPT-OSS parameter roles overlap");
}
void validate_mlp_parameters(CpuFloat32RoutedExpertsParameters &p,
                             const GptOssResolvedConfig &config) {
  const auto e = static_cast<std::int64_t>(config.expert_count);
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto i = static_cast<std::int64_t>(config.intermediate_width);
  std::vector<std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
      shapes{{&p.router_weight, {e, h}},         {&p.router_bias, {e}},
             {&p.gate_up_weight, {e, h, 2 * i}}, {&p.gate_up_bias, {e, 2 * i}},
             {&p.down_weight, {e, i, h}},        {&p.down_bias, {e, h}}};
  for (const auto &[binding, shape] : shapes)
    require_parameter(*binding, shape, "layer-0 MLP parameter");
  for (size_t i = 0; i < shapes.size(); ++i)
    for (size_t j = i + 1; j < shapes.size(); ++j)
      if (overlaps(*shapes[i].first, *shapes[j].first))
        throw std::runtime_error("GPT-OSS MLP parameter roles overlap");
}
std::vector<const ModelExecutionTensorBinding *>
attention_bindings(const CpuFloat32GptOssAttentionParameters &p);
std::vector<const ModelExecutionTensorBinding *>
mlp_bindings(const CpuFloat32RoutedExpertsParameters &p);
void validate_complete_parameters(GptOssGlobalParameters &global,
                                  std::vector<GptOssLayerParameters> &layers,
                                  const GptOssResolvedConfig &config) {
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  require_parameter(global.token_embedding, {v, h}, "token embedding");
  require_parameter(global.final_norm_weight, {h}, "final norm");
  require_parameter(global.lm_head, {v, h}, "LM head");
  std::vector<const ModelExecutionTensorBinding *> all{
      &global.token_embedding, &global.final_norm_weight, &global.lm_head};
  for (auto &layer : layers) {
    require_parameter(layer.input_norm_weight, {h}, "input norm");
    require_parameter(layer.post_attention_norm_weight, {h},
                      "post-attention norm");
    validate_attention_parameters(layer.attention, config,
                                  "attention parameter");
    validate_mlp_parameters(layer.mlp, config);
    all.push_back(&layer.input_norm_weight);
    all.push_back(&layer.post_attention_norm_weight);
    auto attention = attention_bindings(layer.attention);
    auto mlp = mlp_bindings(layer.mlp);
    all.insert(all.end(), attention.begin(), attention.end());
    all.insert(all.end(), mlp.begin(), mlp.end());
  }
  for (std::size_t i = 0; i < all.size(); ++i)
    for (std::size_t j = i + 1; j < all.size(); ++j)
      if (overlaps(*all[i], *all[j]))
        throw std::runtime_error("GPT-OSS complete parameter roles overlap");
}
std::vector<const ModelExecutionTensorBinding *>
attention_bindings(const CpuFloat32GptOssAttentionParameters &p) {
  return {&p.query_weight,  &p.query_bias,   &p.key_weight,
          &p.key_bias,      &p.value_weight, &p.value_bias,
          &p.output_weight, &p.output_bias,  &p.sinks};
}
std::vector<const ModelExecutionTensorBinding *>
mlp_bindings(const CpuFloat32RoutedExpertsParameters &p) {
  return {&p.router_weight, &p.router_bias, &p.gate_up_weight,
          &p.gate_up_bias,  &p.down_weight, &p.down_bias};
}
void reject_cross_role_parameter_overlap(
    const CpuFloat32GptOssAttentionParameters &layer0,
    const CpuFloat32GptOssAttentionParameters &layer1,
    const CpuFloat32RoutedExpertsParameters &mlp) {
  auto all = attention_bindings(layer0);
  auto second = attention_bindings(layer1);
  auto routed = mlp_bindings(mlp);
  all.insert(all.end(), second.begin(), second.end());
  all.insert(all.end(), routed.begin(), routed.end());
  for (std::size_t i = 0; i < all.size(); ++i)
    for (std::size_t j = i + 1; j < all.size(); ++j)
      if (overlaps(*all[i], *all[j]))
        throw std::runtime_error("GPT-OSS cross-role parameters overlap");
}

GptOssResolvedConfig resolve_config(const nlohmann::json &source) {
  if (source.value("model_type", std::string{}) != "gpt_oss" ||
      source.value("hidden_act", std::string{}) != "silu" ||
      source.value("attention_dropout", 0.0) != 0.0)
    throw std::runtime_error("unsupported GPT-OSS model semantics");
  const auto required_size = [&](const char *name) {
    if (!source.contains(name) || !source.at(name).is_number_unsigned())
      throw std::runtime_error(std::string("invalid GPT-OSS config field: ") +
                               name);
    const auto value = source.at(name).get<std::uint64_t>();
    const auto narrowed = checked::try_narrow<std::size_t>(value);
    if (!value || !narrowed)
      throw std::runtime_error(std::string("invalid GPT-OSS config field: ") +
                               name);
    return narrowed.value();
  };
  GptOssResolvedConfig config{};
  config.hidden_width = required_size("hidden_size");
  config.layer_count = required_size("num_hidden_layers");
  config.query_head_count = required_size("num_attention_heads");
  config.kv_head_count = required_size("num_key_value_heads");
  config.head_dimension = required_size("head_dim");
  config.maximum_sequence_length = required_size("max_position_embeddings");
  config.sliding_window = required_size("sliding_window");
  config.rms_norm_epsilon = source.value("rms_norm_eps", 0.0f);
  config.attention_bias = source.value("attention_bias", false);
  config.expert_count = required_size("num_local_experts");
  config.experts_per_token = required_size("num_experts_per_tok");
  config.intermediate_width = required_size("intermediate_size");
  config.swiglu_limit = source.value("swiglu_limit", 0.0f);
  config.vocabulary_size = required_size("vocab_size");
  config.tied_embeddings = source.value("tie_word_embeddings", false);
  const auto rope = source.value("rope_parameters", nlohmann::json::object());
  if (rope.value("rope_type", std::string{}) != "yarn")
    throw std::runtime_error("unsupported GPT-OSS RoPE semantics");
  config.rope_theta = rope.value("rope_theta", 0.0f);
  config.rope_factor = rope.value("factor", 0.0f);
  config.rope_beta_fast = rope.value("beta_fast", 0.0f);
  config.rope_beta_slow = rope.value("beta_slow", 0.0f);
  config.original_context_length =
      rope.value("original_max_position_embeddings", std::size_t{0});
  config.rope_truncate = rope.value("truncate", false);
  const auto query_width =
      checked::try_multiply(config.query_head_count, config.head_dimension);
  if (config.query_head_count < config.kv_head_count ||
      config.query_head_count % config.kv_head_count ||
      config.head_dimension % 2 || !query_width ||
      query_width.value() != config.hidden_width ||
      config.experts_per_token > config.expert_count ||
      !std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0 ||
      !std::isfinite(config.rope_theta) || config.rope_theta <= 0 ||
      !std::isfinite(config.rope_factor) || config.rope_factor <= 0 ||
      !std::isfinite(config.rope_beta_fast) ||
      !std::isfinite(config.rope_beta_slow) ||
      !config.original_context_length || !std::isfinite(config.swiglu_limit) ||
      config.swiglu_limit <= 0)
    throw std::runtime_error("invalid GPT-OSS configuration");
  const auto kinds = source.value("layer_types", std::vector<std::string>{});
  if (kinds.size() != config.layer_count)
    throw std::runtime_error("invalid GPT-OSS layer-type schedule");
  config.layer_kinds.reserve(config.layer_count);
  for (const auto &kind : kinds) {
    if (kind == "full_attention")
      config.layer_kinds.push_back(GptOssAttentionKind::Full);
    else if (kind == "sliding_attention")
      config.layer_kinds.push_back(GptOssAttentionKind::Sliding);
    else
      throw std::runtime_error("unsupported GPT-OSS attention kind");
  }
  CpuFloat32GptOssAttentionConfig rope_config;
  rope_config.head_dimension = config.head_dimension;
  rope_config.rope_theta = config.rope_theta;
  rope_config.rope_factor = config.rope_factor;
  rope_config.rope_beta_fast = config.rope_beta_fast;
  rope_config.rope_beta_slow = config.rope_beta_slow;
  rope_config.original_context_length = config.original_context_length;
  rope_config.rope_truncate = config.rope_truncate;
  auto authority = resolve_gpt_oss_rope_authority(rope_config);
  config.rope_inverse_frequencies = std::move(authority.inverse_frequencies);
  config.rope_magnitude = authority.magnitude;
  return config;
}
} // namespace

class GptOssModelPackage::Impl {
public:
  Impl(GptOssModelIdentity identity, GptOssResolvedConfig config,
       CpuFloat32GptOssAttentionParameters parameters)
      : identity(std::move(identity)), config(config),
        parameters(std::move(parameters)) {}
  GptOssModelIdentity identity;
  GptOssResolvedConfig config;
  CpuFloat32GptOssAttentionParameters parameters;
  std::optional<CpuFloat32GptOssAttentionParameters> layer0_parameters;
  std::optional<CpuFloat32RoutedExpertsParameters> layer0_mlp_parameters;
  std::optional<GptOssGlobalParameters> global_parameters;
  std::optional<std::vector<GptOssLayerParameters>> complete_layers;
  std::shared_ptr<const GptOssPackedCpuModelAuthority> packed_authority;
  ActivationStorageMode activation_storage = ActivationStorageMode::Float32;
};

GptOssModelPackage::GptOssModelPackage(
    GptOssModelIdentity identity, const nlohmann::json &source,
    CpuFloat32GptOssAttentionParameters parameters) {
  auto config = resolve_config(source);
  if (!identity.model_instance.is_valid())
    identity.model_instance = issue_model_instance_authority();
  validate_attention_parameters(parameters, config,
                                "layer-1 attention parameter");
  impl_ = std::make_unique<Impl>(std::move(identity), config,
                                 std::move(parameters));
}
GptOssModelPackage::GptOssModelPackage(
    GptOssModelIdentity identity, const nlohmann::json &source,
    CpuFloat32GptOssAttentionParameters layer0,
    CpuFloat32GptOssAttentionParameters layer1)
    : GptOssModelPackage(std::move(identity), source, std::move(layer1)) {
  validate_attention_parameters(layer0, impl_->config,
                                "layer-0 attention parameter");
  impl_->layer0_parameters.emplace(std::move(layer0));
}
GptOssModelPackage::GptOssModelPackage(
    GptOssModelIdentity identity, const nlohmann::json &source,
    CpuFloat32GptOssAttentionParameters layer0,
    CpuFloat32GptOssAttentionParameters layer1,
    CpuFloat32RoutedExpertsParameters mlp)
    : GptOssModelPackage(std::move(identity), source, std::move(layer0),
                         std::move(layer1)) {
  validate_mlp_parameters(mlp, impl_->config);
  reject_cross_role_parameter_overlap(*impl_->layer0_parameters,
                                      impl_->parameters, mlp);
  impl_->layer0_mlp_parameters.emplace(std::move(mlp));
}
GptOssModelPackage::GptOssModelPackage(
    GptOssModelIdentity identity, const nlohmann::json &source,
    GptOssGlobalParameters global, std::vector<GptOssLayerParameters> layers) {
  auto config = resolve_config(source);
  if (!identity.model_instance.is_valid())
    identity.model_instance = issue_model_instance_authority();
  if (layers.size() != config.layer_count)
    throw std::runtime_error("GPT-OSS layer container mismatch");
  validate_complete_parameters(global, layers, config);
  auto implementation = std::make_unique<Impl>(
      std::move(identity), std::move(config),
      layers.size() > 1 ? layers[1].attention : layers.front().attention);
  implementation->layer0_parameters.emplace(layers.front().attention);
  implementation->layer0_mlp_parameters.emplace(layers.front().mlp);
  implementation->global_parameters.emplace(std::move(global));
  implementation->complete_layers.emplace(std::move(layers));
  impl_ = std::move(implementation);
}
GptOssModelPackage::GptOssModelPackage(
    GptOssModelIdentity identity, GptOssResolvedConfig config,
    GptOssGlobalParameters global, std::vector<GptOssLayerParameters> layers,
    std::shared_ptr<const GptOssPackedCpuModelAuthority> packed_authority,
    ActivationStorageMode activation_storage) {
  if (!valid_activation_storage_mode(activation_storage))
    throw std::invalid_argument("invalid GPT-OSS activation storage mode");
  if (!identity.model_instance.is_valid())
    identity.model_instance = issue_model_instance_authority();
  if (layers.size() != config.layer_count ||
      config.layer_kinds.size() != config.layer_count || !config.hidden_width ||
      !config.vocabulary_size || !config.query_head_count ||
      !config.kv_head_count || !config.head_dimension || !config.expert_count ||
      !config.experts_per_token ||
      config.experts_per_token > config.expert_count ||
      !config.intermediate_width)
    throw std::runtime_error(packed_authority
                                 ? "invalid packed GPT-OSS model geometry"
                                 : "invalid GPT-OSS model geometry");
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  const auto q = static_cast<std::int64_t>(config.query_head_count *
                                           config.head_dimension);
  const auto kv =
      static_cast<std::int64_t>(config.kv_head_count * config.head_dimension);
  const auto e = static_cast<std::int64_t>(config.expert_count);
  const auto i = static_cast<std::int64_t>(config.intermediate_width);
  require_parameter(global.token_embedding, {v, h}, "token embedding");
  require_parameter(global.final_norm_weight, {h}, "final norm");
  require_parameter(global.lm_head, {v, h}, "LM head");
  std::vector<const ModelExecutionTensorBinding *> all{
      &global.token_embedding, &global.final_norm_weight, &global.lm_head};
  for (auto &layer : layers) {
    require_parameter(layer.input_norm_weight, {h}, "input norm");
    require_parameter(layer.post_attention_norm_weight, {h},
                      "post-attention norm");
    const std::vector<
        std::pair<ModelExecutionTensorBinding *, std::vector<std::int64_t>>>
        attention{{&layer.attention.query_weight, {q, h}},
                  {&layer.attention.query_bias, {q}},
                  {&layer.attention.key_weight, {kv, h}},
                  {&layer.attention.key_bias, {kv}},
                  {&layer.attention.value_weight, {kv, h}},
                  {&layer.attention.value_bias, {kv}},
                  {&layer.attention.output_weight, {h, q}},
                  {&layer.attention.output_bias, {h}},
                  {&layer.attention.sinks,
                   {static_cast<std::int64_t>(config.query_head_count)}}};
    std::vector<
        std::pair<ModelExecutionTensorBinding *, std::vector<std::int64_t>>>
        mlp{{&layer.mlp.router_weight, {e, h}},
            {&layer.mlp.router_bias, {e}},
            {&layer.mlp.gate_up_bias, {e, 2 * i}},
            {&layer.mlp.down_bias, {e, h}}};
    if (!packed_authority) {
      mlp.emplace_back(&layer.mlp.gate_up_weight,
                       std::vector<std::int64_t>{e, h, 2 * i});
      mlp.emplace_back(&layer.mlp.down_weight,
                       std::vector<std::int64_t>{e, i, h});
    }
    all.push_back(&layer.input_norm_weight);
    all.push_back(&layer.post_attention_norm_weight);
    for (const auto &[binding, shape] : attention) {
      require_parameter(*binding, shape,
                        packed_authority ? "packed attention parameter"
                                         : "GPT-OSS attention parameter");
      all.push_back(binding);
    }
    for (const auto &[binding, shape] : mlp) {
      require_parameter(*binding, shape,
                        packed_authority ? "packed MLP parameter"
                                         : "GPT-OSS MLP parameter");
      all.push_back(binding);
    }
  }
  for (std::size_t left = 0; left < all.size(); ++left)
    for (std::size_t right = left + 1; right < all.size(); ++right)
      if (overlaps(*all[left], *all[right]))
        throw std::runtime_error(packed_authority
                                     ? "packed GPT-OSS parameter roles overlap"
                                     : "GPT-OSS parameter roles overlap");
  auto implementation = std::make_unique<Impl>(
      std::move(identity), std::move(config), layers.front().attention);
  implementation->global_parameters.emplace(std::move(global));
  implementation->complete_layers.emplace(std::move(layers));
  implementation->layer0_parameters.emplace(
      implementation->complete_layers->front().attention);
  implementation->layer0_mlp_parameters.emplace(
      implementation->complete_layers->front().mlp);
  implementation->packed_authority = std::move(packed_authority);
  implementation->activation_storage = activation_storage;
  impl_ = std::move(implementation);
}
GptOssModelPackage::~GptOssModelPackage() = default;
const GptOssModelIdentity &GptOssModelPackage::identity() const noexcept {
  return impl_->identity;
}
const GptOssResolvedConfig &GptOssModelPackage::config() const noexcept {
  return impl_->config;
}
const CpuFloat32GptOssAttentionParameters &
GptOssModelPackage::layer1_attention() const noexcept {
  return impl_->parameters;
}
const CpuFloat32GptOssAttentionParameters &
GptOssModelPackage::layer0_attention() const {
  if (!impl_->layer0_parameters)
    throw std::runtime_error(
        "GPT-OSS package has no layer-0 attention parameters");
  return *impl_->layer0_parameters;
}
const CpuFloat32RoutedExpertsParameters &
GptOssModelPackage::layer0_mlp() const {
  if (!impl_->layer0_mlp_parameters)
    throw std::runtime_error("GPT-OSS package has no layer-0 MLP parameters");
  return *impl_->layer0_mlp_parameters;
}
const GptOssGlobalParameters &GptOssModelPackage::global() const {
  if (!impl_->global_parameters)
    throw std::runtime_error("GPT-OSS package is not complete");
  return *impl_->global_parameters;
}
const GptOssLayerParameters &
GptOssModelPackage::layer(std::size_t index) const {
  if (!impl_->complete_layers || index >= impl_->complete_layers->size())
    throw std::runtime_error("GPT-OSS complete layer is unavailable");
  return (*impl_->complete_layers)[index];
}
const GptOssPackedCpuModelAuthority *
GptOssModelPackage::packed_cpu_authority() const noexcept {
  return impl_->packed_authority.get();
}
ActivationStorageMode GptOssModelPackage::activation_storage() const noexcept {
  return impl_->activation_storage;
}

std::shared_ptr<const GptOssModelPackage>
make_gpt_oss_activation_storage_package(const GptOssModelPackage &source,
                                        ActivationStorageMode mode) {
  if (!valid_activation_storage_mode(mode))
    throw std::invalid_argument("invalid GPT-OSS activation storage mode");
  auto identity = source.identity();
  identity.model_instance = issue_model_instance_authority();
  std::vector<GptOssLayerParameters> layers;
  layers.reserve(source.config().layer_count);
  for (std::size_t layer = 0; layer < source.config().layer_count; ++layer)
    layers.push_back(source.layer(layer));
  auto packed = source.packed_cpu_authority()
                    ? std::shared_ptr<const GptOssPackedCpuModelAuthority>(
                          source.impl_->packed_authority)
                    : std::shared_ptr<const GptOssPackedCpuModelAuthority>{};
  return std::make_shared<const GptOssModelPackage>(
      std::move(identity), source.config(), source.global(), std::move(layers),
      std::move(packed), mode);
}

// Describe source semantics once; selecting Vulkan does not reinterpret them.
// Geometry-only source mapping is shared by capacity and real construction.
TransformerExecutionConfig
common_gpt_oss_execution_config(const GptOssModelPackage &package) {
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
  config.rotary_dimension = source.head_dimension;
  config.rope_scaling_factor = source.rope_factor;
  config.rope_type = "yarn";
  config.activation = "silu";
  config.attention_bias = true;
  config.output_bias = true;
  config.attention_sinks = true;
  config.layer_resolved_rope_frequencies.assign(source.layer_count, 1);
  // The retained program reads visibility from the immutable profile after
  // cold semantic plans have retired. Preserve the same per-layer schedule
  // used by those plans, including zero window for full attention.
  for (const auto kind : source.layer_kinds) {
    const bool sliding = kind == GptOssAttentionKind::Sliding;
    config.layer_sliding_attention.push_back(sliding ? 1 : 0);
    config.layer_sliding_window.push_back(sliding ? source.sliding_window : 0);
  }
  config.tied_embeddings = source.tied_embeddings;
  config.split_half_rope = true;
  config.uses_rope = TransformerLayerSchedule::all_rope(source.layer_count);
  config.feed_forward_composition =
      TransformerFeedForwardComposition::RoutedExpertsOnly;
  config.expert_count = source.expert_count;
  config.active_expert_count = source.experts_per_token;
  config.normalize_topk_probabilities = true;
  config.cpu_expert_contribution_order =
      CpuExpertContributionOrder::SelectedSlot;
  config.cpu_float32_intermediates = true;
  config.cpu_softmax_selected_logits = true;
  config.cpu_expert_bias_initial_accumulator = true;
  config.cpu_retained_standard_bias_after_dot = true;
  config.routed_activation = TransformerRoutedActivation::ClippedSwiGlu;
  config.routed_activation_limit = source.swiglu_limit;
  config.routed_bias = true;
  if (source.rope_inverse_frequencies.empty()) {
    auto rope = resolve_gpt_oss_rope_authority(CpuFloat32GptOssAttentionConfig{
        source.hidden_width, source.query_head_count, source.kv_head_count,
        source.head_dimension, source.sliding_window, source.rope_theta,
        source.rope_factor, source.rope_beta_fast, source.rope_beta_slow,
        source.original_context_length, source.rope_truncate});
    config.rope_inverse_frequencies = std::move(rope.inverse_frequencies);
    config.rope_magnitude = rope.magnitude;
  } else {
    config.rope_inverse_frequencies = source.rope_inverse_frequencies;
    config.rope_magnitude = source.rope_magnitude;
  }

  config.resolve_layer_geometry();
  return config;
}

std::shared_ptr<const DenseTransformerExecutionModel>
adapt_gpt_oss_for_common_execution(
    std::shared_ptr<const GptOssModelPackage> package) {
  if (!package)
    throw std::invalid_argument("GPT-OSS execution adapter package is absent");
  const auto packed_expert_authority =
      package->packed_cpu_authority()
          ? std::shared_ptr<const GptOssPackedCpuModelAuthority>(
                package, package->packed_cpu_authority())
          : std::shared_ptr<const GptOssPackedCpuModelAuthority>{};
  const auto &source = package->config();
  // The family package retains an independent F32 arithmetic cache. Common
  // providers use original Q8/BF16 matrices when the source supplies them.
  const auto weight = [&](const std::string &name,
                          const ModelExecutionTensorBinding &cpu_parameter) {
    if (packed_expert_authority)
      if (const auto *retained = packed_expert_authority->retained_weight(name))
        return *retained;
    return TransformerWeightParameter(cpu_parameter);
  };
  auto config = common_gpt_oss_execution_config(*package);

  const auto parameter = [](std::vector<std::int64_t> shape,
                            std::size_t elements,
                            std::string_view source_name) {
    auto storage = TensorStorage::make_host(Place::local_cpu(),
                                            TensorMemoryKind::HostPageable,
                                            elements * sizeof(float));
    return ModelExecutionTensorBinding::parameter(
        TensorHandle(TensorDesc::f32(std::move(shape)), std::move(storage)),
        std::string(source_name));
  };
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(source.layer_count);
  for (std::size_t layer_index = 0; layer_index < source.layer_count;
       ++layer_index) {
    const auto &layer = package->layer(layer_index);
    if (packed_expert_authority) {
      const auto root = "blk." + std::to_string(layer_index) + ".";
      layers.push_back({
          .input_norm_weight = layer.input_norm_weight,
          .query_weight =
              weight(root + "attn_q.weight", layer.attention.query_weight),
          .key_weight =
              weight(root + "attn_k.weight", layer.attention.key_weight),
          .value_weight =
              weight(root + "attn_v.weight", layer.attention.value_weight),
          .output_weight = weight(root + "attn_output.weight",
                                  layer.attention.output_weight),
          .post_attention_norm_weight = layer.post_attention_norm_weight,
          // The common aggregate requires dense-FFN fields even though the
          // routed-only GPT-OSS schedule never consumes them. Reuse an
          // already-retained parameter; do not allocate dummy expert tensors.
          .gate_weight =
              TransformerWeightParameter(layer.attention.query_weight),
          .up_weight = TransformerWeightParameter(layer.attention.query_weight),
          .down_weight =
              TransformerWeightParameter(layer.attention.query_weight),
          .query_bias = layer.attention.query_bias,
          .key_bias = layer.attention.key_bias,
          .value_bias = layer.attention.value_bias,
          .output_bias = layer.attention.output_bias,
          .router_weight = layer.mlp.router_weight,
          .router_bias = layer.mlp.router_bias,
          .packed_gate_up_bias = layer.mlp.gate_up_bias,
          .packed_down_bias = layer.mlp.down_bias,
          .attention_sinks = layer.attention.sinks,
      });
      continue;
    }
    const auto expert_matrix_elements =
        source.expert_count * source.intermediate_width * source.hidden_width;
    auto gate = parameter({static_cast<std::int64_t>(source.expert_count),
                           static_cast<std::int64_t>(source.intermediate_width),
                           static_cast<std::int64_t>(source.hidden_width)},
                          expert_matrix_elements,
                          layer.mlp.gate_up_weight.source_name());
    auto up = parameter({static_cast<std::int64_t>(source.expert_count),
                         static_cast<std::int64_t>(source.intermediate_width),
                         static_cast<std::int64_t>(source.hidden_width)},
                        expert_matrix_elements,
                        layer.mlp.gate_up_weight.source_name());
    auto down =
        parameter({static_cast<std::int64_t>(source.expert_count),
                   static_cast<std::int64_t>(source.hidden_width),
                   static_cast<std::int64_t>(source.intermediate_width)},
                  expert_matrix_elements,
                  layer.mlp.down_weight.source_name());
    auto gate_bias =
        parameter({static_cast<std::int64_t>(source.expert_count),
                   static_cast<std::int64_t>(source.intermediate_width)},
                  source.expert_count * source.intermediate_width,
                  layer.mlp.gate_up_bias.source_name());
    auto up_bias =
        parameter({static_cast<std::int64_t>(source.expert_count),
                   static_cast<std::int64_t>(source.intermediate_width)},
                  source.expert_count * source.intermediate_width,
                  layer.mlp.gate_up_bias.source_name());
    const auto *combined_weight = reinterpret_cast<const float *>(
        layer.mlp.gate_up_weight.tensor().storage()->host_ptr() +
        layer.mlp.gate_up_weight.tensor().offset_bytes());
    const auto *combined_bias = reinterpret_cast<const float *>(
        layer.mlp.gate_up_bias.tensor().storage()->host_ptr() +
        layer.mlp.gate_up_bias.tensor().offset_bytes());
    auto *gate_values =
        reinterpret_cast<float *>(gate.tensor().storage()->host_ptr());
    auto *up_values =
        reinterpret_cast<float *>(up.tensor().storage()->host_ptr());
    auto *down_values =
        reinterpret_cast<float *>(down.tensor().storage()->host_ptr());
    auto *gate_bias_values =
        reinterpret_cast<float *>(gate_bias.tensor().storage()->host_ptr());
    auto *up_bias_values =
        reinterpret_cast<float *>(up_bias.tensor().storage()->host_ptr());
    const auto *source_down = reinterpret_cast<const float *>(
        layer.mlp.down_weight.tensor().storage()->host_ptr() +
        layer.mlp.down_weight.tensor().offset_bytes());
    for (std::size_t expert = 0; expert < source.expert_count; ++expert) {
      for (std::size_t hidden = 0; hidden < source.hidden_width; ++hidden)
        for (std::size_t intermediate = 0;
             intermediate < source.intermediate_width; ++intermediate) {
          const auto source_offset = (expert * source.hidden_width + hidden) *
                                         (2 * source.intermediate_width) +
                                     2 * intermediate;
          const auto target_offset =
              (expert * source.intermediate_width + intermediate) *
                  source.hidden_width +
              hidden;
          gate_values[target_offset] = combined_weight[source_offset];
          up_values[target_offset] = combined_weight[source_offset + 1];
          down_values[(expert * source.hidden_width + hidden) *
                          source.intermediate_width +
                      intermediate] =
              source_down[(expert * source.intermediate_width + intermediate) *
                              source.hidden_width +
                          hidden];
        }
      for (std::size_t intermediate = 0;
           intermediate < source.intermediate_width; ++intermediate) {
        const auto source_offset =
            expert * 2 * source.intermediate_width + 2 * intermediate;
        const auto target_offset =
            expert * source.intermediate_width + intermediate;
        gate_bias_values[target_offset] = combined_bias[source_offset];
        up_bias_values[target_offset] = combined_bias[source_offset + 1];
      }
    }
    layers.push_back({
        .input_norm_weight = layer.input_norm_weight,
        .query_weight =
            TransformerWeightParameter(layer.attention.query_weight),
        .key_weight = TransformerWeightParameter(layer.attention.key_weight),
        .value_weight =
            TransformerWeightParameter(layer.attention.value_weight),
        .output_weight =
            TransformerWeightParameter(layer.attention.output_weight),
        .post_attention_norm_weight = layer.post_attention_norm_weight,
        .gate_weight = TransformerWeightParameter(layer.attention.query_weight),
        .up_weight = TransformerWeightParameter(layer.attention.query_weight),
        .down_weight = TransformerWeightParameter(layer.attention.query_weight),
        .query_bias = layer.attention.query_bias,
        .key_bias = layer.attention.key_bias,
        .value_bias = layer.attention.value_bias,
        .output_bias = layer.attention.output_bias,
        .gate_bias = std::move(gate_bias),
        .up_bias = std::move(up_bias),
        .down_bias = layer.mlp.down_bias,
        .router_weight = layer.mlp.router_weight,
        .router_bias = layer.mlp.router_bias,
        .routed_gate_weight = std::move(gate),
        .routed_up_weight = std::move(up),
        .routed_down_weight = std::move(down),
        .attention_sinks = layer.attention.sinks,
    });
  }
  const auto &global = package->global();
  return std::make_shared<const DenseTransformerExecutionModel>(
      package->identity().model_instance, std::move(config),
      TransformerGlobalParameters{
          weight("token_embd.weight", global.token_embedding),
          global.final_norm_weight, weight("output.weight", global.lm_head)},
      std::move(layers), nullptr,
      std::shared_ptr<const void>(package, package.get()),
      std::move(packed_expert_authority), package->activation_storage());
}

// Vulkan adds physical composition and retains the same immutable source root.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_gpt_oss_for_common_vulkan(
    std::shared_ptr<const GptOssModelPackage> package) {
  auto model = adapt_gpt_oss_for_common_execution(package);
  return adapt_dense_transformer_execution_for_common_vulkan(
      std::move(model), std::shared_ptr<const void>(package, package.get()),
      TransformerVulkanEvaluationComposition::OrderedDenseDecodeCohort);
}

std::shared_ptr<const GptOssModelPackage>
load_r3_2_gpt_oss_model_package(const std::string &model_directory) {
  const std::filesystem::path directory(model_directory);
  return load_r3_2_gpt_oss_model_package_from_loaded_payloads(
      read_required(directory / "config.json"),
      read_required(directory / "model.safetensors"));
}

std::shared_ptr<const GptOssModelPackage>
load_r3_2_gpt_oss_model_package_from_loaded_payloads(
    std::string config_payload, std::string weights_payload) {
  HFModel reader;
  if (!reader.load_config_payload(config_payload) ||
      !reader.load_tensor_metadata_payload(std::move(weights_payload)))
    throw std::runtime_error("loaded GPT-OSS model parsing failed");
  auto config = resolve_config(reader.get_config());
  std::vector<GptOssLayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    layers.push_back(load_complete_layer(reader, layer, config));
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  const auto model_id = reader.get_config().value(
      "_name_or_path", reader.get_config().value("model_type", "gpt_oss"));
  const auto source_identity = reader.loaded_source_identity();
  return std::make_shared<const GptOssModelPackage>(
      GptOssModelIdentity{model_id, source_identity}, reader.get_config(),
      GptOssGlobalParameters{
          load_parameter(reader, "model.embed_tokens.weight", {v, h}),
          load_parameter(reader, "model.norm.weight", {h}),
          load_parameter(reader, "lm_head.weight", {v, h})},
      std::move(layers));
}

} // namespace vulformer
