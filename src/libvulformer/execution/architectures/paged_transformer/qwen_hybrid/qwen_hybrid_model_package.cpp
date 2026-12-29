#include "execution/architectures/paged_transformer/qwen_hybrid/qwen_hybrid_model_package.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_vulkan_adapter.hpp"

#include "execution/model_instance/packed_gguf_model_package.hpp"
#include "model/hf/hf_config_utils.hpp"
#include "model/hf/hf_model.hpp"
#include "model/rotary/power_frequencies.hpp"
#include "model/rotary/yarn_frequencies.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>

namespace vulformer {
namespace {

// Official Qwen3NextConfig source defaults (Transformers v5.15.0). These
// describe omitted metadata, never tensor-size admission limits.
namespace defaults {
constexpr std::int64_t kVocabularySize = 151936;
constexpr std::int64_t kHiddenWidth = 2048;
constexpr std::int64_t kIntermediateWidth = 5632;
constexpr std::int64_t kLayerCount = 48;
constexpr std::int64_t kQueryHeads = 16;
constexpr std::int64_t kKvHeads = 2;
constexpr std::int64_t kMaximumPositions = 32768;
constexpr std::int64_t kHeadDimension = 256;
constexpr std::int64_t kConvolutionKernel = 4;
constexpr std::int64_t kLinearKeyDimension = 128;
constexpr std::int64_t kLinearValueDimension = 128;
constexpr std::int64_t kLinearKeyHeads = 16;
constexpr std::int64_t kLinearValueHeads = 32;
constexpr std::int64_t kSparseStep = 1;
constexpr std::int64_t kExpertWidth = 512;
constexpr std::int64_t kSharedExpertWidth = 512;
constexpr std::int64_t kExpertsPerToken = 10;
constexpr std::int64_t kExpertCount = 512;
constexpr std::int64_t kFullAttentionInterval = 4;
constexpr float kRmsNormEpsilon = 1.0e-6F;
constexpr float kRopeTheta = 10000.0F;
constexpr double kPartialRotary = 0.25;
constexpr float kYarnBetaFast = 32.0F;
constexpr float kYarnBetaSlow = 1.0F;
constexpr double kYarnMagnitudeLogScale = 0.1;
constexpr const char *kActivation = "silu";
} // namespace defaults

namespace dense35_defaults {
constexpr std::int64_t kVocabularySize = 248320;
constexpr std::int64_t kHiddenWidth = 4096;
constexpr std::int64_t kIntermediateWidth = 12288;
constexpr std::int64_t kLayerCount = 32;
constexpr std::int64_t kKvHeads = 4;
} // namespace dense35_defaults

// This adapter selects semantic fields; scalar type/range decoding stays with
// the common HF configuration owner. No fixture dimension is an admission key.
std::size_t positive_size(const nlohmann::json &source, const char *name,
                          std::int64_t default_value) {
  const auto value =
      hf_config_get_opt<std::int64_t>(source, name, default_value);
  const auto narrowed = checked::try_narrow<std::size_t>(value);
  if (value <= 0 || !narrowed)
    throw std::invalid_argument(std::string("Qwen hybrid requires positive ") +
                                name);
  return narrowed.value();
}

// The source shared-expert gate is [1, hidden]; the common row gate uses a
// vector. Borrow the same bytes and source identity, without a parameter copy.
ModelExecutionTensorBinding scalar_gate_vector(ModelExecutionTensorBinding gate,
                                               std::size_t hidden) {
  const auto &source = gate.tensor();
  const auto desc = TensorDesc::f32({to_int64_checked(hidden)});
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, source.storage(), source.offset_bytes(),
                   desc.byte_size),
      std::string(gate.source_name()));
}

TransformerLayerParameters load_layer(HFModel &reader,
                                      const TransformerExecutionConfig &config,
                                      std::size_t layer, QwenHybridFamily family,
                                      std::string_view root) {
  const auto prefix = std::string(root) + "layers." + std::to_string(layer) + ".";
  const auto hidden = to_int64_checked(config.hidden_width);
  const auto weight = [&](const std::string &name, std::size_t n,
                          std::size_t k) {
    return load_transformer_hf_weight(
        reader, prefix + name, {to_int64_checked(n), to_int64_checked(k)});
  };
  const auto parameter = [&](const std::string &name,
                             std::vector<std::int64_t> shape) {
    return load_transformer_hf_parameter(reader, prefix + name, shape);
  };
  const bool linear =
      config.attention_kind(layer) == TransformerAttentionKind::GatedDelta;
  const auto absent = ModelExecutionTensorBinding{};
  const auto query_width =
      checked_mul(config.query_head_count, config.head_dimension);
  const auto kv_width =
      checked_mul(config.kv_head_count, config.head_dimension);
  const auto &geometry = config.gated_delta;
  const bool split = family == QwenHybridFamily::Qwen35Dense;
  std::optional<TransformerGatedDeltaLayerParameters> recurrent;
  if (linear)
    recurrent.emplace(TransformerGatedDeltaLayerParameters{
        weight(split ? "linear_attn.in_proj_qkv.weight" : "linear_attn.in_proj_qkvz.weight",
               split ? geometry->convolution_width() : geometry->qkvz_width(),
               config.hidden_width),
        weight(split ? "linear_attn.in_proj_b.weight" : "linear_attn.in_proj_ba.weight",
               split ? geometry->value_heads() : geometry->beta_decay_width(),
               config.hidden_width),
        parameter("linear_attn.conv1d.weight",
                  {to_int64_checked(geometry->convolution_width()), 1,
                   to_int64_checked(geometry->convolution_kernel())}),
        parameter("linear_attn.A_log",
                  {to_int64_checked(geometry->value_heads())}),
        parameter("linear_attn.dt_bias",
                  {to_int64_checked(geometry->value_heads())}),
        parameter("linear_attn.norm.weight",
                  {to_int64_checked(geometry->value_dim())}),
        split ? std::optional(weight("linear_attn.in_proj_z.weight", geometry->value_width(), config.hidden_width)) : std::nullopt,
        split ? std::optional(weight("linear_attn.in_proj_a.weight", geometry->value_heads(), config.hidden_width)) : std::nullopt});
  const bool routed = config.has_routed_experts(layer);
  const auto dense_width = config.dense_feed_forward_width(layer);
  const auto mlp = routed ? "mlp.shared_expert." : "mlp.";
  // Inactive paged projection slots remain empty, just like inactive dense-FFN
  // slots elsewhere. The selected attention kind alone determines consumption.
  return {
      .input_norm_weight = parameter("input_layernorm.weight", {hidden}),
      .query_weight = linear ? TransformerWeightParameter(absent)
                             : weight("self_attn.q_proj.weight",
                                      config.query_weight_width(layer),
                                      config.hidden_width),
      .key_weight = linear ? TransformerWeightParameter(absent)
                           : weight("self_attn.k_proj.weight", kv_width,
                                    config.hidden_width),
      .value_weight =
          linear ? std::nullopt
                 : std::optional(weight("self_attn.v_proj.weight", kv_width,
                                        config.hidden_width)),
      .output_weight = weight(
          linear ? "linear_attn.out_proj.weight" : "self_attn.o_proj.weight",
          config.hidden_width, linear ? geometry->value_width() : query_width),
      .post_attention_norm_weight =
          parameter("post_attention_layernorm.weight", {hidden}),
      .gate_weight = weight(std::string(mlp) + "gate_proj.weight", dense_width,
                            config.hidden_width),
      .up_weight = weight(std::string(mlp) + "up_proj.weight", dense_width,
                          config.hidden_width),
      .down_weight = weight(std::string(mlp) + "down_proj.weight",
                            config.hidden_width, dense_width),
      .query_norm_weight =
          linear ? absent
                 : parameter("self_attn.q_norm.weight",
                             {to_int64_checked(config.head_dimension)}),
      .key_norm_weight =
          linear ? absent
                 : parameter("self_attn.k_norm.weight",
                             {to_int64_checked(config.head_dimension)}),
      .query_bias =
          !linear && config.attention_bias
              ? parameter("self_attn.q_proj.bias",
                          {to_int64_checked(config.query_weight_width(layer))})
              : absent,
      .key_bias =
          !linear && config.attention_bias
              ? parameter("self_attn.k_proj.bias", {to_int64_checked(kv_width)})
              : absent,
      .value_bias =
          !linear && config.attention_bias
              ? parameter("self_attn.v_proj.bias", {to_int64_checked(kv_width)})
              : absent,
      .output_bias = !linear && config.output_bias
                         ? parameter("self_attn.o_proj.bias", {hidden})
                         : absent,
      .router_weight =
          routed ? parameter("mlp.gate.weight",
                             {to_int64_checked(config.expert_count), hidden})
                 : absent,
      .shared_expert_gate_weight =
          routed ? scalar_gate_vector(
                       parameter("mlp.shared_expert_gate.weight", {1, hidden}),
                       config.hidden_width)
                 : absent,
      .gated_delta = std::move(recurrent)};
}

} // namespace

static TransformerExecutionConfig
resolve_qwen_hybrid_execution_config(const nlohmann::json &outer, QwenHybridFamily family) {
  const auto type = hf_config_get_opt<std::string>(outer, "model_type", "");
  const bool dense35 = family == QwenHybridFamily::Qwen35Dense;
  if ((!dense35 && type != "qwen3_next") ||
      (dense35 && type != "qwen3_5_text" && type != "qwen3_5"))
    throw std::invalid_argument("unexpected Qwen hybrid text model_type: " + type);
  const auto empty = nlohmann::json::object();
  const auto &source = dense35 && type == "qwen3_5"
      ? (outer.contains("text_config") && !outer.at("text_config").is_null()
          ? outer.at("text_config") : empty) : outer;
  if (!source.is_object())
    throw std::invalid_argument("Qwen3.5 text_config must be an object");
  TransformerExecutionConfig config;
  config.vocabulary_size =
      positive_size(source, "vocab_size", dense35 ? dense35_defaults::kVocabularySize : defaults::kVocabularySize);
  config.hidden_width =
      positive_size(source, "hidden_size", dense35 ? dense35_defaults::kHiddenWidth : defaults::kHiddenWidth);
  config.layer_count =
      positive_size(source, "num_hidden_layers", dense35 ? dense35_defaults::kLayerCount : defaults::kLayerCount);
  config.maximum_sequence_length = positive_size(
      source, "max_position_embeddings", defaults::kMaximumPositions);
  config.query_head_count =
      positive_size(source, "num_attention_heads", defaults::kQueryHeads);
  config.kv_head_count =
      positive_size(source, "num_key_value_heads", dense35 ? dense35_defaults::kKvHeads : defaults::kKvHeads);
  config.head_dimension =
      positive_size(source, "head_dim", defaults::kHeadDimension);
  config.rms_norm_epsilon = hf_config_get_opt<float>(source, "rms_norm_eps",
                                                     defaults::kRmsNormEpsilon);
  config.activation = hf_config_get_opt<std::string>(source, "hidden_act",
                                                     defaults::kActivation);
  // Conditional generation owns its LM head at the outer model level;
  // the nested bare text model's tying flag does not govern that head.
  config.tied_embeddings = hf_config_get_opt<bool>(
      dense35 && type == "qwen3_5" ? outer : source, "tie_word_embeddings", false);
  config.attention_bias =
      hf_config_get_opt<bool>(source, "attention_bias", false);
  config.output_bias = config.attention_bias;
  config.qk_norm = true;
  config.one_plus_rms_norm = true;
  config.attention_query_gate = true;
  config.split_half_rope = true;
  config.rope_scaling_factor = 1.0F;
  auto selected_rope = hf_config_get_opt_object(source, "rope_parameters");
  if (!selected_rope)
    selected_rope = hf_config_get_opt_object(source, "rope_scaling");
  const auto rope = selected_rope.value_or(nlohmann::json::object());
  config.rope_type = hf_config_get_opt<std::string>(
      rope, "rope_type",
      hf_config_get_opt<std::string>(rope, "type", "default"));
  config.rope_theta = hf_config_get_opt<float>(
      rope, "rope_theta",
      hf_config_get_opt<float>(source, "rope_theta", defaults::kRopeTheta));
  const auto factor = hf_config_get_opt<double>(
      rope, "partial_rotary_factor",
      hf_config_get_opt<double>(source, "partial_rotary_factor",
                                defaults::kPartialRotary));
  const double rotary = static_cast<double>(config.head_dimension) * factor;
  if (!std::isfinite(rotary) || rotary < 0 || rotary > config.head_dimension)
    throw std::invalid_argument("invalid Qwen hybrid partial rotary factor");
  const auto frequency_dimension = static_cast<std::size_t>(rotary);
  const auto original_context = [&] {
    return source.contains("original_max_position_embeddings")
               ? positive_size(source, "original_max_position_embeddings",
                               to_int64_checked(config.maximum_sequence_length))
               : positive_size(
                     rope, "original_max_position_embeddings",
                     to_int64_checked(config.maximum_sequence_length));
  };
  if (config.rope_type == "default" || config.rope_type == "linear" ||
      config.rope_type == "dynamic") {
    const auto scaling = config.rope_type == "default"
                             ? 1.0F
                             : hf_config_get_required<float>(rope, "factor");
    if (!std::isfinite(scaling) || scaling < 1.0F)
      throw std::invalid_argument("invalid Qwen hybrid rotary scaling factor");
    // The common request horizon is bounded by max_position_embeddings. The
    // source dynamic decorator first changes frequencies strictly beyond that
    // horizon; all admitted requests therefore use its initial default table.
    // dim=2 has a singular NTK exponent even at reference initialization.
    if (config.rope_type == "dynamic" && frequency_dimension == 2)
      throw std::invalid_argument(
          "dynamic rotary frequency dimension is singular");
    config.rope_inverse_frequencies =
        resolve_reciprocal_power_frequencies_float32(
            config.rope_theta, frequency_dimension,
            config.rope_type == "linear" ? scaling : 1.0F);
  } else if (config.rope_type == "yarn") {
    const auto context = original_context();
    const auto factor_field = rope.find("factor");
    const auto scaling =
        factor_field == rope.end() || factor_field->is_null()
            ? static_cast<double>(config.maximum_sequence_length) / context
            : hf_config_get_required<double>(rope, "factor");
    auto beta_fast =
        hf_config_get_opt<float>(rope, "beta_fast", defaults::kYarnBetaFast);
    auto beta_slow =
        hf_config_get_opt<float>(rope, "beta_slow", defaults::kYarnBetaSlow);
    // Official source treats explicit zero like its omitted beta default.
    if (beta_fast == 0)
      beta_fast = defaults::kYarnBetaFast;
    if (beta_slow == 0)
      beta_slow = defaults::kYarnBetaSlow;
    config.rope_inverse_frequencies =
        resolve_yarn_reciprocal_power_frequencies_float32(
            {frequency_dimension, config.rope_theta,
             static_cast<float>(scaling), context, beta_fast, beta_slow,
             hf_config_get_opt<bool>(rope, "truncate", true)});
    const auto magnitude_field = rope.find("attention_factor");
    if (magnitude_field != rope.end() && !magnitude_field->is_null()) {
      config.rope_magnitude =
          hf_config_get_required<float>(rope, "attention_factor");
    } else {
      const auto mscale = hf_config_get_opt<double>(rope, "mscale", 0.0);
      const auto all_dim =
          hf_config_get_opt<double>(rope, "mscale_all_dim", 0.0);
      const auto magnitude = [&](double multiplier) {
        return scaling <= 1.0 ? 1.0
                              : 1.0 + defaults::kYarnMagnitudeLogScale *
                                          multiplier * std::log(scaling);
      };
      config.rope_magnitude = static_cast<float>(
          mscale && all_dim ? magnitude(mscale) / magnitude(all_dim)
                            : magnitude(1.0));
    }
    if (!std::isfinite(config.rope_magnitude) || config.rope_magnitude <= 0)
      throw std::invalid_argument("invalid Qwen hybrid rotary attention factor");
  } else if (config.rope_type == "llama3") {
    config.rope_inverse_frequencies =
        resolve_reciprocal_power_frequencies_float32(config.rope_theta,
                                                     frequency_dimension);
    scale_rotary_frequencies_by_wavelength_float32(
        config.rope_inverse_frequencies,
        hf_config_get_required<float>(rope, "factor"),
        hf_config_get_required<float>(rope, "low_freq_factor"),
        hf_config_get_required<float>(rope, "high_freq_factor"),
        original_context());
  } else if (config.rope_type == "proportional") {
    config.rope_inverse_frequencies =
        resolve_proportional_power_frequencies_float32(
            config.rope_theta, config.head_dimension, factor,
            hf_config_get_opt<float>(rope, "factor", 1.0F));
  } else if (config.rope_type == "longrope") {
    const auto short_factors = hf_config_get_opt_array(rope, "short_factor");
    const auto long_factors = hf_config_get_opt_array(rope, "long_factor");
    if (!short_factors || !long_factors)
      throw std::invalid_argument(
          "LongRoPE requires short_factor and long_factor arrays");
    config.rope_inverse_frequencies =
        resolve_factor_scaled_power_frequencies_float32(
            config.rope_theta, frequency_dimension,
            short_factors->get<std::vector<float>>());
    config.rope_long_inverse_frequencies =
        resolve_factor_scaled_power_frequencies_float32(
            config.rope_theta, frequency_dimension,
            long_factors->get<std::vector<float>>());
    const auto context = original_context();
    config.rope_original_context_length =
        config.rope_long_inverse_frequencies.empty() ? 0 : context;
    const auto scaling = hf_config_get_opt<double>(
        rope, "factor",
        static_cast<double>(config.maximum_sequence_length) / context);
    const auto default_magnitude =
        scaling <= 1.0 ? 1.0
                       : std::sqrt(1.0 + std::log(scaling) / std::log(context));
    config.rope_magnitude = hf_config_get_opt<float>(
        rope, "attention_factor", static_cast<float>(default_magnitude));
  } else {
    throw std::runtime_error("Qwen hybrid rotary type is not implemented: " +
                             config.rope_type);
  }
  constexpr std::size_t kSineAndCosineHalves = 2;
  config.rotary_dimension =
      checked_mul(config.rope_inverse_frequencies.size(), kSineAndCosineHalves);
  if (config.rotary_dimension > config.head_dimension)
    throw std::invalid_argument(
        "Qwen hybrid rotary coordinate span exceeds its head");
  config.rope_type = config.rotary_dimension ? "materialized" : "default";
  config.rotary_split_half_span = config.rotary_dimension;

  const auto explicit_types = hf_config_get_opt_array(source, "layer_types");
  const auto interval = hf_config_get_opt<std::int64_t>(
      source, "full_attention_interval", defaults::kFullAttentionInterval);
  if (!explicit_types && interval <= 0)
    throw std::invalid_argument(
        "Qwen hybrid full_attention_interval must be positive");
  if (explicit_types && explicit_types->size() != config.layer_count)
    throw std::invalid_argument(
        "Qwen hybrid layer_types length differs from layer count");
  std::vector<std::uint8_t> rope_schedule;
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    const auto type = explicit_types
                          ? explicit_types->at(layer).get<std::string>()
                          : ((layer + 1) % static_cast<std::size_t>(interval)
                                 ? "linear_attention"
                                 : "full_attention");
    const bool full = type == "full_attention" || type == "attention";
    const bool linear =
        type == "linear_attention" || type == "conv" || type == "mamba";
    if (!linear && !full)
      throw std::invalid_argument(
          "unsupported Qwen hybrid attention layer type: " + type);
    config.layer_attention.push_back(
        full ? TransformerAttentionKind::PagedSoftmax
             : TransformerAttentionKind::GatedDelta);
    rope_schedule.push_back(full && config.rotary_dimension != 0);
  }
  config.uses_rope = TransformerLayerSchedule::from_binary_values(
      std::move(rope_schedule), config.layer_count);
  if (std::find(config.layer_attention.begin(), config.layer_attention.end(),
                TransformerAttentionKind::GatedDelta) !=
      config.layer_attention.end())
    config.gated_delta.emplace(positive_size(source, "linear_num_key_heads",
                                             defaults::kLinearKeyHeads),
                               positive_size(source, "linear_num_value_heads",
                                             defaults::kLinearValueHeads),
                               positive_size(source, "linear_key_head_dim",
                                             defaults::kLinearKeyDimension),
                               positive_size(source, "linear_value_head_dim",
                                             defaults::kLinearValueDimension),
                               positive_size(source, "linear_conv_kernel_dim",
                                             defaults::kConvolutionKernel));

  const auto experts = dense35 ? 0 : hf_config_get_opt<std::int64_t>(source, "num_experts",
                                                       defaults::kExpertCount);
  if (experts < 0)
    throw std::invalid_argument("negative Qwen3Next expert count");
  config.expert_count = static_cast<std::size_t>(experts);
  config.active_expert_count =
      config.expert_count ? positive_size(source, "num_experts_per_tok",
                                          defaults::kExpertsPerToken)
                          : 0;
  config.normalize_topk_probabilities =
      dense35 || hf_config_get_opt<bool>(source, "norm_topk_prob", true);
  const auto dense_width =
      positive_size(source, "intermediate_size", dense35 ? dense35_defaults::kIntermediateWidth : defaults::kIntermediateWidth);
  config.intermediate_width =
      config.expert_count ? positive_size(source, "moe_intermediate_size",
                                          defaults::kExpertWidth)
                          : dense_width;
  config.dense_intermediate_width =
      config.expert_count
          ? positive_size(source, "shared_expert_intermediate_size",
                          defaults::kSharedExpertWidth)
          : 0;
  config.feed_forward_composition =
      config.expert_count
          ? TransformerFeedForwardComposition::DenseAndRoutedExperts
          : TransformerFeedForwardComposition::DenseOnly;
  config.shared_expert_gate = config.expert_count != 0;
  const auto sparse_step =
      config.expert_count
          ? positive_size(source, "decoder_sparse_step", defaults::kSparseStep)
          : 1;
  const auto dense_layers = dense35 ? nlohmann::json::array() : hf_config_get_opt_array(source, "mlp_only_layers")
                                .value_or(nlohmann::json::array());
  std::vector<bool> dense_only(config.layer_count, false);
  for (const auto &entry : dense_layers) {
    if (!entry.is_number_integer())
      throw std::invalid_argument(
          "Qwen3Next mlp_only_layers must contain layer indices");
    const auto index = entry.get<std::int64_t>();
    if (index < 0 || static_cast<std::size_t>(index) >= config.layer_count)
      throw std::invalid_argument(
          "Qwen3Next dense-only layer index out of range");
    dense_only[index] = true;
  }
  std::vector<TransformerFeedForwardComposition> ffn;
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    const bool routed = config.expert_count && !dense_only[layer] &&
                        (layer + 1) % sparse_step == 0;
    ffn.push_back(routed
                      ? TransformerFeedForwardComposition::DenseAndRoutedExperts
                      : TransformerFeedForwardComposition::DenseOnly);
    config.layer_intermediate_width.push_back(
        routed ? config.dense_intermediate_width : dense_width);
  }
  config.layer_feed_forward_composition =
      TransformerFeedForwardSchedule::from_compositions(std::move(ffn));
  config.resolve_layer_geometry();
  return config;
}

static QwenHybridModelPackage
load_qwen_hybrid_hf_model_package(const std::string &model_directory, QwenHybridFamily family) {
  HFModel reader;
  if (!reader.load_config(model_directory))
    throw std::runtime_error("cannot load Qwen hybrid configuration");
  auto config = resolve_qwen_hybrid_execution_config(reader.get_config(), family);
  if (!reader.load_tensor_metadata(model_directory))
    throw std::runtime_error("cannot load Qwen hybrid tensor metadata");
  const auto root = hf_config_get_opt<std::string>(reader.get_config(), "model_type", "") == "qwen3_5"
      ? std::string("model.language_model.") : std::string("model.");
  const auto vocabulary = to_int64_checked(config.vocabulary_size);
  const auto hidden = to_int64_checked(config.hidden_width);
  auto embedding = load_transformer_hf_weight(
      reader, root + "embed_tokens.weight", {vocabulary, hidden});
  auto head = config.tied_embeddings
                  ? embedding
                  : load_transformer_hf_weight(reader, "lm_head.weight",
                                               {vocabulary, hidden});
  TransformerGlobalParameters global{
      std::move(embedding),
      load_transformer_hf_parameter(reader, root + "norm.weight", {hidden}),
      std::move(head)};
  std::vector<TransformerLayerParameters> layers;
  std::vector<TransformerRetainedExpertAuthority::Layer> experts;
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    layers.push_back(load_layer(reader, config, layer, family, root));
    TransformerRetainedExpertAuthority::Layer expert;
    if (config.has_routed_experts(layer)) {
      const auto prefix =
          "model.layers." + std::to_string(layer) + ".mlp.experts.";
      expert = load_transformer_hf_routed_experts(
          reader, prefix, config.expert_count, config.hidden_width,
          config.intermediate_width);
    }
    experts.push_back(std::move(expert));
  }
  std::shared_ptr<const TransformerRetainedExpertAuthority> authority;
  if (config.has_routed_experts())
    authority = std::make_shared<const TransformerRetainedExpertAuthority>(std::move(experts));
  auto execution = std::make_shared<const DenseTransformerExecutionModel>(
      issue_model_instance_authority(), std::move(config), std::move(global),
      std::move(layers), nullptr, nullptr, std::move(authority));
  return {std::move(execution), reader.loaded_source_identity(), family};
}

TransformerExecutionConfig resolve_qwen3_next_execution_config(const nlohmann::json &source) {
  return resolve_qwen_hybrid_execution_config(source, QwenHybridFamily::Qwen3Next);
}
TransformerExecutionConfig resolve_qwen35_execution_config(const nlohmann::json &source) {
  return resolve_qwen_hybrid_execution_config(source, QwenHybridFamily::Qwen35Dense);
}
QwenHybridModelPackage load_qwen3_next_hf_model_package(const std::string &directory) {
  return load_qwen_hybrid_hf_model_package(directory, QwenHybridFamily::Qwen3Next);
}
QwenHybridModelPackage load_qwen35_hf_model_package(const std::string &directory) {
  return load_qwen_hybrid_hf_model_package(directory, QwenHybridFamily::Qwen35Dense);
}

static QwenHybridModelPackage
load_qwen_hybrid_gguf_model_package(const std::string &model_file, QwenHybridFamily family) {
  auto packed = load_q1_2_packed_gguf_model_package(model_file);
  const auto &source = packed->model_config();
  const bool dense35 = family == QwenHybridFamily::Qwen35Dense;
  if (source.architecture != (dense35 ? "qwen35" : "qwen3next") || !source.gated_delta)
    throw std::invalid_argument("expected the selected Qwen hybrid GGUF source");
  TransformerExecutionConfig config;
  config.vocabulary_size = source.vocabulary_size;
  config.hidden_width = source.embedding_length;
  config.layer_count = source.layer_count;
  config.maximum_sequence_length = source.context_length;
  config.query_head_count = source.head_count;
  config.kv_head_count = source.kv_head_count;
  config.head_dimension = source.head_dimension;
  config.rms_norm_epsilon = source.rms_norm_epsilon;
  config.rope_theta = source.rope_frequency_base;
  config.tied_embeddings = source.tied_embeddings;
  config.qk_norm = true;
  config.one_plus_rms_norm = false; // GGUF normalizers already include the +1.
  config.activation = "silu";
  config.attention_query_gate = true;
  config.split_half_rope = true;
  config.rotary_dimension = source.layer_rotary_dimension.front();
  config.rotary_split_half_span = config.rotary_dimension;
  config.rope_inverse_frequencies = source.rope_inverse_frequencies;
  config.rope_scaling_factor = source.rope_scaling_factor;
  config.rope_type = source.rope_type;
  config.uses_rope = TransformerLayerSchedule::from_binary_values(source.uses_rope, source.layer_count);
  const auto &g = *source.gated_delta;
  if (std::any_of(g.recurrent_layers.begin(), g.recurrent_layers.end(),
                  [](auto value) { return value != 0; }))
    config.gated_delta.emplace(g.key_heads, g.value_heads, g.key_dimension,
                               g.value_dimension, g.convolution_kernel, g.head_order);
  for (const auto recurrent : g.recurrent_layers)
    config.layer_attention.push_back(recurrent ? TransformerAttentionKind::GatedDelta
                                              : TransformerAttentionKind::PagedSoftmax);
  config.expert_count = source.expert_count;
  config.active_expert_count = source.active_expert_count;
  config.intermediate_width = dense35 ? source.feed_forward_length : source.expert_feed_forward_length;
  config.dense_intermediate_width = source.shared_expert_feed_forward_length;
  config.feed_forward_composition = dense35 ? TransformerFeedForwardComposition::DenseOnly
      : TransformerFeedForwardComposition::DenseAndRoutedExperts;
  config.shared_expert_gate = source.shared_expert_gate;
  config.normalize_topk_probabilities = source.normalize_topk_probabilities;
  config.layer_intermediate_width.assign(source.layer_count, dense35 ? config.intermediate_width : config.dense_intermediate_width);
  config.resolve_layer_geometry();
  auto loaded = load_dense_transformer_packed_representation(packed);
  auto execution = std::make_shared<const DenseTransformerExecutionModel>(
      issue_model_instance_authority(), std::move(config), std::move(loaded.global),
      std::move(loaded.layers), std::move(loaded.packed_source),
      std::move(loaded.semantic_owner), std::move(loaded.packed_expert_authority));
  return {std::move(execution), packed->capability().source_identity, family};
}

QwenHybridModelPackage load_qwen3_next_gguf_model_package(const std::string &file) {
  return load_qwen_hybrid_gguf_model_package(file, QwenHybridFamily::Qwen3Next);
}
QwenHybridModelPackage load_qwen35_gguf_model_package(const std::string &file) {
  return load_qwen_hybrid_gguf_model_package(file, QwenHybridFamily::Qwen35Dense);
}

std::shared_ptr<const DenseTransformerExecutionModel>
adapt_qwen_hybrid_for_common_execution(
    std::shared_ptr<const QwenHybridModelPackage> package) {
  if (!package || !package->execution)
    throw std::invalid_argument("Qwen hybrid common model package is absent");
  const auto &source = *package->execution;
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(source.config().layer_count);
  for (std::size_t layer = 0; layer < source.config().layer_count; ++layer)
    layers.push_back(source.layer(layer));
  return std::make_shared<const DenseTransformerExecutionModel>(
      source.model_instance(), source.config(), source.global(),
      std::move(layers), source.packed_source(), std::move(package),
      source.packed_expert_authority(), source.activation_storage());
}

std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_qwen_hybrid_for_common_vulkan(
    std::shared_ptr<const QwenHybridModelPackage> package) {
  auto model = adapt_qwen_hybrid_for_common_execution(package);
  return adapt_dense_transformer_execution_for_common_vulkan(
      std::move(model), std::move(package),
      TransformerVulkanEvaluationComposition::PerLayer);
}

} // namespace vulformer
