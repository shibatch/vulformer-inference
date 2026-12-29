#include "execution/architectures/diffusion_gemma/diffusion_gemma_package.hpp"

#include "core/checked/checked.hpp"
#include "model/hf/hf_model.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vulformer::diffusion_gemma {
namespace {

using Json = nlohmann::json;

std::size_t positive_size(const Json &value, const char *field) {
  if (value.is_number_integer()) {
    const auto size = value.is_number_unsigned()
                          ? checked::try_narrow<int>(value.get<std::uint64_t>())
                          : checked::try_narrow<int>(value.get<std::int64_t>());
    if (size && size.value() > 0)
      return static_cast<std::size_t>(size.value());
  }
  throw std::invalid_argument(
      std::string("Invalid DiffusionGemma dimension: ") + field);
}

std::size_t dimension(const Json &config, const char *key) {
  return positive_size(config.at(key), key);
}

std::size_t global_dimension(const Json &config, const char *key,
                             std::size_t default_value) {
  const auto found = config.find(key);
  return found == config.end() || found->is_null() ? default_value
                                                   : positive_size(*found, key);
}

TransformerExecutionConfig resolve_text_config(const Json &text) {
  if (text.at("model_type") != "diffusion_gemma_text" ||
      text.value("hidden_activation", std::string("gelu_pytorch_tanh")) !=
          "gelu_pytorch_tanh" ||
      text.value("attention_bias", false) ||
      !text.value("tie_word_embeddings", true) ||
      text.contains("per_layer_config"))
    throw std::invalid_argument("Unsupported DiffusionGemma text profile");

  TransformerExecutionConfig config;
  config.vocabulary_size = dimension(text, "vocab_size");
  config.hidden_width = dimension(text, "hidden_size");
  config.intermediate_width = dimension(text, "moe_intermediate_size");
  config.dense_intermediate_width = dimension(text, "intermediate_size");
  config.layer_count = dimension(text, "num_hidden_layers");
  config.maximum_sequence_length = dimension(text, "max_position_embeddings");
  config.query_head_count = dimension(text, "num_attention_heads");
  config.kv_head_count = dimension(text, "num_key_value_heads");
  config.head_dimension = dimension(text, "head_dim");
  config.expert_count = dimension(text, "num_experts");
  config.active_expert_count = dimension(text, "top_k_experts");
  const auto window = dimension(text, "sliding_window");
  constexpr std::size_t default_global_head_width = 512;
  const auto global_head =
      global_dimension(text, "global_head_dim", default_global_head_width);
  const auto global_kv = global_dimension(text, "num_global_key_value_heads",
                                          config.kv_head_count);
  if (config.head_dimension % 2 || global_head % 2)
    throw std::invalid_argument(
        "DiffusionGemma RoPE requires even head widths");

  constexpr float default_logit_softcap = 30.0f;
  config.rms_norm_epsilon = text.value("rms_norm_eps", 1.0e-6f);
  config.final_logit_softcap =
      text.value("final_logit_softcapping", default_logit_softcap);
  config.tied_embeddings = true;
  config.qk_norm = true;
  config.full_attention_image_blocks =
      text.value("use_bidirectional_attention", Json(nullptr)) == "vision";
  config.value_norm = true;
  config.gelu_activation = true;
  config.activation = "gelu_pytorch_tanh";
  config.embedding_scale = std::sqrt(static_cast<float>(config.hidden_width));
  config.attention_scale = 1.0f;
  config.post_attention_norm_before_residual = true;
  config.pre_feedforward_norm = true;
  config.post_feedforward_norm = true;
  config.layer_output_scalar = true;
  config.feed_forward_composition =
      TransformerFeedForwardComposition::DenseAndRoutedExperts;
  config.routed_activation = TransformerRoutedActivation::GeluMultiply;
  config.routing_transform =
      TransformerRoutingTransform::NormalizedResidualWithScales;
  config.cpu_expert_contribution_order = CpuExpertContributionOrder::ExpertId;
  config.split_half_rope = true;
  config.rope_scaling_factor = 1.0f;
  config.rope_type = "default";
  const auto &rope = text.at("rope_parameters");
  const auto &sliding = rope.at("sliding_attention");
  const auto &full = rope.at("full_attention");
  if (sliding.at("rope_type") != "default" ||
      full.at("rope_type") != "proportional" ||
      sliding.value("partial_rotary_factor", 1.0f) != 1.0f)
    throw std::invalid_argument("Unsupported DiffusionGemma rotary encoding");
  const auto full_factor = full.at("partial_rotary_factor").get<double>();
  if (!std::isfinite(full_factor) || full_factor <= 0 || full_factor > 1)
    throw std::invalid_argument("Invalid DiffusionGemma rotary proportion");
  const auto full_rotary =
      static_cast<std::size_t>(full_factor * (global_head / 2)) * 2;
  const auto sliding_theta = sliding.at("rope_theta").get<float>();
  const auto full_theta = full.at("rope_theta").get<float>();
  const auto full_scale = full.value("factor", 1.0f);
  config.rope_theta = full_theta;
  config.rotary_dimension = config.head_dimension;
  const auto &kinds = text.at("layer_types");
  if (!kinds.is_array() || kinds.size() != config.layer_count)
    throw std::invalid_argument("Invalid DiffusionGemma attention schedule");
  config.uses_rope = TransformerLayerSchedule::all_rope(config.layer_count);
  for (const auto &kind : kinds) {
    const bool local = kind == "sliding_attention";
    if (!local && kind != "full_attention")
      throw std::invalid_argument("Unsupported DiffusionGemma attention kind");
    const auto heads = local ? config.kv_head_count : global_kv;
    const auto width = local ? config.head_dimension : global_head;
    config.layer_kv_head_count.push_back(heads);
    config.layer_head_dimension.push_back(width);
    config.layer_query_projection_width.push_back(
        checked::try_multiply(config.query_head_count, width).value());
    config.layer_kv_projection_width.push_back(
        checked::try_multiply(heads, width).value());
    config.layer_rotary_dimension.push_back(local ? config.head_dimension
                                                  : full_rotary);
    config.layer_rope_theta.push_back(local ? sliding_theta : full_theta);
    config.layer_rope_scaling_factor.push_back(local ? 1.0f : full_scale);
    config.layer_sliding_attention.push_back(static_cast<std::uint8_t>(local));
    config.layer_sliding_window.push_back(local ? window : 0);
    config.layer_value_from_key_projection.push_back(
        static_cast<std::uint8_t>(!local));
  }
  config.resolve_layer_geometry();
  return config;
}

ModelExecutionTensorBinding unit_scale(std::size_t width) {
  const auto desc = TensorDesc::f32({static_cast<std::int64_t>(width)});
  auto storage = TensorStorage::make_host_for_overwrite(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  std::fill_n(reinterpret_cast<float *>(storage->host_ptr()), width, 1.0f);
  return ModelExecutionTensorBinding::generated_parameter(
      TensorHandle(desc, std::move(storage)));
}

std::int64_t tensor_width(std::size_t dimension) {
  return checked::try_narrow<std::int64_t>(dimension).value();
}

} // namespace

void CanvasSamplingPolicy::validate() const {
  if (!denoising_steps || !std::isfinite(temperature_minimum) ||
      !std::isfinite(temperature_maximum) || temperature_minimum < 0.0f ||
      temperature_maximum <= temperature_minimum ||
      !std::isfinite(entropy_bound) || entropy_bound <= 0.0f ||
      !std::isfinite(confidence_threshold) || confidence_threshold <= 0.0f)
    throw std::invalid_argument(
        "Invalid DiffusionGemma sampling configuration");
}

ModelPackage load_model_package(const std::filesystem::path &root) try {
  HFModel reader;
  if (!reader.load_config(root.string()))
    throw std::invalid_argument("Cannot read DiffusionGemma configuration");
  const auto &source = reader.get_config();
  if (source.at("model_type") != "diffusion_gemma" ||
      !source.value("tie_word_embeddings", true))
    throw std::invalid_argument("Unsupported DiffusionGemma model profile");
  auto config = resolve_text_config(source.at("text_config"));
  const auto canvas = dimension(source, "canvas_length");
  if (canvas >= config.maximum_sequence_length ||
      !std::isfinite(config.final_logit_softcap) ||
      config.final_logit_softcap <= 0)
    throw std::invalid_argument(
        "Invalid DiffusionGemma canvas or logit softcap");
  Json generation = Json::object();
  if (std::ifstream input(root / "generation_config.json"); input)
    generation = Json::parse(input);
  CanvasSamplingPolicy sampling;
  if (const auto steps = generation.find("max_denoising_steps");
      steps != generation.end() && !steps->is_null())
    sampling.denoising_steps = positive_size(*steps, "max_denoising_steps");
  sampling.temperature_minimum =
      generation.value("t_min", sampling.temperature_minimum);
  sampling.temperature_maximum =
      generation.value("t_max", sampling.temperature_maximum);
  if (const auto stability = generation.find("stability_threshold");
      stability != generation.end() && !stability->is_null()) {
    if (!stability->is_number_integer())
      throw std::invalid_argument("Invalid DiffusionGemma stability threshold");
    if (*stability == 0)
      sampling.stability_steps = 0;
    else
      sampling.stability_steps =
          positive_size(*stability, "stability_threshold");
  }
  sampling.confidence_threshold =
      generation.value("confidence_threshold", sampling.confidence_threshold);
  if (const auto it = generation.find("sampler_config");
      it != generation.end() && !it->is_null()) {
    if (it->value("_cls_name", "") != "EntropyBoundSamplerConfig")
      throw std::invalid_argument("Unsupported DiffusionGemma canvas sampler");
    sampling.entropy_bound = it->at("entropy_bound").get<float>();
  }
  sampling.validate();

  auto eos = generation.value(
      "eos_token_id",
      source.at("text_config").value("eos_token_id", Json(nullptr)));
  if (eos.is_number_integer())
    eos = Json::array({eos});
  std::vector<std::int64_t> eos_tokens;
  if (!eos.is_null()) {
    if (!eos.is_array())
      throw std::invalid_argument("Invalid DiffusionGemma end token list");
    for (const auto &id : eos) {
      if (!id.is_number_integer())
        throw std::invalid_argument("Invalid DiffusionGemma end token");
      const auto token = id.get<std::int64_t>();
      if (token < 0 ||
          static_cast<std::uint64_t>(token) >= config.vocabulary_size)
        throw std::invalid_argument(
            "DiffusionGemma end token is outside the vocabulary");
      eos_tokens.push_back(token);
    }
  }

  if (!reader.load_tensor_metadata(root.string()))
    throw std::invalid_argument("Cannot read DiffusionGemma weights");

  const auto hidden = tensor_width(config.hidden_width);
  const auto dense = tensor_width(config.dense_intermediate_width);
  const auto moe = tensor_width(config.intermediate_width);
  const auto experts = tensor_width(config.expert_count);
  const auto embedding = load_transformer_hf_weight(
      reader, "model.decoder.embed_tokens.weight",
      {tensor_width(config.vocabulary_size), hidden});
  const auto norm = load_transformer_hf_parameter(
      reader, "model.decoder.norm.weight", {hidden});
  const TransformerGlobalParameters global{.token_embedding = embedding,
                                           .final_norm_weight = norm,
                                           .lm_head = embedding};

  std::vector<TransformerLayerParameters> encoder_layers, decoder_layers;
  std::vector<TransformerRetainedExpertAuthority::Layer> expert_layers;
  encoder_layers.reserve(config.layer_count);
  decoder_layers.reserve(config.layer_count);
  expert_layers.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    const auto prefix = "model.decoder.layers." + std::to_string(layer) + ".";
    const auto query = tensor_width(config.query_projection_width(layer));
    const auto kv = tensor_width(config.kv_projection_width(layer));
    const auto head = tensor_width(config.attention_head_dimension(layer));
    const auto param = [&](const char *name, std::vector<std::int64_t> shape) {
      return load_transformer_hf_parameter(reader, prefix + name, shape);
    };
    const auto weight = [&](const char *name, std::vector<std::int64_t> shape) {
      return load_transformer_hf_weight(reader, prefix + name, shape);
    };
    const auto input_norm = param("input_layernorm.weight", {hidden});
    const auto q = weight("self_attn.q_proj.weight", {query, hidden});
    const auto k = weight("self_attn.k_proj.weight", {kv, hidden});
    const auto v =
        config.layer_is_sliding(layer)
            ? std::optional(weight("self_attn.v_proj.weight", {kv, hidden}))
            : std::nullopt;
    const auto attention_out =
        weight("self_attn.o_proj.weight", {hidden, query});
    const auto post_attention_norm =
        param("post_attention_layernorm.weight", {hidden});
    const auto gate = weight("mlp.gate_proj.weight", {dense, hidden});
    const auto up = weight("mlp.up_proj.weight", {dense, hidden});
    const auto down = weight("mlp.down_proj.weight", {hidden, dense});
    const auto query_norm = param("self_attn.q_norm.weight", {head});
    const auto key_norm = param("self_attn.k_norm.weight", {head});
    const auto ff_pre = param("pre_feedforward_layernorm.weight", {hidden});
    const auto ff_post = param("post_feedforward_layernorm_1.weight", {hidden});
    const auto router = param("router.proj.weight", {experts, hidden});
    const auto router_scale = param("router.scale", {hidden});
    const auto expert_scale = param("router.per_expert_scale", {experts});
    const auto expert_pre =
        param("pre_feedforward_layernorm_2.weight", {hidden});
    const auto expert_post =
        param("post_feedforward_layernorm_2.weight", {hidden});
    const auto hybrid_post =
        param("post_feedforward_layernorm.weight", {hidden});
    const auto value_norm = unit_scale(static_cast<std::size_t>(head));
    const auto bind_scalar = [&](ModelExecutionTensorBinding scalar) {
      return TransformerLayerParameters{
          .input_norm_weight = input_norm,
          .query_weight = q,
          .key_weight = k,
          .value_weight = v,
          .output_weight = attention_out,
          .post_attention_norm_weight = post_attention_norm,
          .gate_weight = gate,
          .up_weight = up,
          .down_weight = down,
          .query_norm_weight = query_norm,
          .key_norm_weight = key_norm,
          .pre_feedforward_norm_weight = ff_pre,
          .post_feedforward_norm_weight = ff_post,
          .layer_scalar = std::move(scalar),
          .router_weight = router,
          .router_scale = router_scale,
          .router_expert_scale = expert_scale,
          .expert_pre_norm_weight = expert_pre,
          .expert_post_norm_weight = expert_post,
          .hybrid_post_norm_weight = hybrid_post,
          .value_norm_weight = value_norm,
      };
    };
    encoder_layers.push_back(bind_scalar(load_transformer_hf_parameter(
        reader,
        "model.encoder.language_model.layers." + std::to_string(layer) +
            ".layer_scalar",
        {1})));
    decoder_layers.push_back(bind_scalar(param("layer_scalar", {1})));
    expert_layers.push_back({
        .gate_up = load_transformer_hf_expert_weights(
            reader, prefix + "experts.gate_up_proj",
            {experts, 2 * moe, hidden}),
        .down = load_transformer_hf_expert_weights(
            reader, prefix + "experts.down_proj", {experts, hidden, moe}),
    });
  }

  const auto expert_authority =
      std::make_shared<const TransformerRetainedExpertAuthority>(
          std::move(expert_layers));
  auto encoder = std::make_shared<const DenseTransformerExecutionModel>(
      issue_model_instance_authority(), config, global,
      std::move(encoder_layers), nullptr, nullptr, expert_authority);
  auto decoder = std::make_shared<const DenseTransformerExecutionModel>(
      issue_model_instance_authority(), std::move(config), global,
      std::move(decoder_layers), nullptr, nullptr, expert_authority);
  const std::string condition = "model.decoder.self_conditioning.";
  return {canvas,
          std::move(encoder),
          std::move(decoder),
          {load_transformer_hf_parameter(reader, condition + "pre_norm.weight",
                                         {hidden}),
           load_transformer_hf_weight(reader, condition + "gate_proj.weight",
                                      {dense, hidden}),
           load_transformer_hf_weight(reader, condition + "up_proj.weight",
                                      {dense, hidden}),
           load_transformer_hf_weight(reader, condition + "down_proj.weight",
                                      {hidden, dense})},
          sampling,
          std::move(eos_tokens)};
} catch (const DenseTransformerRepresentationError &error) {
  using Kind = DenseTransformerRepresentationErrorKind;
  const char *reason = nullptr;
  switch (error.kind()) {
  case Kind::MissingTensor:
    reason = "missing tensor";
    break;
  case Kind::UnsupportedTensor:
    reason = "unexpected shape or storage type";
    break;
  case Kind::TensorShapeOverflow:
    reason = "tensor shape overflows";
    break;
  case Kind::UnreadableTensor:
    reason = "cannot read tensor";
    break;
  case Kind::TensorByteExtentMismatch:
    reason = "declared tensor extent differs from its payload";
    break;
  case Kind::TensorConversionFailed:
    reason = "cannot convert tensor";
    break;
  case Kind::UnsupportedAttentionGeometry:
    reason = "unsupported attention geometry";
    break;
  }
  throw std::invalid_argument("DiffusionGemma weight '" + error.tensor() +
                              "': " + reason);
}

} // namespace vulformer::diffusion_gemma
