#include "execution/architectures/vision/gemma4_vision_transformer.hpp"

#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "model/hf/hf_model.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace vulformer {
namespace {

std::int64_t dimension(const nlohmann::json &config, const char *name) {
  const auto &value = config.at(name);
  if (value.is_number_integer()) {
    const auto bound =
        value.is_number_unsigned()
            ? checked::try_narrow<std::int64_t>(value.get<std::uint64_t>())
            : checked::try_narrow<std::int64_t>(value.get<std::int64_t>());
    if (bound && bound.value() > 0)
      return bound.value();
  }
  throw std::invalid_argument(
      std::string("Invalid Gemma 4 vision dimension: ") + name);
}

std::int64_t extent(std::int64_t left, std::int64_t right) {
  const auto value = checked::try_multiply(left, right);
  if (!value)
    throw std::overflow_error("Gemma 4 vision tensor shape overflows");
  return value.value();
}

} // namespace

std::shared_ptr<const Gemma4VisionTransformerPackage>
load_gemma4_vision_transformer(const std::filesystem::path &model,
                               std::string_view vision_prefix,
                               std::string_view text_projection_name,
                               std::size_t text_width) try {
  HFModel reader;
  if (!reader.load_config(model.string()))
    throw std::invalid_argument("Cannot read Gemma 4 vision configuration");
  const auto &config = reader.get_config().at("vision_config");
  const auto &rope = config.at("rope_parameters");
  if (config.at("model_type") != "gemma4_vision" ||
      config.at("hidden_activation") != "gelu_pytorch_tanh" ||
      config.value("attention_bias", false) ||
      config.value("use_clipped_linears", false) ||
      rope.at("rope_type") != "default" ||
      config.value("output_proj_dims", config.at("hidden_size")) !=
          config.at("hidden_size"))
    throw std::invalid_argument(
        "Unsupported Gemma 4 vision Transformer profile");

  const auto patch = dimension(config, "patch_size");
  const auto pool = dimension(config, "pooling_kernel_size");
  const auto positions = dimension(config, "position_embedding_size");
  const auto hidden = dimension(config, "hidden_size");
  const auto intermediate = dimension(config, "intermediate_size");
  const auto heads = dimension(config, "num_attention_heads");
  const auto kv_heads = dimension(config, "num_key_value_heads");
  const auto width = dimension(config, "head_dim");
  const auto total_layers = dimension(config, "num_hidden_layers");
  const auto text = checked::try_narrow<std::int64_t>(text_width);
  const auto epsilon = config.at("rms_norm_eps").get<float>();
  const auto theta = rope.at("rope_theta").get<float>();
  constexpr auto spatial_axes = 2;
  if (heads % kv_heads || width % (2 * spatial_axes) || pool > positions ||
      !text || !text.value() || !std::isfinite(epsilon) || epsilon <= 0.0f ||
      !std::isfinite(theta) || theta <= 0.0f)
    throw std::invalid_argument("Invalid Gemma 4 vision attention geometry");

  if (!reader.load_tensor_metadata(model.string()))
    throw std::invalid_argument("Cannot read Gemma 4 vision weights");
  const std::string prefix(vision_prefix);
  const auto param = [&](std::string suffix, std::vector<std::int64_t> shape) {
    return load_transformer_hf_parameter(reader, prefix + suffix, shape);
  };
  const auto matrix = [&](std::string suffix, std::int64_t n, std::int64_t k) {
    return load_transformer_hf_weight(reader, prefix + suffix, {n, k});
  };
  const auto query = extent(heads, width);
  const auto key = extent(kv_heads, width);
  std::vector<Gemma4VisionTransformerLayer> layers;
  for (std::int64_t i = 0; i < total_layers; ++i) {
    const auto layer = "encoder.layers." + std::to_string(i) + ".";
    layers.push_back({
        .input_norm = param(layer + "input_layernorm.weight", {hidden}),
        .query_norm = param(layer + "self_attn.q_norm.weight", {width}),
        .key_norm = param(layer + "self_attn.k_norm.weight", {width}),
        .query =
            matrix(layer + "self_attn.q_proj.linear.weight", query, hidden),
        .key = matrix(layer + "self_attn.k_proj.linear.weight", key, hidden),
        .value = matrix(layer + "self_attn.v_proj.linear.weight", key, hidden),
        .attention_output =
            matrix(layer + "self_attn.o_proj.linear.weight", hidden, query),
        .attention_norm =
            param(layer + "post_attention_layernorm.weight", {hidden}),
        .mlp_input_norm =
            param(layer + "pre_feedforward_layernorm.weight", {hidden}),
        .mlp_output_norm =
            param(layer + "post_feedforward_layernorm.weight", {hidden}),
        .gate =
            matrix(layer + "mlp.gate_proj.linear.weight", intermediate, hidden),
        .up = matrix(layer + "mlp.up_proj.linear.weight", intermediate, hidden),
        .down =
            matrix(layer + "mlp.down_proj.linear.weight", hidden, intermediate),
    });
  }
  const auto standardize = config.value("standardize", false);
  const auto bias =
      standardize ? param("std_bias", {hidden}) : ModelExecutionTensorBinding{};
  const auto scale = standardize ? param("std_scale", {hidden})
                                 : ModelExecutionTensorBinding{};
  const auto patch_width =
      extent(extent(patch, patch), Gemma4VisionTransformerGeometry::channels);
  Gemma4VisionTransformerGeometry geometry{
      static_cast<std::size_t>(patch),
      static_cast<std::size_t>(pool),
      static_cast<std::size_t>(positions),
      static_cast<std::size_t>(hidden),
      static_cast<std::size_t>(intermediate),
      static_cast<std::size_t>(heads),
      static_cast<std::size_t>(kv_heads),
      static_cast<std::size_t>(width),
      epsilon,
      theta};
  return std::make_shared<const Gemma4VisionTransformerPackage>(
      Gemma4VisionTransformerPackage{
          geometry,
          matrix("patch_embedder.input_proj.weight", hidden, patch_width),
          param("patch_embedder.position_embedding_table",
                {spatial_axes, positions, hidden}),
          std::move(layers), std::move(bias), std::move(scale),
          load_transformer_hf_weight(reader, std::string(text_projection_name),
                                     {text.value(), hidden})});
} catch (const DenseTransformerRepresentationError &error) {
  throw std::invalid_argument("Invalid Gemma 4 vision tensor '" +
                              error.tensor() + "'");
}

} // namespace vulformer
