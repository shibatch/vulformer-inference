#include "execution/architectures/digit_diffusion/digit_diffusion_package.hpp"

#include "core/checked/checked.hpp"
#include "model/hf/hf_model.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace vulformer::digit_diffusion {
namespace {

using Shape = std::initializer_list<std::size_t>;
using Json = nlohmann::json;

int dimension(const Json &config, const char *key) {
  const auto &value = config.at(key);
  const auto narrowed =
      value.is_number_unsigned()
          ? checked::try_narrow<int>(value.get<std::uint64_t>())
      : value.is_number_integer()
          ? checked::try_narrow<int>(value.get<std::int64_t>())
          : checked::try_narrow<int>(0);
  if (!narrowed || narrowed.value() <= 0)
    throw std::invalid_argument(
        std::string("Invalid digit diffusion dimension: ") + key);
  return narrowed.value();
}

// The model prepares matrix dimensions as int, matching the host GEMM owner.
int matrix_extent(int left, int right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::invalid_argument("Digit diffusion matrix dimension overflows");
  return result.value();
}

Geometry read_geometry(const Json &config) {
  Geometry g{
      .height = dimension(config, "image_height"),
      .width = dimension(config, "image_width"),
      .max_digits = dimension(config, "max_digits"),
      .slot_width = dimension(config, "slot_width"),
      .embedding_dim = dimension(config, "embedding_dim"),
      .token_embedding_dim = dimension(config, "token_embedding_dim"),
      .condition_channels = dimension(config, "condition_channels"),
      .attention_heads = dimension(config, "attention_heads"),
      .diffusion_steps = dimension(config, "diffusion_steps"),
      .channels = {},
  };
  matrix_extent(g.height, g.width);
  matrix_extent(g.max_digits, g.slot_width);
  matrix_extent(g.max_digits, g.token_embedding_dim);
  if (g.diffusion_steps < 2)
    throw std::invalid_argument(
        "Digit diffusion requires at least two training steps");

  const auto &multipliers = config.at("channel_mults");
  if (!multipliers.is_array() || multipliers.empty())
    throw std::invalid_argument(
        "Digit diffusion requires at least one U-Net stage");
  const int base_channels = dimension(config, "base_channels");
  int height = g.height;
  int width = g.width;
  for (const auto &multiplier : multipliers) {
    if (!multiplier.is_number())
      throw std::invalid_argument("Invalid digit diffusion channel multiplier");
    // The reference truncates base_channels * multiplier toward zero.
    const double channels =
        static_cast<double>(base_channels) * multiplier.get<double>();
    if (!std::isfinite(channels) || channels < normalization_groups ||
        channels > std::numeric_limits<int>::max())
      throw std::invalid_argument("Invalid digit diffusion stage width");
    const auto count = static_cast<int>(channels);
    if (count % normalization_groups != 0)
      throw std::invalid_argument(
          "Digit diffusion stage width must fit GroupNorm");
    matrix_extent(count, 2 * spatial_kernel * spatial_kernel);
    if (!g.channels.empty()) {
      if (height % resampling_stride != 0 || width % resampling_stride != 0)
        throw std::invalid_argument(
            "Digit diffusion down/up stages cannot restore the skip shape");
      height /= resampling_stride;
      width /= resampling_stride;
    }
    g.channels.push_back(count);
  }
  if (g.channels.back() % g.attention_heads != 0)
    throw std::invalid_argument(
        "Digit diffusion attention width must fit its heads");
  const auto input_channels = checked::try_add(g.condition_channels, 1);
  if (!input_channels)
    throw std::invalid_argument("Digit diffusion conditioning width overflows");
  matrix_extent(input_channels.value(), spatial_kernel * spatial_kernel);
  return g;
}

} // namespace

// The loader owns source discovery and typed, shape-checked reads. The
// execution path never decodes the container or looks up tensor names.
class ModelPackage::Loader {
public:
  explicit Loader(const std::string &directory) {
    if (!reader_.load_config(directory))
      throw std::invalid_argument("Cannot read digit diffusion config.json");
    geometry = read_geometry(reader_.get_config());
    if (!reader_.load_tensor_metadata(directory))
      throw std::invalid_argument(
          "Cannot read digit diffusion model.safetensors");
  }

  std::vector<float> tensor(const std::string &name, Shape shape) {
    HFModel::TensorInfo info;
    if (!reader_.get_tensor_info(name, info))
      throw std::invalid_argument("Missing digit diffusion tensor: " + name);
    if (info.dtype != "F32" || !std::ranges::equal(info.shape, shape))
      throw std::invalid_argument(
          "Digit diffusion tensor has unexpected shape or dtype: " + name);

    std::vector<std::uint8_t> raw;
    if (!reader_.read_tensor_data(name, raw))
      throw std::invalid_argument("Cannot read digit diffusion tensor: " +
                                  name);
    return HFModel::to_float32(raw, info.dtype);
  }

  Affine norm(const std::string &name, std::size_t channels) {
    return {tensor(name + ".weight", {channels}),
            tensor(name + ".bias", {channels})};
  }

  Affine linear(const std::string &name, std::size_t in, std::size_t out) {
    return {tensor(name + ".weight", {out, in}), tensor(name + ".bias", {out})};
  }

  Affine conv(const std::string &name, std::size_t in, std::size_t out,
              std::size_t kernel) {
    return {tensor(name + ".weight", {out, in, kernel, kernel}),
            tensor(name + ".bias", {out})};
  }

  ResidualBlock residual(const std::string &name, std::size_t in,
                         std::size_t out) {
    return {norm(name + ".norm1", in),
            conv(name + ".conv1", in, out, spatial_kernel),
            linear(name + ".embedding", geometry.embedding_dim, out),
            norm(name + ".norm2", out),
            conv(name + ".conv2", out, out, spatial_kernel),
            in == out ? Affine{} : conv(name + ".skip", in, out, 1)};
  }

  std::vector<ResidualBlock> down_blocks() {
    std::vector<ResidualBlock> blocks;
    for (std::size_t i = 0; i < geometry.channels.size(); ++i) {
      const auto channels = geometry.channels[i];
      blocks.push_back(
          residual("down_blocks." + std::to_string(i), channels, channels));
    }
    return blocks;
  }

  std::vector<Affine> downsamples() {
    std::vector<Affine> layers;
    for (std::size_t i = 1; i < geometry.channels.size(); ++i)
      layers.push_back(conv("downsamples." + std::to_string(i - 1),
                            geometry.channels[i - 1], geometry.channels[i],
                            resampling_kernel));
    return layers;
  }

  SpatialAttention attention() {
    const auto channels = static_cast<std::size_t>(geometry.channels.back());
    return {norm("mid_attention.norm", channels),
            conv("mid_attention.qkv", channels, 3 * channels, 1),
            conv("mid_attention.proj", channels, channels, 1)};
  }

  std::vector<Affine> upsamples() {
    std::vector<Affine> layers;
    for (std::size_t i = geometry.channels.size() - 1; i > 0; --i) {
      const auto in = static_cast<std::size_t>(geometry.channels[i]);
      const auto out = static_cast<std::size_t>(geometry.channels[i - 1]);
      const auto name = "upsamples." + std::to_string(layers.size());
      layers.push_back({tensor(name + ".weight",
                               {in, out, resampling_kernel, resampling_kernel}),
                        tensor(name + ".bias", {out})});
    }
    return layers;
  }

  std::vector<ResidualBlock> up_blocks() {
    std::vector<ResidualBlock> blocks;
    for (std::size_t i = geometry.channels.size() - 1; i > 0; --i) {
      const auto out = geometry.channels[i - 1];
      blocks.push_back(
          residual("up_blocks." + std::to_string(blocks.size()), 2 * out, out));
    }
    return blocks;
  }

  Geometry geometry;

private:
  HFModel reader_;
};

ModelPackage::ModelPackage(Loader &loader)
    : geometry(loader.geometry),
      time_in(loader.linear("time_embedding.1", time_embedding_width,
                            geometry.embedding_dim)),
      time_out(loader.linear("time_embedding.3", geometry.embedding_dim,
                             geometry.embedding_dim)),
      token_embedding(loader.tensor(
          "token_embedding.weight",
          {vocabulary_size,
           static_cast<std::size_t>(geometry.token_embedding_dim)})),
      position_embedding(loader.tensor(
          "position_embedding",
          {static_cast<std::size_t>(geometry.max_digits),
           static_cast<std::size_t>(geometry.token_embedding_dim)})),
      length_embedding(
          loader.tensor("length_embedding.weight",
                        {static_cast<std::size_t>(geometry.max_digits) + 1,
                         static_cast<std::size_t>(geometry.embedding_dim)})),
      condition_in(loader.linear(
          "condition_mlp.0", geometry.max_digits * geometry.token_embedding_dim,
          geometry.embedding_dim)),
      condition_out(loader.linear("condition_mlp.2", geometry.embedding_dim,
                                  geometry.embedding_dim)),
      spatial_embedding(loader.tensor(
          "spatial_condition.weight",
          {vocabulary_size,
           static_cast<std::size_t>(geometry.condition_channels)})),
      input(loader.conv("input_conv", 1 + geometry.condition_channels,
                        geometry.channels.front(), spatial_kernel)),
      down_blocks(loader.down_blocks()), downsamples(loader.downsamples()),
      mid_in(loader.residual("mid1", geometry.channels.back(),
                             geometry.channels.back())),
      attention(loader.attention()),
      mid_out(loader.residual("mid2", geometry.channels.back(),
                              geometry.channels.back())),
      upsamples(loader.upsamples()), up_blocks(loader.up_blocks()),
      output_norm(loader.norm("output_norm", geometry.channels.front())),
      output(loader.conv("output_conv", geometry.channels.front(), 1,
                         spatial_kernel)) {}

ModelPackage ModelPackage::load(const std::string &directory) {
  Loader loader(directory);
  return ModelPackage(loader);
}

DigitPrompt encode_prompt(std::string_view text, const Geometry &geometry) {
  constexpr std::string_view ascii_whitespace = " \t\r\n\f\v";
  const auto first = text.find_first_not_of(ascii_whitespace);
  if (first != std::string_view::npos)
    text =
        text.substr(first, text.find_last_not_of(ascii_whitespace) - first + 1);
  const auto slots = static_cast<std::size_t>(geometry.max_digits);
  if (first == std::string_view::npos || text.size() > slots ||
      !std::ranges::all_of(text,
                           [](char ch) { return ch >= '0' && ch <= '9'; }))
    throw std::invalid_argument("Digit diffusion prompt must contain 1 to " +
                                std::to_string(slots) + " ASCII digits");

  DigitPrompt prompt{std::vector<int>(slots, pad_token), text.size()};
  std::ranges::transform(text,
                         prompt.tokens.begin() + (slots - text.size()) / 2,
                         [](char ch) { return ch - '0'; });
  return prompt;
}

} // namespace vulformer::digit_diffusion
