#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::digit_diffusion {

// Published tiny digit U-Net format constants. The checkpoint config owns the
// actual image size, channel widths and number of down/up stages.
inline constexpr int digit_count = 10;
inline constexpr int pad_token = digit_count;
inline constexpr int vocabulary_size = digit_count + 2;
inline constexpr int normalization_groups = 8;
inline constexpr int time_embedding_width = 64;
inline constexpr float normalization_epsilon = 1.0e-5f;
inline constexpr int spatial_kernel = 3;
inline constexpr int resampling_kernel = 4;
inline constexpr int resampling_stride = 2;
inline constexpr int resampling_padding = 1;

struct Geometry {
  int height;
  int width;
  int max_digits;
  int slot_width;
  int embedding_dim;
  int token_embedding_dim;
  int condition_channels;
  int attention_heads;
  int diffusion_steps;
  std::vector<int> channels;
};

struct DigitPrompt {
  std::vector<int> tokens;
  std::size_t length;
};

DigitPrompt encode_prompt(std::string_view text, const Geometry &geometry);

// Shape and dtype are resolved at package load. Weights retain PyTorch's
// output-major order, with ConvTranspose2d using its input-major order.
struct Affine {
  std::vector<float> weight;
  std::vector<float> bias;
};

struct ResidualBlock {
  Affine input_norm;
  Affine input_conv;
  Affine embedding;
  Affine output_norm;
  Affine output_conv;
  Affine skip;
};

struct SpatialAttention {
  Affine norm;
  Affine qkv;
  Affine output;
};

// Package storage is immutable after loading. Invocation scratch can borrow
// weights for the lifetime of an inference without maintaining a cache.
class ModelPackage {
public:
  static ModelPackage load(const std::string &directory);

  const Geometry geometry;
  const Affine time_in;
  const Affine time_out;
  const std::vector<float> token_embedding;
  const std::vector<float> position_embedding;
  const std::vector<float> length_embedding;
  const Affine condition_in;
  const Affine condition_out;
  const std::vector<float> spatial_embedding;
  const Affine input;
  const std::vector<ResidualBlock> down_blocks;
  const std::vector<Affine> downsamples;
  const ResidualBlock mid_in;
  const SpatialAttention attention;
  const ResidualBlock mid_out;
  const std::vector<Affine> upsamples;
  const std::vector<ResidualBlock> up_blocks;
  const Affine output_norm;
  const Affine output;

private:
  class Loader;
  explicit ModelPackage(Loader &loader);
};

} // namespace vulformer::digit_diffusion
