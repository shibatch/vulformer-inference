#pragma once

#include "execution/model_instance/transformer_weight_parameter.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <stop_token>
#include <string_view>
#include <vector>

namespace vulformer {

struct Gemma4VisionTransformerGeometry {
  static constexpr std::size_t channels = 3;
  std::size_t patch_edge;
  std::size_t pool_edge;
  std::size_t positions_per_axis;
  std::size_t hidden_width;
  std::size_t mlp_width;
  std::size_t query_heads;
  std::size_t kv_heads;
  std::size_t head_width;
  float rms_epsilon;
  float rope_theta;
};

struct Gemma4VisionTransformerLayer {
  ModelExecutionTensorBinding input_norm, query_norm, key_norm;
  TransformerWeightParameter query, key, value, attention_output;
  ModelExecutionTensorBinding attention_norm, mlp_input_norm, mlp_output_norm;
  TransformerWeightParameter gate, up, down;
};

struct Gemma4VisionTransformerPackage {
  Gemma4VisionTransformerGeometry geometry;
  TransformerWeightParameter patch_projection;
  ModelExecutionTensorBinding axes;
  std::vector<Gemma4VisionTransformerLayer> layers;
  ModelExecutionTensorBinding standardization_bias, standardization_scale;
  TransformerWeightParameter text_projection;
};

// Loads the embedded Gemma 4 vision Transformer and the projection into text
// space. Prefixes describe the containing model's immutable Safetensors names.
std::shared_ptr<const Gemma4VisionTransformerPackage>
load_gemma4_vision_transformer(const std::filesystem::path &model,
                               std::string_view vision_prefix,
                               std::string_view text_projection_name,
                               std::size_t text_width);

struct Gemma4VisionPatchInput {
  TensorHandle patches;
  std::size_t grid_height;
  std::size_t grid_width;
};

Gemma4VisionPatchInput
prepare_gemma4_vision_rgb(const Gemma4VisionTransformerGeometry &geometry,
                          std::span<const std::uint8_t> rgb, std::size_t height,
                          std::size_t width, std::size_t maximum_soft_tokens);

// Float32 RGB patches in raster order. RGB channels follow each pixel inside
// a patch. The grid covers only real patches and is divisible by the pool
// width. Output rows are pooled features in the text embedding space.
TensorHandle project_gemma4_vision_patches_cpu(
    const Gemma4VisionTransformerPackage &model, const TensorHandle &patches,
    std::size_t grid_height, std::size_t grid_width,
    std::stop_token cancellation = {});

} // namespace vulformer
