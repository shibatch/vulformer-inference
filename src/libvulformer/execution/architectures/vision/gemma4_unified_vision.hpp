#pragma once

#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <filesystem>
#include <memory>
#include <span>

namespace vulformer {

inline constexpr std::int64_t kGemma4UnifiedDefaultImageTokens = 280;

struct Gemma4UnifiedImageGeometry {
  static constexpr std::int64_t channels = 3;
  static constexpr float affine_norm_epsilon = 1e-5f;
  std::int64_t patch_side;
  std::int64_t patch_width;
  std::int64_t position_count;
  std::int64_t hidden_width;
  std::int64_t output_width;
  float projection_norm_epsilon;

  // Validates the input boundary shared by CPU and Vulkan. Returns the number
  // of raster-ordered image tokens after patch merging.
  std::int64_t validate_pixels(const TensorHandle &pixels) const;
};

struct Gemma4UnifiedVisionAffine {
  ModelExecutionTensorBinding weight;
  ModelExecutionTensorBinding bias;
};

class Gemma4UnifiedVisionPackage final {
public:
  const Gemma4UnifiedImageGeometry geometry;
  const Gemma4UnifiedVisionAffine input_norm;
  const Gemma4UnifiedVisionAffine patch_projection;
  const Gemma4UnifiedVisionAffine patch_norm;
  const ModelExecutionTensorBinding positions;
  const Gemma4UnifiedVisionAffine position_norm;
  const ModelExecutionTensorBinding output_projection;

private:
  friend std::shared_ptr<const Gemma4UnifiedVisionPackage>
  load_gemma4_unified_vision_package(const std::filesystem::path &path,
                                     std::int64_t text_width);
  Gemma4UnifiedVisionPackage(Gemma4UnifiedImageGeometry geometry,
                             Gemma4UnifiedVisionAffine input_norm,
                             Gemma4UnifiedVisionAffine patch_projection,
                             Gemma4UnifiedVisionAffine patch_norm,
                             ModelExecutionTensorBinding positions,
                             Gemma4UnifiedVisionAffine position_norm,
                             ModelExecutionTensorBinding output_projection);
};

std::shared_ptr<const Gemma4UnifiedVisionPackage>
load_gemma4_unified_vision_package(const std::filesystem::path &path,
                                   std::int64_t text_width);

// Resize packed RGB8 to a patch-aligned CHW image. The token budget bounds
// both the output rows and the intermediate resized image dimensions.
TensorHandle
prepare_gemma4_unified_rgb(const Gemma4UnifiedImageGeometry &geometry,
                           std::span<const std::uint8_t> rgb,
                           std::int64_t height, std::int64_t width,
                           std::int64_t max_image_tokens = kGemma4UnifiedDefaultImageTokens);

// Input uses contiguous RGB CHW Float32 in [0,1] and dimensions already
// aligned to the merged patch grid. The result is a retained Float32 matrix
// in raster patch order, with one row per image token.
TensorHandle
project_gemma4_unified_image_cpu(const Gemma4UnifiedVisionPackage &model,
                                 const TensorHandle &pixels);

} // namespace vulformer
