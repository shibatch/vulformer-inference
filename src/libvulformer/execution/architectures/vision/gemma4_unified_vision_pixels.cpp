#include "execution/architectures/vision/gemma4_unified_vision.hpp"
#include "execution/architectures/vision/vision_rgb_pixels.hpp"

#include "core/checked/checked.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vulformer {

TensorHandle
prepare_gemma4_unified_rgb(const Gemma4UnifiedImageGeometry &geometry,
                           std::span<const std::uint8_t> rgb,
                           std::int64_t height, std::int64_t width,
                           std::int64_t max_image_tokens) {
  if (height <= 0 || width <= 0 ||
      rgb.size() != vision_rgb_element_count(height, width) ||
      max_image_tokens <= 0)
    throw std::invalid_argument(
        "Gemma 4 Unified RGB image or token budget is invalid");
  if (geometry.patch_side <= 0 || geometry.position_count <= 0)
    throw std::invalid_argument("Gemma 4 Unified image geometry is invalid");

  // Resize to the token budget while preserving the source aspect ratio. The
  // merged patch grid is integral, so round dimensions down before resizing.
  const auto max_side = std::min(max_image_tokens, geometry.position_count);
  const auto grid_dimension = [&](long double ratio) {
    return static_cast<std::int64_t>(
        std::clamp(std::floor(std::sqrt(max_image_tokens * ratio)), 1.0L,
                   static_cast<long double>(max_side)));
  };
  const auto grid_rows =
      grid_dimension(static_cast<long double>(height) / width);
  const auto grid_columns =
      grid_dimension(static_cast<long double>(width) / height);
  const auto rows = checked::try_multiply(grid_rows, geometry.patch_side);
  const auto columns = checked::try_multiply(grid_columns, geometry.patch_side);
  if (!rows || !columns || grid_rows > max_image_tokens / grid_columns)
    throw std::invalid_argument(
        "Gemma 4 Unified resized image exceeds its token budget");

  return resize_vision_rgb_pixels(rgb, height, width, rows.value(),
                                  columns.value());
}

} // namespace vulformer
