#pragma once

#include "tensor_handle.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace vulformer {

std::size_t vision_rgb_element_count(std::int64_t height, std::int64_t width);

// Resample packed RGB8 into a contiguous RGB CHW Float32 image in [0, 1].
TensorHandle resize_vision_rgb_pixels(std::span<const std::uint8_t> rgb,
                                      std::int64_t height, std::int64_t width,
                                      std::int64_t output_height,
                                      std::int64_t output_width);

} // namespace vulformer
