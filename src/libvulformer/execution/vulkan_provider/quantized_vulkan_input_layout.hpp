#pragma once

#include <cstddef>

namespace vulformer {

// The bounded path slices logical rows into tiles of this size. An eligible
// ordered projection can instead bind the complete M with a wide kernel.
inline constexpr std::size_t kQuantizedVulkanMaximumPhysicalRows = 32;

// Physical activation-conversion ABI metadata. Planning may evaluate this
// without a Vulkan device; CPU GEMM has its own representation.
struct QuantizedVulkanInputScratchLayout {
  std::size_t blocks_per_row = 0;
  std::size_t row_stride_words = 0;
  std::size_t bytes = 0;
};

// One FP32 scale and eight packed signed-INT8 digit words per block.
QuantizedVulkanInputScratchLayout
quantized_vulkan_int8_input_scratch_layout(std::size_t rows, std::size_t k);

// One FP32 scale and two components of eight digit words per block.
QuantizedVulkanInputScratchLayout
quantized_vulkan_int16_input_scratch_layout(std::size_t rows, std::size_t k);

} // namespace vulformer
