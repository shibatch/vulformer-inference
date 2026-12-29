#pragma once

#include "vulkan_kernel_identity.hpp"
#include <cstddef>
#include <optional>

namespace vulformer {
enum class PackedGgufWeightFormat;

// Immutable physical format and ABI facts. These observations select no
// device, tuning winner, allocation, or execution authority.
enum class QuantizedVulkanKernelPhysicalFormat {
  GgufF16,
  GgufQ4_0,
  GgufQ5_0,
  GgufQ5_1,
  GgufQ8_0,
  GgufQ4_K,
  GgufQ6_K,
  Mxfp4,
  GgufQ5_K,
  GgufQ3_K,
  GgufIQ4_NL,
  GgufIQ4_XS,
  InternalFourBitPalette,
  RetainedFloat32,
  RetainedBf16,
};

// Scalar source bytes have no quality-qualified integer-input consumer.
constexpr bool is_quantized_vulkan_scalar_format(
    QuantizedVulkanKernelPhysicalFormat format) noexcept {
  return format == QuantizedVulkanKernelPhysicalFormat::GgufF16 ||
         format == QuantizedVulkanKernelPhysicalFormat::RetainedFloat32 ||
         format == QuantizedVulkanKernelPhysicalFormat::RetainedBf16;
}

// Maps each packed-weight format covered by KVR1.5 to its stable block-32
// INT16-input consumer identity; F16 has no converted-input consumer.
std::optional<VulkanKernelId> quantized_vulkan_int16_kernel_id(
    QuantizedVulkanKernelPhysicalFormat format) noexcept;

QuantizedVulkanKernelPhysicalFormat
quantized_vulkan_kernel_physical_format(PackedGgufWeightFormat format);

// A format has a converted-input consumer; actual device/shape eligibility
// remains with the native kernel registry and operation selector.
bool quantized_vulkan_has_int16_input(PackedGgufWeightFormat format);

// Vulkan requires storage-buffer descriptor offsets to be aligned by no more
// than 256 bytes on conformant implementations. The residency arena uses that
// specification-derived maximum so planning remains device independent.
inline constexpr std::size_t kQuantizedVulkanResidentArenaAlignment = 256;

struct QuantizedVulkanExpertRowMapLayout {
  static constexpr std::size_t tile_rows = 8;
  static constexpr std::size_t record_words = 1 + tile_rows;
  std::size_t choices = 0;
  std::size_t bytes = 0;
};
QuantizedVulkanExpertRowMapLayout
quantized_vulkan_expert_row_map_layout(std::size_t choices);

} // namespace vulformer
