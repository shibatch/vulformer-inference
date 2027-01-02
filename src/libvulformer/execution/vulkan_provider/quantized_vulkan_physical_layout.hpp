#pragma once

#include "vulkan_kernel_identity.hpp"
#include <array>
#include <cstddef>
#include <optional>
#include <span>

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

enum class QuantizedVulkanWorkgroupGeometry {
  PrivateOutputLane128,
  BlockKOutputTile4Local64,
  BlockKRowTile1OutputTile4Local64,
  BlockKScalarRowTile6Local32,
  BlockKScalarRowTile8Local32,
  BlockKScalarRowTile8Local64,
  Q8ActBlockKRowTile8Column2Local32,
  Q8ActBlockKRowTile8Column2Local64,
  Q8ActBlockKRowTile8Column1Local32,
  Q8ActBlockKRowTile8Column1Local64,
  Q8ActBlockKRowTile4Column2Local32,
  Q8ActBlockKRowTile4Column2Local64,
  Q8ActBlockKRowTile4Column1Local32,
  Q8ActBlockKRowTile4Column1Local64,
  Int16CooperativeRowTile8Column16Local64,
  Int16CooperativeRowTile8Column64Local256,
  Int16CooperativeRowTile24Column64Local256,
  Q8ActBlockKRowTile1Column2Local32,
  Q8ActBlockKRowTile1Column1Local32,
  Q8ActBlockKRowTile1Column2Local64,
  Q8ActBlockKRowTile1Column2Local128,
  Int16BlockKRowTile16Column2Local32,
  Int16CooperativeMatrixRowTile16Column64Local32,
  Int16CooperativeMatrixRowTile16Column64Local64,
  Int16RegisterTile32x64,
  Int16RegisterTile64x64,
  PackedPrefillMatrix128x128,
  PackedPrefillMatrix128x64,
  PackedPrefillMatrix256x128,
};

// One ordinary prefill family per physical encoding. The order within a
// family is retained in tuning profiles. A workgroup tile is independent of
// both active M and the number of rows reserved for converted activations.
struct PackedPrefillKernel {
  QuantizedVulkanKernelPhysicalFormat format;
  QuantizedVulkanWorkgroupGeometry geometry;
  VulkanKernelId kernel;

  // Tensor loads consume whole GGUF blocks. Register tiles can instead
  // mask the last 32-value segment of a partially occupied block.
  constexpr std::size_t matrix_block_values() const noexcept {
    using Format = QuantizedVulkanKernelPhysicalFormat;
    return format == Format::GgufQ4_K || format == Format::GgufQ5_K ||
                   format == Format::GgufQ6_K
               ? 256 : 32;
  }

  constexpr bool uses_converted_input() const noexcept {
    using Tile = QuantizedVulkanWorkgroupGeometry;
    return geometry == Tile::Int16RegisterTile32x64 ||
           geometry == Tile::Int16RegisterTile64x64;
  }
};

inline constexpr auto kPackedPrefillKernels = [] {
  using Format = QuantizedVulkanKernelPhysicalFormat;
  using Tile = QuantizedVulkanWorkgroupGeometry;
  using Id = VulkanKernelId;
  return std::to_array<PackedPrefillKernel>({
      {Format::GgufQ4_K, Tile::Int16RegisterTile32x64,
       Id::QuantizedQ4_KInt16RegisterTile32x64},
      {Format::GgufQ4_K, Tile::Int16RegisterTile64x64,
       Id::QuantizedQ4_KInt16RegisterTile64x64},
      {Format::GgufQ4_K, Tile::PackedPrefillMatrix128x128,
       Id::QuantizedQ4_KPrefillMatrixRow128},
      {Format::GgufQ4_K, Tile::PackedPrefillMatrix256x128,
       Id::QuantizedQ4_KPrefillMatrixRow256},
      {Format::GgufQ6_K, Tile::Int16RegisterTile64x64,
       Id::QuantizedQ6_KInt16RegisterTile64x64},
      {Format::GgufQ6_K, Tile::PackedPrefillMatrix128x64,
       Id::QuantizedQ6_KPrefillMatrixRow128},
      {Format::GgufQ6_K, Tile::PackedPrefillMatrix256x128,
       Id::QuantizedQ6_KPrefillMatrixRow256},
      {Format::GgufQ5_K, Tile::Int16RegisterTile32x64,
       Id::QuantizedQ5_KInt16RegisterTile32x64},
      {Format::GgufQ5_K, Tile::Int16RegisterTile64x64,
       Id::QuantizedQ5_KInt16RegisterTile64x64},
      {Format::GgufQ5_K, Tile::PackedPrefillMatrix128x128,
       Id::QuantizedQ5_KPrefillMatrixRow128},
      {Format::GgufQ5_K, Tile::PackedPrefillMatrix256x128,
       Id::QuantizedQ5_KPrefillMatrixRow256},
      {Format::GgufQ4_0, Tile::Int16RegisterTile32x64,
       Id::QuantizedQ4_0Int16RegisterTile32x64},
      {Format::GgufQ4_0, Tile::Int16RegisterTile64x64,
       Id::QuantizedQ4_0Int16RegisterTile64x64},
      {Format::GgufQ4_0, Tile::PackedPrefillMatrix128x128,
       Id::QuantizedQ4_0PrefillMatrixRow128},
      {Format::GgufQ4_0, Tile::PackedPrefillMatrix256x128,
       Id::QuantizedQ4_0PrefillMatrixRow256},
      {Format::GgufQ8_0, Tile::Int16RegisterTile32x64,
       Id::QuantizedQ8_0Int16RegisterTile32x64},
      {Format::GgufQ8_0, Tile::Int16RegisterTile64x64,
       Id::QuantizedQ8_0Int16RegisterTile64x64},
      {Format::GgufQ8_0, Tile::PackedPrefillMatrix128x128,
       Id::QuantizedQ8_0PrefillMatrixRow128},
      {Format::GgufQ8_0, Tile::PackedPrefillMatrix256x128,
       Id::QuantizedQ8_0PrefillMatrixRow256},
      {Format::GgufQ5_0, Tile::Int16RegisterTile32x64,
       Id::QuantizedQ5_0Int16RegisterTile32x64},
      {Format::GgufQ5_0, Tile::Int16RegisterTile64x64,
       Id::QuantizedQ5_0Int16RegisterTile64x64},
      {Format::GgufQ5_0, Tile::PackedPrefillMatrix128x128,
       Id::QuantizedQ5_0PrefillMatrixRow128},
      {Format::GgufQ5_0, Tile::PackedPrefillMatrix256x128,
       Id::QuantizedQ5_0PrefillMatrixRow256},
      {Format::GgufQ5_1, Tile::Int16RegisterTile32x64,
       Id::QuantizedQ5_1Int16RegisterTile32x64},
      {Format::GgufQ5_1, Tile::Int16RegisterTile64x64,
       Id::QuantizedQ5_1Int16RegisterTile64x64},
      {Format::GgufQ5_1, Tile::PackedPrefillMatrix128x128,
       Id::QuantizedQ5_1PrefillMatrixRow128},
      {Format::GgufQ5_1, Tile::PackedPrefillMatrix256x128,
       Id::QuantizedQ5_1PrefillMatrixRow256},
      {Format::GgufIQ4_NL, Tile::Int16RegisterTile32x64,
       Id::QuantizedIQ4_NLInt16RegisterTile32x64},
      {Format::GgufIQ4_NL, Tile::Int16RegisterTile64x64,
       Id::QuantizedIQ4_NLInt16RegisterTile64x64},
      {Format::GgufIQ4_XS, Tile::Int16RegisterTile32x64,
       Id::QuantizedIQ4_XSInt16RegisterTile32x64},
      {Format::GgufIQ4_XS, Tile::Int16RegisterTile64x64,
       Id::QuantizedIQ4_XSInt16RegisterTile64x64},
  });
}();

inline constexpr auto kPackedPrefillKernelIndex = [] {
  std::array<const PackedPrefillKernel *, kVulkanKernelInventorySize + 1> index{};
  for (const auto &entry : kPackedPrefillKernels)
    index[static_cast<std::size_t>(entry.kernel)] = &entry;
  return index;
}();

// The reverse lookup is also used for bounded kernels during decode. Keep
// it constant time without treating ranges of stable IDs as format tags.
constexpr const PackedPrefillKernel *
packed_prefill_kernel(VulkanKernelId id) noexcept {
  const auto index = static_cast<std::size_t>(id);
  return index < kPackedPrefillKernelIndex.size()
             ? kPackedPrefillKernelIndex[index] : nullptr;
}

// Narrow decode also resolves modules by physical format and geometry.
// Do not scan all wide kernels in that hot path.
inline constexpr auto kPackedPrefillFamilies = [] {
  constexpr auto formats =
      static_cast<std::size_t>(QuantizedVulkanKernelPhysicalFormat::RetainedBf16) + 1;
  std::array<std::span<const PackedPrefillKernel>, formats> result{};
  const auto all = std::span<const PackedPrefillKernel>(kPackedPrefillKernels);
  for (std::size_t start = 0; start < all.size();) {
    auto end = start + 1;
    while (end < all.size() && all[end].format == all[start].format)
      ++end;
    result[static_cast<std::size_t>(all[start].format)] = all.subspan(start, end - start);
    start = end;
  }
  return result;
}();

constexpr std::span<const PackedPrefillKernel>
packed_prefill_kernels(QuantizedVulkanKernelPhysicalFormat format) noexcept {
  const auto index = static_cast<std::size_t>(format);
  if (index >= kPackedPrefillFamilies.size())
    return {};
  return kPackedPrefillFamilies[index];
}

constexpr const PackedPrefillKernel *packed_prefill_kernel(
    QuantizedVulkanKernelPhysicalFormat format,
    QuantizedVulkanWorkgroupGeometry geometry) noexcept {
  for (const auto &entry : packed_prefill_kernels(format))
    if (entry.geometry == geometry)
      return &entry;
  return nullptr;
}

// A duplicate identity, duplicate geometry or discontiguous family would
// hide an entry from one of the two consumers.
static_assert([] {
  for (const auto &entry : kPackedPrefillKernels)
    if (packed_prefill_kernel(entry.kernel) != &entry ||
        packed_prefill_kernel(entry.format, entry.geometry) != &entry)
      return false;
  return true;
}());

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
bool quantized_vulkan_has_wide_int16_input(PackedGgufWeightFormat format);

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
