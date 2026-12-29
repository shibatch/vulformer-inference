#include "representation/mxfp4/mxfp4.hpp"

#include "core/checked/checked.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace vulformer::mxfp4 {
namespace {

constexpr std::size_t kLogicalValuesPerBlock = 32;
constexpr std::size_t kBlockBytes = 16;

std::size_t multiply(std::size_t left, std::size_t right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::invalid_argument("MXFP4 physical extent overflows");
  return result.value();
}

} // namespace

PhysicalView::PhysicalView(bytes::ImmutableByteView blocks,
                           bytes::ImmutableByteView scales,
                           Geometry geometry) noexcept
    : blocks_(std::move(blocks)), scales_(std::move(scales)),
      geometry_(geometry) {}

const Geometry &PhysicalView::geometry() const noexcept { return geometry_; }
const bytes::ImmutableByteView &PhysicalView::blocks() const noexcept {
  return blocks_;
}
const bytes::ImmutableByteView &PhysicalView::scales() const noexcept {
  return scales_;
}
const void *PhysicalView::storage_identity() const noexcept {
  return blocks_.storage_identity();
}

PhysicalView make_physical_view(bytes::ImmutableByteView blocks,
                                bytes::ImmutableByteView scales,
                                Geometry geometry) {
  if (!geometry.row_count || !geometry.blocks_per_row ||
      geometry.logical_k !=
          multiply(geometry.blocks_per_row, kLogicalValuesPerBlock) ||
      geometry.logical_values_per_block != kLogicalValuesPerBlock ||
      geometry.block_bytes != kBlockBytes ||
      geometry.block_row_stride !=
          multiply(geometry.blocks_per_row, geometry.block_bytes) ||
      geometry.scale_row_stride != geometry.blocks_per_row ||
      blocks.storage_identity() == nullptr ||
      blocks.storage_identity() != scales.storage_identity() ||
      blocks.bytes().size() !=
          multiply(geometry.row_count, geometry.block_row_stride) ||
      scales.bytes().size() !=
          multiply(geometry.row_count, geometry.scale_row_stride))
    throw std::invalid_argument("MXFP4 physical representation is invalid");
  return {std::move(blocks), std::move(scales), geometry};
}

std::int16_t decode_e2m1_half_units(std::uint8_t code) noexcept {
  constexpr std::array<std::int16_t, 8> magnitude{0, 1, 2, 3, 4, 6, 8, 12};
  const auto value = magnitude[code & 7U];
  return (code & 8U) ? -value : value;
}

float decode_e2m1(std::uint8_t code, std::uint8_t e8m0_scale) {
  if (code > 0x0fU)
    throw std::invalid_argument("MXFP4 E2M1 code is outside one nibble");
  if (e8m0_scale == 0xffU)
    throw std::invalid_argument("MXFP4 E8M0 scale is invalid");
  const auto value =
      static_cast<float>(decode_e2m1_half_units(code)) * 0.5F;
  return (code == 8U ? -0.0F : value) *
         std::ldexp(1.0F, static_cast<int>(e8m0_scale) - 127);
}

void decode_block(std::span<const std::uint8_t> packed_e2m1,
                  std::uint8_t e8m0_scale, std::span<float> output) {
  if (packed_e2m1.size() != kBlockBytes ||
      output.size() != kLogicalValuesPerBlock)
    throw std::invalid_argument("MXFP4 block geometry is invalid");
  if (e8m0_scale == 0xffU)
    throw std::invalid_argument("MXFP4 E8M0 scale is invalid");
  decode_validated_block(packed_e2m1.data(), e8m0_scale, output.data());
}

void decode_validated_block(const std::uint8_t *packed_e2m1,
                            std::uint8_t e8m0_scale, float *output) noexcept {
  const auto multiplier =
      e8m0_scale == 0xffU
          ? std::numeric_limits<float>::quiet_NaN()
          : std::ldexp(1.0F, static_cast<int>(e8m0_scale) - 127);
  for (std::size_t lane = 0; lane < kLogicalValuesPerBlock; ++lane) {
    const auto byte = packed_e2m1[lane / 2];
    const auto code =
        static_cast<std::uint8_t>(lane % 2 == 0 ? byte & 0x0fU : byte >> 4U);
    const auto value =
        static_cast<float>(decode_e2m1_half_units(code)) * 0.5F;
    output[lane] = (code == 8U ? -0.0F : value) * multiplier;
  }
}

} // namespace vulformer::mxfp4
