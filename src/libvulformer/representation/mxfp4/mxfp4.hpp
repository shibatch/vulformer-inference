#pragma once

#include "core/bytes/byte_range.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace vulformer::mxfp4 {

struct Geometry {
  std::size_t row_count = 0;
  std::size_t logical_k = 0;
  std::size_t blocks_per_row = 0;
  std::size_t logical_values_per_block = 0;
  std::size_t block_bytes = 0;
  std::size_t block_row_stride = 0;
  std::size_t scale_row_stride = 0;
};

class PhysicalView final {
public:
  const Geometry &geometry() const noexcept;
  const bytes::ImmutableByteView &blocks() const noexcept;
  const bytes::ImmutableByteView &scales() const noexcept;
  const void *storage_identity() const noexcept;

private:
  friend PhysicalView make_physical_view(bytes::ImmutableByteView,
                                         bytes::ImmutableByteView, Geometry);
  PhysicalView(bytes::ImmutableByteView blocks, bytes::ImmutableByteView scales,
               Geometry geometry) noexcept;

  bytes::ImmutableByteView blocks_;
  bytes::ImmutableByteView scales_;
  Geometry geometry_;
};

PhysicalView make_physical_view(bytes::ImmutableByteView blocks,
                                bytes::ImmutableByteView scales,
                                Geometry geometry);

float decode_e2m1(std::uint8_t code, std::uint8_t e8m0_scale);

// Exact signed half-unit code used by both floating and integer-dot decoders.
std::int16_t decode_e2m1_half_units(std::uint8_t code) noexcept;

void decode_block(std::span<const std::uint8_t> packed_e2m1,
                  std::uint8_t e8m0_scale, std::span<float> output);

// Allocation-free primitive for extents and scales validated at preparation.
void decode_validated_block(const std::uint8_t *packed_e2m1,
                            std::uint8_t e8m0_scale, float *output) noexcept;

} // namespace vulformer::mxfp4
