#include "representation/four_bit_import/gguf_iq1_source.hpp"

#include "core/bytes/binary16.hpp"
#include "core/bytes/little_endian.hpp"
#include "representation/four_bit_import/gguf_iq_codebooks.hpp"

#include <cstddef>
#include <stdexcept>

namespace vulformer::four_bit_import {
namespace {

// Source algebra follows ggml-quants.c at
// 40b740ad05c531b9d57aca6698c3ed553a9e784c; the pinned table carries
// its MIT license. Execution after import is shared across all source formats.
void decode_octet(std::span<float> output, std::uint64_t grid, float scale,
                  float delta) {
  for (std::size_t lane = 0; lane < 8; ++lane) {
    const auto byte = static_cast<std::uint8_t>(grid >> (lane * 8));
    const int value = byte == 0xffU ? -1 : static_cast<int>(byte);
    output[lane] = scale * (static_cast<float>(value) + delta);
  }
}

void require_extent(std::span<const std::uint8_t> encoded,
                    std::span<float> decoded, std::size_t bytes,
                    const char *message) {
  if (encoded.size() != bytes || decoded.size() != 256)
    throw std::invalid_argument(message);
}

std::uint16_t read_u16(const std::uint8_t *data) {
  return bytes::load_little_u16(std::span<const std::uint8_t, 2>(data, 2));
}

} // namespace

void decode_gguf_iq1_s_block(std::span<const std::uint8_t> encoded,
                             std::span<float> decoded) {
  require_extent(encoded, decoded, 50, "GGUF IQ1_S block extent is invalid");
  const float d = bytes::binary16(read_u16(encoded.data()));
  for (std::size_t group = 0; group < 8; ++group) {
    const auto high = read_u16(encoded.data() + 34 + group * 2);
    const float scale = d * static_cast<float>(2 * ((high >> 12) & 7U) + 1);
    const float delta = (high & 0x8000U) ? -0.125F : 0.125F;
    for (std::size_t octet = 0; octet < 4; ++octet) {
      const auto index = static_cast<std::size_t>(
          encoded[2 + group * 4 + octet] |
          (((high >> (3 * octet)) & 7U) << 8));
      decode_octet(decoded.subspan(group * 32 + octet * 8, 8),
                   iq_codebooks::iq1s_grid[index], scale, delta);
    }
  }
}

void decode_gguf_iq1_m_block(std::span<const std::uint8_t> encoded,
                             std::span<float> decoded) {
  require_extent(encoded, decoded, 56, "GGUF IQ1_M block extent is invalid");
  std::uint16_t scales[4];
  for (std::size_t index = 0; index < 4; ++index)
    scales[index] = read_u16(encoded.data() + 48 + index * 2);
  const auto packed_d = static_cast<std::uint16_t>(
      (scales[0] >> 12) | ((scales[1] >> 8) & 0x00f0U) |
      ((scales[2] >> 4) & 0x0f00U) | (scales[3] & 0xf000U));
  const float d = bytes::binary16(packed_d);
  for (std::size_t group = 0; group < 8; ++group) {
    const auto sc = scales[group / 2];
    const auto shift = 6 * (group % 2);
    const float scale_lo =
        d * static_cast<float>(2 * ((sc >> shift) & 7U) + 1);
    const float scale_hi =
        d * static_cast<float>(2 * ((sc >> (shift + 3)) & 7U) + 1);
    for (std::size_t octet = 0; octet < 4; ++octet) {
      const auto packed_high = encoded[32 + group * 2 + octet / 2];
      const auto code = octet % 2 == 0 ? packed_high : packed_high >> 4;
      const auto index = static_cast<std::size_t>(
          encoded[group * 4 + octet] | ((code & 7U) << 8));
      const float delta = (code & 8U) ? -0.125F : 0.125F;
      decode_octet(decoded.subspan(group * 32 + octet * 8, 8),
                   iq_codebooks::iq1s_grid[index],
                   octet < 2 ? scale_lo : scale_hi, delta);
    }
  }
}

} // namespace vulformer::four_bit_import
