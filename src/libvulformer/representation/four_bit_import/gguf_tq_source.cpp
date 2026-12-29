#include "representation/four_bit_import/gguf_tq_source.hpp"

#include "core/bytes/binary16.hpp"
#include "core/bytes/little_endian.hpp"

#include <cstddef>
#include <stdexcept>

namespace vulformer::four_bit_import {
namespace {

std::uint16_t read_u16(const std::uint8_t *data) {
  return bytes::load_little_u16(std::span<const std::uint8_t, 2>(data, 2));
}

void require_extent(std::span<const std::uint8_t> encoded,
                    std::span<float> decoded, std::size_t bytes,
                    const char *message) {
  if (encoded.size() != bytes || decoded.size() != 256)
    throw std::invalid_argument(message);
}

int ternary_digit(std::uint8_t packed, unsigned power) {
  const auto shifted = static_cast<std::uint8_t>(
      static_cast<unsigned>(packed) * power);
  return static_cast<int>((static_cast<unsigned>(shifted) * 3U) >> 8) - 1;
}

} // namespace

void decode_gguf_tq1_0_block(std::span<const std::uint8_t> encoded,
                             std::span<float> decoded) {
  require_extent(encoded, decoded, 54, "GGUF TQ1_0 block extent is invalid");
  // Match source ternary layout from ggml-quants.c at
  // 40b740ad05c531b9d57aca6698c3ed553a9e784c. Only this source
  // conversion is format-specific; the imported GEMM/gather owner is shared.
  const float d = bytes::binary16(read_u16(encoded.data() + 52));
  constexpr unsigned powers[5]{1, 3, 9, 27, 81};
  std::size_t output = 0;
  for (std::size_t chunk = 0; chunk < 2; ++chunk)
    for (unsigned power : powers)
      for (std::size_t lane = 0; lane < (chunk == 0 ? 32U : 16U); ++lane)
        decoded[output++] = static_cast<float>(ternary_digit(
                                encoded[chunk * 32 + lane], power)) * d;
  for (std::size_t digit = 0; digit < 4; ++digit)
    for (std::size_t lane = 0; lane < 4; ++lane)
      decoded[output++] = static_cast<float>(ternary_digit(
                              encoded[48 + lane], powers[digit])) * d;
}

void decode_gguf_tq2_0_block(std::span<const std::uint8_t> encoded,
                             std::span<float> decoded) {
  require_extent(encoded, decoded, 66, "GGUF TQ2_0 block extent is invalid");
  const float d = bytes::binary16(read_u16(encoded.data() + 64));
  for (std::size_t chunk = 0; chunk < 2; ++chunk)
    for (std::size_t pair = 0; pair < 4; ++pair)
      for (std::size_t lane = 0; lane < 32; ++lane) {
        const int code = (encoded[chunk * 32 + lane] >> (pair * 2)) & 3U;
        decoded[chunk * 128 + pair * 32 + lane] =
            static_cast<float>(code - 1) * d;
      }
}

} // namespace vulformer::four_bit_import
