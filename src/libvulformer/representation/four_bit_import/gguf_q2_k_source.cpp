#include "representation/four_bit_import/gguf_q2_k_source.hpp"

#include "core/bytes/binary16.hpp"
#include "core/bytes/little_endian.hpp"

#include <cstddef>
#include <stdexcept>

namespace vulformer::four_bit_import {

void decode_gguf_q2_k_block(std::span<const std::uint8_t> encoded,
                            std::span<float> decoded) {
  if (encoded.size() != 84 || decoded.size() != 256)
    throw std::invalid_argument("GGUF Q2_K block extent is invalid");
  // The source layout and affine subblock algebra follow ggml-quants.c at
  // 40b740ad05c531b9d57aca6698c3ed553a9e784c. The output is then
  // imported into the same four-bit palette/index execution owner.
  const float d = bytes::binary16(bytes::load_little_u16(
      std::span<const std::uint8_t, 2>(encoded.data() + 80, 2)));
  const float dmin = bytes::binary16(bytes::load_little_u16(
      std::span<const std::uint8_t, 2>(encoded.data() + 82, 2)));
  for (std::size_t half = 0; half < 2; ++half) {
    for (std::size_t group = 0; group < 4; ++group) {
      for (std::size_t part = 0; part < 2; ++part) {
        const auto scale_code = encoded[half * 8 + group * 2 + part];
        const float scale = d * static_cast<float>(scale_code & 15U);
        const float minimum = dmin * static_cast<float>(scale_code >> 4);
        for (std::size_t lane = 0; lane < 16; ++lane) {
          const auto packed = encoded[16 + half * 32 + lane + part * 16];
          const auto code = (packed >> (group * 2)) & 3U;
          decoded[half * 128 + group * 32 + part * 16 + lane] =
              scale * static_cast<float>(code) - minimum;
        }
      }
    }
  }
}

} // namespace vulformer::four_bit_import
