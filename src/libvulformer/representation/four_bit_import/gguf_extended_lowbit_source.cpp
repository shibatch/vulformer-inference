#include "representation/four_bit_import/gguf_extended_lowbit_source.hpp"

#include "core/bytes/binary16.hpp"
#include "core/bytes/little_endian.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace vulformer::four_bit_import {
namespace {

// Source block algebra follows ggml-quants.c/ggml-impl.h at
// 40b740ad05c531b9d57aca6698c3ed553a9e784c. These adapters decode
// source values only; the executable four-bit owner and CPU arithmetic are
// shared with every imported GGUF format.

float scale_f16(std::span<const std::uint8_t> encoded) {
  return bytes::binary16(bytes::load_little_u16(
      std::span<const std::uint8_t, 2>(encoded.data(), 2)));
}

// GGML's UE4M3 scale is halved because its E2M1 value table is doubled.
float scale_ue4m3(std::uint8_t encoded) {
  if (encoded == 0 || encoded == 0x7f)
    return 0.0F;
  const int exponent = (encoded >> 3) & 15;
  const int mantissa = encoded & 7;
  const float raw = exponent == 0
                        ? std::ldexp(static_cast<float>(mantissa), -9)
                        : std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F,
                                     exponent - 7);
  return raw * 0.5F;
}

} // namespace

void decode_gguf_q1_0_block(std::span<const std::uint8_t> encoded,
                            std::span<float> decoded) {
  if (encoded.size() != 18 || decoded.size() != 128)
    throw std::invalid_argument("GGUF Q1_0 block extent is invalid");
  const float scale = scale_f16(encoded);
  for (std::size_t value = 0; value < 128; ++value)
    decoded[value] = (encoded[2 + value / 8] >> (value % 8)) & 1U
                         ? scale
                         : -scale;
}

void decode_gguf_q2_0_block(std::span<const std::uint8_t> encoded,
                            std::span<float> decoded) {
  if (encoded.size() != 18 || decoded.size() != 64)
    throw std::invalid_argument("GGUF Q2_0 block extent is invalid");
  const float scale = scale_f16(encoded);
  for (std::size_t value = 0; value < 64; ++value) {
    const int code = (encoded[2 + value / 4] >> ((value % 4) * 2)) & 3U;
    decoded[value] = static_cast<float>(code - 1) * scale;
  }
}

void decode_gguf_nvfp4_block(std::span<const std::uint8_t> encoded,
                             std::span<float> decoded) {
  if (encoded.size() != 36 || decoded.size() != 64)
    throw std::invalid_argument("GGUF NVFP4 block extent is invalid");
  constexpr int e2m1_doubled[16]{0, 1, 2, 3, 4, 6, 8, 12,
                                  0, -1, -2, -3, -4, -6, -8, -12};
  for (std::size_t subblock = 0; subblock < 4; ++subblock) {
    const float scale = scale_ue4m3(encoded[subblock]);
    for (std::size_t pair = 0; pair < 8; ++pair) {
      const auto codes = encoded[4 + subblock * 8 + pair];
      decoded[subblock * 16 + pair] =
          static_cast<float>(e2m1_doubled[codes & 15U]) * scale;
      decoded[subblock * 16 + pair + 8] =
          static_cast<float>(e2m1_doubled[codes >> 4]) * scale;
    }
  }
}

} // namespace vulformer::four_bit_import
