#include "representation/four_bit_import/gguf_iq3_source.hpp"

#include "core/bytes/binary16.hpp"
#include "core/bytes/little_endian.hpp"
#include "representation/four_bit_import/gguf_iq_codebooks.hpp"

#include <cstddef>
#include <stdexcept>

namespace vulformer::four_bit_import {
namespace {

// Source layout and codebooks follow ggml-quants.c and ggml-common.h at
// 40b740ad05c531b9d57aca6698c3ed553a9e784c (MIT license in the table
// header). These functions decode source values only; execution is shared.
float delta(std::span<const std::uint8_t> encoded) {
  return bytes::binary16(bytes::load_little_u16(
      std::span<const std::uint8_t, 2>(encoded.data(), 2)));
}

float grid_value(std::uint32_t grid, std::size_t lane) {
  return static_cast<float>((grid >> (8 * lane)) & 0xffU);
}

void decode_octet(std::span<float> output, std::uint32_t first,
                  std::uint32_t second, std::uint8_t signs, float scale) {
  for (std::size_t lane = 0; lane < 8; ++lane) {
    const auto value = grid_value(lane < 4 ? first : second, lane % 4);
    output[lane] = scale * value * ((signs >> lane) & 1U ? -1.0F : 1.0F);
  }
}

} // namespace

void decode_gguf_iq3_xxs_block(std::span<const std::uint8_t> encoded,
                               std::span<float> decoded) {
  if (encoded.size() != 98 || decoded.size() != 256)
    throw std::invalid_argument("GGUF IQ3_XXS block extent is invalid");
  const float d = delta(encoded);
  for (std::size_t group = 0; group < 8; ++group) {
    const auto aux = bytes::load_little_u32(
        std::span<const std::uint8_t, 4>(encoded.data() + 66 + group * 4, 4));
    const float scale = d * (0.5F + static_cast<float>(aux >> 28)) * 0.5F;
    for (std::size_t octet = 0; octet < 4; ++octet) {
      const auto signs = iq_codebooks::ksigns_iq2xs[
          (aux >> (7 * octet)) & 127U];
      const auto first = iq_codebooks::iq3xxs_grid[
          encoded[2 + group * 8 + octet * 2]];
      const auto second = iq_codebooks::iq3xxs_grid[
          encoded[2 + group * 8 + octet * 2 + 1]];
      decode_octet(decoded.subspan(group * 32 + octet * 8, 8), first, second,
                   signs, scale);
    }
  }
}

void decode_gguf_iq3_s_block(std::span<const std::uint8_t> encoded,
                             std::span<float> decoded) {
  if (encoded.size() != 110 || decoded.size() != 256)
    throw std::invalid_argument("GGUF IQ3_S block extent is invalid");
  const float d = delta(encoded);
  for (std::size_t pair = 0; pair < 4; ++pair) {
    const auto scale_byte = encoded[106 + pair];
    for (std::size_t half = 0; half < 2; ++half) {
      const auto scale_code =
          half ? scale_byte >> 4 : scale_byte & 0x0fU;
      const float scale = d * static_cast<float>(1 + 2 * scale_code);
      const auto qh = encoded[66 + pair * 2 + half];
      const auto group = pair * 2 + half;
      for (std::size_t octet = 0; octet < 4; ++octet) {
        const auto first_index = static_cast<std::size_t>(
            encoded[2 + group * 8 + octet * 2] |
            ((static_cast<unsigned>(qh) << (8 - 2 * octet)) & 256U));
        const auto second_index = static_cast<std::size_t>(
            encoded[2 + group * 8 + octet * 2 + 1] |
            ((static_cast<unsigned>(qh) << (7 - 2 * octet)) & 256U));
        decode_octet(decoded.subspan(group * 32 + octet * 8, 8),
                     iq_codebooks::iq3s_grid[first_index],
                     iq_codebooks::iq3s_grid[second_index],
                     encoded[74 + group * 4 + octet], scale);
      }
    }
  }
}

} // namespace vulformer::four_bit_import
