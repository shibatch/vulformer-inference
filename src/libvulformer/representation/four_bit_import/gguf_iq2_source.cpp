#include "representation/four_bit_import/gguf_iq2_source.hpp"

#include "core/bytes/binary16.hpp"
#include "core/bytes/little_endian.hpp"
#include "representation/four_bit_import/gguf_iq_codebooks.hpp"

#include <cstddef>
#include <stdexcept>

namespace vulformer::four_bit_import {
namespace {

// GGUF source algebra follows ggml-quants.c at
// 40b740ad05c531b9d57aca6698c3ed553a9e784c (MIT license in the shared
// codebook header). The common importer and CPU/Vulkan operations are separate.
float delta(std::span<const std::uint8_t> encoded) {
  return bytes::binary16(bytes::load_little_u16(
      std::span<const std::uint8_t, 2>(encoded.data(), 2)));
}

void decode_grid(std::span<float> output, std::uint64_t grid,
                 std::uint8_t signs, float scale) {
  for (std::size_t lane = 0; lane < 8; ++lane) {
    const float value = static_cast<float>((grid >> (lane * 8)) & 0xffU);
    output[lane] = scale * value * ((signs >> lane) & 1U ? -1.0F : 1.0F);
  }
}

void require_extent(std::span<const std::uint8_t> encoded,
                    std::span<float> decoded, std::size_t bytes,
                    const char *message) {
  if (encoded.size() != bytes || decoded.size() != 256)
    throw std::invalid_argument(message);
}

} // namespace

void decode_gguf_iq2_xxs_block(std::span<const std::uint8_t> encoded,
                               std::span<float> decoded) {
  require_extent(encoded, decoded, 66, "GGUF IQ2_XXS block extent is invalid");
  const float d = delta(encoded);
  for (std::size_t group = 0; group < 8; ++group) {
    const auto aux = bytes::load_little_u32(
        std::span<const std::uint8_t, 4>(encoded.data() + 2 + group * 8 + 4,
                                         4));
    const float scale = d * (0.5F + static_cast<float>(aux >> 28)) * 0.25F;
    for (std::size_t octet = 0; octet < 4; ++octet) {
      const auto grid = iq_codebooks::iq2xxs_grid[
          encoded[2 + group * 8 + octet]];
      const auto signs =
          iq_codebooks::ksigns_iq2xs[(aux >> (7 * octet)) & 127U];
      decode_grid(decoded.subspan(group * 32 + octet * 8, 8), grid, signs,
                  scale);
    }
  }
}

void decode_gguf_iq2_xs_block(std::span<const std::uint8_t> encoded,
                              std::span<float> decoded) {
  require_extent(encoded, decoded, 74, "GGUF IQ2_XS block extent is invalid");
  const float d = delta(encoded);
  for (std::size_t group = 0; group < 8; ++group) {
    const auto packed_scale = encoded[66 + group];
    for (std::size_t octet = 0; octet < 4; ++octet) {
      const auto code = bytes::load_little_u16(
          std::span<const std::uint8_t, 2>(
              encoded.data() + 2 + (group * 4 + octet) * 2, 2));
      const auto scale_code =
          octet < 2 ? packed_scale & 15U : packed_scale >> 4;
      const float scale =
          d * (0.5F + static_cast<float>(scale_code)) * 0.25F;
      decode_grid(decoded.subspan(group * 32 + octet * 8, 8),
                  iq_codebooks::iq2xs_grid[code & 511U],
                  iq_codebooks::ksigns_iq2xs[code >> 9], scale);
    }
  }
}

void decode_gguf_iq2_s_block(std::span<const std::uint8_t> encoded,
                             std::span<float> decoded) {
  require_extent(encoded, decoded, 82, "GGUF IQ2_S block extent is invalid");
  const float d = delta(encoded);
  for (std::size_t group = 0; group < 8; ++group) {
    const auto packed_scale = encoded[74 + group];
    const auto high = encoded[66 + group];
    for (std::size_t octet = 0; octet < 4; ++octet) {
      const auto index = static_cast<std::size_t>(
          encoded[2 + group * 4 + octet] |
          ((static_cast<unsigned>(high) << (8 - 2 * octet)) & 0x300U));
      const auto scale_code =
          octet < 2 ? packed_scale & 15U : packed_scale >> 4;
      const float scale =
          d * (0.5F + static_cast<float>(scale_code)) * 0.25F;
      decode_grid(decoded.subspan(group * 32 + octet * 8, 8),
                  iq_codebooks::iq2s_grid[index],
                  encoded[34 + group * 4 + octet], scale);
    }
  }
}

} // namespace vulformer::four_bit_import
