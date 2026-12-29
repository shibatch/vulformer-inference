#include "representation/four_bit_import/gguf_q4_0_lossless_import.hpp"

#include "core/bytes/binary16.hpp"
#include "core/bytes/little_endian.hpp"
#include "core/checked/checked.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace vulformer::four_bit_import {
namespace {

std::size_t multiply(std::size_t left, std::size_t right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::length_error("lossless Q4_0 import extent overflows");
  return result.value();
}

std::size_t scale_offset(const GgufSourceFormat &format) {
  switch (format.ggml_type) {
  case 41: // Q1_0
  case 42: // Q2_0
    return 0;
  case 34: // TQ1_0
  case 35: // TQ2_0
    return format.block_bytes - 2;
  default:
    throw std::invalid_argument("GGUF source has no lossless Q4_0 mapping");
  }
}

std::uint8_t exact_q4_code(float scale, float value) {
  if (!std::isfinite(scale) || !std::isfinite(value))
    throw std::invalid_argument("lossless Q4_0 source value is nonfinite");
  const auto expected = std::bit_cast<std::uint32_t>(value);
  for (unsigned code = 0; code < 16; ++code)
    if (std::bit_cast<std::uint32_t>(
            scale * static_cast<float>(static_cast<int>(code) - 8)) == expected)
      return static_cast<std::uint8_t>(code);
  throw std::invalid_argument("GGUF source value cannot fit Q4_0 exactly");
}

template <class Consumer>
void visit_q4_blocks(const bytes::ImmutableByteView &source,
                     const GgufSourceFormat &format,
                     const Q4ZeroImportPlan &plan, Consumer &&consume) {
  const auto blocks_per_row = plan.logical_k / format.block_values;
  std::array<float, 256> decoded{};
  const auto scale_at = scale_offset(format);
  for (std::size_t row = 0; row < plan.rows; ++row)
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
      const auto source_offset =
          (row * blocks_per_row + block) * format.block_bytes;
      const auto encoded =
          source.bytes().subspan(source_offset, format.block_bytes);
      format.decode_block(encoded,
                          std::span<float>(decoded).first(format.block_values));
      const float scale = bytes::binary16(bytes::load_little_u16(
          std::span<const std::uint8_t, 2>(encoded.data() + scale_at, 2)));
      for (std::size_t part = 0; part < format.block_values / 32; ++part) {
        std::array<std::uint8_t, 18> q4{};
        q4[0] = encoded[scale_at];
        q4[1] = encoded[scale_at + 1];
        for (std::size_t lane = 0; lane < 16; ++lane) {
          const auto low = exact_q4_code(scale, decoded[part * 32 + lane]);
          const auto high =
              exact_q4_code(scale, decoded[part * 32 + lane + 16]);
          q4[2 + lane] = static_cast<std::uint8_t>(low | (high << 4));
        }
        consume(q4);
      }
    }
}

} // namespace

PlannedGgufQ4ZeroImport::PlannedGgufQ4ZeroImport(
    bytes::ImmutableByteView source, GgufSourceFormat format,
    std::size_t rows, std::size_t logical_k)
    : source_(std::move(source)), format_(format) {
  const auto canonical = find_gguf_four_bit_source_format(format.ggml_type);
  if (!canonical || format.name != canonical->name ||
      format.physical_format != canonical->physical_format ||
      format.block_values != canonical->block_values ||
      format.block_bytes != canonical->block_bytes ||
      format.decode_block != canonical->decode_block)
    throw std::invalid_argument("lossless Q4_0 source format is not canonical");
  (void)scale_offset(format);
  if (!source_.owner() || !rows || !logical_k ||
      logical_k % format.block_values != 0)
    throw std::invalid_argument("lossless Q4_0 source geometry is invalid");
  const auto source_bytes =
      multiply(multiply(rows, logical_k / format.block_values),
               format.block_bytes);
  if (source_.bytes().size() != source_bytes)
    throw std::invalid_argument("lossless Q4_0 source byte extent is invalid");
  plan_ = {source_bytes, multiply(multiply(rows, logical_k / 32), 18),
           multiply(format.block_values, sizeof(float)), rows, logical_k};
  visit_q4_blocks(source_, format_, plan_, [](const auto &) {});
}

std::vector<std::uint8_t> PlannedGgufQ4ZeroImport::build() && {
  if (consumed_ || !source_.owner())
    throw std::logic_error("lossless Q4_0 import plan was already consumed");
  consumed_ = true;
  std::vector<std::uint8_t> output(plan_.resident_bytes);
  std::size_t cursor = 0;
  visit_q4_blocks(source_, format_, plan_, [&](const auto &q4) {
    std::copy(q4.begin(), q4.end(), output.begin() + cursor);
    cursor += q4.size();
  });
  if (cursor != output.size())
    throw std::logic_error("lossless Q4_0 build differs from its plan");
  source_ = {};
  return output;
}

} // namespace vulformer::four_bit_import
