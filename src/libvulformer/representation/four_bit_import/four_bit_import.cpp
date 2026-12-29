#include "representation/four_bit_import/four_bit_import.hpp"

#include "core/checked/checked.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer::four_bit_import {
namespace {

std::size_t add(std::size_t a, std::size_t b) {
  const auto result = checked::try_add(a, b);
  if (!result)
    throw std::length_error("four-bit import extent overflows");
  return result.value();
}

std::size_t multiply(std::size_t a, std::size_t b) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::length_error("four-bit import extent overflows");
  return result.value();
}

std::size_t group_length(const Layout &layout, std::size_t cursor) {
  if (cursor >= layout.group_count)
    throw std::invalid_argument("four-bit import has too many groups");
  const auto group_in_row = cursor % layout.groups_per_row;
  return std::min(layout.group_width,
                  layout.logical_k - group_in_row * layout.group_width);
}

struct EncodedGroup {
  std::array<std::uint32_t, 16> values{};
  std::array<std::uint8_t, 32> codes{};
  std::uint8_t size = 0;
};

class PaletteCapacityError final : public std::invalid_argument {
public:
  PaletteCapacityError()
      : std::invalid_argument(
            "four-bit import group needs more than 16 exact values; split it") {}
};

EncodedGroup encode_group(std::span<const float> decoded,
                          std::size_t expected) {
  if (decoded.size() != expected)
    throw std::invalid_argument("four-bit import group extent differs from plan");
  EncodedGroup group;
  for (std::size_t position = 0; position < decoded.size(); ++position) {
    if (!std::isfinite(decoded[position]))
      throw std::invalid_argument("four-bit import source value is nonfinite");
    const auto bits = std::bit_cast<std::uint32_t>(decoded[position]);
    std::size_t index = 0;
    while (index < group.size && group.values[index] != bits)
      ++index;
    if (index == group.size) {
      if (group.size == group.values.size())
        throw PaletteCapacityError();
      group.values[index] = bits;
      ++group.size;
    }
    group.codes[position] = static_cast<std::uint8_t>(index);
  }
  return group;
}

void feed_u64(digest::Sha256Sink &sink, std::uint64_t value) {
  std::array<std::uint8_t, 8> bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = static_cast<std::uint8_t>(value >> (i * 8));
  sink.append(bytes);
}

void feed_u32(digest::Sha256Sink &sink, std::uint32_t value) {
  std::array<std::uint8_t, 4> bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = static_cast<std::uint8_t>(value >> (i * 8));
  sink.append(bytes);
}

std::size_t validate_source(const SourceMatrixView &source) {
  if (!source.rows || !source.logical_k || !source.decode_block ||
      source.source_format.empty() || source.block_values < 32 ||
      source.block_values > 256 || source.block_values % 32 ||
      !source.block_bytes)
    throw std::invalid_argument("four-bit source matrix geometry is invalid");
  const auto blocks_per_row = 1 + (source.logical_k - 1) / source.block_values;
  const auto expected_bytes =
      multiply(multiply(source.rows, blocks_per_row), source.block_bytes);
  if (source.encoded.size() != expected_bytes)
    throw std::invalid_argument("four-bit source matrix encoded extent is invalid");
  return blocks_per_row;
}

template <class Consumer>
void visit_source(const SourceMatrixView &source, std::size_t blocks_per_row,
                  std::size_t group_width, Consumer &consumer) {
  std::array<float, 256> staging{};
  for (std::size_t row = 0; row < source.rows; ++row) {
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
      const auto offset = (row * blocks_per_row + block) * source.block_bytes;
      source.decode_block(source.encoded.subspan(offset, source.block_bytes),
                          std::span<float>(staging).first(source.block_values));
      const auto first_column = block * source.block_values;
      const auto valid =
          std::min(source.block_values, source.logical_k - first_column);
      for (std::size_t first = 0; first < valid; first += group_width)
        consumer.append_group(std::span<const float>(
            staging.data() + first, std::min(group_width, valid - first)));
    }
  }
}

} // namespace

Layout make_layout(std::size_t rows, std::size_t logical_k,
                   std::size_t group_width,
                   std::size_t source_block_values) {
  if (!rows || !logical_k || !source_block_values ||
      (group_width != 16 && group_width != 32))
    throw std::invalid_argument("four-bit import geometry is invalid");
  Layout layout;
  layout.rows = rows;
  layout.logical_k = logical_k;
  layout.group_width = group_width;
  layout.groups_per_row = 1 + (logical_k - 1) / group_width;
  layout.group_count = multiply(rows, layout.groups_per_row);
  layout.index_bytes = multiply(layout.group_count, group_width / 2);
  layout.metadata_bytes = multiply(layout.group_count, sizeof(GroupMetadata));
  layout.maximum_palette_bytes = multiply(multiply(layout.group_count, 16), 4);
  layout.decode_staging_bytes =
      multiply(std::max(group_width, source_block_values), sizeof(float));
  (void)add(add(layout.index_bytes, layout.metadata_bytes),
            layout.maximum_palette_bytes);
  return layout;
}

Scan::Scan(Layout layout) : layout_(layout) {
  const auto expected = make_layout(
      layout_.rows, layout_.logical_k, layout_.group_width,
      layout_.decode_staging_bytes / sizeof(float));
  if (layout_.groups_per_row != expected.groups_per_row ||
      layout_.group_count != expected.group_count ||
      layout_.index_bytes != expected.index_bytes ||
      layout_.metadata_bytes != expected.metadata_bytes ||
      layout_.maximum_palette_bytes != expected.maximum_palette_bytes ||
      layout_.decode_staging_bytes != expected.decode_staging_bytes)
    throw std::invalid_argument("four-bit import scan layout is invalid");
}

void Scan::append_group(std::span<const float> decoded) {
  const auto group = encode_group(decoded, group_length(layout_, group_cursor_));
  palette_words_ = add(palette_words_, group.size);
  ++group_cursor_;
}

Plan Scan::finish() const {
  if (group_cursor_ != layout_.group_count)
    throw std::invalid_argument("four-bit import scan is incomplete");
  if (palette_words_ > std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("four-bit import palette offsets exceed shader range");
  const auto resident_bytes = add(
      add(layout_.index_bytes, layout_.metadata_bytes),
      multiply(palette_words_, sizeof(float)));
  return {layout_, palette_words_, resident_bytes};
}

Builder::Builder(Plan plan, digest::Sha256Digest source_identity)
    : plan_(plan), source_identity_(source_identity) {
  const auto expected = make_layout(
      plan.layout.rows, plan.layout.logical_k, plan.layout.group_width,
      plan.layout.decode_staging_bytes / sizeof(float));
  if (plan.layout.group_count != expected.group_count ||
      plan.layout.index_bytes != expected.index_bytes ||
      plan.layout.metadata_bytes != expected.metadata_bytes ||
      plan.layout.maximum_palette_bytes != expected.maximum_palette_bytes ||
      plan.layout.decode_staging_bytes != expected.decode_staging_bytes ||
      plan.palette_words > std::numeric_limits<std::uint32_t>::max() ||
      plan.palette_words > plan.layout.group_count * 16 ||
      plan.resident_bytes !=
          add(add(plan.layout.index_bytes, plan.layout.metadata_bytes),
              multiply(plan.palette_words, sizeof(float))))
    throw std::invalid_argument("four-bit import allocation plan is invalid");
  bytes_.resize(plan.resident_bytes);
}

namespace {
void write_u32(std::span<std::uint8_t> bytes, std::size_t offset,
               std::uint32_t value) {
  for (unsigned part = 0; part < 4; ++part)
    bytes[offset + part] = static_cast<std::uint8_t>(value >> (8 * part));
}

std::uint32_t read_u32(std::span<const std::uint8_t> bytes,
                       std::size_t offset) {
  std::uint32_t value = 0;
  for (unsigned part = 0; part < 4; ++part)
    value |= static_cast<std::uint32_t>(bytes[offset + part]) << (8 * part);
  return value;
}
} // namespace

void Builder::append_group(std::span<const float> decoded) {
  const auto group = encode_group(decoded,
                                  group_length(plan_.layout, group_cursor_));
  if (group.size > plan_.palette_words - palette_cursor_)
    throw std::invalid_argument("four-bit import differs from scanned plan");
  const auto layout = contiguous_payload_layout(plan_);
  const auto metadata = layout.metadata_offset + group_cursor_ * 8;
  write_u32(bytes_, metadata, static_cast<std::uint32_t>(palette_cursor_));
  bytes_[metadata + 4] = group.size;
  const auto index_offset = group_cursor_ * (plan_.layout.group_width / 2);
  for (std::size_t position = 0; position < decoded.size(); ++position) {
    const auto shift = (position % 2) * 4;
    bytes_[index_offset + position / 2] |=
        static_cast<std::uint8_t>(group.codes[position] << shift);
  }
  for (std::size_t value = 0; value < group.size; ++value)
    write_u32(bytes_, layout.palette_offset +
                          (palette_cursor_ + value) * sizeof(float),
              group.values[value]);
  palette_cursor_ += group.size;
  ++group_cursor_;
}

Owner Builder::finish() && {
  if (group_cursor_ != plan_.layout.group_count ||
      palette_cursor_ != plan_.palette_words)
    throw std::invalid_argument("four-bit import builder is incomplete");
  return Owner(plan_, source_identity_, std::move(bytes_));
}

Owner::Owner(Plan plan, digest::Sha256Digest source_identity,
             std::vector<std::uint8_t> bytes)
    : plan_(plan), source_identity_(source_identity),
      bytes_(std::move(bytes)) {
  if (bytes_.size() != plan_.resident_bytes)
    throw std::invalid_argument("four-bit import owner extent differs from plan");
  const auto layout = contiguous_payload_layout(plan_);
  representation_identity_ = digest::sha256_stream([&](digest::Sha256Sink &sink) {
    sink.append(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t *>("four-bit-palette-v1"), 19));
    feed_u64(sink, plan_.layout.rows);
    feed_u64(sink, plan_.layout.logical_k);
    feed_u64(sink, plan_.layout.group_width);
    sink.append(indices());
    for (std::size_t group = 0; group < group_count(); ++group) {
      const auto metadata = layout.metadata_offset + group * 8;
      feed_u32(sink, read_u32(bytes_, metadata));
      feed_u32(sink, bytes_[metadata + 4]);
    }
    for (std::size_t word = 0; word < palette_words(); ++word)
      feed_u32(sink, read_u32(bytes_, layout.palette_offset + word * 4));
  });
}

float Owner::at(std::size_t row, std::size_t column) const {
  if (row >= plan_.layout.rows || column >= plan_.layout.logical_k)
    throw std::out_of_range("four-bit import logical coordinate is invalid");
  const auto group_index = row * plan_.layout.groups_per_row +
                           column / plan_.layout.group_width;
  const auto local = column % plan_.layout.group_width;
  const auto byte_offset =
      group_index * (plan_.layout.group_width / 2) + local / 2;
  const auto code = (bytes_[byte_offset] >> ((local % 2) * 4)) & 0x0f;
  const auto layout = contiguous_payload_layout(plan_);
  const auto metadata = layout.metadata_offset + group_index * 8;
  if (code >= bytes_[metadata + 4])
    throw std::logic_error("four-bit import index exceeds its palette");
  const auto word = read_u32(bytes_, metadata) + code;
  return std::bit_cast<float>(read_u32(bytes_, layout.palette_offset + word * 4));
}

ContiguousPayloadLayout contiguous_payload_layout(const Plan &plan) {
  const auto palette_offset =
      add(plan.layout.index_bytes, plan.layout.metadata_bytes);
  if (add(palette_offset, multiply(plan.palette_words, sizeof(float))) !=
      plan.resident_bytes)
    throw std::invalid_argument("four-bit transfer extent differs from plan");
  return {0, plan.layout.index_bytes, palette_offset, plan.resident_bytes};
}

std::size_t Owner::decode_group(std::size_t row, std::size_t group,
                                std::span<float> output) const {
  if (row >= plan_.layout.rows || group >= plan_.layout.groups_per_row ||
      output.size() < plan_.layout.group_width)
    throw std::invalid_argument("four-bit decoded group destination is invalid");
  const auto group_index = row * plan_.layout.groups_per_row + group;
  const auto valid = std::min(plan_.layout.group_width,
                              plan_.layout.logical_k - group * plan_.layout.group_width);
  const auto index_offset = group_index * (plan_.layout.group_width / 2);
  const auto layout = contiguous_payload_layout(plan_);
  const auto metadata = layout.metadata_offset + group_index * 8;
  const auto palette_word = read_u32(bytes_, metadata);
  for (std::size_t lane = 0; lane < valid; ++lane) {
    const auto code = (bytes_[index_offset + lane / 2] >>
                       ((lane % 2) * 4)) & 0x0f;
    if (code >= bytes_[metadata + 4])
      throw std::logic_error("four-bit import index exceeds its palette");
    output[lane] = std::bit_cast<float>(read_u32(
        bytes_, layout.palette_offset + (palette_word + code) * 4));
  }
  return valid;
}

Plan plan_exact_source_matrix(const SourceMatrixView &source) {
  const auto blocks_per_row = validate_source(source);
  const auto scan = [&](std::size_t group_width) {
    Scan scanner(make_layout(source.rows, source.logical_k, group_width,
                             source.block_values));
    visit_source(source, blocks_per_row, group_width, scanner);
    return scanner.finish();
  };
  try {
    return scan(32);
  } catch (const PaletteCapacityError &) {
    return scan(16);
  }
}

Owner build_exact_source_matrix(const SourceMatrixView &source, Plan plan) {
  const auto blocks_per_row = validate_source(source);
  if (plan.layout.rows != source.rows ||
      plan.layout.logical_k != source.logical_k ||
      plan.layout.decode_staging_bytes != source.block_values * sizeof(float))
    throw std::invalid_argument("four-bit source differs from its allocation plan");
  const auto source_identity = digest::sha256_stream([&](digest::Sha256Sink &sink) {
    constexpr std::string_view label = "four-bit-source-v1";
    sink.append({reinterpret_cast<const std::uint8_t *>(label.data()),
                 label.size()});
    feed_u64(sink, source.source_format.size());
    sink.append({reinterpret_cast<const std::uint8_t *>(
                     source.source_format.data()),
                 source.source_format.size()});
    feed_u64(sink, source.rows);
    feed_u64(sink, source.logical_k);
    feed_u64(sink, source.block_values);
    feed_u64(sink, source.block_bytes);
    sink.append(source.encoded);
  });
  Builder builder(plan, source_identity);
  visit_source(source, blocks_per_row, plan.layout.group_width, builder);
  return std::move(builder).finish();
}

Owner import_exact_source_matrix(const SourceMatrixView &source) {
  return build_exact_source_matrix(source, plan_exact_source_matrix(source));
}

} // namespace vulformer::four_bit_import
