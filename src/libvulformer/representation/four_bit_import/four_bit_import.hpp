#pragma once

#include "core/digest/sha256.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::four_bit_import {

// A value palette is local to 16 or 32 consecutive values of one matrix row.
// The source decoder supplies Float32 values in bounded blocks; this owner
// only assigns exact bit patterns to four-bit indices. It does not requantize.
struct Layout {
  std::size_t rows = 0;
  std::size_t logical_k = 0;
  std::size_t group_width = 0;
  std::size_t groups_per_row = 0;
  std::size_t group_count = 0;
  std::size_t index_bytes = 0;
  std::size_t metadata_bytes = 0;
  std::size_t maximum_palette_bytes = 0;
  std::size_t decode_staging_bytes = 0;
};

// Resident bytes are finalized by an allocation-free first pass over source
// blocks. The second pass is allowed to allocate exactly this plan, never a
// full Float32 model or an unbudgeted conversion scratch buffer.
struct Plan {
  Layout layout;
  std::size_t palette_words = 0;
  std::size_t resident_bytes = 0;
};

// A source-format adapter supplies one independently decoded physical block.
// The importer reads it twice (scan, then build) without retaining a decoded
// matrix. Source-specific GGUF arithmetic belongs only in that adapter.
using DecodeSourceBlock = void (*)(std::span<const std::uint8_t>,
                                   std::span<float>);
struct SourceMatrixView {
  std::span<const std::uint8_t> encoded;
  std::string_view source_format;
  std::size_t rows = 0;
  std::size_t logical_k = 0;
  std::size_t block_values = 0;
  std::size_t block_bytes = 0;
  DecodeSourceBlock decode_block = nullptr;
};

Layout make_layout(std::size_t rows, std::size_t logical_k,
                   std::size_t group_width,
                   std::size_t source_block_values);

class Scan final {
public:
  explicit Scan(Layout layout);
  void append_group(std::span<const float> decoded);
  Plan finish() const;

private:
  Layout layout_;
  std::size_t group_cursor_ = 0;
  std::size_t palette_words_ = 0;
};

// This fixed ABI is used by both CPU and Vulkan consumers. A palette offset
// addresses Float32 words within this immutable tensor, not GGUF source bytes.
struct GroupMetadata {
  std::uint32_t palette_offset_words = 0;
  std::uint8_t palette_size = 0;
  std::uint8_t reserved[3]{};
};
static_assert(sizeof(GroupMetadata) == 8);

class Owner final {
public:
  const Plan &plan() const noexcept { return plan_; }
  std::span<const std::uint8_t> bytes() const noexcept { return bytes_; }
  std::span<const std::uint8_t> indices() const noexcept {
    return std::span<const std::uint8_t>(bytes_).first(plan_.layout.index_bytes);
  }
  std::size_t group_count() const noexcept { return plan_.layout.group_count; }
  std::size_t palette_words() const noexcept { return plan_.palette_words; }
  const digest::Sha256Digest &source_identity() const noexcept {
    return source_identity_;
  }
  const digest::Sha256Digest &representation_identity() const noexcept {
    return representation_identity_;
  }
  float at(std::size_t row, std::size_t column) const;
  std::size_t decode_group(std::size_t row, std::size_t group,
                           std::span<float> output) const;

private:
  friend class Builder;
  Owner(Plan plan, digest::Sha256Digest source_identity,
        std::vector<std::uint8_t> bytes);

  Plan plan_;
  digest::Sha256Digest source_identity_;
  digest::Sha256Digest representation_identity_;
  std::vector<std::uint8_t> bytes_;
};

// The owner's single allocation is directly transferable to the common
// Vulkan consumer. Metadata and Float32 words use little-endian encoding,
// independently of host object layout.
struct ContiguousPayloadLayout {
  std::size_t indices_offset = 0;
  std::size_t metadata_offset = 0;
  std::size_t palette_offset = 0;
  std::size_t bytes = 0;
};
ContiguousPayloadLayout contiguous_payload_layout(const Plan &plan);

class Builder final {
public:
  Builder(Plan plan, digest::Sha256Digest source_identity);
  void append_group(std::span<const float> decoded);
  Owner finish() &&;

private:
  Plan plan_;
  digest::Sha256Digest source_identity_;
  std::vector<std::uint8_t> bytes_;
  std::size_t group_cursor_ = 0;
  std::size_t palette_cursor_ = 0;
};

// The caller inspects the exact expanded resident demand and admits it before
// build allocates. Both phases consume the same immutable encoded source.
// Planning tries 32 values/group, then splits to 16 only when exact values
// require it. Malformed source blocks are rejected.
Plan plan_exact_source_matrix(const SourceMatrixView &source);
Owner build_exact_source_matrix(const SourceMatrixView &source, Plan plan);

// Direct owner tests and callers with an already admitted capacity may use the
// combined form. Production package publication uses the two-phase interface.
Owner import_exact_source_matrix(const SourceMatrixView &source);

} // namespace vulformer::four_bit_import
