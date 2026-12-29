#pragma once

#include "representation/four_bit_import/four_bit_import.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace vulformer::four_bit_import {

// Container-specific arithmetic and geometry are selected once, before the
// common CPU/Vulkan representation is built. This registry does not authorize
// a model to run: the package and provider must still admit expanded bytes.
struct GgufSourceFormat {
  std::uint32_t ggml_type = 0;
  std::string_view name;
  std::string_view physical_format;
  std::size_t block_values = 0;
  std::size_t block_bytes = 0;
  DecodeSourceBlock decode_block = nullptr;
};

std::optional<GgufSourceFormat>
find_gguf_four_bit_source_format(std::uint32_t ggml_type);

// The encoded view is borrowed; the package must retain its immutable owner
// across planning and construction. All extent checks occur in the importer.
SourceMatrixView
make_gguf_four_bit_source_matrix_view(GgufSourceFormat format,
                                      std::span<const std::uint8_t> encoded,
                                      std::size_t rows, std::size_t logical_k);

} // namespace vulformer::four_bit_import
