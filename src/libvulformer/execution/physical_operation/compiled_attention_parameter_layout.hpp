#pragma once

#include "core/checked/checked.hpp"
#include <cstddef>

namespace vulformer {
// Current mapped attention-parameter ABI. Capacity and physical readers share
// these checked header/layer/tail extents; no storage is acquired.
struct CompiledAttentionParameterLayout {
  static constexpr std::size_t parameter_header_words = 4;
  static constexpr std::size_t score_scale_word = 24;
  static constexpr std::size_t score_parameter_word = 25;
  static constexpr std::size_t parameter_layer_record_words = 26;
  static constexpr checked::Result<std::size_t>
  parameter_row_words(std::size_t layers,
                      std::size_t rotary_words_per_row = 0) noexcept {
    const auto records =
        checked::try_multiply(layers, parameter_layer_record_words);
    const auto prefix =
        records ? checked::try_add(parameter_header_words, records.value())
                : checked::Result<std::size_t>::failure();
    return prefix ? checked::try_add(prefix.value(), rotary_words_per_row)
                  : checked::Result<std::size_t>::failure();
  }
  static constexpr checked::Result<std::size_t>
  parameter_metadata_prefix_words(std::size_t rows,
                                  std::size_t layers) noexcept {
    const auto width = parameter_row_words(layers);
    return width ? checked::try_multiply(rows, width.value())
                 : checked::Result<std::size_t>::failure();
  }
};
} // namespace vulformer
