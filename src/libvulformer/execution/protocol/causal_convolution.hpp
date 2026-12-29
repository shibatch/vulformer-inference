#pragma once

#include "core/checked/checked.hpp"

#include <cstddef>
#include <stdexcept>

namespace vulformer {

// History includes the current sample. Taps read from oldest to newest.
inline std::size_t causal_convolution_history_width(std::size_t taps,
                                                    std::size_t dilation) {
  if (!taps || !dilation)
    throw std::invalid_argument("causal convolution requires positive taps and dilation");
  const auto extent = checked::try_multiply(taps - 1, dilation);
  const auto width = extent ? checked::try_add(extent.value(), std::size_t{1})
                            : checked::Result<std::size_t>::failure();
  if (!width)
    throw std::overflow_error("causal convolution history width overflows");
  return width.value();
}

} // namespace vulformer
