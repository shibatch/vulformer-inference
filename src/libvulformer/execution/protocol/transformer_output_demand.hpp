#pragma once

#include <cstddef>
#include <stdexcept>

namespace vulformer {

// Semantic terminal payload. Intermediate chunks may commit KV without output;
// normalized hidden output has no vocabulary projection or token selection.
enum class DenseTransformerOutputDemand { FullLogits, None, NormalizedHiddenStates };

inline std::size_t transformer_terminal_output_width(
    std::size_t hidden_width, std::size_t vocabulary_size,
    DenseTransformerOutputDemand demand) {
  switch (demand) {
  case DenseTransformerOutputDemand::FullLogits: return vocabulary_size;
  case DenseTransformerOutputDemand::NormalizedHiddenStates: return hidden_width;
  case DenseTransformerOutputDemand::None: return 0;
  }
  throw std::invalid_argument("unknown transformer output demand");
}

} // namespace vulformer
