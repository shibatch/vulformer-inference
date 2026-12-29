#pragma once

#include "tensor_handle.hpp"

namespace vulformer {

// Image replacement rows for a prepared prefill step. The native prompt
// owner supplies logical media identity and builds step-local offsets.
struct DenseTransformerImageEmbedding {
  std::size_t first_row;
  TensorHandle rows;
};

} // namespace vulformer
