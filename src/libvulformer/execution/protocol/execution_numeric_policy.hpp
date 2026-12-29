#pragma once

#include "core/checked/checked.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace vulformer {

// Selects the retained representation of activation and intermediate values;
// model weights, KV storage, and public logits keep independent contracts.
enum class ActivationStorageMode : std::uint8_t {
  Float32,
  Float16,
  BFloat16,
};

// Selects numerical requirements independently of activation representation.
enum class ComputationMode : std::uint8_t {
  Performance,
  Correctness,
};

constexpr bool valid_activation_storage_mode(ActivationStorageMode mode) {
  switch (mode) {
  case ActivationStorageMode::Float32:
  case ActivationStorageMode::Float16:
  case ActivationStorageMode::BFloat16:
    return true;
  }
  return false;
}

constexpr bool
valid_computation_mode(ComputationMode computation_mode) {
  switch (computation_mode) {
  case ComputationMode::Performance:
  case ComputationMode::Correctness:
    return true;
  }
  return false;
}

// Admits only representation/mode pairs exposed by production execution.
constexpr bool supported_activation_computation_pair(
    ActivationStorageMode storage, ComputationMode mode) noexcept {
  return valid_activation_storage_mode(storage) &&
         valid_computation_mode(mode) &&
         (mode != ComputationMode::Correctness ||
          storage == ActivationStorageMode::Float32);
}

// Derives the shared Float32 staging needed to convert one complete layer's
// Q/K/V boundary without embedding a family-specific capacity approximation.
inline std::size_t activation_qkv_conversion_scratch_float_elements(
    ActivationStorageMode mode, std::size_t layer_count,
    std::size_t token_count, std::size_t query_width,
    std::size_t key_value_width) {
  if (mode == ActivationStorageMode::Float32)
    return 0;
  const auto doubled_kv =
      checked::try_multiply(key_value_width, std::size_t{2});
  const auto layer_width =
      doubled_kv ? checked::try_add(query_width, doubled_kv.value())
                 : checked::Result<std::size_t>::failure();
  const auto row_scratch =
      layer_width ? checked::try_multiply(token_count, layer_width.value())
                  : checked::Result<std::size_t>::failure();
  const auto total =
      row_scratch ? checked::try_multiply(layer_count, row_scratch.value())
                  : checked::Result<std::size_t>::failure();
  if (!total)
    throw std::overflow_error("activation Q/K/V conversion capacity overflows");
  return total.value();
}

} // namespace vulformer
