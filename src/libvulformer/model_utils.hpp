#pragma once
#include "core/checked/checked.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace vulformer {

inline std::size_t checked_mul(std::size_t a, std::size_t b) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::runtime_error("Size multiplication overflow");
  return result.value();
}

inline std::size_t checked_add(std::size_t a, std::size_t b) {
  const auto result = checked::try_add(a, b);
  if (!result)
    throw std::runtime_error("Size addition overflow");
  return result.value();
}

// Fixed-size token multiplication with int overflow check
inline int checked_token_mul(int a, int b) {
  if (a < 0 || b < 0)
    throw std::runtime_error("Negative token count in checked_token_mul");
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw std::runtime_error("Token multiplication overflow");
  return result.value();
}

inline int checked_token_add(int a, int b) {
  if (a < 0 || b < 0)
    throw std::runtime_error("Negative token count in checked_token_add");
  const auto result = checked::try_add(a, b);
  if (!result)
    throw std::runtime_error("Token addition overflow");
  return result.value();
}

inline int to_int_checked(std::size_t value) {
  const auto result = checked::try_narrow<int>(value);
  if (!result)
    throw std::runtime_error("Value overflow when converting to int");
  return result.value();
}

inline std::int64_t to_int64_checked(std::size_t value) {
  const auto result = checked::try_narrow<std::int64_t>(value);
  if (!result)
    throw std::runtime_error("Value overflow when converting to int64_t");
  return result.value();
}

inline std::size_t checked_ceil_div(std::size_t value, std::size_t divisor) {
  const auto result = checked::try_ceil_div(value, divisor);
  if (!result)
    throw std::runtime_error("zero divisor in checked_ceil_div");
  return result.value();
}

inline int ceil_div_tokens_to_pages(int tokens, int tokens_per_page) {
  if (tokens < 0) {
    throw std::runtime_error("negative token count");
  }
  if (tokens_per_page <= 0) {
    throw std::runtime_error("invalid tokens_per_page");
  }
  if (tokens == 0) {
    return 0;
  }
  return checked::try_ceil_div(tokens, tokens_per_page).value();
}

void permute_weights(float *weights, int n_heads, int head_size, int dim);

} // namespace vulformer
