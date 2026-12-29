#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

namespace vulformer::checked {

template <typename T> class Result {
public:
  static constexpr Result
  success(T value) noexcept(std::is_nothrow_move_constructible_v<T>) {
    return Result(std::move(value));
  }
  static constexpr Result failure() noexcept { return Result(); }

  constexpr explicit operator bool() const noexcept {
    return value_.has_value();
  }
  constexpr const T &value() const & noexcept { return *value_; }
  constexpr T &value() & noexcept { return *value_; }
  constexpr T &&value() && noexcept { return std::move(*value_); }

private:
  constexpr Result() noexcept = default;
  constexpr explicit Result(T value) noexcept(
      std::is_nothrow_move_constructible_v<T>)
      : value_(std::move(value)) {}

  std::optional<T> value_;
};

template <typename To, typename From>
  requires(std::is_integral_v<To> && std::is_integral_v<From>)
constexpr Result<To> try_narrow(From value) noexcept {
  if (!std::in_range<To>(value))
    return Result<To>::failure();
  return Result<To>::success(static_cast<To>(value));
}

template <typename T>
  requires std::is_integral_v<T>
constexpr Result<T> try_add(T left, T right) noexcept {
  if constexpr (std::is_unsigned_v<T>) {
    if (right > std::numeric_limits<T>::max() - left)
      return Result<T>::failure();
  } else {
    if ((right > 0 && left > std::numeric_limits<T>::max() - right) ||
        (right < 0 && left < std::numeric_limits<T>::min() - right))
      return Result<T>::failure();
  }
  return Result<T>::success(static_cast<T>(left + right));
}

template <typename T>
  requires std::is_integral_v<T>
constexpr Result<T> try_multiply(T left, T right) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  if constexpr (!std::is_same_v<T, bool>) {
    if (!std::is_constant_evaluated()) {
      T product;
      if (__builtin_mul_overflow(left, right, &product))
        return Result<T>::failure();
      return Result<T>::success(product);
    }
  }
#endif
  if (left == 0 || right == 0)
    return Result<T>::success(0);
  if constexpr (std::is_unsigned_v<T>) {
    if (left > std::numeric_limits<T>::max() / right)
      return Result<T>::failure();
  } else {
    if (left == -1) {
      if (right == std::numeric_limits<T>::min())
        return Result<T>::failure();
      return Result<T>::success(static_cast<T>(-right));
    }
    if (right == -1) {
      if (left == std::numeric_limits<T>::min())
        return Result<T>::failure();
      return Result<T>::success(static_cast<T>(-left));
    }
    if ((left > 0 && right > 0 &&
         left > std::numeric_limits<T>::max() / right) ||
        (left > 0 && right < 0 &&
         right < std::numeric_limits<T>::min() / left) ||
        (left < 0 && right > 0 &&
         left < std::numeric_limits<T>::min() / right) ||
        (left < 0 && right < 0 && left < std::numeric_limits<T>::max() / right))
      return Result<T>::failure();
  }
  return Result<T>::success(static_cast<T>(left * right));
}

template <typename T>
  requires std::is_integral_v<T>
constexpr Result<T> try_ceil_div(T value, T divisor) noexcept {
  if (divisor == 0)
    return Result<T>::failure();
  if constexpr (std::is_signed_v<T>) {
    if (value == std::numeric_limits<T>::min() && divisor == -1)
      return Result<T>::failure();
  }
  const auto quotient = static_cast<T>(value / divisor);
  const auto remainder = static_cast<T>(value % divisor);
  if (remainder == 0 || ((remainder < 0) != (divisor < 0)))
    return Result<T>::success(quotient);
  return try_add(quotient, T{1});
}

// Aligns an unsigned extent without assuming power-of-two alignment.
template <typename T>
  requires(std::is_integral_v<T> && std::is_unsigned_v<T>)
constexpr Result<T> try_align_up(T value, T alignment) noexcept {
  const auto units = try_ceil_div(value, alignment);
  return units ? try_multiply(units.value(), alignment) : Result<T>::failure();
}

Result<std::uint64_t> try_offset_extent(std::uint64_t offset,
                                        std::uint64_t extent) noexcept;

} // namespace vulformer::checked
