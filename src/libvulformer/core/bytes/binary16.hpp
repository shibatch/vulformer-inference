#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace vulformer::bytes {

// Narrow one IEEE 754 binary32 value to binary16 with round-to-nearest-even.
inline std::uint16_t binary16_rne(float value) noexcept {
  const auto round_right_even = [](std::uint32_t bits, unsigned shift) {
    const auto truncated = bits >> shift;
    const auto halfway = std::uint32_t{1} << (shift - 1);
    const auto remainder = bits & (halfway * 2 - 1);
    return truncated + static_cast<std::uint32_t>(
        remainder > halfway || (remainder == halfway && (truncated & 1U)));
  };
  const auto bits = std::bit_cast<std::uint32_t>(value);
  const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
  const auto exponent = static_cast<int>((bits >> 23) & 0xffU);
  const auto fraction = bits & 0x7fffffU;
  if (exponent == 0xff) {
    if (fraction == 0)
      return static_cast<std::uint16_t>(sign | 0x7c00U);
    auto payload = static_cast<std::uint16_t>(fraction >> 13);
    payload = static_cast<std::uint16_t>(payload | 0x0200U);
    return static_cast<std::uint16_t>(sign | 0x7c00U | payload);
  }
  const auto unbiased = exponent - 127;
  if (unbiased > 15)
    return static_cast<std::uint16_t>(sign | 0x7c00U);
  if (unbiased < -14) {
    if (unbiased < -25)
      return sign;
    const auto significand = fraction | 0x800000U;
    const auto rounded =
        round_right_even(significand, static_cast<unsigned>(-unbiased - 1));
    return static_cast<std::uint16_t>(sign | rounded);
  }
  auto half_exponent = static_cast<std::uint32_t>(unbiased + 15);
  auto half_fraction = round_right_even(fraction, 13);
  if (half_fraction == 0x400U) {
    half_fraction = 0;
    ++half_exponent;
    if (half_exponent >= 0x1fU)
      return static_cast<std::uint16_t>(sign | 0x7c00U);
  }
  return static_cast<std::uint16_t>(sign | (half_exponent << 10) |
                                    half_fraction);
}

// Saturate finite overflow while preserving IEEE encodings of NaN and infinity.
inline std::uint16_t binary16_saturated_rne(float value) noexcept {
  if (std::isfinite(value))
    value = std::clamp(value, -65504.0f, 65504.0f);
  return binary16_rne(value);
}

// Decode one IEEE 754 binary16 value without host half-type or rounding-mode
// dependence. GGUF block decoders share this exact bit expansion.
inline float binary16(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
  std::uint32_t exponent = (bits >> 10U) & 0x1fU;
  std::uint32_t mantissa = bits & 0x03ffU;
  if (exponent == 0) {
    if (mantissa == 0)
      return std::bit_cast<float>(sign);
    std::uint32_t exponent32 = 113;
    while ((mantissa & 0x0400U) == 0) {
      mantissa <<= 1U;
      --exponent32;
    }
    mantissa &= 0x03ffU;
    return std::bit_cast<float>(sign | (exponent32 << 23U) | (mantissa << 13U));
  }
  if (exponent == 31)
    return std::bit_cast<float>(sign | 0x7f800000U | (mantissa << 13U));
  return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) |
                              (mantissa << 13U));
}

// BFloat16 stores the upper half of the Float32 representation exactly.
inline float bfloat16(std::uint16_t bits) noexcept {
  constexpr unsigned low_fraction_bits = 16;
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) <<
                              low_fraction_bits);
}

} // namespace vulformer::bytes
