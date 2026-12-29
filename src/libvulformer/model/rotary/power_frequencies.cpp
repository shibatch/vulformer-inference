#include "model/rotary/power_frequencies.hpp"
#include "core/checked/checked.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace vulformer {

std::vector<float> resolve_reciprocal_power_frequencies_float32(
    float theta, std::size_t frequency_dimension, float scaling_factor) {
  if (!std::isfinite(theta) || theta <= 0 || !std::isfinite(scaling_factor) ||
      scaling_factor < 1.0F)
    throw std::invalid_argument(
        "invalid reciprocal-power rotary frequency geometry");
  const auto count = checked::try_ceil_div(frequency_dimension, std::size_t{2});
  std::vector<float> result(count.value());
  for (std::size_t pair = 0; pair < result.size(); ++pair) {
    const float exponent =
        static_cast<float>(pair * 2) / static_cast<float>(frequency_dimension);
    result[pair] = (1.0F / std::pow(theta, exponent)) / scaling_factor;
    if (!std::isfinite(result[pair]) || result[pair] <= 0)
      throw std::invalid_argument(
          "rotary frequency is not representable in Float32");
  }
  return result;
}

std::vector<float> resolve_factor_scaled_power_frequencies_float32(
    float theta, std::size_t dimension, std::span<const float> factors) {
  auto result = resolve_reciprocal_power_frequencies_float32(theta, dimension);
  if (factors.size() != result.size())
    throw std::invalid_argument(
        "rotary extension factor count differs from frequency count");
  for (std::size_t pair = 0; pair < result.size(); ++pair) {
    if (!std::isfinite(factors[pair]) || factors[pair] <= 0)
      throw std::invalid_argument(
          "rotary extension factors must be positive and finite");
    const float exponent =
        static_cast<float>(pair * 2) / static_cast<float>(dimension);
    result[pair] = 1.0F / (factors[pair] * std::pow(theta, exponent));
  }
  return result;
}

std::vector<float> resolve_proportional_power_frequencies_float32(
    float theta, std::size_t head_dimension, double proportion, float factor) {
  if (!std::isfinite(proportion) || proportion < 0 || proportion > 1 ||
      !std::isfinite(factor) || factor <= 0)
    throw std::invalid_argument("invalid proportional rotary geometry");
  auto result =
      resolve_reciprocal_power_frequencies_float32(theta, head_dimension);
  result.resize(head_dimension / 2);
  const auto rotated_pairs = static_cast<std::size_t>(
      std::floor(proportion * static_cast<double>(head_dimension) / 2.0));
  for (std::size_t pair = 0; pair < result.size(); ++pair)
    result[pair] = pair < rotated_pairs ? result[pair] / factor : 0.0F;
  return result;
}

void scale_rotary_frequencies_by_wavelength_float32(
    std::span<float> frequencies, float factor, float low, float high,
    std::size_t original_context) {
  if (!std::isfinite(factor) || factor < 1 || !std::isfinite(low) || low <= 0 ||
      !std::isfinite(high) || high <= low || !original_context)
    throw std::invalid_argument("invalid wavelength rotary scaling");
  const float low_wavelength = static_cast<float>(original_context) / low;
  const float high_wavelength = static_cast<float>(original_context) / high;
  for (auto &frequency : frequencies) {
    const float wavelength = 2.0F * std::numbers::pi_v<float> / frequency;
    if (wavelength > low_wavelength) {
      frequency /= factor;
    } else if (wavelength >= high_wavelength) {
      const float smooth =
          (static_cast<float>(original_context) / wavelength - low) /
          (high - low);
      frequency = (1.0F - smooth) * frequency / factor + smooth * frequency;
    }
  }
}

} // namespace vulformer
