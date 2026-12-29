#include "model/rotary/yarn_frequencies.hpp"
#include "model/rotary/power_frequencies.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

void validate(const YarnFrequencyConfig &c) {
  if (!c.rotary_width || c.rotary_width % 2 || !c.original_context ||
      !std::isfinite(c.theta) || c.theta <= 1.0f || !std::isfinite(c.factor) ||
      c.factor < 1.0f || !std::isfinite(c.beta_fast) ||
      !std::isfinite(c.beta_slow) || c.beta_slow <= 0.0f ||
      c.beta_fast <= c.beta_slow)
    throw std::invalid_argument("invalid YaRN frequency policy");
}

// The correction geometry is shared; the source arithmetic contract chooses
// its precision without an architecture or backend dispatch table.
template <typename Float>
std::pair<Float, Float> correction_range(const YarnFrequencyConfig &c) {
  const auto width = static_cast<Float>(c.rotary_width);
  const auto correction = [&](Float rotations) {
    return width *
           std::log(static_cast<Float>(c.original_context) /
                    (rotations * Float{2} * std::numbers::pi_v<Float>)) /
           (Float{2} * std::log(static_cast<Float>(c.theta)));
  };
  auto low = correction(static_cast<Float>(c.beta_fast));
  auto high = correction(static_cast<Float>(c.beta_slow));
  if (c.truncate_correction) {
    low = std::floor(low);
    high = std::ceil(high);
  }
  low = std::max(low, Float{0});
  high = std::min(high, width - Float{1});
  if (!std::isfinite(low) || !std::isfinite(high))
    throw std::invalid_argument("invalid YaRN correction range");
  return {low, high};
}

} // namespace

std::vector<float>
resolve_yarn_frequencies_float64(const YarnFrequencyConfig &c) {
  validate(c);
  const auto [low, high] = correction_range<double>(c);
  if (high <= low)
    throw std::invalid_argument("invalid YaRN correction range");
  std::vector<float> frequencies(c.rotary_width / 2);
  for (std::size_t pair = 0; pair < frequencies.size(); ++pair) {
    const float ramp = static_cast<float>(
        std::clamp((static_cast<double>(pair) - low) / (high - low), 0.0, 1.0));
    const float extrapolation = 1.0f - ramp;
    const float base_frequency = static_cast<float>(
        1.0 / std::pow(static_cast<double>(c.theta),
                       static_cast<double>(2 * pair) /
                           static_cast<double>(c.rotary_width)));
    frequencies[pair] =
        base_frequency * (extrapolation + (1.0f - extrapolation) / c.factor);
  }
  return frequencies;
}

std::vector<float>
resolve_yarn_frequencies_float32(const YarnFrequencyConfig &c) {
  validate(c);
  const auto [low, high] = correction_range<float>(c);
  const float frequency_scale = 1.0f / c.factor;
  const float step =
      std::pow(c.theta, -2.0f / static_cast<float>(c.rotary_width));
  float frequency = 1.0f;
  std::vector<float> frequencies(c.rotary_width / 2);
  for (std::size_t pair = 0; pair < frequencies.size(); ++pair) {
    const float ramp = 1.0f - std::clamp((static_cast<float>(pair) - low) /
                                             std::max(0.001f, high - low),
                                         0.0f, 1.0f);
    const float interpolated = frequency_scale * frequency;
    frequencies[pair] = interpolated * (1.0f - ramp) + frequency * ramp;
    frequency *= step;
  }
  return frequencies;
}

std::vector<float> resolve_yarn_reciprocal_power_frequencies_float32(
    const YarnFrequencyConfig &c) {
  // This source contract permits coincident/reversed correction bounds and
  // compression factors. Do not inherit another arithmetic contract's limits.
  if (c.rotary_width % 2 || !c.original_context || !std::isfinite(c.theta) ||
      c.theta <= 0 || c.theta == 1 || !std::isfinite(c.factor) ||
      c.factor <= 0 || !std::isfinite(c.beta_fast) || c.beta_fast <= 0 ||
      !std::isfinite(c.beta_slow) || c.beta_slow <= 0)
    throw std::invalid_argument(
        "invalid reciprocal-power YaRN frequency geometry");
  const auto [low, high] = correction_range<double>(c);
  // The source perturbs exactly coincident bounds, not every narrow ramp.
  constexpr double kCoincidentCorrectionSpan = 0.001;
  const float lower = static_cast<float>(low);
  const float span = static_cast<float>(
      (high == low ? high + kCoincidentCorrectionSpan : high) - low);
  auto frequencies =
      resolve_reciprocal_power_frequencies_float32(c.theta, c.rotary_width);
  for (std::size_t pair = 0; pair < frequencies.size(); ++pair) {
    const float ramp =
        std::clamp((static_cast<float>(pair) - lower) / span, 0.0F, 1.0F);
    const float extrapolation = 1.0F - ramp;
    // Keep 1/(factor*positive_power), rather than dividing the reciprocal:
    // the Float32 rounding boundary differs in the reference implementation.
    const float exponent =
        static_cast<float>(pair * 2) / static_cast<float>(c.rotary_width);
    const float interpolated = 1.0F / (c.factor * std::pow(c.theta, exponent));
    frequencies[pair] = interpolated * (1.0F - extrapolation) +
                        frequencies[pair] * extrapolation;
  }
  return frequencies;
}

} // namespace vulformer
