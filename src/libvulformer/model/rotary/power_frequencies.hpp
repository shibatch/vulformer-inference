#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace vulformer {

// Materializes reciprocal positive-power Float32 frequencies using the source
// frequency dimension as exponent denominator. Odd dimensions include the last
// even-indexed frequency; twice the returned count is the coordinate span.
// Zero denotes no rotation. This source order differs from iterative powers.
std::vector<float> resolve_reciprocal_power_frequencies_float32(
    float theta, std::size_t frequency_dimension, float scaling_factor = 1.0F);

// Scale each positive-power denominator by its corresponding extension factor.
std::vector<float>
resolve_factor_scaled_power_frequencies_float32(float theta,
                                                std::size_t frequency_dimension,
                                                std::span<const float> factors);

// Full-head exponent denominator with zero frequencies for unrotated pairs.
std::vector<float> resolve_proportional_power_frequencies_float32(
    float theta, std::size_t head_dimension, double rotated_proportion,
    float scaling_factor);

// Shared Float32 wavelength-band interpolation; the caller supplies its source
// arithmetic's base frequencies, so existing negative-power users are
// unchanged.
void scale_rotary_frequencies_by_wavelength_float32(
    std::span<float> frequencies, float factor, float low_frequency_factor,
    float high_frequency_factor, std::size_t original_context);

} // namespace vulformer
