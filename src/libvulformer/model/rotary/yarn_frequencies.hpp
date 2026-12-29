#pragma once

#include <cstddef>
#include <vector>

namespace vulformer {

struct YarnFrequencyConfig {
  std::size_t rotary_width;
  float theta;
  float factor;
  std::size_t original_context;
  float beta_fast;
  float beta_slow;
  bool truncate_correction = true;
};

// These arithmetic contracts preserve the source runtime's rounding and
// frequency progression; architecture identity does not select them.
std::vector<float>
resolve_yarn_frequencies_float64(const YarnFrequencyConfig &config);
std::vector<float>
resolve_yarn_frequencies_float32(const YarnFrequencyConfig &config);
// Float64 correction bounds, reciprocal positive-power Float32 frequencies,
// and separate interpolation/extrapolation products (HF source arithmetic).
std::vector<float> resolve_yarn_reciprocal_power_frequencies_float32(
    const YarnFrequencyConfig &config);

} // namespace vulformer
