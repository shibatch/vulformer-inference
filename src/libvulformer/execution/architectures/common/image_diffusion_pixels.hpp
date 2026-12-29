#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace vulformer::diffusion {

// Map the signed sample to a byte using nearest-even rounding, matching the
// conversion shared by the digit and RGB reference pipelines.
inline std::uint8_t quantize_pixel(float value) {
  if (!std::isfinite(value))
    throw std::runtime_error("Image diffusion produced a nonfinite pixel");
  const float scaled = (std::clamp(value, -1.0f, 1.0f) + 1.0f) * 127.5f;
  const auto integral = static_cast<unsigned>(scaled);
  const auto fraction = scaled - integral;
  return static_cast<std::uint8_t>(
      integral + (fraction > 0.5f || (fraction == 0.5f && integral % 2 != 0)));
}

} // namespace vulformer::diffusion
