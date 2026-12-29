#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vulformer::diffusion_gemma {

struct CanvasSamplingPolicy {
  std::size_t denoising_steps = 48;
  float temperature_minimum = 0.4f;
  float temperature_maximum = 0.8f;
  float entropy_bound = 0.1f;
  std::size_t stability_steps = 1;
  float confidence_threshold = 0.005f;

  void validate() const;
};

struct CanvasSample {
  std::vector<std::int64_t> sampled;
  std::vector<std::int64_t> argmax;
  std::vector<float> entropy;
  std::vector<std::uint8_t> accepted_rows;
  std::vector<std::int64_t> next;
};

// The logits buffer becomes the distribution used for self-conditioning.
// Each invocation owns independently drawn categorical and renoising inputs.
CanvasSample sample_canvas(std::span<float> logits, std::size_t vocabulary_size,
                           std::span<const float> uniform,
                           std::span<const std::int64_t> noise,
                           std::size_t remaining,
                           const CanvasSamplingPolicy &policy,
                           std::span<const std::uint8_t> suppressed = {});

class CanvasStability final {
public:
  bool observe(const CanvasSample &sample, const CanvasSamplingPolicy &policy);

private:
  std::vector<std::int64_t> previous_;
  std::size_t unchanged_steps_ = 0;
};

} // namespace vulformer::diffusion_gemma
