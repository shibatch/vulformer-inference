#include "execution/architectures/diffusion_gemma/diffusion_gemma_sampling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace vulformer::diffusion_gemma {

CanvasSample sample_canvas(std::span<float> logits, std::size_t vocabulary_size,
                           std::span<const float> uniform,
                           std::span<const std::int64_t> noise,
                           std::size_t remaining,
                           const CanvasSamplingPolicy &policy,
                           std::span<const std::uint8_t> suppressed) {
  policy.validate();
  const auto rows = uniform.size();
  if (!remaining || remaining > policy.denoising_steps || !vocabulary_size ||
      !rows || rows != noise.size() || logits.size() % vocabulary_size ||
      logits.size() / vocabulary_size != rows ||
      (!suppressed.empty() && suppressed.size() != vocabulary_size))
    throw std::invalid_argument(
        "Invalid DiffusionGemma categorical input shape");
  const float temperature =
      policy.temperature_minimum +
      (policy.temperature_maximum - policy.temperature_minimum) *
          static_cast<float>(remaining) /
          static_cast<float>(policy.denoising_steps);
  CanvasSample out;
  out.sampled.resize(rows);
  out.argmax.resize(rows);
  out.entropy.resize(rows);
  out.accepted_rows.resize(rows);
  out.next.assign(noise.begin(), noise.end());
  for (std::size_t row = 0; row < rows; ++row) {
    const float draw = uniform[row];
    if (!(draw >= 0.0f && draw < 1.0f) || noise[row] < 0 ||
        static_cast<std::uint64_t>(noise[row]) >= vocabulary_size)
      throw std::invalid_argument("Invalid DiffusionGemma sampler draw");

    const auto probabilities =
        logits.subspan(row * vocabulary_size, vocabulary_size);
    if (!suppressed.empty())
      for (std::size_t token = 0; token < vocabulary_size; ++token)
        if (suppressed[token])
          probabilities[token] = -std::numeric_limits<float>::infinity();
    const auto maximum =
        std::max_element(probabilities.begin(), probabilities.end());
    const auto shift = *maximum;
    if (!std::isfinite(shift))
      throw std::runtime_error(
          "DiffusionGemma sampling has no finite allowed logit");
    out.argmax[row] =
        static_cast<std::int64_t>(maximum - probabilities.begin());
    double sum = 0.0;
    double relative_logit_mass = 0.0;
    for (std::size_t token = 0; token < vocabulary_size; ++token) {
      float &value = probabilities[token];
      if (!suppressed.empty() && suppressed[token]) {
        value = 0.0f;
        continue;
      }
      if (!std::isfinite(value))
        throw std::runtime_error("Nonfinite DiffusionGemma canvas logit");
      const float relative = (value - shift) / temperature;
      const float weight = std::exp(relative);
      if (weight != 0.0f)
        relative_logit_mass += static_cast<double>(weight) * relative;
      sum += weight;
      value = weight;
    }
    out.entropy[row] =
        static_cast<float>(std::log(sum) - relative_logit_mass / sum);
    double cumulative = 0.0;
    bool sampled = false;
    // Rounding can leave the final cumulative sum just below 1. Keep the
    // remaining mass on the last candidate with a nonzero probability.
    out.sampled[row] = out.argmax[row];
    for (std::size_t token = 0; token < vocabulary_size; ++token) {
      probabilities[token] = static_cast<float>(probabilities[token] / sum);
      cumulative += probabilities[token];
      if (!sampled && probabilities[token] > 0.0f) {
        out.sampled[row] = static_cast<std::int64_t>(token);
        sampled = cumulative > draw;
      }
    }
  }

  std::vector<std::size_t> order(rows);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) {
                     return out.entropy[a] < out.entropy[b];
                   });
  float prefix_entropy = 0.0f;
  for (const auto row : order) {
    if (prefix_entropy > policy.entropy_bound)
      break;
    out.accepted_rows[row] = true;
    out.next[row] = out.sampled[row];
    prefix_entropy += out.entropy[row];
  }
  return out;
}

bool CanvasStability::observe(const CanvasSample &sample,
                              const CanvasSamplingPolicy &policy) {
  if (sample.argmax.empty() || sample.entropy.size() != sample.argmax.size())
    throw std::invalid_argument("Invalid DiffusionGemma stopping input");
  if (previous_ == sample.argmax)
    ++unchanged_steps_;
  else {
    previous_ = sample.argmax;
    unchanged_steps_ = 0;
  }
  const auto entropy =
      std::accumulate(sample.entropy.begin(), sample.entropy.end(), 0.0);
  return unchanged_steps_ >= policy.stability_steps &&
         entropy / static_cast<double>(sample.entropy.size()) <
             policy.confidence_threshold;
}

} // namespace vulformer::diffusion_gemma
