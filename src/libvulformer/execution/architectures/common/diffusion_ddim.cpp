#include "execution/architectures/common/diffusion_ddim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace vulformer::diffusion {
namespace {

constexpr double cosine_schedule_offset = 0.008;
constexpr double beta_min = 1.0e-5;
constexpr double beta_max = 0.999;

double cosine_alpha(std::int64_t step, int training_steps) {
  const double position = static_cast<double>(step) / training_steps;
  const double angle =
      ((position + cosine_schedule_offset) / (1.0 + cosine_schedule_offset)) *
      (std::numbers::pi / 2);
  const double cosine = std::cos(angle);
  return cosine * cosine;
}

// The endpoints are both inclusive. Integer rounding gives ties-to-even
// without depending on the calling thread's floating point rounding mode.
int sampling_timestep(int index, int training_steps, int sampling_steps) {
  const std::int64_t intervals = sampling_steps - 1;
  const std::int64_t position = (intervals - index) * (training_steps - 1);
  const auto quotient = position / intervals;
  const auto twice_remainder = 2 * (position % intervals);
  return static_cast<int>(
      quotient + (twice_remainder > intervals ||
                  (twice_remainder == intervals && quotient % 2 != 0)));
}

} // namespace

DdimSchedule DdimSchedule::cosine_endpoints(int training_steps,
                                            int sampling_steps) {
  if (sampling_steps < 2 || sampling_steps > training_steps)
    throw std::invalid_argument(
        "DDIM sampling steps must be between 2 and the training schedule size");

  std::vector<int> timesteps;
  timesteps.reserve(sampling_steps);
  for (int i = 0; i < sampling_steps; ++i)
    timesteps.push_back(sampling_timestep(i, training_steps, sampling_steps));

  return DdimSchedule(
      std::move(timesteps),
      [training_steps,
       previous = cosine_alpha(0, training_steps)](int step) mutable {
        const double next =
            cosine_alpha(static_cast<std::int64_t>(step) + 1, training_steps);
        const auto beta = static_cast<float>(
            std::clamp(1.0 - next / previous, beta_min, beta_max));
        previous = next;
        return beta;
      },
      -1, 1.0f);
}

DdimSchedule DdimSchedule::linear_leading(LinearDdimConfig config,
                                          int sampling_steps) {
  if (sampling_steps < 1 || sampling_steps > config.training_steps ||
      config.steps_offset < 0 ||
      !(config.beta_start >= 0 && config.beta_start < 1 &&
        config.beta_end >= 0 && config.beta_end < 1) ||
      (config.clip_range &&
       !(*config.clip_range >= 0 && std::isfinite(*config.clip_range))))
    throw std::invalid_argument("Invalid linear DDIM schedule");
  const int stride = config.training_steps / sampling_steps;
  const int highest = (sampling_steps - 1) * stride;
  if (config.steps_offset > config.training_steps - 1 - highest)
    throw std::invalid_argument(
        "DDIM steps offset exceeds the training schedule");

  // Diffusers only uses the terminal alpha when the previous index is
  // negative. A positive offset can leave a real final training timestep.
  int terminal_timestep = config.steps_offset - stride;
  if (terminal_timestep < 0 && !config.set_alpha_to_one)
    terminal_timestep = 0;

  std::vector<int> timesteps;
  timesteps.reserve(sampling_steps);
  for (int remaining = sampling_steps - 1; remaining >= 0; --remaining)
    timesteps.push_back(remaining * stride + config.steps_offset);
  return DdimSchedule(
      std::move(timesteps),
      [config](int step) {
        if (config.training_steps == 1)
          return config.beta_start;
        const auto fraction =
            static_cast<double>(step) / (config.training_steps - 1);
        return static_cast<float>(std::lerp(
            static_cast<double>(config.beta_start), config.beta_end, fraction));
      },
      terminal_timestep, config.clip_range);
}

template <class Beta>
DdimSchedule::DdimSchedule(std::vector<int> timesteps, Beta beta,
                           int terminal_timestep,
                           std::optional<float> clip_range)
    : timesteps_(std::move(timesteps)), coefficients_(timesteps_.size() + 1),
      clip_range_(clip_range) {
  const auto coefficient = [](float alpha_bar) {
    return Coefficients{std::sqrt(alpha_bar), std::sqrt(1.0f - alpha_bar)};
  };
  coefficients_.back() = {1.0f, 0.0f};
  // Accumulate the Float32 alphas in training order. Keep only the selected
  // timesteps and the terminal coefficient used by the inference schedule.
  double cumulative = 1.0;
  std::size_t selected = timesteps_.size();
  for (int step = 0; selected != 0; ++step) {
    cumulative *= 1.0f - beta(step);
    const float alpha_bar = static_cast<float>(cumulative);
    if (step == terminal_timestep)
      coefficients_.back() = coefficient(alpha_bar);
    if (step == timesteps_[selected - 1]) {
      if (alpha_bar == 0)
        throw std::invalid_argument("DDIM alpha underflows at a sampled step");
      coefficients_[--selected] = coefficient(alpha_bar);
    }
  }
}

void DdimSchedule::advance(std::size_t step, std::span<const float> prediction,
                           std::span<float> image) const {
  if (prediction.size() != image.size())
    throw std::invalid_argument("DDIM prediction and image extents differ");
  const auto current = coefficients_.at(step);
  const auto next = coefficients_.at(step + 1);
  for (std::size_t i = 0; i < image.size(); ++i) {
    float clean = (image[i] - current.noise * prediction[i]) / current.alpha;
    if (clip_range_)
      clean = std::clamp(clean, -*clip_range_, *clip_range_);
    image[i] = next.alpha * clean + next.noise * prediction[i];
  }
}

} // namespace vulformer::diffusion
