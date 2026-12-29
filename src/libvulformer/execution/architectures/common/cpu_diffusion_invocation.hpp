#pragma once

#include "execution/architectures/common/diffusion_ddim.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <stop_token>
#include <utility>

namespace vulformer::diffusion {

enum class GenerationProgress { Continuing, Completed, Cancelled };

// A complete denoiser step settles synchronously from the invocation's
// perspective. The schedule owns latent arithmetic and the provider owns its
// prediction. Only this owner updates or publishes the latent.
template <class Result, class Schedule = DdimSchedule>
class DiffusionInvocation {
  using Timestep = std::ranges::range_value_t<
      decltype(std::declval<const Schedule &>().timesteps())>;

public:
  DiffusionInvocation(std::size_t size, std::span<const float> initial,
                      Schedule schedule)
      : latent_(copy_initial(size, initial)), schedule_(std::move(schedule)) {}

  template <class Predict, class Finish>
  GenerationProgress advance(std::stop_token cancellation, Predict predict,
                             Finish finish) {
    if (progress_ != GenerationProgress::Continuing)
      return progress_;
    if (cancellation.stop_requested())
      return cancel();

    const auto times = schedule_.timesteps();
    const auto prediction =
        predict(std::span<const float>(latent_), times[step_]);
    if (cancellation.stop_requested())
      return cancel();
    schedule_.advance(step_, prediction, latent_);

    if (step_ + 1 == times.size()) {
      auto result = finish(std::move(latent_));
      if (cancellation.stop_requested())
        return cancel();
      result_.emplace(std::move(result));
      progress_ = GenerationProgress::Completed;
    }
    ++step_;
    return progress_;
  }

  std::optional<Result> take_result() { return std::exchange(result_, {}); }

  // The timestep is meaningful only while more steps are available.
  std::optional<Timestep> next_timestep() const noexcept {
    if (progress_ != GenerationProgress::Continuing)
      return std::nullopt;
    return schedule_.timesteps()[step_];
  }

private:
  static std::vector<float> copy_initial(std::size_t size,
                                         std::span<const float> initial) {
    if (initial.size() != size ||
        !std::ranges::all_of(initial,
                             [](float value) { return std::isfinite(value); }))
      throw std::invalid_argument("Invalid initial diffusion latent");
    return {initial.begin(), initial.end()};
  }

  GenerationProgress cancel() noexcept {
    progress_ = GenerationProgress::Cancelled;
    return progress_;
  }

  std::vector<float> latent_;
  Schedule schedule_;
  std::size_t step_ = 0;
  GenerationProgress progress_ = GenerationProgress::Continuing;
  std::optional<Result> result_;
};

template <class Result> using CpuDdimInvocation = DiffusionInvocation<Result>;

} // namespace vulformer::diffusion
