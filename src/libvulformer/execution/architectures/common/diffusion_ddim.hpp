#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace vulformer::diffusion {

// Diffusers' leading spacing uses the integer inference stride and an
// optional offset. The coefficients and clipping policy come from the model.
struct LinearDdimConfig {
  int training_steps;
  float beta_start;
  float beta_end;
  int steps_offset;
  bool set_alpha_to_one;
  std::optional<float> clip_range;
};

class DdimSchedule {
public:
  static DdimSchedule cosine_endpoints(int training_steps, int sampling_steps);
  static DdimSchedule linear_leading(LinearDdimConfig config,
                                     int sampling_steps);

  std::span<const int> timesteps() const noexcept { return timesteps_; }
  void advance(std::size_t step, std::span<const float> prediction,
               std::span<float> image) const;

private:
  struct Coefficients {
    float alpha;
    float noise;
  };

  template <class Beta>
  DdimSchedule(std::vector<int> timesteps, Beta beta, int terminal_timestep,
               std::optional<float> clip_range);

  std::vector<int> timesteps_;
  std::vector<Coefficients> coefficients_;
  std::optional<float> clip_range_;
};

} // namespace vulformer::diffusion
