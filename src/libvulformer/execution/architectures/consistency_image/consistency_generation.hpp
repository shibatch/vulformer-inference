#pragma once

#include "execution/architectures/common/cpu_diffusion_invocation.hpp"
#include "execution/architectures/consistency_image/consistency_unet.hpp"

#include <cstdint>

namespace vulformer::consistency_image {

struct SchedulerConfig {
  static SchedulerConfig load(const std::filesystem::path &root);

  int train_steps;
  double sigma_min, sigma_max, sigma_data, rho, noise_multiplier;
  bool clip;
};

struct ConsistencyStep {
  float model_time;
  float input_denominator;
  float skip, out;
  float noise_factor;
};

class ConsistencySchedule {
public:
  // Diffusers' explicit indices are descending, with 0 denoting the clean
  // training boundary. The model instead receives the floating-point time
  // derived from the Karras noise levels traversed by those indices.
  ConsistencySchedule(SchedulerConfig config, std::span<const int> indices,
                      std::size_t image_elements,
                      std::vector<float> step_noise);

  std::span<const ConsistencyStep> timesteps() const { return steps_; }
  void advance(std::size_t step, std::span<const float> prediction,
               std::span<float> latent) const;

private:
  std::vector<ConsistencyStep> steps_;
  std::vector<float> noise_;
  std::size_t elements_;
  float noise_multiplier_;
  bool clip_;
};

struct Image {
  int side;
  std::vector<float> values;
  std::vector<std::uint8_t> rgb() const;
};

std::vector<float> initial_sample(const Unet &model, SchedulerConfig config,
                                  std::span<const float> initial_noise);

template <class UnetProvider> class Generation {
public:
  // Noise is supplied explicitly to make CPU, Vulkan and other implementations
  // directly comparable. For multistep runs, supply one image per step.
  Generation(UnetProvider provider, const Unet &model, SchedulerConfig config,
             int class_id, std::span<const int> timesteps,
             std::span<const float> initial_noise,
             std::vector<float> step_noise)
      : provider_(std::move(provider)), side_(model.geometry.side),
        class_id_(class_id),
        input_(model.buffers[model.image].shape.elements()),
        invocation_(input_.size(), initial_sample(model, config, initial_noise),
                    ConsistencySchedule(config, timesteps, input_.size(),
                                        std::move(step_noise))) {
    model.class_features(class_id_);
  }

  diffusion::GenerationProgress advance(std::stop_token cancellation = {},
                                        const Trace &trace = {}) {
    return invocation_.advance(
        cancellation,
        [&](std::span<const float> latent, const ConsistencyStep &step) {
          std::ranges::transform(latent, input_.begin(), [&](float value) {
            return value / step.input_denominator;
          });
          if (trace)
            trace("input", input_);
          return provider_.predict(input_, step.model_time, class_id_, trace);
        },
        [&](std::vector<float> values) {
          return Image{side_, std::move(values)};
        });
  }

  std::optional<Image> take_result() { return invocation_.take_result(); }

private:
  UnetProvider provider_;
  int side_, class_id_;
  std::vector<float> input_;
  diffusion::DiffusionInvocation<Image, ConsistencySchedule> invocation_;
};

} // namespace vulformer::consistency_image
