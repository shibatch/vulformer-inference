#pragma once

#include "execution/architectures/common/cpu_diffusion_invocation.hpp"
#include "execution/architectures/digit_diffusion/digit_diffusion_package.hpp"

#include <memory>
#include <optional>
#include <span>
#include <stop_token>

namespace vulformer::digit_diffusion {

// Prepared U-Net invocation. The package must outlive the invocation and
// its workspace is private to the caller. Successive steps reuse that space.
class CpuDenoiser {
public:
  CpuDenoiser(const ModelPackage &model, std::string_view prompt);
  CpuDenoiser(ModelPackage &&, std::string_view) = delete;
  ~CpuDenoiser();

  void predict(std::span<const float> image, int timestep,
               std::span<float> prediction);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

struct Image {
  int height;
  int width;
  std::vector<std::uint8_t> pixels;
};

using diffusion::GenerationProgress;

// Each call advances one completed denoiser step. Cancellation at either
// step boundary makes the invocation terminal without publishing pixels.
// Discard the invocation if execution throws before publishing a result.
class CpuGeneration {
public:
  CpuGeneration(const ModelPackage &model, std::string_view prompt,
                std::span<const float> initial_noise, int sampling_steps);
  CpuGeneration(ModelPackage &&, std::string_view, std::span<const float>,
                int) = delete;
  ~CpuGeneration();

  GenerationProgress advance(std::stop_token cancellation = {});
  std::optional<Image> take_result();

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer::digit_diffusion
