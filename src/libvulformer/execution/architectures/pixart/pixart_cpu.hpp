#pragma once

#include "execution/architectures/common/cpu_diffusion_invocation.hpp"
#include "execution/architectures/pixart/pixart_package.hpp"

#include <span>

namespace vulformer::pixart {

enum class DenoiserStage {
  PatchPosition,
  TimeModulation,
  EmbeddedTimestep,
  CaptionProjection,
  SelfAttention,
  CrossAttention,
  FeedForward,
  Block,
};

// Numerical diagnostics borrow completed stage values only for this call.
class DenoiserTrace {
public:
  virtual ~DenoiserTrace() = default;
  virtual void completed(DenoiserStage stage, std::size_t block,
                         std::span<const float> values) = 0;
};

// One prepared FP32 invocation retains read-only projected caption K/V and
// reusable image scratch. Prediction is CHW and includes the model's entire
// output, including the variance channels when present.
class CpuDenoiser {
public:
  CpuDenoiser(std::shared_ptr<const ModelPackage> model, const Input &input);
  ~CpuDenoiser();

  std::span<const float> predict(int timestep, std::span<const float> latent,
                                 DenoiserTrace *trace = nullptr);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

struct Latent {
  int channels;
  int height;
  int width;
  std::vector<float> values;
};

// The caller owns progression. Each advance completes one denoiser and DDIM
// step. Only a fully completed latent can be taken, once.
class CpuGeneration {
public:
  CpuGeneration(std::shared_ptr<const ModelPackage> model, const Input &input,
                diffusion::LinearDdimConfig scheduler, int steps);
  ~CpuGeneration();

  std::optional<int> next_timestep() const noexcept;
  diffusion::GenerationProgress advance(std::stop_token cancellation = {});
  std::optional<Latent> take_result();

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer::pixart
