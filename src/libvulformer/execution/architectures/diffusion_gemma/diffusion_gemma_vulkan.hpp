#pragma once

#include "execution/architectures/diffusion_gemma/diffusion_gemma_package.hpp"
#include "execution/protocol/execution_numeric_policy.hpp"

#include <memory>
#include <stop_token>

namespace vulformer {

class RequestPagedKvState;
class VulkanKvRequestReservation;
class VulkanRuntime;

namespace diffusion_gemma {

// A one-device model owner for a complete denoiser forward. Its caller
// supplies the encoder's current device-resident prefix and owns publication.
class VulkanDenoiser final {
public:
  VulkanDenoiser(ModelPackage package, std::shared_ptr<VulkanRuntime> device,
                 ComputationMode computation_mode);
  ~VulkanDenoiser();
  TensorHandle forward(std::shared_ptr<RequestPagedKvState> prefix,
                       std::shared_ptr<VulkanKvRequestReservation> reservation,
                       std::span<const std::int64_t> tokens,
                       std::span<const float> previous_probabilities = {},
                       std::stop_token cancellation = {});

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace diffusion_gemma
} // namespace vulformer
