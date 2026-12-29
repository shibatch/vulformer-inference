#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/architectures/consistency_image/consistency_unet.hpp"

namespace vulformer {
class VulkanRuntime;

namespace consistency_image {

class VulkanUnet {
public:
  VulkanUnet(std::shared_ptr<const Unet> model,
             std::shared_ptr<VulkanRuntime> runtime);
  ~VulkanUnet();
  VulkanUnet(VulkanUnet &&) noexcept;
  VulkanUnet &operator=(VulkanUnet &&) noexcept;

  // Without tracing, one submission executes the complete U-Net and only
  // the prediction is read back. Tracing settles at the requested checkpoints.
  std::span<const float> predict(std::span<const float> image, float timestep,
                                 int class_id, const Trace &trace = {});

private:
  class Prepared;
  std::unique_ptr<Prepared> prepared_;
};

} // namespace consistency_image
} // namespace vulformer

#endif
