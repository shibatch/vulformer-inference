#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/architectures/vision/gemma4_unified_vision.hpp"

#include <optional>
#include <stop_token>

namespace vulformer {

// The selected runtime owns the immutable weights across images. A caller
// runs project on a worker, and receives device-local image rows after the
// single covering submission has settled.
class VulkanGemma4UnifiedVisionProjector final {
public:
  VulkanGemma4UnifiedVisionProjector(const Gemma4UnifiedVisionPackage &model,
                                     std::shared_ptr<VulkanRuntime> runtime);
  ~VulkanGemma4UnifiedVisionProjector();

  std::optional<TensorHandle> project(ModelExecutionRequestId request,
                                      const TensorHandle &pixels,
                                      std::stop_token cancellation = {}) const;

private:
  class Impl;
  std::shared_ptr<const Impl> impl_;
};

} // namespace vulformer

#endif
