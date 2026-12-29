#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/architectures/vision/siglip_vision_package.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>

namespace vulformer {

class PreparedSingleGpuFloat32Dispatch;

class PreparedVulkanSiglipVision {
public:
  ~PreparedVulkanSiglipVision();
  PreparedVulkanSiglipVision(const PreparedVulkanSiglipVision &) = delete;
  PreparedVulkanSiglipVision &
  operator=(const PreparedVulkanSiglipVision &) = delete;

  // One batch covers the entire image. A cancelled request owns its submitted
  // buffers through completion, including if the caller drops it.
  bool submit();
  std::optional<TensorHandle> complete();

private:
  class Impl;
  explicit PreparedVulkanSiglipVision(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend class VulkanSiglipVisionEncoder;
  friend struct VulkanSiglipVisionTestPeer;
};

// Immutable weights are uploaded once to the selected runtime. Each prepared
// image owns independent physical commands, intermediate rows and scratch.
class VulkanSiglipVisionEncoder {
public:
  VulkanSiglipVisionEncoder(const SiglipVisionPackage &model,
                            std::shared_ptr<VulkanRuntime> runtime);
  ~VulkanSiglipVisionEncoder();

  std::unique_ptr<PreparedVulkanSiglipVision>
  prepare(ModelExecutionRequestId request, const TensorHandle &pixels,
          std::stop_token cancellation = {}) const;

private:
  class Impl;
  std::shared_ptr<const Impl> impl_;
  friend struct VulkanSiglipVisionTestPeer;
};

struct VulkanSiglipVisionTestPeer {
  static TensorHandle execute_block(const VulkanSiglipVisionEncoder &encoder,
                                    std::size_t index,
                                    const TensorHandle &input);
  static std::span<const TensorHandle>
  completed_stage_outputs(const PreparedVulkanSiglipVision &request);
  static std::span<const PreparedSingleGpuFloat32Dispatch>
  prepared_dispatches(const PreparedVulkanSiglipVision &request);
};

} // namespace vulformer

#endif
