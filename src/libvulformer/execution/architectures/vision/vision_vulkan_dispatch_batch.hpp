#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/float32_vulkan_dispatch_batch.hpp"
#include "shaders/vision_unpack_patches.spv.hpp"

namespace vulformer::vision_vulkan {

using float32_vulkan::device_tensor;
using float32_vulkan::Runtime;
using float32_vulkan::shader_dimension;
using float32_vulkan::slice;
using float32_vulkan::upload;

struct PatchPush {
  std::uint32_t image_width, image_height, patch_size, patch_width,
      patch_columns;
  std::uint64_t argument_address = 0;
};
static_assert(sizeof(PatchPush) == 32);

class DispatchBatch : public float32_vulkan::DispatchBatch {
public:
  using float32_vulkan::DispatchBatch::DispatchBatch;

  void unpack(const TensorHandle &pixels, const TensorHandle &patches,
              std::size_t patch_side) {
    constexpr std::size_t patch_threads = 64;
    const auto &image_shape = pixels.desc().shape;
    const auto &patch_shape = patches.desc().shape;
    const std::array operands{slice(pixels), slice(patches)};
    shader(PatchPush{shader_dimension(image_shape[2]),
                     shader_dimension(image_shape[1]),
                     shader_dimension(patch_side),
                     shader_dimension(patch_shape[1]),
                     shader_dimension(image_shape[2] / patch_side)},
           k_vision_unpack_patches_spv, VulkanKernelId::VisionUnpackPatches,
           {shader_dimension(checked_ceil_div(patch_shape[1], patch_threads)),
            shader_dimension(patch_shape[0]), 1},
           operands);
  }
};

} // namespace vulformer::vision_vulkan

#endif
