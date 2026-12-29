#pragma once
#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "vulkan_runtime.hpp"
#include <memory>
#include <optional>

namespace vulformer {
// Plans one exact reusable buffer shape. Device-local credit is held before
// admission, lent to one live allocation, and restored by its last reader.
// Host-only heaps retain their ordinary allocation-failure boundary.
class VulkanReusableBufferReservation final {
public:
  VulkanReusableBufferReservation(
      std::shared_ptr<VulkanRuntime> runtime, std::size_t bytes,
      vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties,
      bool force_staging = false,
      vulformer::SourceLocation origin = vulformer::SourceLocation::current());
  const VulkanBufferAllocationRequirement &allocation_requirement() const {
    return requirement_;
  }
  bool try_reserve();
  VulkanDeviceBuffer allocate();

private:
  std::shared_ptr<VulkanRuntime> runtime_;
  std::size_t bytes_;
  vk::BufferUsageFlags usage_;
  vk::MemoryPropertyFlags properties_;
  bool force_staging_;
  vulformer::SourceLocation origin_;
  VulkanBufferAllocationRequirement requirement_;
  std::optional<VulkanFutureDeviceAllocationReservation> future_;
  bool reserved_ = false;
};
} // namespace vulformer
#endif
