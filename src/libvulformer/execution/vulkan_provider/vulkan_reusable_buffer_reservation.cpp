#include "core/source_location.hpp"
#include "execution/vulkan_provider/vulkan_reusable_buffer_reservation.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include <stdexcept>
#include <utility>
namespace vulformer {
VulkanReusableBufferReservation::VulkanReusableBufferReservation(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t bytes,
    vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties,
    bool force_staging, vulformer::SourceLocation origin)
    : runtime_(std::move(runtime)), bytes_(bytes), usage_(usage),
      properties_(properties), force_staging_(force_staging), origin_(origin) {
  if (!runtime_ || !bytes_)
    throw std::invalid_argument("invalid reusable Vulkan buffer plan");
  requirement_ =
      runtime_->buffer_allocation_requirement(bytes_, usage_, properties_);
}
bool VulkanReusableBufferReservation::try_reserve() {
  if (reserved_)
    throw std::logic_error("reusable Vulkan buffer is already reserved");
  if (requirement_.device_local) {
    future_ = runtime_->try_reserve_device_local_future_bytes(
        requirement_.bytes, requirement_.heap_index);
    if (!future_)
      return false;
  }
  reserved_ = true;
  return true;
}
VulkanDeviceBuffer VulkanReusableBufferReservation::allocate() {
  if (!reserved_)
    throw std::logic_error("reusable Vulkan buffer was not admitted");
  auto buffer =
      future_
          ? runtime_->create_reserved_buffer(bytes_, usage_, properties_,
                                             *future_, force_staging_, origin_)
          : runtime_->create_buffer(bytes_, usage_, properties_, force_staging_,
                                    VulkanBufferMappingMode::Unmapped, origin_);
  if (buffer.allocation_size() != requirement_.bytes ||
      buffer.allocation_heap_index() != requirement_.heap_index)
    throw std::logic_error(
        "reusable Vulkan buffer differs from its projection");
  return buffer;
}
} // namespace vulformer
#endif
