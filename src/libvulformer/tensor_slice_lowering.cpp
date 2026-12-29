#include "tensor_slice_lowering.hpp"
#include <stdexcept>

namespace vulformer {

HostBufferSlice tensor_handle_to_host_buffer_slice(const TensorHandle& handle) {
    if (!handle.is_valid()) {
        throw std::runtime_error("Invalid TensorHandle");
    }
    if (!handle.storage()->is_host_storage()) {
        throw std::runtime_error("TensorHandle storage is not host-accessible");
    }

    std::byte* ptr = handle.storage()->host_ptr();
    if (!ptr) {
        throw std::runtime_error("Null host pointer in host-storage TensorHandle");
    }

    HostBufferSlice slice;
    slice.data = reinterpret_cast<void*>(ptr);
    slice.offset_bytes = handle.offset_bytes();
    slice.size_bytes = handle.offset_bytes() + handle.desc().byte_size;
    slice.place = handle.place();
    return slice;
}

#ifdef VULFORMER_ENABLE_VULKAN
VulkanBufferSlice tensor_handle_to_vulkan_buffer_slice(const TensorHandle& handle) {
    if (!handle.is_valid()) {
        throw std::runtime_error("Invalid TensorHandle");
    }
    if (!handle.storage()->is_vulkan_storage()) {
        throw std::runtime_error("TensorHandle storage is not Vulkan-based");
    }

    const auto& buffer = handle.storage()->vulkan_buffer();
    if (!buffer.is_valid()) {
        throw std::runtime_error("Invalid Vulkan buffer in Vulkan-storage TensorHandle");
    }

    VulkanBufferSlice slice;
    slice.buffer = buffer;
    slice.offset_bytes =
        handle.storage()->vulkan_base_offset_bytes() + handle.offset_bytes();
    slice.size_bytes = slice.offset_bytes + handle.desc().byte_size;
    slice.place = handle.place();
    slice.retained_storage = handle.storage();
    return slice;
}

// Reuse storage validation and absolute addressing, but expose only the
// logical view's bytes to consumers that bind an exact argument range.
VulkanBufferSlice
tensor_handle_to_vulkan_buffer_range(const TensorHandle &handle) {
  auto slice = tensor_handle_to_vulkan_buffer_slice(handle);
  slice.size_bytes = handle.desc().byte_size;
  return slice;
}
#endif

PreparedGemmBufferSlice tensor_handle_to_prepared_gemm_buffer_slice(const TensorHandle& handle) {
    if (!handle.is_valid()) {
        throw std::runtime_error("Invalid TensorHandle");
    }

    if (handle.storage()->is_host_storage()) {
        return tensor_handle_to_host_buffer_slice(handle);
    }

#ifdef VULFORMER_ENABLE_VULKAN
    if (handle.storage()->is_vulkan_storage()) {
        return tensor_handle_to_vulkan_buffer_slice(handle);
    }
#endif

    throw std::runtime_error("Unsupported storage kind for PreparedGemmBufferSlice lowering");
}

} // namespace vulformer
