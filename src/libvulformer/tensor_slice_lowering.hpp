#pragma once

#include "tensor_handle.hpp"
#include "gemm_backend.hpp"

namespace vulformer {

/**
 * @brief Lowers a TensorHandle to a HostBufferSlice.
 * Throws std::runtime_error if storage is not host-based or accessible.
 */
HostBufferSlice tensor_handle_to_host_buffer_slice(const TensorHandle& handle);

/**
 * @brief Lowers a TensorHandle to a VulkanBufferSlice.
 * Throws std::runtime_error if storage is not Vulkan-based.
 */
#ifdef VULFORMER_ENABLE_VULKAN
VulkanBufferSlice tensor_handle_to_vulkan_buffer_slice(const TensorHandle& handle);
// Lower the exact logical byte extent while retaining the same storage owner.
// Unlike the legacy address envelope, this cannot expose adjacent row leases
// when an argument consumer interprets size_bytes as a range length.
VulkanBufferSlice
tensor_handle_to_vulkan_buffer_range(const TensorHandle &handle);
#endif

/**
 * @brief Lowers a TensorHandle to a PreparedGemmBufferSlice.
 * This is a variant that can hold either a host or a Vulkan slice.
 */
PreparedGemmBufferSlice tensor_handle_to_prepared_gemm_buffer_slice(const TensorHandle& handle);

} // namespace vulformer
