#pragma once

#include "place.hpp"
#include "gemm_backend.hpp"
#include "tensor_handle.hpp"
#include <vector>
#include <cstddef>
#include <memory>
#include <variant>

namespace vulformer {

/**
 * @brief A limited activation/scratch buffer abstraction.
 *
 * This abstraction owns the underlying storage (host vector or Vulkan device buffer)
 * for a specific Place. It provides helpers to create slices for use in GEMM and
 * other resident tasks.
 */
class ScratchBuffer {
public:
    ScratchBuffer(const Place& place, std::size_t size_bytes, std::string label = "");

    // Move-only
    ScratchBuffer(const ScratchBuffer&) = delete;
    ScratchBuffer& operator=(const ScratchBuffer&) = delete;
    ScratchBuffer(ScratchBuffer&&) noexcept = default;
    ScratchBuffer& operator=(ScratchBuffer&&) noexcept = default;

    std::size_t size() const { return size_bytes_; }
    const std::string& label() const { return label_; }

    /**
     * @brief Returns a slice of the buffer.
     * @param offset_bytes Byte offset from the start of the buffer.
     * @param size_bytes Size of the slice in bytes.
     * @return A PreparedGemmBufferSlice representing the requested sub-region.
     */
    PreparedGemmBufferSlice slice(std::size_t offset_bytes, std::size_t size_bytes) const;

    /**
     * @brief Returns a slice covering the entire buffer.
     */
    PreparedGemmBufferSlice full_slice() const {
        return slice(0, size_bytes_);
    }

    /**
     * @brief Returns a TensorHandle view into the buffer.
     * @param desc Descriptor for the tensor.
     * @param offset_bytes Byte offset from the start of the buffer.
     * @return A TensorHandle viewing the requested sub-region.
     */
    TensorHandle to_tensor_handle(TensorDesc desc, std::size_t offset_bytes) const;

private:
    Place place_;
    std::size_t size_bytes_ = 0;
    std::string label_;

    struct HostStorage {
        std::shared_ptr<TensorStorage> tensor_storage;
    };

#ifdef VULFORMER_ENABLE_VULKAN
    using VulkanStorage = std::shared_ptr<TensorStorage>;
#else
    using VulkanStorage = std::monostate;
#endif

    std::variant<HostStorage, VulkanStorage> storage_;
};

} // namespace vulformer
