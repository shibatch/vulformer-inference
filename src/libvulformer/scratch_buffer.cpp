#include "scratch_buffer.hpp"
#include <stdexcept>

namespace vulformer {

ScratchBuffer::ScratchBuffer(const Place& place, std::size_t size_bytes, std::string label)
    : place_(place), size_bytes_(size_bytes), label_(std::move(label)) {

    place_.validate();

    if (place_.is_cpu()) {
        HostStorage host;
        host.tensor_storage = TensorStorage::make_host(place_, TensorMemoryKind::HostPageable, size_bytes_);
        storage_ = std::move(host);
    } else if (place_.is_gpu()) {
#ifdef VULFORMER_ENABLE_VULKAN
        auto runtime = get_vulkan_runtime_for_place(place_);
        auto buf = runtime->create_buffer(
            size_bytes_,
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent
        );
        storage_ = TensorStorage::make_vulkan(place_, TensorMemoryKind::GpuHostVisible, std::move(buf));
#else
        throw std::runtime_error("Vulkan support is not enabled.");
#endif
    } else {
        throw std::runtime_error("Unsupported place for ScratchBuffer: " + place_.to_string());
    }
}

PreparedGemmBufferSlice ScratchBuffer::slice(std::size_t offset_bytes, std::size_t size_bytes) const {
    if (offset_bytes > size_bytes_ || size_bytes > size_bytes_ - offset_bytes) {
        throw std::runtime_error("ScratchBuffer slice out of bounds");
    }

    if (place_.is_cpu()) {
        HostBufferSlice h_slice;
        h_slice.place = place_;
        h_slice.data = std::get<HostStorage>(storage_).tensor_storage->host_ptr();
        h_slice.offset_bytes = offset_bytes;
        h_slice.size_bytes = offset_bytes + size_bytes;
        return h_slice;
    } else {
#ifdef VULFORMER_ENABLE_VULKAN
        VulkanBufferSlice v_slice;
        v_slice.place = place_;
        auto tensor_storage =
            std::get<std::shared_ptr<TensorStorage>>(storage_);
        v_slice.buffer = tensor_storage->vulkan_buffer();
        v_slice.offset_bytes =
            tensor_storage->vulkan_base_offset_bytes() + offset_bytes;
        v_slice.size_bytes = v_slice.offset_bytes + size_bytes;
        v_slice.retained_storage = std::move(tensor_storage);
        return v_slice;
#else
        throw std::runtime_error("Vulkan support is not enabled.");
#endif
    }
}

TensorHandle ScratchBuffer::to_tensor_handle(TensorDesc desc, std::size_t offset_bytes) const {
    if (place_.is_cpu()) {
        return TensorHandle(std::move(desc), std::get<HostStorage>(storage_).tensor_storage, offset_bytes);
    } else {
#ifdef VULFORMER_ENABLE_VULKAN
        return TensorHandle(std::move(desc), std::get<std::shared_ptr<TensorStorage>>(storage_), offset_bytes);
#else
        throw std::runtime_error("Vulkan support is not enabled.");
#endif
    }
}

} // namespace vulformer
