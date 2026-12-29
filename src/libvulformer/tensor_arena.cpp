#include "tensor_arena.hpp"
#include <stdexcept>

#ifdef VULFORMER_ENABLE_VULKAN
#include "vulkan_runtime.hpp"
#endif

namespace vulformer {

TensorArena::TensorArena(const Place& place, TensorMemoryKind kind, std::size_t capacity_bytes)
    : place_(place), kind_(kind), capacity_bytes_(capacity_bytes) {

    if (capacity_bytes == 0) {
        throw std::runtime_error("TensorArena capacity must be non-zero");
    }

    // Place/memory kind compatibility validation
    if (place_.is_cpu()) {
        if (kind_ != TensorMemoryKind::HostPageable && kind_ != TensorMemoryKind::HostPinned) {
            throw std::runtime_error("CPU place requires host memory kind for TensorArena");
        }
        storages_.push_back(TensorStorage::make_host(place_, kind_, capacity_bytes_));
    } else if (place_.is_gpu()) {
        if (kind_ != TensorMemoryKind::GpuDeviceLocal &&
            kind_ != TensorMemoryKind::GpuHostVisible &&
            kind_ != TensorMemoryKind::GpuStaging) {
            throw std::runtime_error("GPU place requires GPU memory kind for TensorArena");
        }
#ifdef VULFORMER_ENABLE_VULKAN
        auto runtime = get_vulkan_runtime_for_place(place_);
        vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eTransferSrc |
                                     vk::BufferUsageFlagBits::eTransferDst;
        if (kind_ != TensorMemoryKind::GpuStaging)
            usage |= vk::BufferUsageFlagBits::eStorageBuffer;
        vk::MemoryPropertyFlags props;
        if (kind_ == TensorMemoryKind::GpuDeviceLocal) {
            props = vk::MemoryPropertyFlagBits::eDeviceLocal;
        } else if (kind_ == TensorMemoryKind::GpuHostVisible) {
            props = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
        } else if (kind_ == TensorMemoryKind::GpuStaging) {
            props = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
        }

        auto buffer = runtime->create_buffer(capacity_bytes_, usage, props);
        storages_.push_back(TensorStorage::make_vulkan(place_, kind_, std::move(buffer)));
#else
        throw std::runtime_error("GPU support is not enabled (TensorArena)");
#endif
    } else {
        throw std::runtime_error("Unsupported place for TensorArena: " + place_.to_string());
    }
}


} // namespace vulformer
