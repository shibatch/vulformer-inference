#pragma once

#include "place.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#ifdef VULFORMER_ENABLE_VULKAN
#include "vulkan_initialized_buffer_pool.hpp"
#endif

namespace vulformer {

/**
 * @brief Minimal tensor data type enum.
 */
enum class TensorDType {
    Float32,
    Float16,
    BFloat16,
    UInt32,
};

const char* tensor_dtype_name(TensorDType dtype);
std::size_t tensor_dtype_size(TensorDType dtype);

/**
 * @brief Memory properties of the storage backing a tensor.
 * Separate from execution Place.
 */
enum class TensorMemoryKind {
    HostPageable,
    HostPinned,
    GpuDeviceLocal,
    GpuHostVisible,
    GpuStaging,
};

const char* tensor_memory_kind_name(TensorMemoryKind kind);

/**
 * @brief Logical tensor descriptor.
 */
struct TensorDesc {
    TensorDType dtype = TensorDType::Float32;
    std::vector<int64_t> shape;
    std::size_t element_count = 0;
    std::size_t byte_size = 0;

    TensorDesc() = default;
    TensorDesc(TensorDType dtype, std::vector<int64_t> shape);

    static TensorDesc f32(std::vector<int64_t> shape);
    static TensorDesc f16(std::vector<int64_t> shape);
    static TensorDesc bf16(std::vector<int64_t> shape);
    static TensorDesc u32(std::vector<int64_t> shape);

    bool operator==(const TensorDesc& other) const;
    bool operator!=(const TensorDesc& other) const { return !(*this == other); }
};

/**
 * @brief Owning or shared storage abstraction for tensor data.
 */
class TensorStorage {
public:
    // Host storage factory
    static std::shared_ptr<TensorStorage> make_host(
        const Place& place,
        TensorMemoryKind kind,
        std::size_t capacity_bytes);

    // Owning host output/scratch whose producer overwrites every byte before
    // any reader observes it. Unlike make_host, initial values are unspecified.
    static std::shared_ptr<TensorStorage> make_host_for_overwrite(
        const Place &place, TensorMemoryKind kind, std::size_t capacity_bytes);

    // Internal immutable host view. The byte range is derived from and
    // checked against the retained owner; writable access is unavailable.
    static std::shared_ptr<TensorStorage> make_host_read_only_view(
        const Place& place,
        TensorMemoryKind kind,
        std::shared_ptr<const std::vector<std::uint8_t>> owner,
        std::size_t offset_bytes,
        std::size_t size_bytes);

    // Internal immutable view over externally owned host bytes. The generic
    // owner keeps the exact source allocation alive for the view lifetime.
    static std::shared_ptr<TensorStorage> make_host_read_only_external_view(
        const Place& place,
        TensorMemoryKind kind,
        std::shared_ptr<void> owner,
        const std::byte* data,
        std::size_t size_bytes);

    // Mutable checked view over a caller-owned fixed arena. The owner keeps
    // the byte range live through asynchronous transfer completion.
    static std::shared_ptr<TensorStorage>
    make_host_mutable_external_view(const Place &place, TensorMemoryKind kind,
                                    std::shared_ptr<void> owner,
                                    std::byte *data, std::size_t size_bytes);

#ifdef VULFORMER_ENABLE_VULKAN
    static std::shared_ptr<TensorStorage> serving_storage(
        VulkanRuntime &runtime, TensorMemoryKind kind, vk::DeviceSize bytes,
        vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties,
        VulkanBufferMappingMode mapping = VulkanBufferMappingMode::Unmapped,
        SourceLocation caller = SourceLocation::current()) {
      if (auto pool = runtime.serving_pool(usage, properties)) {
        const auto alignment = std::max<vk::DeviceSize>(
            256, runtime.capability_snapshot().min_storage_buffer_offset_alignment);
        auto lease = pool->try_acquire_compatible(bytes, alignment, usage, properties, mapping);
        if (!lease)
          throw std::length_error("serving arena cannot cover tensor bytes=" +
                                  std::to_string(bytes) + " at " +
                                  caller.function_name() + " line=" + std::to_string(caller.line()));
        return make_vulkan(runtime.place(), kind, std::move(*lease));
      }
      return make_vulkan(runtime.place(), kind,
                         runtime.create_buffer(bytes, usage, properties, false, mapping));
    }
    // Vulkan storage factory
    static std::shared_ptr<TensorStorage> make_vulkan(
        const Place& place,
        TensorMemoryKind kind,
        VulkanDeviceBuffer buffer);
    static std::shared_ptr<TensorStorage>
    make_vulkan(const Place &place, TensorMemoryKind kind,
                VulkanInitializedBufferPool::Lease lease) {
      if (!lease)
        throw std::invalid_argument(
            "Vulkan tensor storage requires a live lease");
      const auto bytes = lease.size();
      const auto base = lease.offset();
      auto storage = make_vulkan(place, kind, kind == TensorMemoryKind::GpuStaging
          ? lease.buffer().transfer_only_view() : lease.buffer());
      storage->adopt_vulkan_lease(std::move(lease), bytes, base);
      return storage;
    }
#endif

    const Place& place() const;
    TensorMemoryKind memory_kind() const;
    std::size_t capacity_bytes() const;
    std::uint64_t storage_identity() const;

    bool is_host_storage() const;
    bool is_vulkan_storage() const;
    bool is_host_visible() const;
    bool is_host_writable() const;
    bool is_device_accessible() const;

    // Accessors for lowering (internal use)
    const std::byte* host_ptr() const;
    std::byte* host_ptr();

#ifdef VULFORMER_ENABLE_VULKAN
    const VulkanDeviceBuffer& vulkan_buffer() const;
    std::size_t vulkan_base_offset_bytes() const;
    std::byte *vulkan_mapped_data() const {
      auto *base = vulkan_buffer().persistent_mapped_data();
      return base ? base + vulkan_base_offset_bytes() : nullptr;
    }
    vk::DescriptorBufferInfo
    vulkan_descriptor_info(std::size_t relative_offset, std::size_t range,
                           std::size_t alignment = 1) const {
      const auto base = vulkan_base_offset_bytes();
      if (!range || !alignment || (alignment & (alignment - 1)) ||
          relative_offset > capacity_bytes() ||
          range > capacity_bytes() - relative_offset ||
          base > std::numeric_limits<std::size_t>::max() - relative_offset ||
          (base + relative_offset) % alignment)
        throw std::out_of_range("Vulkan tensor descriptor exceeds its lease");
      return {vulkan_buffer().buffer(), base + relative_offset, range};
    }
#endif

private:
#ifdef VULFORMER_ENABLE_VULKAN
  friend class VulkanKvFixedBufferRegistry;
  // Registry-owned relocatable range. Publication is restricted to the
  // registry's exclusive, drained maintenance boundary.
  static std::shared_ptr<TensorStorage> make_vulkan_relocatable(
      const Place &place, VulkanDeviceBuffer buffer, std::shared_ptr<void> owner,
      std::size_t bytes, std::size_t base);
  void relocate_vulkan_range(VulkanDeviceBuffer buffer, std::size_t base) noexcept;
  bool can_retain_vulkan_workspace() const noexcept;
  void retain_vulkan_workspace(std::shared_ptr<void> owner) noexcept;
  void adopt_vulkan_lease(VulkanInitializedBufferPool::Lease lease,
                          std::size_t bytes, std::size_t base);
#endif
  struct Impl;
  std::shared_ptr<Impl> impl_;

  explicit TensorStorage(std::shared_ptr<Impl> impl);
};

/**
 * @brief Minimal tensor view/handle over storage.
 */
class TensorHandle {
public:
    TensorHandle() = default;

    /**
     * @brief Create a handle covering the full accessible range of storage starting at offset.
     * accessible_size_bytes defaults to capacity - offset.
     */
    TensorHandle(
        TensorDesc desc,
        std::shared_ptr<TensorStorage> storage,
        std::size_t offset_bytes = 0);

    /**
     * @brief Create a handle with explicit accessible range.
     */
    TensorHandle(
        TensorDesc desc,
        std::shared_ptr<TensorStorage> storage,
        std::size_t offset_bytes,
        std::size_t accessible_size_bytes);

    const TensorDesc& desc() const { return desc_; }
    const std::shared_ptr<TensorStorage>& storage() const { return storage_; }
    std::size_t offset_bytes() const { return offset_bytes_; }
    std::size_t accessible_size_bytes() const { return accessible_size_bytes_; }

    const Place& place() const { return storage_->place(); }
    TensorMemoryKind memory_kind() const { return storage_->memory_kind(); }

    bool is_valid() const { return (bool)storage_; }

private:
    void validate() const;

    TensorDesc desc_;
    std::shared_ptr<TensorStorage> storage_;
    std::size_t offset_bytes_ = 0;
    std::size_t accessible_size_bytes_ = 0;
};

} // namespace vulformer
