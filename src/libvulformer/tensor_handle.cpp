#include "tensor_handle.hpp"
#include "core/bytes/host_memory.hpp"
#include "model_utils.hpp"
#include <atomic>
#include <stdexcept>

namespace vulformer {

const char* tensor_dtype_name(TensorDType dtype) {
    switch (dtype) {
        case TensorDType::Float32: return "Float32";
        case TensorDType::Float16: return "Float16";
        case TensorDType::BFloat16: return "BFloat16";
        case TensorDType::UInt32: return "UInt32";
        default: return "Unknown";
    }
}

std::size_t tensor_dtype_size(TensorDType dtype) {
    switch (dtype) {
        case TensorDType::Float32: return 4;
        case TensorDType::Float16: return 2;
        case TensorDType::BFloat16: return 2;
        case TensorDType::UInt32: return 4;
        default: return 0;
    }
}

const char* tensor_memory_kind_name(TensorMemoryKind kind) {
    switch (kind) {
        case TensorMemoryKind::HostPageable: return "HostPageable";
        case TensorMemoryKind::HostPinned: return "HostPinned";
        case TensorMemoryKind::GpuDeviceLocal: return "GpuDeviceLocal";
        case TensorMemoryKind::GpuHostVisible: return "GpuHostVisible";
        case TensorMemoryKind::GpuStaging: return "GpuStaging";
        default: return "Unknown";
    }
}

TensorDesc::TensorDesc(TensorDType dt, std::vector<int64_t> s) : dtype(dt), shape(std::move(s)) {
  if (tensor_dtype_size(dtype) == 0) {
    throw std::runtime_error("Unsupported dtype in TensorDesc");
  }
  if (shape.empty()) {
        throw std::runtime_error("Empty shape in TensorDesc (minimal PR rejects scalars)");
    }
    element_count = 1;
    for (auto d : shape) {
        if (d < 0) {
            throw std::runtime_error("Negative dimension in TensorDesc");
        }
        if (d == 0) {
            throw std::runtime_error("Zero dimension in TensorDesc");
        }
        element_count = checked_mul(element_count, static_cast<std::size_t>(d));
    }
    byte_size = checked_mul(element_count, tensor_dtype_size(dtype));
}

TensorDesc TensorDesc::f32(std::vector<int64_t> shape) {
    return TensorDesc(TensorDType::Float32, std::move(shape));
}

TensorDesc TensorDesc::f16(std::vector<int64_t> shape) {
    return TensorDesc(TensorDType::Float16, std::move(shape));
}

TensorDesc TensorDesc::bf16(std::vector<int64_t> shape) {
    return TensorDesc(TensorDType::BFloat16, std::move(shape));
}

TensorDesc TensorDesc::u32(std::vector<int64_t> shape) {
    return TensorDesc(TensorDType::UInt32, std::move(shape));
}

bool TensorDesc::operator==(const TensorDesc& other) const {
    return dtype == other.dtype && shape == other.shape;
}

struct TensorStorage::Impl {
    Place place;
    TensorMemoryKind kind;
    std::size_t capacity_bytes;
    std::uint64_t storage_identity;

    std::vector<std::byte> host_data;
    std::unique_ptr<std::byte[]> host_overwrite_data;
    std::shared_ptr<const std::vector<std::uint8_t>> external_host_owner;
    std::shared_ptr<void> generic_external_host_owner;
    const std::byte* external_host_data = nullptr;
    std::byte *external_mutable_host_data = nullptr;
#ifdef VULFORMER_ENABLE_VULKAN
    VulkanDeviceBuffer vulkan_buffer;
    VulkanInitializedBufferPool::Lease vulkan_lease;
    std::shared_ptr<void> vulkan_range_owner;
    std::size_t vulkan_base_offset = 0;
#endif

    Impl(const Place& p, TensorMemoryKind k, std::size_t cap)
        : place(p), kind(k), capacity_bytes(cap),
          storage_identity(next_storage_identity()) {}

    ~Impl() {
        if (kind != TensorMemoryKind::HostPageable)
            return;
        if (host_overwrite_data) {
            bytes::reclaim_large_host_allocation(
                {host_overwrite_data.get(), capacity_bytes});
            host_overwrite_data.reset();
        } else {
            bytes::reclaim_large_host_allocation(host_data);
            std::vector<std::byte>().swap(host_data);
        }
        bytes::trim_after_large_host_release(capacity_bytes);
    }

    static std::uint64_t next_storage_identity() {
        static std::atomic<std::uint64_t> next{1};
        return next.fetch_add(1, std::memory_order_relaxed);
    }
};

TensorStorage::TensorStorage(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

std::shared_ptr<TensorStorage> TensorStorage::make_host(
    const Place& place,
    TensorMemoryKind kind,
    std::size_t capacity_bytes)
{
    if (!place.is_cpu()) {
        throw std::runtime_error("Host storage requires a CPU place");
    }
    if (kind != TensorMemoryKind::HostPageable && kind != TensorMemoryKind::HostPinned) {
        throw std::runtime_error("Invalid memory kind for host storage");
    }

    auto impl = std::make_shared<Impl>(place, kind, capacity_bytes);
    impl->host_data.resize(capacity_bytes);
    return std::shared_ptr<TensorStorage>(new TensorStorage(impl));
}

// Preserve make_host's place/kind validation and owning lifetime, but do not
// fault in and clear pages that a later producer will completely overwrite.
std::shared_ptr<TensorStorage> TensorStorage::make_host_for_overwrite(
    const Place &place, TensorMemoryKind kind, std::size_t capacity_bytes) {
    auto storage = make_host(place, kind, 0);
    storage->impl_->host_overwrite_data =
        std::make_unique_for_overwrite<std::byte[]>(capacity_bytes);
    storage->impl_->capacity_bytes = capacity_bytes;
    return storage;
}

std::shared_ptr<TensorStorage> TensorStorage::make_host_read_only_view(
    const Place& place,
    TensorMemoryKind kind,
    std::shared_ptr<const std::vector<std::uint8_t>> owner,
    std::size_t offset_bytes,
    std::size_t size_bytes)
{
    if (!place.is_cpu()) {
        throw std::runtime_error("Host storage requires a CPU place");
    }
    if (kind != TensorMemoryKind::HostPageable && kind != TensorMemoryKind::HostPinned) {
        throw std::runtime_error("Invalid memory kind for host storage");
    }
    if (!owner || size_bytes == 0) {
        throw std::runtime_error("Read-only host storage requires owned bytes");
    }
    if (offset_bytes > owner->size() ||
        size_bytes > owner->size() - offset_bytes) {
        throw std::runtime_error("Read-only host storage range exceeds owner");
    }
    auto impl = std::make_shared<Impl>(place, kind, size_bytes);
    impl->external_host_data = reinterpret_cast<const std::byte *>(
        owner->data() + offset_bytes);
    impl->external_host_owner = std::move(owner);
    return std::shared_ptr<TensorStorage>(new TensorStorage(std::move(impl)));
}

std::shared_ptr<TensorStorage>
TensorStorage::make_host_read_only_external_view(
    const Place& place, TensorMemoryKind kind, std::shared_ptr<void> owner,
    const std::byte* data, std::size_t size_bytes) {
    if (!place.is_cpu())
        throw std::runtime_error("Host storage requires a CPU place");
    if (kind != TensorMemoryKind::HostPageable &&
        kind != TensorMemoryKind::HostPinned)
        throw std::runtime_error("Invalid memory kind for host storage");
    if (!owner || !data || size_bytes == 0)
        throw std::runtime_error(
            "External host storage requires owned non-empty bytes");
    auto impl = std::make_shared<Impl>(place, kind, size_bytes);
    impl->generic_external_host_owner = std::move(owner);
    impl->external_host_data = data;
    return std::shared_ptr<TensorStorage>(new TensorStorage(std::move(impl)));
}

std::shared_ptr<TensorStorage> TensorStorage::make_host_mutable_external_view(
    const Place &place, TensorMemoryKind kind, std::shared_ptr<void> owner,
    std::byte *data, std::size_t size_bytes) {
  if (!place.is_cpu() ||
      (kind != TensorMemoryKind::HostPageable &&
       kind != TensorMemoryKind::HostPinned) ||
      !owner || !data || !size_bytes)
    throw std::invalid_argument("Mutable host storage requires owned bytes");
  auto impl = std::make_shared<Impl>(place, kind, size_bytes);
  impl->generic_external_host_owner = std::move(owner);
  impl->external_mutable_host_data = data;
  return std::shared_ptr<TensorStorage>(new TensorStorage(std::move(impl)));
}

#ifdef VULFORMER_ENABLE_VULKAN
std::shared_ptr<TensorStorage> TensorStorage::make_vulkan(
    const Place& place,
    TensorMemoryKind kind,
    VulkanDeviceBuffer buffer)
{
    if (!place.is_gpu()) {
        throw std::runtime_error("Vulkan storage requires a GPU place");
    }
    if (kind != TensorMemoryKind::GpuDeviceLocal &&
        kind != TensorMemoryKind::GpuHostVisible &&
        kind != TensorMemoryKind::GpuStaging) {
        throw std::runtime_error("Invalid memory kind for Vulkan storage");
    }
    if (place != buffer.place()) {
        throw std::runtime_error("Place mismatch between storage and Vulkan buffer");
    }
    constexpr auto transfer_usage = vk::BufferUsageFlagBits::eTransferSrc |
                                    vk::BufferUsageFlagBits::eTransferDst;
    if (kind == TensorMemoryKind::GpuStaging &&
        (buffer.usage() & ~transfer_usage)) {
        throw std::invalid_argument("Vulkan staging storage requires a transfer-only buffer");
    }

    auto impl = std::make_shared<Impl>(place, kind, buffer.size());
    impl->vulkan_buffer = std::move(buffer);
    return std::shared_ptr<TensorStorage>(new TensorStorage(impl));
}

std::shared_ptr<TensorStorage> TensorStorage::make_vulkan_relocatable(
    const Place &place, VulkanDeviceBuffer buffer, std::shared_ptr<void> owner,
    std::size_t bytes, std::size_t base) {
  if (!owner || !bytes || base > buffer.size() || bytes > buffer.size() - base)
    throw std::invalid_argument("relocatable Vulkan storage has invalid range");
  auto result = make_vulkan(place, TensorMemoryKind::GpuDeviceLocal, std::move(buffer));
  result->impl_->capacity_bytes = bytes;
  result->impl_->vulkan_base_offset = base;
  result->impl_->vulkan_range_owner = std::move(owner);
  return result;
}

void TensorStorage::relocate_vulkan_range(VulkanDeviceBuffer buffer,
                                           std::size_t base) noexcept {
  // Destination validation belongs to the registry before destructive copying.
  // Every TensorHandle alias observes this same Impl after publication.
  impl_->vulkan_buffer = std::move(buffer);
  impl_->vulkan_base_offset = base;
}

bool TensorStorage::can_retain_vulkan_workspace() const noexcept {
  return impl_->vulkan_buffer.is_valid() && !impl_->vulkan_lease &&
         !impl_->vulkan_range_owner && impl_->vulkan_base_offset == 0;
}

void TensorStorage::retain_vulkan_workspace(std::shared_ptr<void> owner) noexcept {
  impl_->vulkan_range_owner = std::move(owner);
}

void TensorStorage::adopt_vulkan_lease(VulkanInitializedBufferPool::Lease lease,
                                       std::size_t bytes, std::size_t base) {
  impl_->capacity_bytes = bytes;
  impl_->vulkan_base_offset = base;
  impl_->vulkan_lease = std::move(lease);
}
#endif

const Place& TensorStorage::place() const { return impl_->place; }
TensorMemoryKind TensorStorage::memory_kind() const { return impl_->kind; }
std::size_t TensorStorage::capacity_bytes() const { return impl_->capacity_bytes; }
std::uint64_t TensorStorage::storage_identity() const { return impl_->storage_identity; }

bool TensorStorage::is_host_storage() const {
    return impl_->kind == TensorMemoryKind::HostPageable || impl_->kind == TensorMemoryKind::HostPinned;
}

bool TensorStorage::is_vulkan_storage() const {
    return impl_->kind == TensorMemoryKind::GpuDeviceLocal ||
           impl_->kind == TensorMemoryKind::GpuHostVisible ||
           impl_->kind == TensorMemoryKind::GpuStaging;
}

bool TensorStorage::is_host_visible() const {
    return impl_->kind == TensorMemoryKind::HostPageable ||
           impl_->kind == TensorMemoryKind::HostPinned ||
           impl_->kind == TensorMemoryKind::GpuHostVisible;
}

bool TensorStorage::is_host_writable() const {
    return is_host_storage() && !impl_->external_host_data;
}

bool TensorStorage::is_device_accessible() const {
    return true;
}

const std::byte* TensorStorage::host_ptr() const {
    if (!is_host_storage()) return nullptr;
    if (impl_->external_host_data) return impl_->external_host_data;
    if (impl_->external_mutable_host_data)
      return impl_->external_mutable_host_data;
    if (impl_->host_overwrite_data) return impl_->host_overwrite_data.get();
    return impl_->host_data.data();
}

std::byte* TensorStorage::host_ptr() {
    if (!is_host_storage()) return nullptr;
    if (impl_->external_host_data) return nullptr;
    if (impl_->external_mutable_host_data)
      return impl_->external_mutable_host_data;
    if (impl_->host_overwrite_data) return impl_->host_overwrite_data.get();
    return impl_->host_data.data();
}

#ifdef VULFORMER_ENABLE_VULKAN
const VulkanDeviceBuffer& TensorStorage::vulkan_buffer() const {
    if (!is_vulkan_storage()) {
        throw std::runtime_error("TensorStorage is not Vulkan-based");
    }
    return impl_->vulkan_buffer;
}

std::size_t TensorStorage::vulkan_base_offset_bytes() const {
  (void)vulkan_buffer();
  return impl_->vulkan_base_offset;
}

#endif

TensorHandle::TensorHandle(
    TensorDesc desc,
    std::shared_ptr<TensorStorage> storage,
    std::size_t offset_bytes)
    : desc_(std::move(desc)), storage_(std::move(storage)), offset_bytes_(offset_bytes)
{
    if (storage_) {
        if (offset_bytes_ > storage_->capacity_bytes()) {
             throw std::runtime_error("TensorHandle offset out of bounds");
        }
        accessible_size_bytes_ = storage_->capacity_bytes() - offset_bytes_;
    }
    validate();
}

TensorHandle::TensorHandle(
    TensorDesc desc,
    std::shared_ptr<TensorStorage> storage,
    std::size_t offset_bytes,
    std::size_t accessible_size_bytes)
    : desc_(std::move(desc)), storage_(std::move(storage)),
      offset_bytes_(offset_bytes), accessible_size_bytes_(accessible_size_bytes)
{
    validate();
}

void TensorHandle::validate() const {
    if (!storage_) {
        throw std::runtime_error("TensorHandle has no storage");
    }

    std::size_t dtype_size = tensor_dtype_size(desc_.dtype);
    if (dtype_size == 0) {
    throw std::runtime_error("TensorHandle has an unsupported dtype");
  }
  if (offset_bytes_ % dtype_size != 0) {
        throw std::runtime_error("TensorHandle offset is not aligned for dtype");
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (storage_->is_vulkan_storage() &&
        (storage_->vulkan_base_offset_bytes() % dtype_size +
         offset_bytes_ % dtype_size) %
                dtype_size !=
            0) {
      throw std::runtime_error(
          "TensorHandle physical offset is not aligned for dtype");
    }
#endif

    std::size_t capacity = storage_->capacity_bytes();

    if (offset_bytes_ > capacity) {
        throw std::runtime_error("TensorHandle offset exceeds storage capacity");
    }

    if (accessible_size_bytes_ > capacity - offset_bytes_) {
        throw std::runtime_error("TensorHandle accessible range exceeds storage capacity");
    }

    if (desc_.byte_size > accessible_size_bytes_) {
        throw std::runtime_error("Tensor byte size exceeds accessible range");
    }
}

} // namespace vulformer
