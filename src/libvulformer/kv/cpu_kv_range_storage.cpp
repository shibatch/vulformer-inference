#include "kv/cpu_kv_range_storage.hpp"
#include "core/process_fatal.hpp"
#include "core/bytes/host_memory.hpp"
#include "core/checked/checked.hpp"
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <functional>
#include <limits>
#include <cstring>

namespace vulformer {

static size_t checked_add(size_t a, size_t b) {
    const auto result = checked::try_add(a, b);
    if (!result) {
        throw std::runtime_error("Overflow in size_t addition");
    }
    return result.value();
}

namespace {

struct CpuKvBacking {
    CpuKvBacking(size_t bytes, std::shared_ptr<std::atomic<size_t>> live)
        : data(std::make_unique_for_overwrite<std::byte[]>(bytes)),
          bytes(bytes), live(std::move(live)) {
        // Different requests can allocate outside the manager monitor.
        // Each live generation adds its byte charge once.
        auto current = this->live->load(std::memory_order_relaxed);
        while (!this->live->compare_exchange_weak(current, checked_add(current, bytes),
                                                  std::memory_order_relaxed)) {
        }
    }
    ~CpuKvBacking() {
        vulformer::bytes::reclaim_large_host_allocation({data.get(), bytes});
        data.reset();
        live->fetch_sub(bytes, std::memory_order_relaxed);
        vulformer::bytes::trim_after_large_host_release(bytes);
    }

    std::unique_ptr<std::byte[]> data;
    size_t bytes;
    std::shared_ptr<std::atomic<size_t>> live;
};

} // namespace

CpuKvRangeStoragePool::CpuKvRangeStoragePool(CpuKvRangeStorageConfig config)
    : config_(std::move(config)) {
    if (config_.total_slots <= 0 || config_.tokens_per_unit <= 0 ||
        config_.layout.owners.empty() || config_.layout.alignment != kCpuKvPlaneAlignment ||
        (config_.encoded_key_only && !config_.block_format))
        throw std::invalid_argument("invalid CPU KV range geometry");
    const auto &owners = config_.layout.owners;
    key_layouts_.reserve(owners.size());
    value_layouts_.reserve(owners.size());
    for (const auto &owner : owners) {
        const auto key_dimension = checked::try_multiply(
            owner.kv_head_count, owner.key_head_dim);
        const auto value_dimension = checked::try_multiply(
            owner.kv_head_count, owner.value_head_dim);
        if (!key_dimension || !value_dimension)
            throw std::overflow_error("CPU layered KV owner width overflows");
        auto key = config_.block_format
            ? make_block_kv_tensor_layout(*config_.block_format,
                  config_.tokens_per_unit, owner.kv_head_count,
                  owner.key_head_dim)
            : make_f32_kv_tensor_layout(config_.tokens_per_unit,
                                         key_dimension.value());
        auto value = config_.block_format &&
                             !config_.encoded_key_only
            ? make_block_kv_tensor_layout(*config_.block_format,
                  config_.tokens_per_unit, owner.kv_head_count,
                  owner.value_head_dim)
            : make_f32_kv_tensor_layout(config_.tokens_per_unit,
                                         value_dimension.value());
        if (key.data_bytes_per_page != owner.key.payload_bytes ||
            value.data_bytes_per_page != owner.value.payload_bytes)
            throw std::invalid_argument("CPU layered KV owner layout differs");
        key_layouts_.push_back(std::move(key));
        value_layouts_.push_back(std::move(value));
    }
    allocation_bytes_per_slot_ = checked_add(
        checked_add(config_.layout.key_plane.page_stride_bytes,
                    config_.layout.value_plane.page_stride_bytes),
        config_.layout.alignment);
}

int CpuKvRangeStoragePool::total_slots() const {
    return config_.total_slots;
}

int CpuKvRangeStoragePool::entry_capacity() const {
    return config_.tokens_per_unit;
}

size_t CpuKvRangeStoragePool::allocation_bytes_per_slot() const noexcept {
  return allocation_bytes_per_slot_;
}

const KvTensorLayout& CpuKvRangeStoragePool::key_layout() const {
    return key_layouts_.front();
}

const KvTensorLayout& CpuKvRangeStoragePool::value_layout() const {
    return value_layouts_.front();
}

CpuKvRangeStoragePool::Backing
CpuKvRangeStoragePool::allocate(size_t capacity_units) const {
    const auto alignment = config_.layout.alignment;
    const auto extent = [capacity_units](size_t stride) {
        const auto bytes = checked::try_multiply(capacity_units, stride);
        if (!bytes)
            throw std::overflow_error("CPU KV range exceeds address space");
        return bytes.value();
    };
    const auto key_bytes = extent(config_.layout.key_plane.page_stride_bytes);
    const auto value_bytes = extent(config_.layout.value_plane.page_stride_bytes);
    const auto allocation_bytes = checked_add(checked_add(key_bytes, value_bytes), alignment);
    Backing result;
    if (capacity_units == 1 && allocation_bytes != allocation_bytes_per_slot_)
      ::vulformer::process_fatal_invariant(
          "CPU KV single-slot backing charge differs from its layout");
    result.capacity_units = capacity_units;
    result.allocated_bytes = allocation_bytes;
    auto backing = std::make_shared<CpuKvBacking>(allocation_bytes, allocated_bytes_);
    result.owner = std::shared_ptr<std::byte[]>(backing, backing->data.get());
    const uintptr_t raw = reinterpret_cast<uintptr_t>(result.owner.get());
    const uintptr_t aligned =
        (raw + alignment - 1) &
        ~(static_cast<uintptr_t>(alignment) - 1);
    auto *base = reinterpret_cast<std::byte *>(aligned);
    result.key_data = base;
    result.value_data = base + key_bytes;
    return result;
}

std::byte* CpuKvRangeStoragePool::plane_start(
    std::byte* base, const Backing& range, size_t owner_offset) {
    // The entire aligned plane extent was checked at allocation.
    return base + range.capacity_units * owner_offset;
}

size_t CpuKvRangeStoragePool::copy_prefix(
    const Backing& destination,
    const Backing& source, size_t tokens) const {
    size_t copied = 0;
    for (const auto& owner : config_.layout.owners) {
        const KvOwnerTokenLayout layout{{owner.key.entry_stride_bytes},
                                        {owner.value.entry_stride_bytes}};
        const auto bytes = layout.prefix(tokens);
        std::memcpy(plane_start(destination.key_data, destination, owner.key_offset_bytes),
                    plane_start(source.key_data, source, owner.key_offset_bytes),
                    bytes.keys);
        std::memcpy(plane_start(destination.value_data, destination, owner.value_offset_bytes),
                    plane_start(source.value_data, source, owner.value_offset_bytes),
                    bytes.values);
        copied += bytes.keys + bytes.values;
    }
    return copied;
}

CpuKvTokenRange CpuKvRangeStoragePool::layer_token_range(
    int layer, std::size_t token_offset, const Backing& storage) const {
    if (!storage.owner)
        throw std::logic_error("CPU KV token interval has no backing");
    const auto& owner = config_.layout.for_layer(layer);
    const auto index = static_cast<std::size_t>(
        &owner - config_.layout.owners.data());
    auto* keys = plane_start(storage.key_data, storage, owner.key_offset_bytes);
    auto* values = plane_start(storage.value_data, storage, owner.value_offset_bytes);
    return {storage.owner,
            keys + token_offset * owner.key.entry_stride_bytes,
            values + token_offset * owner.value.entry_stride_bytes,
            key_layouts_[index], value_layouts_[index]};
}

} // namespace vulformer
