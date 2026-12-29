#pragma once

#include "kv/kv_page_storage.hpp"
#include <atomic>
#include <cstddef>
#include <vector>
#include <optional>
#include <memory>
#include <span>

namespace vulformer {

class CpuKvPageManager;
inline constexpr std::size_t kCpuKvPlaneAlignment = 64;

struct CpuKvRangeStorageConfig {
    int total_slots = 0;
    KvLayeredPageByteLayout layout;
    std::optional<KvBlockFormat> block_format;
    bool encoded_key_only = false;
    int tokens_per_unit = 0;
};

// A leased pair of host planes beginning at the requested logical token.
// The physical owner supplies one stride per plane through the layouts.
struct CpuKvTokenRange {
    std::shared_ptr<const void> backing;
    std::byte* keys;
    std::byte* values;
    KvTensorLayout key_layout;
    KvTensorLayout value_layout;
};

class CpuKvRangeStoragePool {
public:
    explicit CpuKvRangeStoragePool(CpuKvRangeStorageConfig config);
    ~CpuKvRangeStoragePool() = default;

    // Disable copy/move to avoid double frees or slice invalidation
    CpuKvRangeStoragePool(const CpuKvRangeStoragePool&) = delete;
    CpuKvRangeStoragePool& operator=(const CpuKvRangeStoragePool&) = delete;
    CpuKvRangeStoragePool(CpuKvRangeStoragePool&&) = delete;
    CpuKvRangeStoragePool& operator=(CpuKvRangeStoragePool&&) = delete;

    int total_slots() const;

    int entry_capacity() const;

    // Returns the exact byte-array extent allocated for each live KV slot.
    size_t allocation_bytes_per_slot() const noexcept;
    size_t allocated_bytes() const noexcept { return allocated_bytes_->load(std::memory_order_relaxed); }

    const KvTensorLayout& key_layout() const;
    const KvTensorLayout& value_layout() const;

private:
    friend class CpuKvPageManager;
    struct Backing {
        std::shared_ptr<std::byte[]> owner;
        size_t capacity_units = 0;
        size_t allocated_bytes = 0;
        std::byte* key_data = nullptr;
        std::byte* value_data = nullptr;
    };
    CpuKvTokenRange layer_token_range(int layer, std::size_t token_offset,
                                      const Backing& storage) const;

    static std::byte* plane_start(std::byte* base, const Backing& range,
                                  size_t owner_offset);
    size_t copy_prefix(const Backing& destination, const Backing& source,
                       size_t tokens) const;
    Backing allocate(size_t capacity_units) const;
    CpuKvRangeStorageConfig config_;

    std::shared_ptr<std::atomic<size_t>> allocated_bytes_ =
        std::make_shared<std::atomic<size_t>>(0);
    size_t allocation_bytes_per_slot_ = 0;
    // Construct and validate owner-local views once, before any request runs.
    std::vector<KvTensorLayout> key_layouts_;
    std::vector<KvTensorLayout> value_layouts_;
};

} // namespace vulformer
