#pragma once

#include "tensor_handle.hpp"
#include "place.hpp"
#include <string>
#include <memory>
#include <cstddef>
#include <vector>

namespace vulformer {

// Resolves aligned subranges without allocating storage. TensorArena and its
// callers use this same cursor, so capacity planning cannot drift from
// allocation.
class TensorArenaLayout {
public:
  explicit TensorArenaLayout(std::size_t segment_bytes = 0)
      : segment_bytes_(segment_bytes) {}
  std::size_t append(const TensorDesc &desc, std::size_t alignment_bytes = 0);
  std::size_t append_bytes(std::size_t bytes, std::size_t alignment_bytes);
  std::size_t bytes() const noexcept { return next_offset_; }

private:
  std::size_t segment_bytes_ = 0;
  std::size_t next_offset_ = 0;
};

/**
 * @brief A simple lifetime-scoped allocation arena for TensorHandle-backed storage.
 *
 * Owns fixed-capacity TensorStorage blocks and uses a bump allocator. A
 * segmented arena never lets one TensorHandle cross a physical storage block.
 * Does not support individual free or compaction.
 */
class TensorArena {
public:
    /**
     * @brief Construct a TensorArena with fixed capacity.
     *
     * @param place The execution place (CPU or GPU).
     * @param kind The memory kind to allocate.
     * @param capacity_bytes Total capacity in bytes.
     */
    TensorArena(const Place& place, TensorMemoryKind kind, std::size_t capacity_bytes);

    /**
     * @brief Construct a TensorArena wrapping existing storage.
     *
     * @param storage The existing storage to wrap.
     * @param logical_capacity_bytes The usable payload, or zero for all storage.
     */
    explicit TensorArena(std::shared_ptr<TensorStorage> storage,
                         std::size_t logical_capacity_bytes = 0);

    // Physical segments except the last have segment_bytes capacity. The
    // layout cursor uses the same limit as the planning-only TensorArenaLayout.
    // The final backing may be padded beyond the usable payload.
    TensorArena(std::vector<std::shared_ptr<TensorStorage>> storages,
                std::size_t segment_bytes, std::size_t logical_capacity_bytes = 0);

    /**
     * @brief Allocate a TensorHandle from the arena.
     *
     * @param desc The tensor descriptor.
     * @param alignment_bytes Requested alignment in bytes (must be power of 2).
     * @param label Optional debug name for the allocation.
     * @return TensorHandle A handle viewing a sub-region of the arena's storage.
     * @throws std::runtime_error if allocation fails or exceeds capacity.
     */
    TensorHandle allocate(
        const TensorDesc& desc,
        std::size_t alignment_bytes = 0,
        std::string label = ""
    );

    const Place& place() const { return place_; }
    std::size_t capacity_bytes() const { return capacity_bytes_; }
    std::size_t allocated_bytes() const { return layout_.bytes(); }
    std::size_t remaining_bytes() const {
      return capacity_bytes_ - layout_.bytes();
    }

    const std::shared_ptr<TensorStorage>& storage() const { return storages_.front(); }
    const std::vector<std::shared_ptr<TensorStorage>>& storages() const {
      return storages_;
    }

private:
    void limit_logical_capacity(std::size_t bytes);

    Place place_;
    TensorMemoryKind kind_;
    std::size_t capacity_bytes_;
    TensorArenaLayout layout_;
    std::vector<std::shared_ptr<TensorStorage>> storages_;
};

} // namespace vulformer
