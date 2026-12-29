#include "core/checked/checked.hpp"
#include "tensor_arena.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace vulformer {

namespace {
// Preserve the arena's power-of-two alignment contract before cursor mutation.
bool is_power_of_two(std::size_t n) { return n > 0 && (n & (n - 1)) == 0; }

// Resolve the same checked aligned offset used by planning and allocation.
std::size_t align_up(std::size_t n, std::size_t alignment) {
  if (alignment == 0)
    return n;
  const auto aligned = checked::try_align_up(n, alignment);
  if (!aligned) {
    throw std::overflow_error("Alignment overflow in TensorArena");
  }
  return aligned.value();
}
} // namespace

// Append commits only after alignment and extent arithmetic both succeed.
std::size_t TensorArenaLayout::append_bytes(std::size_t bytes,
                                            std::size_t alignment_bytes) {
  if (alignment_bytes > 0 && !is_power_of_two(alignment_bytes))
    throw std::runtime_error(
        "TensorArena allocation alignment must be a power of two");
  if (segment_bytes_ && bytes > segment_bytes_)
    throw std::length_error(
        "TensorArena allocation exceeds one physical segment: requested=" +
        std::to_string(bytes) + " segment=" +
        std::to_string(segment_bytes_));
  auto offset = align_up(next_offset_, alignment_bytes);
  for (;;) {
    const auto end = checked::try_add(offset, bytes);
    if (!end)
      throw std::overflow_error("TensorArena allocation size overflow");
    if (!segment_bytes_ || !bytes ||
        offset / segment_bytes_ == (end.value() - 1) / segment_bytes_) {
      next_offset_ = end.value();
      return offset;
    }
    const auto next_segment = checked::try_multiply(
        offset / segment_bytes_ + 1, segment_bytes_);
    if (!next_segment)
      throw std::overflow_error("TensorArena physical segment offset overflow");
    offset = align_up(next_segment.value(), alignment_bytes);
  }
}

// Typed allocation additionally preserves the element's natural alignment.
std::size_t TensorArenaLayout::append(const TensorDesc &desc,
                                      std::size_t alignment_bytes) {
  if (alignment_bytes > 0 && !is_power_of_two(alignment_bytes))
    throw std::runtime_error(
        "TensorArena allocation alignment must be a power of two");
  return append_bytes(desc.byte_size,
                      std::max(alignment_bytes, tensor_dtype_size(desc.dtype)));
}

// Wrapping storage and carving ranges are independent of its physical allocator.
TensorArena::TensorArena(std::shared_ptr<TensorStorage> storage,
                         std::size_t logical_capacity_bytes)
    : storages_{std::move(storage)} {
  if (!storages_.front()) {
    throw std::runtime_error("TensorArena cannot wrap null storage");
  }
  place_ = storages_.front()->place();
  kind_ = storages_.front()->memory_kind();
  capacity_bytes_ = storages_.front()->capacity_bytes();
  limit_logical_capacity(logical_capacity_bytes);
}

TensorArena::TensorArena(std::vector<std::shared_ptr<TensorStorage>> storages,
                         std::size_t segment_bytes,
                         std::size_t logical_capacity_bytes)
    : layout_(segment_bytes), storages_(std::move(storages)) {
  if (!segment_bytes || storages_.empty() || !storages_.front())
    throw std::invalid_argument("TensorArena physical segments are invalid");
  place_ = storages_.front()->place();
  kind_ = storages_.front()->memory_kind();
  capacity_bytes_ = 0;
  for (std::size_t index = 0; index < storages_.size(); ++index) {
    const auto &storage = storages_[index];
    if (!storage || storage->place() != place_ ||
        storage->memory_kind() != kind_ ||
        !storage->capacity_bytes() ||
        storage->capacity_bytes() > segment_bytes ||
        (index + 1 != storages_.size() &&
         storage->capacity_bytes() != segment_bytes))
      throw std::invalid_argument("TensorArena physical segment geometry differs");
    const auto total = checked::try_add(capacity_bytes_, storage->capacity_bytes());
    if (!total)
      throw std::overflow_error("TensorArena physical capacity overflows");
    capacity_bytes_ = total.value();
  }
  limit_logical_capacity(logical_capacity_bytes);
}

void TensorArena::limit_logical_capacity(std::size_t bytes) {
  if (!bytes)
    return;
  if (bytes > capacity_bytes_ ||
      bytes <= capacity_bytes_ - storages_.back()->capacity_bytes())
    throw std::invalid_argument("TensorArena payload differs from its physical segments");
  capacity_bytes_ = bytes;
}

TensorHandle TensorArena::allocate(const TensorDesc &desc,
                                   std::size_t alignment_bytes,
                                   std::string label) {
  (void)label; // Label not stored in minimal handle yet

  auto candidate = layout_;
  const auto aligned_offset = candidate.append(desc, alignment_bytes);
  if (candidate.bytes() > capacity_bytes_) {
    throw std::runtime_error(
        "TensorArena out of capacity. Requested: " +
        std::to_string(desc.byte_size) + " at offset " +
        std::to_string(aligned_offset) +
        ", Total Capacity: " + std::to_string(capacity_bytes_));
  }

  // An arena allocation owns only its exact subrange. Exposing the remainder
  // would let a caller accidentally address a later allocation in the same
  // backing store and would defeat physical-range alias validation.
  const auto segment_bytes = storages_.size() == 1 ? capacity_bytes_ :
      storages_.front()->capacity_bytes();
  const auto segment = aligned_offset / segment_bytes;
  const auto local_offset = aligned_offset % segment_bytes;
  if (segment >= storages_.size() ||
      local_offset > storages_[segment]->capacity_bytes() ||
      desc.byte_size > storages_[segment]->capacity_bytes() - local_offset)
    throw std::logic_error("TensorArena planned physical segment differs");
  TensorHandle handle(desc, storages_[segment], local_offset, desc.byte_size);
  layout_ = candidate;

  return handle;
}

} // namespace vulformer
