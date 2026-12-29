#pragma once

#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace vulformer {

struct VulkanKvPageLocation {
  std::uint32_t buffer_id = 0;
  // Relative to this backing's usable origin, independently of KV geometry.
  std::uint64_t byte_offset = 0;
  bool operator==(const VulkanKvPageLocation &) const = default;
};

// Resolve physical range geometry once for both planning and acquisition.
// Alignment comes from the operand and Vulkan buffer/transfer requirements,
// independently of any reference KV format used when sizing the backing.
class VulkanKvByteRangeGeometry {
public:
  static constexpr std::size_t operand_alignment = sizeof(std::uint32_t);
  static VulkanKvByteRangeGeometry operand(std::size_t payload, std::size_t stride) {
    return page(payload, stride, operand_alignment);
  }
  static std::size_t quantum(std::size_t device_alignment) {
    constexpr auto transfer_word_bytes = sizeof(std::uint32_t);
    if (!device_alignment)
      throw std::invalid_argument("VRAM range device alignment is zero");
    const auto value = checked::try_multiply(
        device_alignment / std::gcd(device_alignment, transfer_word_bytes),
        transfer_word_bytes);
    if (!value)
      throw std::overflow_error("VRAM range device alignment overflows");
    return value.value();
  }
  static std::size_t usable_bytes(std::size_t bytes, std::size_t device_alignment) {
    const auto unit = quantum(device_alignment);
    return bytes / unit * unit;
  }
  static std::optional<VulkanKvByteRangeGeometry> workspace(std::size_t payload,
      std::size_t requested_alignment, std::size_t device_alignment) {
    if (!payload || !requested_alignment)
      throw std::invalid_argument("workspace requires nonzero size and alignment");
    const auto unit = quantum(device_alignment);
    const auto bytes = checked::try_align_up(payload, unit);
    const auto alignment = checked::try_multiply(
        requested_alignment / std::gcd(requested_alignment, unit), unit);
    if (!bytes || !alignment)
      return std::nullopt;
    return VulkanKvByteRangeGeometry{payload, bytes.value(), alignment.value()};
  }
  static VulkanKvByteRangeGeometry page(std::size_t payload, std::size_t stride,
                                         std::size_t device_alignment) {
    const auto alignment = quantum(device_alignment);
    if (!payload || stride < payload || stride % alignment)
      throw std::invalid_argument("KV page byte geometry is invalid");
    return {payload, stride, alignment};
  }
  VulkanKvByteRangeGeometry repeated(std::size_t count) const {
    if (!count)
      throw std::invalid_argument("VRAM allocation interval has no elements");
    const auto charged = checked::try_multiply(bytes_, count);
    const auto prefix = checked::try_multiply(bytes_, count - 1);
    const auto payload = prefix ? checked::try_add(prefix.value(), payload_)
                                : checked::Result<std::size_t>::failure();
    if (!charged || !payload)
      throw std::overflow_error("VRAM allocation interval extent overflows");
    return {payload.value(), charged.value(), alignment_};
  }
  bool aligned(std::size_t first, std::size_t origin) const noexcept {
    const auto absolute = checked::try_add(origin, first);
    return absolute && absolute.value() % alignment_ == 0;
  }
  std::size_t payload_bytes() const noexcept { return payload_; }
  std::size_t charged_bytes() const noexcept { return bytes_; }
  std::size_t alignment() const noexcept { return alignment_; }
  std::optional<std::size_t> place(std::size_t begin, std::size_t end,
                                  std::size_t origin, bool centered = false) const {
    if (begin > end || bytes_ > end - begin)
      return std::nullopt;
    if (centered)
      begin += (end - begin - bytes_) / 2;
    const auto absolute = checked::try_add(origin, begin);
    const auto aligned = absolute ? checked::try_align_up(absolute.value(), alignment_)
                                 : checked::Result<std::size_t>::failure();
    if (!aligned || aligned.value() < origin)
      return std::nullopt;
    const auto first = aligned.value() - origin;
    return first <= end && bytes_ <= end - first
               ? std::optional<std::size_t>{first} : std::nullopt;
  }
private:
  VulkanKvByteRangeGeometry(std::size_t payload, std::size_t bytes,
                            std::size_t alignment)
      : payload_(payload), bytes_(bytes), alignment_(alignment) {}
  std::size_t payload_, bytes_, alignment_;
};

// Indexed byte extents for free capacity, live ownership and projections. Failed overlap/capacity checks do not mutate it.
class VulkanKvByteRanges {
public:
  using Ranges = std::map<std::size_t, std::size_t>;
  const Ranges &entries() const noexcept { return ranges_; }
  auto begin() const noexcept { return ranges_.begin(); }
  auto end() const noexcept { return ranges_.end(); }
  std::size_t bytes() const noexcept { return bytes_; }
  // Diagnostic only: O(F) free extents, no byte/page scan or allocation.
  // Capacity decisions use the existing indexed fit owner and cached totals.
  std::size_t largest_range_bytes() const noexcept {
    std::size_t largest = 0;
    for (const auto &[begin, end] : ranges_)
      largest = std::max(largest, end - begin);
    return largest;
  }

  void clear() noexcept { ranges_.clear(); bytes_ = 0; }
  std::optional<std::size_t> find(const VulkanKvByteRangeGeometry &geometry,
                                   std::size_t origin) const {
    for (const auto &[begin, end] : ranges_)
      if (auto first = geometry.place(begin, end, origin))
        return first;
    return std::nullopt;
  }
  std::size_t free_suffix(std::size_t capacity) const noexcept {
    if (ranges_.empty() || ranges_.rbegin()->second != capacity)
      return 0;
    return capacity - ranges_.rbegin()->first;
  }
  bool insert(std::size_t begin, std::size_t bytes) {
    const auto range = checked_range(begin, bytes);
    auto next = ranges_.lower_bound(begin);
    auto previous = next == ranges_.begin() ? ranges_.end() : std::prev(next);
    if ((previous != ranges_.end() && previous->second > begin) ||
        (next != ranges_.end() && next->first < range.end()))
      return false;
    const auto total = checked::try_add(bytes_, bytes);
    if (!total)
      throw std::overflow_error("VRAM interval byte count overflows");
    if (previous != ranges_.end() && previous->second == begin) {
      previous->second = range.end();
      if (next != ranges_.end() && next->first == range.end()) {
        previous->second = next->second;
        ranges_.erase(next);
      }
    } else if (next != ranges_.end() && next->first == range.end()) {
      auto node = ranges_.extract(next);
      node.key() = begin;
      ranges_.insert(std::move(node));
    } else {
      ranges_.emplace(begin, range.end());
    }
    bytes_ = total.value();
    return true;
  }
  bool erase(std::size_t begin, std::size_t bytes) {
    const auto range = checked_range(begin, bytes);
    auto after = ranges_.upper_bound(begin);
    if (after == ranges_.begin())
      return false;
    auto found = std::prev(after);
    if (range.end() > found->second)
      return false;
    if (bytes_ < bytes)
      throw std::logic_error("VRAM interval byte count underflows");
    const auto old_begin = found->first, old_end = found->second;
    if (old_begin < begin) {
      // Acquire the extra node before changing the existing interval. An
      // allocation exception therefore leaves the interval inventory intact.
      if (range.end() < old_end)
        ranges_.emplace(range.end(), old_end);
      found->second = begin;
    } else if (range.end() < old_end) {
      auto node = ranges_.extract(found);
      node.key() = range.end();
      ranges_.insert(std::move(node));
    } else {
      ranges_.erase(found);
    }
    bytes_ -= bytes;
    return true;
  }
private:
  static bytes::SizeByteRange checked_range(std::size_t begin,
                                             std::size_t count) {
    if (!count)
      throw std::invalid_argument("VRAM byte range is empty");
    const auto range = bytes::try_size_byte_range(begin, count);
    if (!range)
      throw std::overflow_error("VRAM byte range boundary overflows");
    return range.value();
  }
  Ranges ranges_;
  std::size_t bytes_ = 0;
};

} // namespace vulformer
