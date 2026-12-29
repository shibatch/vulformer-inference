#pragma once

#include "execution/vulkan_provider/vulkan_kv_page_storage.hpp"
#include "kv/kv_byte_range_inventory.hpp"

namespace vulformer {

// Unvisited byte coordinates share one default state. Only state transitions
// materialize records, so an empty backing has constant metadata cost.
class VulkanKvRangeStateInventory {
public:
  void reset(std::size_t capacity, VulkanKvRegisteredPageState state) {
    records_.clear();
    capacity_ = capacity;
    default_ = VulkanKvRegisteredPageSlot(state);
  }
  std::size_t size() const noexcept { return capacity_; }
  bool empty() const noexcept { return capacity_ == 0; }
  std::size_t stored_ranges() const noexcept { return records_.size(); }
  const VulkanKvRegisteredPageSlot &at(std::size_t index) const {
    if (index >= capacity_)
      throw std::out_of_range("registered range state exceeds backing byte capacity");
    auto after = records_.upper_bound(index);
    if (after != records_.begin()) {
      const auto found = std::prev(after);
      if (index - found->first < found->second.count)
        return found->second.slot;
    }
    return default_;
  }
  const VulkanKvRegisteredPageSlot &operator[](std::size_t index) const {
    return at(index);
  }
  // Visits extents, including gaps in the sparse map, without expanding
  // either allocated or free bytes. False stops traversal immediately.
  template <class Visitor>
  bool visit_ranges(std::size_t begin, std::size_t count,
                    Visitor &&visitor) const {
    validate_range(begin, count);
    const auto end = begin + count;
    auto record = records_.upper_bound(begin);
    if (record != records_.begin()) {
      const auto previous = std::prev(record);
      if (begin - previous->first < previous->second.count)
        record = previous;
    }
    while (begin < end) {
      if (record == records_.end() || record->first > begin) {
        const auto next = record == records_.end() ? end
                                                  : std::min(end, record->first);
        if (!visitor(begin, next - begin, default_))
          return false;
        begin = next;
      } else {
        const auto next = std::min(end, record->first + record->second.count);
        if (!visitor(begin, next - begin, record->second.slot))
          return false;
        begin = next;
        ++record;
      }
    }
    return true;
  }
  bool range_has_state(std::size_t begin, std::size_t count,
                       VulkanKvRegisteredPageState state) const {
    return visit_ranges(begin, count,
        [state](std::size_t, std::size_t, const auto &slot) {
          return slot.state() == state;
        });
  }
  void set_range(std::size_t begin, std::size_t count,
                 VulkanKvRegisteredPageSlot slot) {
    validate_range(begin, count);
    const auto end = begin + count;
    split(begin);
    split(end);
    records_.erase(records_.lower_bound(begin), records_.lower_bound(end));
    if (slot.state() != default_.state() ||
        slot.allocation_generation() != default_.allocation_generation()) {
      auto current = records_.emplace(begin, Record{count, slot}).first;
      if (current != records_.begin()) {
        auto previous = std::prev(current);
        if (previous->first + previous->second.count == current->first &&
            previous->second.slot == current->second.slot) {
          previous->second.count += current->second.count;
          records_.erase(current);
          current = previous;
        }
      }
      const auto next = std::next(current);
      if (next != records_.end() &&
          current->first + current->second.count == next->first &&
          current->second.slot == next->second.slot) {
        current->second.count += next->second.count;
        records_.erase(next);
      }
    }
  }

private:
  struct Record {
    std::size_t count;
    VulkanKvRegisteredPageSlot slot;
  };
  void validate_range(std::size_t begin, std::size_t count) const {
    if (!count || begin >= capacity_ || count > capacity_ - begin)
      throw std::out_of_range("registered state range exceeds backing capacity");
  }
  void split(std::size_t position) {
    auto after = records_.upper_bound(position);
    if (after == records_.begin())
      return;
    auto found = std::prev(after);
    const auto begin = found->first;
    const auto end = begin + found->second.count;
    if (position == begin || position >= end)
      return;
    const auto slot = found->second.slot;
    records_.emplace(position, Record{end - position, slot});
    found->second.count = position - begin;
  }
  std::size_t capacity_ = 0;
  VulkanKvRegisteredPageSlot default_;
  std::map<std::size_t, Record> records_;
};

} // namespace vulformer
