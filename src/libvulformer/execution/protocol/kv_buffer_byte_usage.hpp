#pragma once

#include "core/checked/checked.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>

namespace vulformer {
// Exact usage in the allocator's byte coordinate system. These values remain
// meaningful when one backing contains multiple logical KV page sizes.
struct KvBufferByteUsage {
  std::size_t capacity_bytes = 0;
  std::size_t unavailable_bytes = 0;
  std::size_t free_bytes = 0;
  std::size_t reserved_bytes = 0;
  std::size_t occupied_bytes = 0;
  std::size_t attention_workspace_bytes = 0;
  std::size_t retirement_pending_bytes = 0;
  std::size_t execution_workspace_bytes = 0;
  std::size_t largest_free_range_bytes = 0;
  void add(const KvBufferByteUsage &other) {
    constexpr std::array fields{
        &KvBufferByteUsage::capacity_bytes, &KvBufferByteUsage::unavailable_bytes,
        &KvBufferByteUsage::free_bytes, &KvBufferByteUsage::reserved_bytes,
        &KvBufferByteUsage::occupied_bytes, &KvBufferByteUsage::attention_workspace_bytes,
        &KvBufferByteUsage::retirement_pending_bytes, &KvBufferByteUsage::execution_workspace_bytes};
    auto next = *this;
    for (auto member : fields) {
      const auto sum = checked::try_add(next.*member, other.*member);
      if (!sum) throw std::overflow_error("shared buffer byte usage overflows");
      next.*member = sum.value();
    }
    next.largest_free_range_bytes = std::max(largest_free_range_bytes, other.largest_free_range_bytes);
    *this = next;
  }

};

} // namespace vulformer
