#pragma once

#include <cstdint>
#include <limits>

namespace vulformer {

// A query may belong to a different counter epoch after GPU suspend. Only
// accept a forward distance within half a cycle (including a genuine wrap).
inline bool
usable_device_clock_sample(std::uint64_t start, std::uint64_t elapsed,
                           std::uint64_t mask, double period,
                           std::uint64_t anchor_tick = 0,
                           std::uint64_t anchor_host_ns = 0) noexcept {
  const auto offset = anchor_host_ns ? ((start - anchor_tick) & mask) : 0;
  if (offset > mask / 2 || elapsed > mask / 2 - offset)
    return false;
  const long double ns = static_cast<long double>(offset + elapsed) * period;
  return ns < 0x1p64L &&
         static_cast<std::uint64_t>(ns) <=
             std::numeric_limits<std::uint64_t>::max() - anchor_host_ns;
}

} // namespace vulformer
