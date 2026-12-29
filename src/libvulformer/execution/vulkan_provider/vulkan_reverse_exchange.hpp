#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace vulformer {

struct VulkanReverseExchangeArguments {
  std::uint64_t low, high;
  std::uint32_t words;
};

// The copy owner validates positive, word-aligned disjoint endpoint ranges.
// Rebase both BDA pointers so the shader's uint byte indexing never wraps.
// Encoding and command accounting consume this same window sequence.
template <class Visit>
std::size_t for_each_vulkan_reverse_exchange_window(
    std::uint64_t low, std::uint64_t high, std::uint64_t bytes, Visit &&visit) {
  constexpr std::uint64_t address_window_bytes = std::uint64_t{1} << 32;
  constexpr std::uint32_t local_size = 64;
  // Vulkan's guaranteed minimum workgroup count, independent of the device.
  constexpr std::uint32_t guaranteed_group_limit = 65535;
  std::size_t commands = 0;
  for (std::uint64_t offset = 0; offset < bytes;) {
    const auto count = std::min(address_window_bytes, bytes - offset);
    const auto words = static_cast<std::uint32_t>(count / sizeof(std::uint32_t));
    const VulkanReverseExchangeArguments arguments{
        low + offset, high + bytes - offset - count, words};
    visit(arguments, std::min(guaranteed_group_limit,
                             (words + local_size - 1) / local_size));
    offset += count;
    ++commands;
  }
  return commands;
}

} // namespace vulformer
