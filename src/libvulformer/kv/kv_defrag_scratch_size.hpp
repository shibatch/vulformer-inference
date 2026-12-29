#pragma once

#include <cstdint>

namespace vulformer {

inline constexpr std::uint64_t kKvDefragScratchBytesPerMiB = 1024 * 1024;
inline constexpr std::uint32_t kDefaultKvDefragScratchMiB = 1;
inline constexpr std::uint64_t kDefaultKvDefragScratchBytes =
    kDefaultKvDefragScratchMiB * kKvDefragScratchBytesPerMiB;

} // namespace vulformer
