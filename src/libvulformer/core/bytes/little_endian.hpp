#pragma once

#include "core/checked/checked.hpp"

#include <cstdint>
#include <span>

namespace vulformer::bytes {

checked::Result<std::uint16_t>
try_load_little_u16(std::span<const std::uint8_t> input) noexcept;
checked::Result<std::uint32_t>
try_load_little_u32(std::span<const std::uint8_t> input) noexcept;
checked::Result<std::uint64_t>
try_load_little_u64(std::span<const std::uint8_t> input) noexcept;

std::uint16_t load_little_u16(std::span<const std::uint8_t, 2> input) noexcept;
std::uint32_t load_little_u32(std::span<const std::uint8_t, 4> input) noexcept;
std::uint64_t load_little_u64(std::span<const std::uint8_t, 8> input) noexcept;

void store_little_u32(std::uint32_t value,
                      std::span<std::uint8_t, 4> output) noexcept;
void store_little_u64(std::uint64_t value,
                      std::span<std::uint8_t, 8> output) noexcept;

} // namespace vulformer::bytes
