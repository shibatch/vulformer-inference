#include "core/bytes/little_endian.hpp"

namespace vulformer::bytes {
namespace {

template <class T, std::size_t Width>
T load(std::span<const std::uint8_t, Width> input) noexcept {
  T result = 0;
  for (std::size_t index = 0; index < Width; ++index)
    result |= static_cast<T>(input[index]) << (index * 8U);
  return result;
}

template <class T, std::size_t Width>
checked::Result<T> try_load(std::span<const std::uint8_t> input) noexcept {
  if (input.size() < Width)
    return checked::Result<T>::failure();
  return checked::Result<T>::success(
      load<T>(std::span<const std::uint8_t, Width>(input.data(), Width)));
}

} // namespace

checked::Result<std::uint16_t>
try_load_little_u16(std::span<const std::uint8_t> input) noexcept {
  return try_load<std::uint16_t, 2>(input);
}

checked::Result<std::uint32_t>
try_load_little_u32(std::span<const std::uint8_t> input) noexcept {
  return try_load<std::uint32_t, 4>(input);
}

checked::Result<std::uint64_t>
try_load_little_u64(std::span<const std::uint8_t> input) noexcept {
  return try_load<std::uint64_t, 8>(input);
}

std::uint16_t load_little_u16(std::span<const std::uint8_t, 2> input) noexcept {
  return load<std::uint16_t>(input);
}

std::uint32_t load_little_u32(std::span<const std::uint8_t, 4> input) noexcept {
  return load<std::uint32_t>(input);
}

std::uint64_t load_little_u64(std::span<const std::uint8_t, 8> input) noexcept {
  return load<std::uint64_t>(input);
}

void store_little_u32(std::uint32_t value,
                      std::span<std::uint8_t, 4> output) noexcept {
  for (std::size_t index = 0; index < output.size(); ++index)
    output[index] = static_cast<std::uint8_t>(value >> (index * 8U));
}

void store_little_u64(std::uint64_t value,
                      std::span<std::uint8_t, 8> output) noexcept {
  for (std::size_t index = 0; index < output.size(); ++index)
    output[index] = static_cast<std::uint8_t>(value >> (index * 8U));
}

} // namespace vulformer::bytes
