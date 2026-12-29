#pragma once

#include "core/checked/checked.hpp"
#include "io/file/file_io.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace vulformer {

struct HostMemory {
  std::optional<std::uint64_t> total, available, process_resident;
};

inline std::optional<std::uint64_t> proc_memory_field_bytes(
    std::string_view remaining, std::string_view field) {
  while (!remaining.empty()) {
    const auto end = remaining.find('\n');
    auto line = remaining.substr(0, end);
    if (line.starts_with(field)) {
      line.remove_prefix(field.size());
      const auto begin = line.find_first_not_of(" \t");
      if (begin == std::string_view::npos)
        return std::nullopt;
      line.remove_prefix(begin);
      std::uint64_t kib = 0;
      const auto parsed = std::from_chars(line.data(), line.data() + line.size(), kib);
      if (parsed.ec != std::errc{})
        return std::nullopt;
      auto unit = std::string_view(parsed.ptr, line.data() + line.size());
      const auto unit_begin = unit.find_first_not_of(" \t");
      if (unit_begin == std::string_view::npos || unit.substr(unit_begin) != "kB")
        return std::nullopt;
      constexpr std::uint64_t bytes_per_proc_memory_kib = 1024;
      const auto bytes = checked::try_multiply(kib, bytes_per_proc_memory_kib);
      return bytes ? std::optional(bytes.value()) : std::nullopt;
    }
    if (end == std::string_view::npos)
      break;
    remaining.remove_prefix(end + 1);
  }
  return std::nullopt;
}

inline HostMemory host_memory_usage() {
  HostMemory result;
  if (const auto contents = file_io::read_binary_to_eof_checked("/proc/meminfo")) {
    result.total = proc_memory_field_bytes(contents.value(), "MemTotal:");
    result.available = proc_memory_field_bytes(contents.value(), "MemAvailable:");
  }
  if (const auto contents = file_io::read_binary_to_eof_checked("/proc/self/status"))
    result.process_resident = proc_memory_field_bytes(contents.value(), "VmRSS:");
  return result;
}

inline constexpr std::uint64_t ram_mib = 1024 * 1024;

inline std::optional<std::int64_t> parse_ram_limit(std::string_view text) {
  std::int64_t value = 0;
  const auto end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value);
  constexpr auto maximum = static_cast<std::int64_t>(
      std::numeric_limits<std::uint64_t>::max() / ram_mib);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value == 0 ||
      value < -maximum || value > maximum)
    return std::nullopt;
  return value;
}

// Internal zero means automatic. Explicit nonzero limits bypass both clamps.
inline constexpr std::uint64_t automatic_ram_reserve(std::uint64_t total) {
  return std::clamp(total / 4, 2048 * ram_mib, 8192 * ram_mib);
}

static_assert(automatic_ram_reserve(4096 * ram_mib) == 2048 * ram_mib);
static_assert(automatic_ram_reserve(16384 * ram_mib) == 4096 * ram_mib);
static_assert(automatic_ram_reserve(65536 * ram_mib) == 8192 * ram_mib);

// Sample at admission only. Running generations keep their existing rights.
inline const char *ram_admission_error(std::int64_t mib) {
#ifndef __linux__
  if (!mib)
    return nullptr;
#endif
  const bool reserve = mib <= 0;
  const auto contents = file_io::read_binary_to_eof_checked(
      reserve ? "/proc/meminfo" : "/proc/self/status");
  constexpr auto unavailable = "--max-ram-mib: required Linux memory information is unavailable";
  if (!contents)
    return unavailable;
  const auto bytes = proc_memory_field_bytes(
      contents.value(), reserve ? "MemAvailable:" : "VmRSS:");
  if (!bytes)
    return unavailable;
  auto limit = static_cast<std::uint64_t>(reserve ? -mib : mib) * ram_mib;
  if (!mib) {
    const auto total = proc_memory_field_bytes(contents.value(), "MemTotal:");
    if (!total || !*total)
      return unavailable;
    limit = automatic_ram_reserve(*total);
  }
  if (reserve ? *bytes > limit : *bytes < limit)
    return nullptr;
  return reserve ? "--max-ram-mib: available system RAM is at or below the reserve"
                 : "--max-ram-mib: process resident memory has reached the limit";
}

} // namespace vulformer
