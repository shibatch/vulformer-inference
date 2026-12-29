#pragma once

#include <vulformer/vulformer.h>

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::application {

struct CpuPlacementRange {
  vulformer_placement_target_kind kind = VULFORMER_PLACEMENT_LAYER_RANGE;
  std::uint64_t layer_begin = 0;
  std::uint64_t layer_end = 0;
  std::uint64_t expert_begin = 0;
  std::uint64_t expert_end = 0;
  std::uint64_t sequence = 0;
};

struct GpuPlacementRange {
  CpuPlacementRange range;
  std::string device_id;
};

struct GpuMemoryLimit {
  std::string_view device_id;
  std::uint64_t bytes = 0;
};

inline bool is_explicit_vulkan_selector(std::string_view device) noexcept {
  return device.starts_with("dvulkan:") ||
         device.starts_with("ivulkan:") ||
         device.starts_with("ovulkan:");
}

inline bool is_vulkan_selector(std::string_view device) noexcept {
  return device.starts_with("vulkan:") ||
         is_explicit_vulkan_selector(device);
}

// Views borrow the original argv value. A list names GPU primary/peers;
// CPU stays a standalone selection. Native loading resolves exact devices.
inline std::optional<std::vector<std::string_view>>
parse_device_list(std::string_view text) {
  const bool multiple = text.find(',') != std::string_view::npos;
  std::vector<std::string_view> devices;
  for (;;) {
    const auto separator = text.find(',');
    const auto device = text.substr(0, separator);
    if (device.empty() || (multiple && !is_explicit_vulkan_selector(device)))
      return std::nullopt;
    devices.push_back(device);
    if (separator == std::string_view::npos)
      return devices;
    text.remove_prefix(separator + 1);
  }
}

// CLI spelling is shared by the inference and Web Chat applications. The
// native model loader remains the authority for model-specific range validity.
inline std::optional<CpuPlacementRange>
parse_cpu_placement(std::string_view text, bool expert) {
  std::uint64_t parts[3]{};
  // A layer count is the prefix [0, N); expert placement still requires its
  // explicit layer and expert interval. Native loading checks model bounds.
  const bool prefix_count = !expert && text.find(':') == std::string_view::npos;
  const std::size_t expected = expert ? 3 : (prefix_count ? 1 : 2);
  for (std::size_t index = 0; index < expected; ++index) {
    const auto separator = text.find(':');
    const auto field = text.substr(0, separator);
    if (field.empty() || field.front() == '-')
      return std::nullopt;
    const auto parsed = std::from_chars(
        field.data(), field.data() + field.size(), parts[index]);
    if (parsed.ec != std::errc{} || parsed.ptr != field.data() + field.size())
      return std::nullopt;
    if (index + 1 == expected) {
      if (separator != std::string_view::npos)
        return std::nullopt;
    } else {
      if (separator == std::string_view::npos)
        return std::nullopt;
      text.remove_prefix(separator + 1);
    }
  }
  CpuPlacementRange result;
  if (expert) {
    if (parts[0] == std::numeric_limits<std::uint64_t>::max() ||
        parts[1] >= parts[2])
      return std::nullopt;
    result.kind = VULFORMER_PLACEMENT_EXPERT_RANGE;
    result.layer_begin = parts[0];
    result.layer_end = parts[0] + 1;
    result.expert_begin = parts[1];
    result.expert_end = parts[2];
  } else {
    if (prefix_count) {
      parts[1] = parts[0];
      parts[0] = 0;
    }
    if (parts[0] >= parts[1])
      return std::nullopt;
    result.layer_begin = parts[0];
    result.layer_end = parts[1];
  }
  return result;
}

// A range and exact GPU selector are separated by '@' because Vulkan device
// selectors themselves contain ':'. Model-specific validity remains native.
inline std::optional<GpuPlacementRange>
parse_gpu_placement(std::string_view text, bool expert) {
  const auto separator = text.find('@');
  if (separator == std::string_view::npos ||
      text.find('@', separator + 1) != std::string_view::npos)
    return std::nullopt;
  const auto range = parse_cpu_placement(text.substr(0, separator), expert);
  const auto device = text.substr(separator + 1);
  const auto digits =
      device.starts_with("vulkan:")    ? device.substr(sizeof("vulkan:") - 1)
      : device.starts_with("dvulkan:") ? device.substr(sizeof("dvulkan:") - 1)
      : device.starts_with("ivulkan:") ? device.substr(sizeof("ivulkan:") - 1)
      : device.starts_with("ovulkan:") ? device.substr(sizeof("ovulkan:") - 1)
                                        : std::string_view{};
  if (!range || digits.empty())
    return std::nullopt;
  std::uint64_t index = 0;
  const auto parsed =
      std::from_chars(digits.data(), digits.data() + digits.size(), index);
  if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size())
    return std::nullopt;
  return GpuPlacementRange{*range, std::string(device)};
}

inline vulformer_tensor_placement_rule
cpu_placement_rule(const CpuPlacementRange &placement,
                   std::size_t cpu_device_selection_index) {
  vulformer_tensor_placement_rule rule{};
  vulformer_tensor_placement_rule_init(&rule);
  rule.target_kind = placement.kind;
  rule.layer_begin = placement.layer_begin;
  rule.layer_end = placement.layer_end;
  rule.expert_begin = placement.expert_begin;
  rule.expert_end = placement.expert_end;
  rule.device_selection_index = cpu_device_selection_index;
  return rule;
}

} // namespace vulformer::application
