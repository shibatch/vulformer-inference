#pragma once

#include <vulformer/vulformer.h>

#ifdef VULFORMER_ENABLE_VULKAN
#include "vulkan_runtime.hpp"
#endif

#include <algorithm>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::application {

struct VulkanDeviceChoice {
  std::string selector, name;
  std::size_t physical_index;
  bool integrated;
};

// Keep the CLI and local catalog on the same enumeration and selector order.
inline std::optional<std::vector<VulkanDeviceChoice>> vulkan_device_choices() {
  std::vector<VulkanDeviceChoice> choices;
#ifdef VULFORMER_ENABLE_VULKAN
  std::size_t count = 0;
  if (vulformer_device_count(&count).code != VULFORMER_STATUS_OK)
    return std::nullopt;
  const auto snapshots = discover_vulkan_physical_devices();
  std::size_t discrete_ordinal = 0;
  std::size_t integrated_ordinal = 0;
  std::size_t other_ordinal = 0;
  for (std::size_t index = 0; index < count; ++index) {
    vulformer_device_info info{};
    info.struct_size = sizeof(info);
    info.api_version = VULFORMER_API_VERSION;
    if (vulformer_device_get_info(index, &info).code != VULFORMER_STATUS_OK ||
        info.kind != VULFORMER_DEVICE_VULKAN)
      continue;
    const std::string id(info.device_id.data, info.device_id.size);
    const auto snapshot = std::find_if(
        snapshots.begin(), snapshots.end(), [&](const auto &candidate) {
          return id ==
                 "vulkan:" + std::to_string(candidate.physical_device_index);
        });
    if (snapshot == snapshots.end())
      continue;
    const bool integrated =
        snapshot->device_class == VulkanPhysicalDeviceClass::Integrated;
    auto selector =
        snapshot->device_class == VulkanPhysicalDeviceClass::Discrete
            ? "dvulkan:" + std::to_string(discrete_ordinal++)
        : integrated ? "ivulkan:" + std::to_string(integrated_ordinal++)
                     : "ovulkan:" + std::to_string(other_ordinal++);
    choices.push_back({std::move(selector),
                       std::string(info.name.data, info.name.size),
                       snapshot->physical_device_index, integrated});
  }
#endif
  return choices;
}

inline void print_vulkan_device_help(std::ostream &output) {
#ifdef VULFORMER_ENABLE_VULKAN
  const auto choices = vulkan_device_choices();
  if (!choices) {
    output << "Available Vulkan devices: discovery unavailable\n";
    return;
  }
  if (choices->empty()) {
    output << "Available Vulkan devices: none\n";
    return;
  }
  output << "Available Vulkan devices:\n";
  for (const auto &choice : *choices) {
    output << "  " << choice.selector << "  " << choice.name
           << " [physical:" << choice.physical_index << ']';
    if (choice.integrated)
      output << " [integrated]";
    output << '\n';
  }
#else
  output << "Available Vulkan devices: Vulkan is disabled in this build\n";
#endif
}

} // namespace vulformer::application
