#pragma once

#include <vulformer/vulformer.h>

#ifdef VULFORMER_ENABLE_VULKAN
#include "vulkan_runtime.hpp"
#endif

#include <algorithm>
#include <ostream>
#include <string>
#include <string_view>

namespace vulformer::application {

inline void print_vulkan_device_help(std::ostream &output) {
#ifdef VULFORMER_ENABLE_VULKAN
  std::size_t count = 0;
  if (vulformer_device_count(&count).code != VULFORMER_STATUS_OK) {
    output << "Available Vulkan devices: discovery unavailable\n";
    return;
  }
  const auto snapshots = discover_vulkan_physical_devices();
  std::size_t discrete_ordinal = 0;
  std::size_t integrated_ordinal = 0;
  std::size_t other_ordinal = 0;
  bool found = false;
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
    if (!found)
      output << "Available Vulkan devices:\n";
    found = true;
    output << "  ";
    if (snapshot->device_class == VulkanPhysicalDeviceClass::Discrete)
      output << "dvulkan:" << discrete_ordinal++;
    else if (snapshot->device_class == VulkanPhysicalDeviceClass::Integrated)
      output << "ivulkan:" << integrated_ordinal++;
    else
      output << "ovulkan:" << other_ordinal++;
    output << "  " << std::string_view(info.name.data, info.name.size)
           << " [physical:" << snapshot->physical_device_index << ']';
    if (snapshot->device_class == VulkanPhysicalDeviceClass::Integrated)
      output << " [integrated]";
    output << '\n';
  }
  if (!found)
    output << "Available Vulkan devices: none\n";
#else
  output << "Available Vulkan devices: Vulkan is disabled in this build\n";
#endif
}

} // namespace vulformer::application
