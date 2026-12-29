#pragma once

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace vulformer {

// Keep every device's prepared ranges private until the entire growth fits.
// A refusal destroys the earlier grants before returning to the coordinator.
// The caller selects the devices and supplies each device's existing
// allocator. This operation publishes neither slots nor resource readiness.
template <class DeviceGrant, class TryClaim>
std::optional<std::vector<DeviceGrant>>
try_stage_execution_slot_devices(std::size_t device_count,
                                 TryClaim &&try_claim) {
  std::vector<DeviceGrant> grants;
  grants.reserve(device_count);
  for (std::size_t index = 0; index < device_count; ++index) {
    auto grant = try_claim(index);
    if (!grant)
      return std::nullopt;
    grants.push_back(std::move(*grant));
  }
  return grants;
}

} // namespace vulformer
