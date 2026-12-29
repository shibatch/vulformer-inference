#include "execution/placement/local_device_inventory.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {
std::atomic<std::uint64_t> next_inventory_generation{1};

std::uint64_t allocate_inventory_generation() {
  auto current = next_inventory_generation.load(std::memory_order_relaxed);
  for (;;) {
    if (current == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("local device inventory generation exhausted");
    if (next_inventory_generation.compare_exchange_weak(
            current, current + 1, std::memory_order_relaxed))
      return current;
  }
}
} // namespace

LocalDeviceInventory::LocalDeviceInventory(
    std::vector<LocalDeviceDescriptor> devices)
    : devices_(std::move(devices)),
      generation_(allocate_inventory_generation()) {
  if (devices_.empty() || devices_[0].kind != LocalDeviceKind::Cpu ||
      devices_[0].id != "cpu")
    throw std::invalid_argument("local device inventory has no CPU authority");
  for (std::size_t index = 0; index < devices_.size(); ++index) {
    const auto &device = devices_[index];
    if (device.id.empty() || device.name.empty() ||
        !device.memory_capacity_bytes || !device.capability_bits ||
        (index > 0 && device.kind != LocalDeviceKind::Vulkan))
      throw std::invalid_argument("local device inventory entry is invalid");
    if (std::find_if(devices_.begin(), devices_.begin() + index,
                     [&](const auto &earlier) {
                       return earlier.id == device.id;
                     }) != devices_.begin() + index)
      throw std::invalid_argument("local device inventory duplicates a device");
  }
}

LocalDeviceHandle
LocalDeviceInventory::select(std::string_view canonical_id) const {
  const auto found =
      std::find_if(devices_.begin(), devices_.end(), [&](const auto &device) {
        return device.id == canonical_id;
      });
  if (found == devices_.end())
    throw std::invalid_argument("selected local device is unavailable");
  return {generation_, static_cast<std::size_t>(found - devices_.begin())};
}

const LocalDeviceDescriptor &
LocalDeviceInventory::device(LocalDeviceHandle handle) const {
  if (handle.generation != generation_ || handle.index >= devices_.size())
    throw std::invalid_argument("local device handle is stale or foreign");
  return devices_[handle.index];
}

void LocalDeviceInventory::require(LocalDeviceHandle handle,
                                   std::string_view canonical_id) const {
  if (device(handle).id != canonical_id)
    throw std::invalid_argument(
        "local device handle belongs to another device");
}

} // namespace vulformer
