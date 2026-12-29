#pragma once

#include "execution/placement/local_device_inventory.hpp"
#include "tensor_handle.hpp"

#include <cstddef>
#include <cstdint>

namespace vulformer {

class VulkanRuntime;

enum class LocalPeerTransferDisposition {
  DeviceGroupQueryUnavailable,
  DifferentPhysicalDeviceGroups,
  SeparateLogicalDeviceOwners,
};

struct LocalPeerTransferCapability {
  bool same_physical_device_group = false;
  // Current local runtimes own distinct logical devices and allocations;
  // membership alone cannot authorize importing one runtime's buffer.
  bool direct_transfer_available = false;
  LocalPeerTransferDisposition disposition =
      LocalPeerTransferDisposition::DeviceGroupQueryUnavailable;
};

// Probe the actual Vulkan device-group membership of the selected pair.
// Host staging remains authoritative unless a later group-enabled runtime
// proves import, ownership, synchronization and delivery end to end.
LocalPeerTransferCapability probe_local_peer_transfer(
    const VulkanRuntime &source, const VulkanRuntime &destination);

struct LocalActivationTransferIdentity {
  std::uint64_t request = 0;
  std::uint64_t epoch = 0;
  std::uint64_t operation = 0;
  std::size_t first_row = 0;
  std::size_t rows = 0;
  std::size_t width = 0;
};

struct LocalActivationTransferObservation {
  LocalActivationTransferIdentity identity;
  LocalDeviceHandle source_device;
  LocalDeviceHandle destination_device;
  std::size_t logical_bytes = 0;
  std::size_t physical_operations = 0;
  std::size_t physical_bytes = 0;
  // Host monotonic clock around each complete prepared copy, including
  // queue/fence settlement. These are observed elapsed costs, not PCIe-only
  // bandwidth or a promise about a later transfer of different size.
  std::uint64_t download_elapsed_ns = 0;
  std::uint64_t upload_elapsed_ns = 0;
};

// Synchronous M21.2A primitive. Both copies use the existing prepared Vulkan
// transfer owner and independently settle on their own runtime before the
// caller can reuse the host bank. The caller retains all three tensor owners.
LocalActivationTransferObservation execute_local_host_staged_activation(
    const LocalDeviceInventory &inventory, LocalDeviceHandle source_device,
    LocalDeviceHandle destination_device, const TensorHandle &source,
    const TensorHandle &host_bank, const TensorHandle &destination,
    std::size_t source_offset_bytes, std::size_t destination_offset_bytes,
    LocalActivationTransferIdentity identity);

} // namespace vulformer
