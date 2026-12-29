#include "execution/architectures/paged_transformer/common/local_host_staged_activation_transfer.hpp"

#include "core/checked/checked.hpp"
#include "execution/vulkan_provider/prepared_vulkan_transfer.hpp"
#include "vulkan_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vulformer {

LocalPeerTransferCapability probe_local_peer_transfer(
    const VulkanRuntime &source, const VulkanRuntime &destination) {
  if (source.place() == destination.place())
    throw std::invalid_argument("local peer transfer requires distinct GPUs");
  const auto instance = static_cast<VkInstance>(source.instance());
  auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDeviceGroups>(
      vkGetInstanceProcAddr(instance, "vkEnumeratePhysicalDeviceGroups"));
  if (!enumerate)
    enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDeviceGroups>(
        vkGetInstanceProcAddr(instance,
                              "vkEnumeratePhysicalDeviceGroupsKHR"));
  if (!enumerate)
    return {};
  const auto source_index = source.place().device_id;
  const auto destination_index = destination.place().device_id;
  const auto devices = source.instance().enumeratePhysicalDevices();
  if (source_index < 0 || destination_index < 0 ||
      static_cast<std::size_t>(source_index) >= devices.size() ||
      static_cast<std::size_t>(destination_index) >= devices.size() ||
      devices[source_index] != source.physical_device())
    return {};
  std::uint32_t count = 0;
  if (enumerate(instance, &count, nullptr) != VK_SUCCESS)
    return {};
  std::vector<VkPhysicalDeviceGroupProperties> groups(count);
  for (auto &group : groups)
    group.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
  if (enumerate(instance, &count, groups.data()) != VK_SUCCESS)
    return {};
  for (const auto &group : groups) {
    bool has_source = false;
    bool has_destination = false;
    for (std::uint32_t index = 0; index < group.physicalDeviceCount; ++index) {
      has_source |= group.physicalDevices[index] ==
                    static_cast<VkPhysicalDevice>(devices[source_index]);
      has_destination |= group.physicalDevices[index] ==
                         static_cast<VkPhysicalDevice>(
                             devices[destination_index]);
    }
    if (has_source && has_destination)
      return {true, false,
              LocalPeerTransferDisposition::SeparateLogicalDeviceOwners};
  }
  return {false, false,
          LocalPeerTransferDisposition::DifferentPhysicalDeviceGroups};
}

namespace {

void require_device(const LocalDeviceInventory &inventory,
                    LocalDeviceHandle selected, const TensorHandle &handle) {
  const auto &device = inventory.device(selected);
  if (device.kind != LocalDeviceKind::Vulkan || !handle.is_valid() ||
      !handle.storage()->is_vulkan_storage())
    throw std::invalid_argument("local activation device is invalid");
  const auto &runtime = handle.storage()->vulkan_buffer().runtime();
  if (!runtime || handle.place() != runtime->place() ||
      device.id != "vulkan:" + std::to_string(runtime->place().device_id))
    throw std::invalid_argument("local activation runtime differs from plan");
}

PhysicalMemoryKind memory_kind(TensorMemoryKind kind) {
  switch (kind) {
  case TensorMemoryKind::GpuDeviceLocal:
    return PhysicalMemoryKind::DeviceLocal;
  case TensorMemoryKind::GpuHostVisible:
    return PhysicalMemoryKind::DeviceHostVisible;
  case TensorMemoryKind::GpuStaging:
    return PhysicalMemoryKind::DeviceStaging;
  default:
    throw std::invalid_argument("local activation endpoint is not Vulkan");
  }
}

void execute_copy(PreparedVulkanTransferRequest request,
                  std::uint64_t operation) {
  auto transfer = PreparedVulkanTransfer::prepare(std::move(request));
  if (transfer.execute() != PreparedVulkanTransferOutcome::Success)
    throw std::runtime_error("local activation transfer was cancelled");
  auto completion = transfer.take_completion();
  if (completion.operation_identity() != operation)
    throw std::logic_error("local activation completion identity differs");
  completion.acknowledge();
}

} // namespace

LocalActivationTransferObservation execute_local_host_staged_activation(
    const LocalDeviceInventory &inventory, LocalDeviceHandle source_device,
    LocalDeviceHandle destination_device, const TensorHandle &source,
    const TensorHandle &host_bank, const TensorHandle &destination,
    std::size_t source_offset_bytes, std::size_t destination_offset_bytes,
    LocalActivationTransferIdentity identity) {
  require_device(inventory, source_device, source);
  require_device(inventory, destination_device, destination);
  if (source_device == destination_device || !host_bank.is_valid() ||
      !host_bank.storage()->is_host_storage() ||
      !host_bank.storage()->is_host_writable() ||
      source.desc().dtype != TensorDType::Float32 ||
      host_bank.desc().dtype != TensorDType::Float32 ||
      destination.desc().dtype != TensorDType::Float32 || !identity.request ||
      !identity.epoch || !identity.operation ||
      identity.operation == std::numeric_limits<std::uint64_t>::max() ||
      !identity.rows || !identity.width)
    throw std::invalid_argument("local activation transfer shape is invalid");
  const auto elements = checked::try_multiply(identity.rows, identity.width);
  const auto bytes =
      elements ? checked::try_multiply(elements.value(), sizeof(float))
               : checked::Result<std::size_t>::failure();
  const auto physical_bytes =
      bytes ? checked::try_multiply(bytes.value(), std::size_t{2})
            : checked::Result<std::size_t>::failure();
  if (!physical_bytes || source_offset_bytes > source.accessible_size_bytes() ||
      bytes.value() > source.accessible_size_bytes() - source_offset_bytes ||
      destination_offset_bytes > destination.accessible_size_bytes() ||
      bytes.value() >
          destination.accessible_size_bytes() - destination_offset_bytes ||
      bytes.value() > host_bank.accessible_size_bytes())
    throw std::length_error("local activation transfer exceeds a bank");
  const auto host_memory =
      host_bank.memory_kind() == TensorMemoryKind::HostPinned
          ? PhysicalMemoryKind::HostPinned
          : PhysicalMemoryKind::HostPageable;

  PreparedVulkanTransferRequest download;
  download.bridge.contract = {PhysicalBridgeKind::DeviceToHost,
                              ServingExecutionDomain::Device,
                              source.place(),
                              memory_kind(source.memory_kind()),
                              ServingExecutionDomain::Cpu,
                              host_bank.place(),
                              host_memory};
  download.bridge.source = make_exact_physical_storage_range(
      source, source_offset_bytes, bytes.value());
  download.bridge.destination =
      make_exact_physical_storage_range(host_bank, 0, bytes.value());
  download.source_storage = source.storage();
  download.destination_storage = host_bank.storage();
  download.semantic_identity = identity.request;
  download.operation_identity = identity.operation;
  const auto download_begin = std::chrono::steady_clock::now();
  execute_copy(std::move(download), identity.operation);
  const auto download_end = std::chrono::steady_clock::now();

  PreparedVulkanTransferRequest upload;
  upload.bridge.contract = {PhysicalBridgeKind::HostToDevice,
                            ServingExecutionDomain::Cpu,
                            host_bank.place(),
                            host_memory,
                            ServingExecutionDomain::Device,
                            destination.place(),
                            memory_kind(destination.memory_kind())};
  upload.bridge.source =
      make_exact_physical_storage_range(host_bank, 0, bytes.value());
  upload.bridge.destination = make_exact_physical_storage_range(
      destination, destination_offset_bytes, bytes.value());
  upload.source_storage = host_bank.storage();
  upload.destination_storage = destination.storage();
  upload.semantic_identity = identity.request;
  upload.operation_identity = identity.operation + 1;
  const auto upload_begin = std::chrono::steady_clock::now();
  execute_copy(std::move(upload), identity.operation + 1);
  const auto upload_end = std::chrono::steady_clock::now();
  const auto elapsed_ns = [](auto begin, auto end) {
    return std::max<std::uint64_t>(
        1, std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin)
               .count());
  };
  return {identity,
          source_device,
          destination_device,
          bytes.value(),
          2,
          physical_bytes.value(),
          elapsed_ns(download_begin, download_end),
          elapsed_ns(upload_begin, upload_end)};
}

} // namespace vulformer
