#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "core/checked/checked.hpp"

#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/vulkan_provider/prepared_vulkan_transfer.hpp"
#include "execution/vulkan_provider/vulkan_timing.hpp"
#include "vulkan_dispatch.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {

std::atomic_size_t live_prepared_resources{0};
std::atomic_size_t live_completion_authorities{0};

bool same_owner(const std::shared_ptr<void> &left,
                const std::shared_ptr<TensorStorage> &right) noexcept {
  return !left.owner_before(right) && !right.owner_before(left);
}

PhysicalMemoryKind physical_memory_kind(TensorMemoryKind kind) {
  switch (kind) {
  case TensorMemoryKind::HostPageable:
    return PhysicalMemoryKind::HostPageable;
  case TensorMemoryKind::HostPinned:
    return PhysicalMemoryKind::HostPinned;
  case TensorMemoryKind::GpuDeviceLocal:
    return PhysicalMemoryKind::DeviceLocal;
  case TensorMemoryKind::GpuHostVisible:
    return PhysicalMemoryKind::DeviceHostVisible;
  case TensorMemoryKind::GpuStaging:
    return PhysicalMemoryKind::DeviceStaging;
  }
  throw std::invalid_argument("invalid tensor memory kind for transfer");
}

bool has_all(vk::MemoryPropertyFlags value,
             vk::MemoryPropertyFlags required) noexcept {
  return (value & required) == required;
}

bool has_all(vk::BufferUsageFlags value,
             vk::BufferUsageFlags required) noexcept {
  return (value & required) == required;
}

[[noreturn]] void
admitted_transfer_fault(const vulformer::SourceLocation location =
                            vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("prepared Vulkan transfer", location);
}

// D2H owns the dependency that makes every preceding device write visible to
// its transfer read. The source is intentionally generic: a bridge slice can
// be produced by a shader, a scatter copy, or another architecture-owned
// device command. Keeping this conservative dependency at the actual consumer
// avoids a trailing transfer-stage barrier on every copy-free producer.
// The execution dependency also orders a preceding Context upload's staging
// read before a following Query download overwrites the same bytes.
void encode_device_to_host_dependency(vk::CommandBuffer command) {
  const vk::MemoryBarrier producer_to_copy(vk::AccessFlagBits::eMemoryWrite,
                                           vk::AccessFlagBits::eTransferRead);
  command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                          vk::PipelineStageFlagBits::eTransfer, {},
                          producer_to_copy, {}, {});
}

} // namespace

namespace {

enum class ContiguousBatchState {
  Available,
  Prepared,
  Submitted,
  Completed,
  Cancelled
};

struct PreparedVulkanTransferBatchSegment {
  std::size_t device_offset = 0;
  std::size_t staging_offset = 0;
  std::size_t bytes = 0;
};

} // namespace

// Owns one actual Vulkan copy/fence while member transfers retain only their
// exact host publication and cancellation responsibilities.
struct PreparedVulkanContiguousBatchResources {
  std::shared_ptr<VulkanRuntime> runtime;
  VulkanDeviceBuffer device_buffer;
  VulkanDeviceBuffer staging_buffer;
  VulkanCommandBufferLease command_buffer;
  VulkanFenceLease fence;
  PreparedVulkanCopyTiming device_timing;
  PreparedVulkanContiguousBatchObservation observation;
  std::vector<PreparedVulkanTransferBatchSegment> segments;
  std::vector<vk::BufferCopy> copy_regions;
  std::vector<vk::MappedMemoryRange> flush_ranges;
  VulkanQueueSubmissionIdentity queue_submission;
  PreparedVulkanContiguousBatchTestControl *test_control = nullptr;
  ContiguousBatchState state = ContiguousBatchState::Available;
  std::size_t active_transfers = 0;
  bool host_to_device = false;
  bool mapped_device_local = false;

  ~PreparedVulkanContiguousBatchResources() {
    if (state == ContiguousBatchState::Prepared) {
      if (device_timing)
        device_timing.cancel_before_submission();
      state = ContiguousBatchState::Cancelled;
    } else if (state == ContiguousBatchState::Submitted) {
      admitted_transfer_fault();
    }
  }
};

// Retains ranges, staging and queries through exact copy settlement. Independent
// copies own leases; covering-only members retain the parent's queue prefix.
struct VulkanTransferCompletion::Resources {
  PreparedVulkanTransferRequest request;
  std::shared_ptr<VulkanRuntime> runtime;
  VulkanDeviceBuffer device_buffer;
  VulkanDeviceBuffer staging_buffer;
  VulkanCommandBufferLease command_buffer;
  VulkanFenceLease fence;
  PreparedVulkanCopyTiming device_timing;
  VulkanQueueSubmissionIdentity queue_submission;
  std::shared_ptr<PreparedVulkanContiguousBatchResources> contiguous_batch;
  std::atomic<PreparedVulkanTransferState> state{
      PreparedVulkanTransferState::Unsubmitted};
  bool host_to_device = false;
  bool staged = false;

  explicit Resources(PreparedVulkanTransferRequest value)
      : request(std::move(value)) {
    live_prepared_resources.fetch_add(1, std::memory_order_relaxed);
  }
  ~Resources() {
    live_prepared_resources.fetch_sub(1, std::memory_order_relaxed);
  }
};

PreparedVulkanTransferBatchCandidate::PreparedVulkanTransferBatchCandidate(
    std::shared_ptr<PreparedVulkanContiguousBatchResources> resources) noexcept
    : resources_(std::move(resources)) {}

PreparedVulkanTransferBatchCandidate
PreparedVulkanTransferBatchCandidate::prepare(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t maximum_regions) {
  if (!runtime || maximum_regions == 0)
    throw std::invalid_argument("invalid exact Vulkan batch candidate");
  auto resources = std::make_shared<PreparedVulkanContiguousBatchResources>();
  resources->runtime = std::move(runtime);
  resources->segments.reserve(maximum_regions);
  resources->copy_regions.reserve(maximum_regions);
  resources->command_buffer = resources->runtime->acquire_command_buffer();
  resources->fence = resources->runtime->acquire_fence();
  return PreparedVulkanTransferBatchCandidate(std::move(resources));
}

PreparedVulkanTransferBatchCandidate
PreparedVulkanTransferBatchCandidate::prepare_mapped(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t maximum_regions) {
  if (!runtime || maximum_regions == 0)
    throw std::invalid_argument("invalid mapped Vulkan batch candidate");
  auto resources = std::make_shared<PreparedVulkanContiguousBatchResources>();
  resources->runtime = std::move(runtime);
  resources->segments.reserve(maximum_regions);
  resources->flush_ranges.reserve(maximum_regions);
  resources->mapped_device_local = true;
  return PreparedVulkanTransferBatchCandidate(std::move(resources));
}

bool PreparedVulkanTransferBatchCandidate::recycle() noexcept {
  if (!resources_ || resources_.use_count() != 1)
    admitted_transfer_fault();
  auto &resources = *resources_;
  const bool used = resources.state != ContiguousBatchState::Available;
  if (used && resources.state != ContiguousBatchState::Completed &&
      resources.state != ContiguousBatchState::Cancelled)
    admitted_transfer_fault();
  resources.device_buffer = {};
  resources.staging_buffer = {};
  resources.device_timing = {};
  resources.observation = {};
  resources.segments.clear();
  resources.copy_regions.clear();
  resources.flush_ranges.clear();
  resources.queue_submission = {};
  resources.test_control = nullptr;
  resources.active_transfers = 0;
  resources.host_to_device = false;
  resources.state = ContiguousBatchState::Available;
  return used;
}

PhysicalStorageRange
make_exact_physical_storage_range(const TensorHandle &handle,
                                  std::size_t relative_offset_bytes,
                                  std::size_t size_bytes) {
  if (!handle.is_valid() || size_bytes == 0 ||
      relative_offset_bytes > handle.accessible_size_bytes() ||
      size_bytes > handle.accessible_size_bytes() - relative_offset_bytes) {
    std::fprintf(stderr,
                 "invalid tensor transfer range: valid=%d offset=%zu "
                 "size=%zu accessible=%zu\n",
                 static_cast<int>(handle.is_valid()), relative_offset_bytes,
                 size_bytes,
                 handle.is_valid() ? handle.accessible_size_bytes() : 0);
    throw std::invalid_argument("invalid tensor transfer range");
  }

  const auto storage_offset =
      checked::try_add(handle.offset_bytes(), relative_offset_bytes);
  if (!storage_offset)
    throw std::invalid_argument("invalid tensor transfer range");

  const auto storage = handle.storage();
  PhysicalStorageRange range;
  range.offset_bytes = storage_offset.value();
  range.size_bytes = size_bytes;
  range.storage_identity = storage->storage_identity();
  range.place = storage->place();
  range.memory_kind = physical_memory_kind(storage->memory_kind());
  if (storage->is_host_storage()) {
    const auto *base = static_cast<const TensorStorage &>(*storage).host_ptr();
    if (!base)
      throw std::invalid_argument("host transfer storage is not readable");
    range.owner = std::shared_ptr<void>(storage, const_cast<std::byte *>(base));
    range.host_data = const_cast<std::byte *>(base) + range.offset_bytes;
    range.kind = PhysicalStorageKind::Host;
  } else if (storage->is_vulkan_storage()) {
    range.owner = std::shared_ptr<void>(storage, storage.get());
    range.kind = PhysicalStorageKind::Device;
  } else {
    throw std::invalid_argument("unsupported tensor transfer storage");
  }
  range.validate(size_bytes);
  return range;
}

namespace {

constexpr auto kStandaloneStagingProperties =
    vk::MemoryPropertyFlagBits::eHostVisible |
    vk::MemoryPropertyFlagBits::eHostCoherent;

constexpr vk::BufferUsageFlagBits
standalone_staging_usage(bool host_to_device) noexcept {
  return host_to_device ? vk::BufferUsageFlagBits::eTransferSrc
                        : vk::BufferUsageFlagBits::eTransferDst;
}

void validate_bound_range(const PhysicalStorageRange &range,
                          const std::shared_ptr<TensorStorage> &storage,
                          bool destination) {
  if (!storage || !same_owner(range.owner, storage) ||
      range.storage_identity != storage->storage_identity() ||
      range.place != storage->place() ||
      range.memory_kind != physical_memory_kind(storage->memory_kind()) ||
      range.offset_bytes > storage->capacity_bytes() ||
      range.size_bytes > storage->capacity_bytes() - range.offset_bytes)
    throw std::invalid_argument(
        "physical transfer range is not bound to storage");

  if (storage->is_host_storage()) {
    const auto *base = static_cast<const TensorStorage &>(*storage).host_ptr();
    if (!base || range.kind != PhysicalStorageKind::Host ||
        range.owner.get() != base ||
        range.host_data != base + range.offset_bytes)
      throw std::invalid_argument("physical host transfer identity mismatch");
    if (destination && !storage->is_host_writable())
      throw std::invalid_argument("physical host destination is not writable");
  } else {
    if (!storage->is_vulkan_storage() ||
        range.kind != PhysicalStorageKind::Device || range.host_data ||
        range.owner.get() != storage.get())
      throw std::invalid_argument("physical device transfer identity mismatch");
    const auto &buffer = storage->vulkan_buffer();
    if (!buffer.is_valid() || buffer.storage_identity() == 0 ||
        buffer.place() != storage->place() ||
        range.offset_bytes > static_cast<std::size_t>(buffer.size()) ||
        range.size_bytes >
            static_cast<std::size_t>(buffer.size()) - range.offset_bytes)
      throw std::invalid_argument(
          "physical transfer range exceeds Vulkan storage");
  }
}

// A flush must not reach neighboring live rows in the shared mapped arena.
void validate_mapped_upload_range(const VulkanDeviceBuffer &buffer,
                                  std::size_t offset, std::size_t bytes) {
  const auto atom = static_cast<std::size_t>(std::max<std::uint64_t>(
      buffer.runtime()->capability_snapshot().non_coherent_atom_size, 1));
  if (!has_all(buffer.memory_properties(),
               vk::MemoryPropertyFlagBits::eHostCoherent) &&
      (offset % atom != 0 || bytes % atom != 0))
    throw std::invalid_argument(
        "mapped Vulkan upload range is not atom aligned");
}

void prepare_copy_timing(VulkanTransferCompletion::Resources &resources) {
  const auto size = resources.request.bridge.source.size_bytes;
  if (resources.staged && execution_diagnostic_timing_enabled()) {
    const auto operation = VulkanDeviceOperationIdentity{
        resources.host_to_device ? VulkanDeviceOperationKind::HostToDeviceCopy
                                 : VulkanDeviceOperationKind::DeviceToHostCopy,
        static_cast<std::uint32_t>(resources.request.bridge.contract.kind), 1};
    VulkanDeviceOperationDetail detail;
    detail.workload.rows = 1;
    if (resources.host_to_device)
      detail.workload.input_bytes = size;
    else
      detail.workload.output_bytes = size;
    detail.resource_identity = resources.request.semantic_identity;
    detail.semantic_role =
        static_cast<std::uint32_t>(resources.request.bridge.contract.kind);
    detail.cohort_members = 1;
    detail.copy_regions = 1;
    detail.transfer_bytes = size;
    detail.compute_to_transfer_barriers = resources.host_to_device ? 0 : 1;
    detail.first_source_storage_identity =
        resources.host_to_device ? resources.staging_buffer.storage_identity()
                                 : resources.device_buffer.storage_identity();
    detail.first_source_offset_bytes =
        resources.host_to_device ? resources.request.staging_offset_bytes
                                 : resources.request.bridge.source.offset_bytes;
    detail.first_destination_storage_identity =
        resources.host_to_device ? resources.device_buffer.storage_identity()
                                 : resources.staging_buffer.storage_identity();
    detail.first_destination_offset_bytes =
        resources.host_to_device
            ? resources.request.bridge.destination.offset_bytes
            : resources.request.staging_offset_bytes;
    detail.transfer_range_fingerprint = vulkan_transfer_range_fingerprint(
        0, detail.first_source_storage_identity,
        detail.first_source_offset_bytes,
        detail.first_destination_storage_identity,
        detail.first_destination_offset_bytes, size);
    if (prepare_vulkan_copy_timing(resources.runtime, operation,
                                   resources.runtime->next_command_generation(),
                                   resources.device_timing, detail) !=
        VulkanDispatchPrepareStatus::Prepared)
      throw std::length_error(
          "Vulkan copy timestamp query capacity is occupied");
  }
}

// One physical copy body serves standalone, composed and retained encodings.
// Host staging/publication and logical timestamps belong to their invocation.
void encode_copy_body(VulkanTransferCompletion::Resources &resources,
                      vk::CommandBuffer command) {
  if (!resources.staged) {
    // The CPU writes before queue submission; no device copy is recorded.
    const vk::MemoryBarrier host_to_consumer(vk::AccessFlagBits::eHostWrite,
                                             vk::AccessFlagBits::eMemoryRead);
    command.pipelineBarrier(vk::PipelineStageFlagBits::eHost,
                            vk::PipelineStageFlagBits::eAllCommands, {},
                            host_to_consumer, {}, {});
    return;
  }
  const auto &source = resources.request.bridge.source;
  const auto &destination = resources.request.bridge.destination;
  const vk::BufferCopy region(
      resources.host_to_device ? resources.request.staging_offset_bytes
                               : source.offset_bytes,
      resources.host_to_device ? destination.offset_bytes
                               : resources.request.staging_offset_bytes,
      source.size_bytes);
  if (!resources.host_to_device)
    encode_device_to_host_dependency(command);
  command.copyBuffer(
      resources.host_to_device ? resources.staging_buffer.buffer()
                               : resources.device_buffer.buffer(),
      resources.host_to_device ? resources.device_buffer.buffer()
                               : resources.staging_buffer.buffer(),
      1, &region);
}

void prepare_staged(VulkanTransferCompletion::Resources &resources,
                    vulformer::SourceLocation origin) {
  const auto size = resources.request.bridge.source.size_bytes;
  const auto usage = standalone_staging_usage(resources.host_to_device);
  if (resources.request.staging_storage) {
    const auto &storage = resources.request.staging_storage;
    if (storage->memory_kind() != TensorMemoryKind::GpuStaging ||
        !storage->is_vulkan_storage() ||
        resources.request.staging_offset_bytes > storage->capacity_bytes() ||
        size >
            storage->capacity_bytes() - resources.request.staging_offset_bytes)
      throw std::invalid_argument("prepared Vulkan staging slice is invalid");
    resources.staging_buffer = storage->vulkan_buffer();
    if (resources.staging_buffer.runtime() != resources.runtime ||
        resources.staging_buffer.place() != resources.runtime->place())
      throw std::invalid_argument(
          "prepared Vulkan staging runtime/device mismatch");
    const auto physical_offset =
        checked::try_add(storage->vulkan_base_offset_bytes(),
                         resources.request.staging_offset_bytes);
    if (!physical_offset ||
        physical_offset.value() > resources.staging_buffer.size() ||
        size > resources.staging_buffer.size() - physical_offset.value())
      throw std::invalid_argument(
          "prepared Vulkan staging physical range is invalid");
    resources.request.staging_offset_bytes = physical_offset.value();
  } else {
    if (resources.request.staging_offset_bytes != 0)
      throw std::invalid_argument(
          "prepared Vulkan staging offset has no owner");
    resources.staging_buffer = resources.runtime->create_buffer(
        size, usage, kStandaloneStagingProperties, false,
        VulkanBufferMappingMode::Unmapped, origin);
  }
  if (!has_all(resources.staging_buffer.memory_properties(),
               vk::MemoryPropertyFlagBits::eHostVisible |
                   vk::MemoryPropertyFlagBits::eHostCoherent))
    throw std::invalid_argument("Vulkan staging memory is not host coherent");
  if (!has_all(resources.staging_buffer.usage(), usage))
    throw std::invalid_argument("Vulkan staging buffer usage is incompatible");

  if (resources.request.physical_binding ==
      PreparedVulkanPhysicalBinding::ContiguousBatchMember) {
    return;
  }

  // Covering-only members reserve staging and queries here, not a disposable
  // copy command/fence. Their first encoding belongs to the parent command.
  const bool covering_member =
      resources.request.physical_binding ==
      PreparedVulkanPhysicalBinding::CoveringCommandMember;
  if (!covering_member) {
    resources.command_buffer = resources.runtime->acquire_command_buffer();
    if (resources.request.physical_binding !=
        PreparedVulkanPhysicalBinding::BatchedCommandMember)
      resources.fence = resources.runtime->acquire_fence();
  }

  prepare_copy_timing(resources);

  if (!covering_member) {
    auto access = resources.command_buffer.acquire_host_access();
    const auto command = access.command_buffer();
    command.begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    if (resources.device_timing)
      resources.device_timing.encode_begin(command);
    encode_copy_body(resources, command);
    if (resources.device_timing)
      resources.device_timing.encode_end(command);
    command.end();
  }
}

} // namespace

bool PreparedVulkanTransfer::requires_private_staging(
    TensorMemoryKind device_kind, bool supplied_staging) noexcept {
  return device_kind == TensorMemoryKind::GpuDeviceLocal && !supplied_staging;
}

VulkanBufferAllocationRequirement
PreparedVulkanTransfer::staging_allocation_requirement(
    const VulkanRuntime &runtime, std::size_t bytes, bool host_to_device) {
  return runtime.buffer_allocation_requirement(
      bytes, standalone_staging_usage(host_to_device),
      kStandaloneStagingProperties);
}

PreparedVulkanTransfer
PreparedVulkanTransfer::prepare(PreparedVulkanTransferRequest request,
                                vulformer::SourceLocation origin) {
  if (request.semantic_identity == 0 || request.operation_identity == 0 ||
      !request.source_storage || !request.destination_storage)
    throw std::invalid_argument("invalid prepared Vulkan transfer identity");

  const auto &contract = request.bridge.contract;
  const bool h2d =
      contract.source_domain == ServingExecutionDomain::Cpu &&
      contract.destination_domain == ServingExecutionDomain::Device;
  const bool d2h = contract.source_domain == ServingExecutionDomain::Device &&
                   contract.destination_domain == ServingExecutionDomain::Cpu;
  if (!h2d && !d2h)
    throw std::invalid_argument(
        "prepared Vulkan transfer direction is unsupported");
  const Place device_place =
      h2d ? contract.destination_place : contract.source_place;
  request.bridge.validate(request.bridge.source.size_bytes,
                          ServingExecutionDomain::Device, device_place, h2d);
  if (request.bridge.source.size_bytes != request.bridge.destination.size_bytes)
    throw std::invalid_argument("physical transfer ranges differ in size");
  validate_bound_range(request.bridge.source, request.source_storage, false);
  validate_bound_range(request.bridge.destination, request.destination_storage,
                       true);
  // Bridge construction validates offsets within the logical tensor storage.
  // Every recorded copy, mapped access and diagnostic below addresses the
  // backing VkBuffer, so translate its device endpoint exactly once here.
  auto &device_range = h2d ? request.bridge.destination : request.bridge.source;
  const auto &endpoint_storage =
      h2d ? request.destination_storage : request.source_storage;
  const auto physical_offset = checked::try_add(
      endpoint_storage->vulkan_base_offset_bytes(), device_range.offset_bytes);
  const auto &physical_buffer = endpoint_storage->vulkan_buffer();
  if (!physical_offset || physical_offset.value() > physical_buffer.size() ||
      device_range.size_bytes >
          physical_buffer.size() - physical_offset.value())
    throw std::invalid_argument(
        "prepared Vulkan physical transfer range is invalid");
  device_range.offset_bytes = physical_offset.value();
  if (request.source_storage->memory_kind() == TensorMemoryKind::HostPinned ||
      request.destination_storage->memory_kind() ==
          TensorMemoryKind::HostPinned)
    throw std::invalid_argument(
        "pageable host storage cannot claim pinned memory");

  auto resources = std::make_shared<Resources>(std::move(request));
  resources->host_to_device = h2d;
  auto &device_storage = h2d ? resources->request.destination_storage
                             : resources->request.source_storage;
  resources->device_buffer = device_storage->vulkan_buffer();
  resources->runtime = resources->device_buffer.runtime();
  if (!resources->runtime || resources->runtime->place() != device_place ||
      resources->device_buffer.place() != device_place)
    throw std::invalid_argument("Vulkan transfer runtime/device mismatch");

  const auto device_kind = device_storage->memory_kind();
  const auto properties = resources->device_buffer.memory_properties();
  if (device_kind == TensorMemoryKind::GpuDeviceLocal) {
    if (!has_all(properties, vk::MemoryPropertyFlagBits::eDeviceLocal))
      throw std::invalid_argument(
          "device-local transfer storage is not device local");
  } else if (device_kind == TensorMemoryKind::GpuHostVisible ||
             device_kind == TensorMemoryKind::GpuStaging) {
    if (!has_all(properties, vk::MemoryPropertyFlagBits::eHostVisible))
      throw std::invalid_argument("direct transfer memory is not host visible");
  } else {
    throw std::invalid_argument("unsupported Vulkan transfer memory kind");
  }
  // Supplied staging preserves the hardware-copy route for mapped endpoints;
  // otherwise private acquisition and planning share the endpoint predicate.
  resources->staged = resources->request.staging_storage ||
                      requires_private_staging(device_kind, false);

  const auto required_usage = h2d ? vk::BufferUsageFlagBits::eTransferDst
                                  : vk::BufferUsageFlagBits::eTransferSrc;
  if (!has_all(resources->device_buffer.usage(), required_usage))
    throw std::invalid_argument("Vulkan transfer buffer usage is incompatible");

  if (resources->staged) {
    const auto &source = resources->request.bridge.source;
    const auto &destination = resources->request.bridge.destination;
    if ((source.offset_bytes % 4) != 0 || (destination.offset_bytes % 4) != 0 ||
        (source.size_bytes % 4) != 0)
      throw std::invalid_argument(
          "Vulkan buffer copy range is not 4-byte aligned");
    prepare_staged(*resources, origin);
  } else if (resources->request.physical_binding !=
                 PreparedVulkanPhysicalBinding::Independent &&
             !(h2d && resources->device_buffer.persistently_mapped() &&
               (resources->request.physical_binding ==
                    PreparedVulkanPhysicalBinding::ContiguousBatchMember ||
                resources->request.physical_binding ==
                    PreparedVulkanPhysicalBinding::CoveringCommandMember))) {
    throw std::invalid_argument(
        "direct Vulkan transfer cannot use this physical binding");
  }
  if (!resources->staged &&
      resources->request.physical_binding ==
          PreparedVulkanPhysicalBinding::CoveringCommandMember)
    validate_mapped_upload_range(
        resources->device_buffer,
        resources->request.bridge.destination.offset_bytes,
        resources->request.bridge.source.size_bytes);
  return PreparedVulkanTransfer(std::move(resources));
}

PreparedVulkanContiguousBatchObservation
PreparedVulkanTransfer::bind_contiguous_batch(
    std::span<PreparedVulkanTransfer *> transfers,
    const TensorHandle &device_block, const TensorHandle &staging_block,
    std::uint64_t batch_identity,
    PreparedVulkanContiguousBatchTestControl *test_control) {
  return bind_physical_batch(transfers, &device_block, &staging_block, nullptr,
                             batch_identity, test_control);
}

PreparedVulkanContiguousBatchObservation
PreparedVulkanTransfer::bind_exact_batch(
    std::span<PreparedVulkanTransfer *> transfers,
    PreparedVulkanTransferBatchCandidate &candidate,
    std::uint64_t batch_identity,
    PreparedVulkanContiguousBatchTestControl *test_control) {
  return bind_physical_batch(transfers, nullptr, nullptr, &candidate,
                             batch_identity, test_control);
}

PreparedVulkanContiguousBatchObservation
PreparedVulkanTransfer::bind_physical_batch(
    std::span<PreparedVulkanTransfer *> transfers,
    const TensorHandle *device_block, const TensorHandle *staging_block,
    PreparedVulkanTransferBatchCandidate *candidate,
    std::uint64_t batch_identity,
    PreparedVulkanContiguousBatchTestControl *test_control) {
  const bool contiguous = device_block != nullptr;
  if (transfers.empty() || batch_identity == 0 ||
      (contiguous && (!staging_block || !device_block->is_valid() ||
                      !staging_block->is_valid())) ||
      (!contiguous && (staging_block || !candidate || !candidate->resources_)))
    throw std::invalid_argument("invalid Vulkan transfer batch");
  if (contiguous &&
      (device_block->desc().byte_size !=
           device_block->accessible_size_bytes() ||
       staging_block->desc().byte_size !=
           staging_block->accessible_size_bytes() ||
       device_block->desc().byte_size != staging_block->desc().byte_size ||
       !device_block->storage()->is_vulkan_storage() ||
       !staging_block->storage()->is_vulkan_storage()))
    throw std::invalid_argument("invalid contiguous Vulkan transfer batch");

  auto *first_transfer = transfers.front();
  if (!first_transfer || !first_transfer->resources_)
    throw std::invalid_argument("invalid Vulkan transfer batch member");
  auto &first_resources = *first_transfer->resources_;
  const bool mapped_direct = !first_resources.staged;
  const auto dependency_epoch =
      first_resources.request.physical_dependency_epoch;
  if (!contiguous && dependency_epoch == 0)
    throw std::invalid_argument(
        "exact Vulkan transfer batch has no dependency epoch");
  const auto &device_buffer = contiguous
                                  ? device_block->storage()->vulkan_buffer()
                                  : first_resources.device_buffer;
  const auto staging_buffer = contiguous
                                  ? staging_block->storage()->vulkan_buffer()
                                  : first_resources.staging_buffer;
  const auto transfer_bytes =
      contiguous ? device_block->desc().byte_size : std::size_t{0};
  const auto device_offset =
      contiguous ? device_block->offset_bytes() : std::size_t{0};
  const auto staging_offset =
      contiguous ? staging_block->offset_bytes() : std::size_t{0};
  const auto device_end = checked::try_add(device_offset, transfer_bytes);
  if ((contiguous &&
       (!device_end || !transfer_bytes || transfer_bytes % 4 != 0 ||
        device_offset % 4 != 0 || staging_offset % 4 != 0)) ||
      device_buffer.runtime() == nullptr ||
      (!mapped_direct && device_buffer.runtime() != staging_buffer.runtime()) ||
      (contiguous && staging_block->storage()->memory_kind() !=
                         TensorMemoryKind::GpuStaging) ||
      (!mapped_direct &&
       !has_all(staging_buffer.memory_properties(),
                vk::MemoryPropertyFlagBits::eHostVisible |
                    vk::MemoryPropertyFlagBits::eHostCoherent)) ||
      (mapped_direct &&
       (!device_buffer.persistently_mapped() ||
        !has_all(device_buffer.memory_properties(),
                 vk::MemoryPropertyFlagBits::eDeviceLocal |
                     vk::MemoryPropertyFlagBits::eHostVisible))))
    throw std::invalid_argument("invalid Vulkan transfer batch storage");

  std::shared_ptr<PreparedVulkanContiguousBatchResources> batch;
  std::vector<PreparedVulkanTransferBatchSegment> local_segments;
  if (contiguous) {
    local_segments.reserve(transfers.size());
  } else {
    batch = candidate->resources_;
    if (!batch || batch->runtime != first_resources.runtime ||
        batch->state != ContiguousBatchState::Available ||
        batch->segments.capacity() < transfers.size() ||
        batch->mapped_device_local != mapped_direct ||
        (mapped_direct && batch->flush_ranges.capacity() < transfers.size()) ||
        (!mapped_direct && (batch->copy_regions.capacity() < transfers.size() ||
                            !batch->command_buffer || !batch->fence)))
      throw std::length_error(
          "exact Vulkan transfer batch exceeds prepared capacity");
    batch->segments.clear();
    batch->copy_regions.clear();
    batch->flush_ranges.clear();
  }
  auto &segments = contiguous ? local_segments : batch->segments;
  std::size_t payload_bytes = 0;
  std::shared_ptr<VulkanRuntime> runtime;
  bool host_to_device = false;
  bool direction_set = false;
  for (auto *transfer : transfers) {
    if (!transfer || !transfer->resources_)
      throw std::invalid_argument("invalid Vulkan transfer batch member");
    auto &resources = *transfer->resources_;
    const auto state = resources.state.load(std::memory_order_acquire);
    if (resources.staged == mapped_direct || resources.contiguous_batch ||
        resources.request.physical_binding !=
            PreparedVulkanPhysicalBinding::ContiguousBatchMember ||
        (!contiguous &&
         resources.request.physical_dependency_epoch != dependency_epoch) ||
        resources.request.committed_kv_page ||
        state != PreparedVulkanTransferState::Unsubmitted ||
        resources.device_buffer.storage_identity() !=
            device_buffer.storage_identity() ||
        (!mapped_direct && resources.staging_buffer.storage_identity() !=
                               staging_buffer.storage_identity()) ||
        resources.runtime != device_buffer.runtime())
      throw std::invalid_argument(
          "Vulkan transfer batch member has incompatible authority");
    if (!direction_set) {
      runtime = resources.runtime;
      host_to_device = resources.host_to_device;
      direction_set = true;
    } else if (resources.runtime != runtime ||
               resources.host_to_device != host_to_device) {
      throw std::invalid_argument("Vulkan transfer batch directions differ");
    }
    const auto member_bytes = resources.request.bridge.source.size_bytes;
    const auto member_device_offset =
        host_to_device ? resources.request.bridge.destination.offset_bytes
                       : resources.request.bridge.source.offset_bytes;
    const auto member_staging_offset =
        mapped_direct ? member_device_offset
                      : resources.request.staging_offset_bytes;
    if (member_bytes == 0 || member_bytes % 4 != 0 ||
        member_device_offset % 4 != 0 || member_staging_offset % 4 != 0 ||
        (contiguous && (member_device_offset < device_offset ||
                        member_staging_offset < staging_offset ||
                        member_device_offset - device_offset !=
                            member_staging_offset - staging_offset ||
                        member_device_offset - device_offset > transfer_bytes ||
                        member_bytes > transfer_bytes - (member_device_offset -
                                                         device_offset))))
      throw std::invalid_argument(
          "Vulkan transfer batch member is outside its block");
    const auto payload = checked::try_add(payload_bytes, member_bytes);
    if (!payload)
      throw std::length_error("Vulkan transfer batch payload overflows");
    payload_bytes = payload.value();
    segments.push_back(
        {member_device_offset, member_staging_offset, member_bytes});
  }
  std::sort(segments.begin(), segments.end(),
            [](const PreparedVulkanTransferBatchSegment &left,
               const PreparedVulkanTransferBatchSegment &right) {
              return left.device_offset < right.device_offset;
            });
  const auto first_device = segments.front().device_offset;
  const auto first_staging = segments.front().staging_offset;
  if (!mapped_direct)
    for (const auto &segment : segments)
      if (segment.staging_offset < first_staging ||
          segment.device_offset - first_device !=
              segment.staging_offset - first_staging)
        throw std::invalid_argument(
            "Vulkan transfer batch device/staging layouts differ");
  for (std::size_t index = 1; index < segments.size(); ++index) {
    const auto prior_device_end = checked::try_add(
        segments[index - 1].device_offset, segments[index - 1].bytes);
    const auto prior_staging_end = checked::try_add(
        segments[index - 1].staging_offset, segments[index - 1].bytes);
    if (!prior_device_end || !prior_staging_end ||
        prior_device_end.value() > segments[index].device_offset ||
        prior_staging_end.value() > segments[index].staging_offset)
      throw std::invalid_argument(
          "Vulkan transfer batch member ranges overlap");
  }
  if (contiguous) {
    const auto last_end =
        checked::try_add(segments.back().device_offset, segments.back().bytes);
    if (segments.front().device_offset != device_offset || !last_end ||
        last_end.value() != device_end.value() ||
        payload_bytes > transfer_bytes)
      throw std::invalid_argument(
          "contiguous Vulkan transfer members do not cover block bounds");
  }

  if (contiguous)
    batch = std::make_shared<PreparedVulkanContiguousBatchResources>();
  batch->runtime = runtime;
  batch->device_buffer = device_buffer;
  batch->staging_buffer = staging_buffer;
  batch->host_to_device = host_to_device;
  batch->test_control = test_control;
  batch->state = ContiguousBatchState::Prepared;
  if (mapped_direct) {
    if (!host_to_device || contiguous)
      throw std::invalid_argument(
          "mapped Vulkan batch must be an exact host-to-device cohort");
    for (const auto &segment : segments)
      validate_mapped_upload_range(device_buffer, segment.device_offset,
                                   segment.bytes);
  } else if (contiguous) {
    batch->copy_regions.emplace_back(
        host_to_device ? staging_offset : device_offset,
        host_to_device ? device_offset : staging_offset, transfer_bytes);
  } else {
    batch->copy_regions.reserve(segments.size());
    for (const auto &segment : segments) {
      const vk::BufferCopy region(
          host_to_device ? segment.staging_offset : segment.device_offset,
          host_to_device ? segment.device_offset : segment.staging_offset,
          segment.bytes);
      if (!batch->copy_regions.empty()) {
        auto &prior = batch->copy_regions.back();
        if (prior.srcOffset + prior.size == region.srcOffset &&
            prior.dstOffset + prior.size == region.dstOffset) {
          prior.size += region.size;
          continue;
        }
      }
      batch->copy_regions.push_back(region);
    }
  }
  const auto physical_bytes = contiguous ? transfer_bytes : payload_bytes;
  batch->observation = {};
  batch->observation.batch_identity = batch_identity;
  batch->observation.device_buffer_identity = device_buffer.storage_identity();
  batch->observation.staging_buffer_identity =
      mapped_direct ? 0 : staging_buffer.storage_identity();
  batch->observation.device_offset_bytes =
      contiguous ? device_offset : first_device;
  batch->observation.staging_offset_bytes =
      mapped_direct ? 0 : (contiguous ? staging_offset : first_staging);
  batch->observation.transfer_bytes = physical_bytes;
  batch->observation.payload_bytes = payload_bytes;
  batch->observation.padding_bytes =
      contiguous ? transfer_bytes - payload_bytes : 0;
  batch->observation.logical_segments = transfers.size();
  batch->observation.copy_regions = batch->copy_regions.size();
  batch->observation.fences = mapped_direct ? 0 : 1;
  batch->observation.flush_ranges = 0;
  batch->observation.mapped_device_local = mapped_direct;
  if (contiguous) {
    batch->command_buffer = runtime->acquire_command_buffer();
    batch->fence = runtime->acquire_fence();
  }
  if (!mapped_direct && execution_diagnostic_timing_enabled()) {
    const auto kind = first_resources.request.bridge.contract.kind;
    const auto operation = VulkanDeviceOperationIdentity{
        host_to_device ? VulkanDeviceOperationKind::HostToDeviceCopy
                       : VulkanDeviceOperationKind::DeviceToHostCopy,
        static_cast<std::uint32_t>(kind), 1};
    VulkanDeviceOperationDetail detail;
    detail.workload.rows = transfers.size();
    if (host_to_device)
      detail.workload.input_bytes = physical_bytes;
    else
      detail.workload.output_bytes = physical_bytes;
    detail.resource_identity = batch_identity;
    detail.semantic_role = static_cast<std::uint32_t>(kind);
    detail.cohort_members = transfers.size();
    detail.copy_regions = batch->copy_regions.size();
    detail.transfer_bytes = physical_bytes;
    detail.compute_to_transfer_barriers = host_to_device ? 0 : 1;
    detail.first_source_storage_identity =
        host_to_device ? staging_buffer.storage_identity()
                       : device_buffer.storage_identity();
    detail.first_source_offset_bytes = batch->copy_regions.front().srcOffset;
    detail.first_destination_storage_identity =
        host_to_device ? device_buffer.storage_identity()
                       : staging_buffer.storage_identity();
    detail.first_destination_offset_bytes =
        batch->copy_regions.front().dstOffset;
    for (const auto &region : batch->copy_regions)
      detail.transfer_range_fingerprint = vulkan_transfer_range_fingerprint(
          detail.transfer_range_fingerprint,
          detail.first_source_storage_identity, region.srcOffset,
          detail.first_destination_storage_identity, region.dstOffset,
          region.size);
    if (contiguous) {
      if (prepare_vulkan_copy_timing(runtime, operation,
                                     runtime->next_command_generation(),
                                     batch->device_timing, detail) !=
          VulkanDispatchPrepareStatus::Prepared)
        throw std::length_error(
            "Vulkan transfer batch timestamp query capacity is occupied");
    } else if (prepare_vulkan_copy_timing(runtime, operation,
                                          runtime->next_command_generation(),
                                          batch->device_timing, detail) !=
               VulkanDispatchPrepareStatus::Prepared) {
      throw std::length_error(
          "Vulkan transfer batch timestamp capacity is occupied");
    }
  }
  if (!mapped_direct) {
    auto access = batch->command_buffer.acquire_host_access();
    const auto command = access.command_buffer();
    command.begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
    if (batch->device_timing)
      batch->device_timing.encode_begin(command);
    if (!host_to_device)
      encode_device_to_host_dependency(command);
    command.copyBuffer(
        host_to_device ? staging_buffer.buffer() : device_buffer.buffer(),
        host_to_device ? device_buffer.buffer() : staging_buffer.buffer(),
        batch->copy_regions.size(), batch->copy_regions.data());
    if (batch->device_timing)
      batch->device_timing.encode_end(command);
    command.end();
  }

  for (auto *transfer : transfers) {
    auto &resources = *transfer->resources_;
    if (resources.device_timing || resources.command_buffer || resources.fence)
      admitted_transfer_fault();
    resources.contiguous_batch = batch;
  }
  return batch->observation;
}

PreparedVulkanTransfer::PreparedVulkanTransfer(
    std::shared_ptr<Resources> resources) noexcept
    : resources_(std::move(resources)) {}

PreparedVulkanTransfer::PreparedVulkanTransfer(
    PreparedVulkanTransfer &&other) noexcept
    : resources_(std::move(other.resources_)) {}

PreparedVulkanTransfer &
PreparedVulkanTransfer::operator=(PreparedVulkanTransfer &&other) noexcept {
  if (this != &other) {
    this->~PreparedVulkanTransfer();
    new (this) PreparedVulkanTransfer(std::move(other));
  }
  return *this;
}

PreparedVulkanTransfer::~PreparedVulkanTransfer() {
  if (!resources_)
    return;
  const auto state = resources_->state.load(std::memory_order_acquire);
  if (state == PreparedVulkanTransferState::Unsubmitted) {
    if (resources_->device_timing)
      resources_->device_timing.cancel_before_submission();
    resources_->state.store(PreparedVulkanTransferState::Cancelled,
                            std::memory_order_release);
  } else if (state == PreparedVulkanTransferState::Submitted ||
             state == PreparedVulkanTransferState::CancellationRequested ||
             state == PreparedVulkanTransferState::Publishing ||
             state == PreparedVulkanTransferState::Completed ||
             state == PreparedVulkanTransferState::CompletionTaken) {
    admitted_transfer_fault();
  }
}

PreparedVulkanTransfer::operator bool() const noexcept {
  return static_cast<bool>(resources_);
}

PreparedVulkanTransferState PreparedVulkanTransfer::state() const noexcept {
  return resources_ ? resources_->state.load(std::memory_order_acquire)
                    : PreparedVulkanTransferState::Cancelled;
}

bool PreparedVulkanTransfer::uses_staging() const noexcept {
  return resources_ && resources_->staged;
}

const PhysicalBridgeTransfer &PreparedVulkanTransfer::bridge() const noexcept {
  if (!resources_)
    admitted_transfer_fault();
  return resources_->request.bridge;
}

std::uint64_t PreparedVulkanTransfer::semantic_identity() const noexcept {
  return resources_ ? resources_->request.semantic_identity : 0;
}

std::uint64_t PreparedVulkanTransfer::operation_identity() const noexcept {
  return resources_ ? resources_->request.operation_identity : 0;
}

std::uint64_t PreparedVulkanTransfer::runtime_identity() const noexcept {
  return resources_ && resources_->runtime
             ? resources_->runtime->runtime_identity()
             : 0;
}

std::uint64_t PreparedVulkanTransfer::device_buffer_identity() const noexcept {
  return resources_ ? resources_->device_buffer.storage_identity() : 0;
}

std::uint64_t PreparedVulkanTransfer::staging_buffer_identity() const noexcept {
  return resources_ && resources_->staged
             ? resources_->staging_buffer.storage_identity()
             : 0;
}

std::size_t PreparedVulkanTransfer::staging_offset_bytes() const noexcept {
  return resources_ && resources_->staged
             ? resources_->request.staging_offset_bytes
             : 0;
}

std::size_t PreparedVulkanTransfer::staging_size_bytes() const noexcept {
  return resources_ && resources_->staged
             ? resources_->request.bridge.source.size_bytes
             : 0;
}

std::optional<PreparedVulkanContiguousBatchObservation>
PreparedVulkanTransfer::contiguous_batch_observation() const noexcept {
  if (!resources_ || !resources_->contiguous_batch)
    return std::nullopt;
  return resources_->contiguous_batch->observation;
}

Place PreparedVulkanTransfer::device() const noexcept {
  return resources_ && resources_->runtime ? resources_->runtime->place()
                                           : Place::local_gpu(0);
}

std::shared_ptr<const TensorStorage>
PreparedVulkanTransfer::source_storage() const noexcept {
  return resources_ ? resources_->request.source_storage : nullptr;
}

std::shared_ptr<const TensorStorage>
PreparedVulkanTransfer::destination_storage() const noexcept {
  return resources_ ? resources_->request.destination_storage : nullptr;
}

PreparedVulkanTransferCancellation::PreparedVulkanTransferCancellation(
    std::shared_ptr<VulkanTransferCompletion::Resources> resources) noexcept
    : resources_(std::move(resources)) {}

PreparedVulkanTransferCancellation::operator bool() const noexcept {
  return static_cast<bool>(resources_);
}

void PreparedVulkanTransferCancellation::request_cancel() noexcept {
  if (!resources_)
    return;
  auto state = resources_->state.load(std::memory_order_acquire);
  for (;;) {
    if (state == PreparedVulkanTransferState::Unsubmitted) {
      if (resources_->state.compare_exchange_weak(
              state, PreparedVulkanTransferState::Cancelled,
              std::memory_order_acq_rel))
        return;
      continue;
    }
    if (state == PreparedVulkanTransferState::Submitted) {
      if (resources_->state.compare_exchange_weak(
              state, PreparedVulkanTransferState::CancellationRequested,
              std::memory_order_acq_rel))
        return;
      continue;
    }
    return;
  }
}

PreparedVulkanTransferCancellation
PreparedVulkanTransfer::cancellation_authority() const noexcept {
  return PreparedVulkanTransferCancellation(resources_);
}

void PreparedVulkanTransfer::request_cancel() noexcept {
  cancellation_authority().request_cancel();
}

namespace {

using TransferResources = VulkanTransferCompletion::Resources;

bool begin_transfer(TransferResources &resources) noexcept {
  if (auto *control = resources.request.test_control;
      control && control->before_submit_transition)
    control->before_submit_transition(control->context);
  auto expected = PreparedVulkanTransferState::Unsubmitted;
  if (!resources.state.compare_exchange_strong(
          expected, PreparedVulkanTransferState::Submitted,
          std::memory_order_acq_rel)) {
    if (expected == PreparedVulkanTransferState::Cancelled) {
      if (resources.device_timing)
        resources.device_timing.cancel_before_submission();
      return false;
    }
    admitted_transfer_fault();
  }
  return true;
}

// Both batch and retained uploads write the already validated mapped range.
// The caller flushes the resulting range before any GPU consumer is submitted.
void write_mapped_upload(TransferResources &resources) {
  std::memcpy(resources.device_buffer.persistent_mapped_data() +
                  resources.request.bridge.destination.offset_bytes,
              resources.request.bridge.source.host_data,
              resources.request.bridge.source.size_bytes);
}

// Mapping serialization belongs to the actual Vulkan allocation. Batch callers
// can supply all dirty rows once; a retained invocation supplies its own row.
void flush_mapped_uploads(const VulkanDeviceBuffer &buffer,
                          std::span<const vk::MappedMemoryRange> ranges) {
  if (ranges.empty())
    return;
  std::lock_guard<std::mutex> mapping_lock(buffer.mapping_mutex());
  buffer.runtime()->device().flushMappedMemoryRanges(ranges);
}

void stage_upload(TransferResources &resources) {
  if (!resources.host_to_device)
    return;
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::HostToDeviceTransfer);
  const auto size = resources.request.bridge.source.size_bytes;
  if (!resources.staged) {
    const auto begin = execution_diagnostic_timing_enabled()
                           ? execution_diagnostic_now_nanoseconds()
                           : 0;
    write_mapped_upload(resources);
    if (!has_all(resources.device_buffer.memory_properties(),
                 vk::MemoryPropertyFlagBits::eHostCoherent)) {
      const vk::MappedMemoryRange range(
          resources.device_buffer.memory(),
          resources.request.bridge.destination.offset_bytes, size);
      flush_mapped_uploads(resources.device_buffer, {&range, 1});
    }
    resources.runtime->instrumentation().direct_map_upload_count.fetch_add(
        1, std::memory_order_relaxed);
    record_execution_diagnostic_transfer(
        {ExecutionDiagnosticTransferDirection::HostToDevice,
         static_cast<std::uint32_t>(resources.request.bridge.contract.kind),
         resources.request.semantic_identity, size, false,
         resources.request.committed_kv_page,
         resources.runtime->runtime_identity(), begin,
         begin ? execution_diagnostic_now_nanoseconds() : 0,
         static_cast<std::uint32_t>(
             resources.device_buffer.memory_properties()),
         static_cast<std::uint64_t>(resources.device_buffer.size()),
         resources.runtime->capability_snapshot().non_coherent_atom_size});
    return;
  }
  VulkanBufferHostAccess access(resources.staging_buffer,
                                resources.request.staging_offset_bytes, size);
  std::memcpy(access.data(), resources.request.bridge.source.host_data, size);
}

void after_submit(TransferResources &resources) noexcept {
  if (auto *control = resources.request.test_control) {
    if (control->after_submit)
      control->after_submit(control->context);
    if (control->fault == VulkanTransferTestFault::AdmittedSubmission ||
        control->fault == VulkanTransferTestFault::ImpossibleState)
      admitted_transfer_fault();
  }
}

PreparedVulkanTransferOutcome
complete_transfer(TransferResources &resources,
                  bool physical_copy_already_accounted = false) noexcept {
  const auto size = resources.request.bridge.source.size_bytes;
  if (resources.staged) {
    if (!physical_copy_already_accounted && resources.device_timing)
      resources.device_timing.consume_after_completion();
    if (resources.request.test_control &&
        (resources.request.test_control->fault ==
             VulkanTransferTestFault::WrongRuntimeCompletion ||
         resources.request.test_control->fault ==
             VulkanTransferTestFault::Completion))
      admitted_transfer_fault();
    if (!resources.host_to_device) {
      if (auto *control = resources.request.test_control;
          control && control->before_publication_transition)
        control->before_publication_transition(control->context);
      auto expected = PreparedVulkanTransferState::Submitted;
      if (!resources.state.compare_exchange_strong(
              expected, PreparedVulkanTransferState::Publishing,
              std::memory_order_acq_rel)) {
        if (expected == PreparedVulkanTransferState::CancellationRequested) {
          resources.state.store(PreparedVulkanTransferState::Cancelled,
                                std::memory_order_release);
          return PreparedVulkanTransferOutcome::Cancelled;
        }
        admitted_transfer_fault();
      }
      if (auto *control = resources.request.test_control;
          control && control->after_publication_transition)
        control->after_publication_transition(control->context);
      if (resources.request.test_control &&
          resources.request.test_control->fault ==
              VulkanTransferTestFault::Publication)
        admitted_transfer_fault();
      // Attribute CPU publication separately from the already completed GPU
      // copy and fence. Uncached mapped reads can otherwise look like a gap
      // outside every measured transfer stage.
      ExecutionDiagnosticTimingScope publication_timing(
          ExecutionDiagnosticStage::DeviceToHostTransfer);
      VulkanBufferHostAccess access(resources.staging_buffer,
                                    resources.request.staging_offset_bytes,
                                    size);
      if (auto *control = resources.request.test_control;
          control && control->while_mapping)
        control->while_mapping(control->context, access.lock());
      std::memcpy(resources.request.bridge.destination.host_data, access.data(),
                  size);
    }
    if (!physical_copy_already_accounted && resources.host_to_device)
      resources.runtime->instrumentation().staging_upload_count.fetch_add(
          1, std::memory_order_relaxed);
    else if (!physical_copy_already_accounted)
      resources.runtime->instrumentation().staging_download_count.fetch_add(
          1, std::memory_order_relaxed);
  } else if (resources.host_to_device && !physical_copy_already_accounted) {
    VulkanBufferHostAccess access(
        resources.device_buffer,
        resources.request.bridge.destination.offset_bytes, size);
    if (auto *control = resources.request.test_control;
        control && control->while_mapping)
      control->while_mapping(control->context, access.lock());
    std::memcpy(access.data(), resources.request.bridge.source.host_data, size);
    resources.runtime->instrumentation().direct_map_upload_count.fetch_add(
        1, std::memory_order_relaxed);
  } else if (!resources.host_to_device) {
    if (auto *control = resources.request.test_control;
        control && control->before_publication_transition)
      control->before_publication_transition(control->context);
    auto expected = PreparedVulkanTransferState::Submitted;
    if (!resources.state.compare_exchange_strong(
            expected, PreparedVulkanTransferState::Publishing,
            std::memory_order_acq_rel)) {
      if (expected == PreparedVulkanTransferState::CancellationRequested) {
        resources.state.store(PreparedVulkanTransferState::Cancelled,
                              std::memory_order_release);
        return PreparedVulkanTransferOutcome::Cancelled;
      }
      admitted_transfer_fault();
    }
    if (auto *control = resources.request.test_control;
        control && control->after_publication_transition)
      control->after_publication_transition(control->context);
    if (resources.request.test_control &&
        resources.request.test_control->fault ==
            VulkanTransferTestFault::Publication)
      admitted_transfer_fault();
    ExecutionDiagnosticTimingScope publication_timing(
        ExecutionDiagnosticStage::DeviceToHostTransfer);
    VulkanBufferHostAccess access(resources.device_buffer,
                                  resources.request.bridge.source.offset_bytes,
                                  size);
    if (auto *control = resources.request.test_control;
        control && control->while_mapping)
      control->while_mapping(control->context, access.lock());
    std::memcpy(resources.request.bridge.destination.host_data, access.data(),
                size);
    resources.runtime->instrumentation().direct_map_download_count.fetch_add(
        1, std::memory_order_relaxed);
  }

  auto expected = resources.host_to_device
                      ? PreparedVulkanTransferState::Submitted
                      : PreparedVulkanTransferState::Publishing;
  if (!resources.state.compare_exchange_strong(
          expected, PreparedVulkanTransferState::Completed,
          std::memory_order_acq_rel)) {
    if (resources.host_to_device &&
        expected == PreparedVulkanTransferState::CancellationRequested) {
      resources.state.store(PreparedVulkanTransferState::Cancelled,
                            std::memory_order_release);
      return PreparedVulkanTransferOutcome::Cancelled;
    }
    admitted_transfer_fault();
  }
  if (!physical_copy_already_accounted)
    record_execution_diagnostic_transfer(
        {resources.host_to_device
             ? ExecutionDiagnosticTransferDirection::HostToDevice
             : ExecutionDiagnosticTransferDirection::DeviceToHost,
         static_cast<std::uint32_t>(resources.request.bridge.contract.kind),
         resources.request.semantic_identity,
         resources.request.bridge.source.size_bytes, resources.staged,
         resources.request.committed_kv_page});
  return PreparedVulkanTransferOutcome::Success;
}

} // namespace

void PreparedVulkanTransfer::reserve_batch_completion_fence() {
  if (!resources_ || resources_.use_count() != 1 ||
      resources_->request.physical_binding !=
          PreparedVulkanPhysicalBinding::BatchedCommandMember ||
      resources_->state.load(std::memory_order_acquire) !=
          PreparedVulkanTransferState::Unsubmitted ||
      resources_->fence)
    throw std::logic_error("KV transfer batch fence is not preparable");
  resources_->fence = resources_->runtime->acquire_fence();
}

PreparedVulkanTransferOutcome PreparedVulkanTransfer::execute() noexcept {
  if (!resources_)
    admitted_transfer_fault();
  if (resources_->request.physical_binding ==
          PreparedVulkanPhysicalBinding::CoveringCommandMember ||
      resources_->request.physical_binding ==
          PreparedVulkanPhysicalBinding::BatchedCommandMember)
    admitted_transfer_fault();
  if (resources_->contiguous_batch &&
      resources_->state.load(std::memory_order_acquire) ==
          PreparedVulkanTransferState::Cancelled)
    return PreparedVulkanTransferOutcome::Cancelled;
  if (resources_->contiguous_batch)
    admitted_transfer_fault();
  if (!begin_transfer(*resources_))
    return PreparedVulkanTransferOutcome::Cancelled;
  try {
    if (resources_->staged) {
      stage_upload(*resources_);
      const auto command = resources_->command_buffer.submission_handle();
      vk::SubmitInfo submit_info(0, nullptr, nullptr, 1, &command);
      resources_->command_buffer.mark_submitted();
      {
        ExecutionDiagnosticTimingScope timing(
            ExecutionDiagnosticStage::VulkanQueueSubmission);
        std::lock_guard<std::mutex> lock(resources_->runtime->queue_mutex());
        resources_->runtime->reset_fence_for_submission(resources_->fence);
        auto submission = resources_->runtime->prepare_queue_submission_locked(
            *resources_->fence);
        resources_->runtime->submit_compute_queue(submit_info,
                                                  *resources_->fence);
        resources_->runtime->finish_queue_submission_locked(submission);
        resources_->queue_submission = submission;
      }
      if (resources_->device_timing)
        resources_->device_timing.mark_submitted(&resources_->queue_submission);
    }
    after_submit(*resources_);
    if (resources_->staged) {
      if (wait_for_vulkan_fence(
              resources_->runtime->device(), *resources_->fence,
              resources_->runtime->runtime_identity(),
              resources_->host_to_device
                  ? ExecutionDiagnosticFenceRole::TransferHostToDevice
                  : ExecutionDiagnosticFenceRole::TransferDeviceToHost,
              1, 1) != vk::Result::eSuccess)
        admitted_transfer_fault();
      resources_->command_buffer.mark_settled();
    }
    return complete_transfer(*resources_);
  } catch (...) {
    admitted_transfer_fault();
  }
}

PreparedVulkanTransferOutcome PreparedVulkanTransfer::execute_batch(
    std::span<PreparedVulkanTransfer *> transfers,
    std::vector<vk::CommandBuffer> &command_scratch) noexcept {
  if (transfers.empty())
    return PreparedVulkanTransferOutcome::Success;
  const auto staged =
      std::all_of(transfers.begin(), transfers.end(), [](const auto *transfer) {
        return transfer && transfer->resources_ && transfer->resources_->staged;
      });
  const auto mapped_batch =
      transfers.front() && transfers.front()->resources_
          ? transfers.front()->resources_->contiguous_batch
          : nullptr;
  if (!staged && mapped_batch && mapped_batch->mapped_device_local) {
    try {
      if (mapped_batch->state != ContiguousBatchState::Prepared ||
          !mapped_batch->host_to_device ||
          !mapped_batch->device_buffer.persistently_mapped())
        admitted_transfer_fault();
      auto outcome = PreparedVulkanTransferOutcome::Success;
      for (auto *transfer : transfers) {
        if (!transfer || !transfer->resources_ ||
            transfer->resources_->staged ||
            transfer->resources_->contiguous_batch != mapped_batch)
          admitted_transfer_fault();
        if (!begin_transfer(*transfer->resources_)) {
          outcome = PreparedVulkanTransferOutcome::Cancelled;
          continue;
        }
        ++mapped_batch->active_transfers;
      }
      if (!mapped_batch->active_transfers) {
        mapped_batch->state = ContiguousBatchState::Cancelled;
        return PreparedVulkanTransferOutcome::Cancelled;
      }
      mapped_batch->state = ContiguousBatchState::Submitted;
      const auto diagnostic_write_begin =
          execution_diagnostic_timing_enabled()
              ? execution_diagnostic_now_nanoseconds()
              : 0;
      const auto write_begin = std::chrono::steady_clock::now();
      mapped_batch->flush_ranges.clear();
      const bool coherent =
          has_all(mapped_batch->device_buffer.memory_properties(),
                  vk::MemoryPropertyFlagBits::eHostCoherent);
      {
        ExecutionDiagnosticTimingScope timing(
            ExecutionDiagnosticStage::HostToDeviceTransfer);
        for (auto *transfer : transfers) {
          auto &resources = *transfer->resources_;
          const auto state = resources.state.load(std::memory_order_acquire);
          if (state == PreparedVulkanTransferState::Cancelled)
            continue;
          if (state != PreparedVulkanTransferState::Submitted &&
              state != PreparedVulkanTransferState::CancellationRequested)
            admitted_transfer_fault();
          write_mapped_upload(resources);
          if (!coherent)
            mapped_batch->flush_ranges.emplace_back(
                mapped_batch->device_buffer.memory(),
                resources.request.bridge.destination.offset_bytes,
                resources.request.bridge.source.size_bytes);
        }
      }
      const auto write_end = std::chrono::steady_clock::now();
      const auto diagnostic_write_end =
          diagnostic_write_begin ? execution_diagnostic_now_nanoseconds() : 0;
      mapped_batch->observation.direct_write_nanoseconds =
          static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(write_end -
                                                                   write_begin)
                  .count());
      if (!mapped_batch->flush_ranges.empty()) {
        const auto flush_begin = std::chrono::steady_clock::now();
        flush_mapped_uploads(mapped_batch->device_buffer,
                             mapped_batch->flush_ranges);
        const auto flush_end = std::chrono::steady_clock::now();
        mapped_batch->observation.flush_nanoseconds =
            static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    flush_end - flush_begin)
                    .count());
      }
      mapped_batch->observation.flush_ranges =
          mapped_batch->flush_ranges.size();
      mapped_batch->runtime->instrumentation()
          .direct_map_upload_count.fetch_add(1, std::memory_order_relaxed);
      const auto &first = *transfers.front()->resources_;
      record_execution_diagnostic_transfer(
          {ExecutionDiagnosticTransferDirection::HostToDevice,
           static_cast<std::uint32_t>(first.request.bridge.contract.kind),
           mapped_batch->observation.batch_identity,
           mapped_batch->observation.transfer_bytes, false, false,
           mapped_batch->runtime->runtime_identity(), diagnostic_write_begin,
           diagnostic_write_end,
           static_cast<std::uint32_t>(
               mapped_batch->device_buffer.memory_properties()),
           static_cast<std::uint64_t>(mapped_batch->device_buffer.size()),
           mapped_batch->runtime->capability_snapshot()
               .non_coherent_atom_size});
      mapped_batch->state = ContiguousBatchState::Completed;
      for (auto *transfer : transfers) {
        auto &resources = *transfer->resources_;
        if (resources.state.load(std::memory_order_acquire) ==
            PreparedVulkanTransferState::Cancelled)
          continue;
        after_submit(resources);
        if (complete_transfer(resources, true) ==
            PreparedVulkanTransferOutcome::Cancelled)
          outcome = PreparedVulkanTransferOutcome::Cancelled;
      }
      return outcome;
    } catch (...) {
      admitted_transfer_fault();
    }
  }
  if (!staged) {
    auto outcome = PreparedVulkanTransferOutcome::Success;
    for (auto *fallback : transfers) {
      if (!fallback)
        admitted_transfer_fault();
      if (fallback->execute() == PreparedVulkanTransferOutcome::Cancelled)
        outcome = PreparedVulkanTransferOutcome::Cancelled;
    }
    return outcome;
  }
  const auto submitted = submit_batch(transfers, command_scratch);
  const auto completed = complete_submitted_batch(transfers);
  return submitted == PreparedVulkanTransferOutcome::Cancelled ||
                 completed == PreparedVulkanTransferOutcome::Cancelled
             ? PreparedVulkanTransferOutcome::Cancelled
             : PreparedVulkanTransferOutcome::Success;
}

void PreparedVulkanTransfer::stage_batch_upload(
    PreparedVulkanContiguousBatchResources &batch,
    std::span<PreparedVulkanTransfer *> transfers) {
  if (!batch.host_to_device || !batch.active_transfers)
    return;
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::HostToDeviceTransfer);
  const auto begin = batch.copy_regions.front().srcOffset;
  const auto &last = batch.copy_regions.back();
  const auto bytes = last.srcOffset - begin + last.size;
  VulkanBufferHostAccess access(batch.staging_buffer, begin, bytes);
  const bool mapped = access.owns_mapping();
  if (mapped && batch.test_control && batch.test_control->after_staging_map)
    batch.test_control->after_staging_map(batch.test_control->context);
  for (auto *transfer : transfers) {
    auto &resources = *transfer->resources_;
    if (resources.contiguous_batch.get() != &batch)
      continue;
    const auto state = resources.state.load(std::memory_order_acquire);
    if (state == PreparedVulkanTransferState::Cancelled)
      continue;
    if (state != PreparedVulkanTransferState::Submitted &&
        state != PreparedVulkanTransferState::CancellationRequested)
      admitted_transfer_fault();
    std::memcpy(access.data() +
                    (resources.request.staging_offset_bytes - begin),
                resources.request.bridge.source.host_data,
                resources.request.bridge.source.size_bytes);
  }
  access.finish();
  if (mapped && batch.test_control && batch.test_control->after_staging_unmap)
    batch.test_control->after_staging_unmap(batch.test_control->context);
}

PreparedVulkanTransferOutcome
PreparedVulkanTransfer::replay_composed_batch_commands(
    std::span<PreparedVulkanTransfer *> transfers,
    std::uint64_t expected_runtime_identity,
    vk::CommandBuffer covering_command) noexcept {
  return record_composed_batch_commands(transfers, expected_runtime_identity,
                                        covering_command, true);
}

PreparedVulkanTransferOutcome
PreparedVulkanTransfer::encode_composed_batch_commands(
    std::span<PreparedVulkanTransfer *> transfers,
    std::uint64_t expected_runtime_identity,
    vk::CommandBuffer covering_command) noexcept {
  return record_composed_batch_commands(transfers, expected_runtime_identity,
                                        covering_command, false);
}

PreparedVulkanTransferOutcome
PreparedVulkanTransfer::record_composed_batch_commands(
    std::span<PreparedVulkanTransfer *> transfers,
    std::uint64_t expected_runtime_identity, vk::CommandBuffer covering_command,
    bool replay) noexcept {
  if (transfers.empty())
    return PreparedVulkanTransferOutcome::Success;
  if (!expected_runtime_identity || !covering_command)
    admitted_transfer_fault();
  const auto batch_runtime = transfers.front() && transfers.front()->resources_
                                 ? transfers.front()->resources_->runtime
                                 : nullptr;
  // Replay requires an earlier independent encoding. Current composition may
  // also first-encode a covering-only copy extracted from a prepared GEMM.
  for (const auto *transfer : transfers)
    if (!transfer || !transfer->resources_ || !transfer->resources_->staged ||
        transfer->resources_->runtime != batch_runtime ||
        (replay && transfer->resources_->request.physical_binding ==
                       PreparedVulkanPhysicalBinding::CoveringCommandMember) ||
        transfer->resources_->runtime->runtime_identity() !=
            expected_runtime_identity)
      admitted_transfer_fault();

  const auto contiguous_batch = transfers.front()->resources_->contiguous_batch;
  for (const auto *transfer : transfers)
    if (static_cast<bool>(transfer->resources_->contiguous_batch) !=
        static_cast<bool>(contiguous_batch))
      admitted_transfer_fault();

  try {
    auto outcome = PreparedVulkanTransferOutcome::Success;
    for (auto *transfer : transfers) {
      auto &resources = *transfer->resources_;
      if (!begin_transfer(resources)) {
        outcome = PreparedVulkanTransferOutcome::Cancelled;
        continue;
      }
      if (resources.contiguous_batch) {
        ++resources.contiguous_batch->active_transfers;
        continue;
      }
      stage_upload(resources);
      const bool replay_copy =
          resources.request.physical_binding !=
          PreparedVulkanPhysicalBinding::CoveringCommandMember;
      if (resources.device_timing) {
        if (replay_copy)
          resources.device_timing.replay_begin(covering_command);
        else
          resources.device_timing.encode_begin(covering_command);
      }
      encode_copy_body(resources, covering_command);
      if (resources.device_timing) {
        if (replay_copy)
          resources.device_timing.replay_end(covering_command);
        else
          resources.device_timing.encode_end(covering_command);
      }
    }

    if (!contiguous_batch)
      return outcome;

    for (auto position = transfers.begin(); position != transfers.end();
         ++position) {
      auto &batch = *(*position)->resources_->contiguous_batch;
      const auto duplicate =
          std::find_if(transfers.begin(), position, [&](const auto *earlier) {
            return earlier->resources_->contiguous_batch.get() == &batch;
          });
      if (duplicate != position)
        continue;
      stage_batch_upload(batch, transfers);
      if (batch.active_transfers) {
        if (batch.device_timing)
          batch.device_timing.replay_begin(covering_command);
        if (!batch.host_to_device)
          encode_device_to_host_dependency(covering_command);
        covering_command.copyBuffer(
            batch.host_to_device ? batch.staging_buffer.buffer()
                                 : batch.device_buffer.buffer(),
            batch.host_to_device ? batch.device_buffer.buffer()
                                 : batch.staging_buffer.buffer(),
            batch.copy_regions.size(), batch.copy_regions.data());
        if (batch.device_timing)
          batch.device_timing.replay_end(covering_command);
      } else {
        if (batch.device_timing)
          batch.device_timing.cancel_before_submission();
        batch.state = ContiguousBatchState::Cancelled;
      }
    }
    return outcome;
  } catch (...) {
    admitted_transfer_fault();
  }
}

void PreparedVulkanTransfer::mark_composed_batch_submitted(
    std::span<PreparedVulkanTransfer *> transfers,
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (transfers.empty())
    return;
  if (!submission)
    admitted_transfer_fault();
  try {
    for (auto position = transfers.begin(); position != transfers.end();
         ++position) {
      auto &resources = *(*position)->resources_;
      if (resources.state.load(std::memory_order_acquire) ==
          PreparedVulkanTransferState::Cancelled)
        continue;
      if (resources.contiguous_batch) {
        auto &batch = *resources.contiguous_batch;
        const auto duplicate =
            std::find_if(transfers.begin(), position, [&](const auto *earlier) {
              return earlier->resources_->contiguous_batch.get() == &batch;
            });
        if (duplicate == position) {
          if (batch.state != ContiguousBatchState::Prepared ||
              !batch.active_transfers)
            admitted_transfer_fault();
          batch.command_buffer.mark_submitted();
          batch.queue_submission = submission;
          batch.state = ContiguousBatchState::Submitted;
          if (batch.device_timing)
            batch.device_timing.mark_submitted(&submission);
        }
      } else {
        if (resources.request.physical_binding !=
            PreparedVulkanPhysicalBinding::CoveringCommandMember)
          resources.command_buffer.mark_submitted();
        resources.queue_submission = submission;
        if (resources.device_timing)
          resources.device_timing.mark_submitted(&submission);
      }
      after_submit(resources);
    }
  } catch (...) {
    admitted_transfer_fault();
  }
}

PreparedVulkanTransferOutcome PreparedVulkanTransfer::submit_batch(
    std::span<PreparedVulkanTransfer *> transfers,
    std::vector<vk::CommandBuffer> &command_scratch) noexcept {
  if (transfers.empty())
    return PreparedVulkanTransferOutcome::Success;
  // Observe only the measured batch-submit owner. Diagnostics never wait
  // for completion or print while holding the runtime queue mutex.
  const auto diagnostic_begin = execution_diagnostic_timing_enabled()
      ? execution_diagnostic_now_nanoseconds() : 0;
  std::uint64_t diagnostic_staged = 0, diagnostic_locked = 0,
                diagnostic_submitted = 0, diagnostic_sequence = 0;
  if (command_scratch.capacity() < transfers.size())
    admitted_transfer_fault();
  const auto batch_runtime = transfers.front() && transfers.front()->resources_
                                 ? transfers.front()->resources_->runtime
                                 : nullptr;
  for (const auto *transfer : transfers)
    if (!transfer || !transfer->resources_ || !transfer->resources_->staged ||
        transfer->resources_->runtime != batch_runtime ||
        transfer->resources_->request.physical_binding ==
            PreparedVulkanPhysicalBinding::CoveringCommandMember)
      admitted_transfer_fault();

  const auto contiguous_batch = transfers.front()->resources_->contiguous_batch;
  const bool batched_commands =
      transfers.front()->resources_->request.physical_binding ==
      PreparedVulkanPhysicalBinding::BatchedCommandMember;
  for (const auto *transfer : transfers)
    if (static_cast<bool>(transfer->resources_->contiguous_batch) !=
            static_cast<bool>(contiguous_batch) ||
        (transfer->resources_->request.physical_binding ==
         PreparedVulkanPhysicalBinding::BatchedCommandMember) !=
            batched_commands)
      admitted_transfer_fault();
  if (batched_commands &&
      (!transfers.back()->resources_->fence ||
       std::any_of(transfers.begin(), transfers.end() - 1,
                   [](const auto *transfer) {
                     return bool(transfer->resources_->fence);
                   })))
    admitted_transfer_fault();

  try {
    command_scratch.clear();
    TransferResources *last_active = nullptr;
    auto outcome = PreparedVulkanTransferOutcome::Success;

    for (auto *transfer : transfers) {
      auto &resources = *transfer->resources_;
      if (!begin_transfer(resources)) {
        outcome = PreparedVulkanTransferOutcome::Cancelled;
        continue;
      }
      if (resources.contiguous_batch)
        ++resources.contiguous_batch->active_transfers;
      else {
        stage_upload(resources);
        command_scratch.push_back(resources.command_buffer.submission_handle());
      }
      last_active = &resources;
    }

    if (contiguous_batch) {
      for (auto position = transfers.begin(); position != transfers.end();
           ++position) {
        auto &batch = *(*position)->resources_->contiguous_batch;
        const auto duplicate =
            std::find_if(transfers.begin(), position, [&](const auto *earlier) {
              return earlier->resources_->contiguous_batch.get() == &batch;
            });
        if (duplicate == position)
          stage_batch_upload(batch, transfers);
      }
      for (auto position = transfers.begin(); position != transfers.end();
           ++position) {
        auto *transfer = *position;
        auto &batch = *transfer->resources_->contiguous_batch;
        const auto duplicate =
            std::find_if(transfers.begin(), position, [&](const auto *earlier) {
              return earlier->resources_->contiguous_batch.get() == &batch;
            });
        if (duplicate != position)
          continue;
        if (batch.state == ContiguousBatchState::Prepared &&
            batch.active_transfers) {
          command_scratch.push_back(batch.command_buffer.submission_handle());
          batch.command_buffer.mark_submitted();
        }
      }
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::VulkanQueueSubmission);
      std::lock_guard<std::mutex> lock(batch_runtime->queue_mutex());
      std::size_t command_index = 0;
      for (auto *transfer : transfers) {
        auto &batch = *transfer->resources_->contiguous_batch;
        if (batch.state != ContiguousBatchState::Prepared)
          continue;
        if (!batch.active_transfers) {
          if (batch.device_timing)
            batch.device_timing.cancel_before_submission();
          batch.state = ContiguousBatchState::Cancelled;
          continue;
        }
        if (command_index >= command_scratch.size())
          admitted_transfer_fault();
        const auto command = command_scratch[command_index++];
        const vk::SubmitInfo submit_info(0, nullptr, nullptr, 1, &command);
        batch_runtime->reset_fence_for_submission(batch.fence);
        batch.queue_submission =
            batch_runtime->prepare_queue_submission_locked(*batch.fence);
        batch_runtime->submit_compute_queue(submit_info, *batch.fence);
        batch_runtime->finish_queue_submission_locked(batch.queue_submission);
        batch.state = ContiguousBatchState::Submitted;
        if (batch.device_timing)
          batch.device_timing.mark_submitted(&batch.queue_submission);
      }
    } else if (last_active) {
      vk::SubmitInfo submit_info({}, {}, command_scratch);
      for (auto *transfer : transfers) {
        auto &resources = *transfer->resources_;
        if (resources.state.load(std::memory_order_acquire) !=
            PreparedVulkanTransferState::Cancelled)
          resources.command_buffer.mark_submitted();
      }
      if (diagnostic_begin)
        diagnostic_staged = execution_diagnostic_now_nanoseconds();
      {
        ExecutionDiagnosticTimingScope timing(
            ExecutionDiagnosticStage::VulkanQueueSubmission);
        std::lock_guard<std::mutex> lock(batch_runtime->queue_mutex());
        if (diagnostic_begin)
          diagnostic_locked = execution_diagnostic_now_nanoseconds();
        auto &fence = batched_commands
                          ? transfers.back()->resources_->fence
                          : last_active->fence;
        batch_runtime->reset_fence_for_submission(fence);
        auto submission =
            batch_runtime->prepare_queue_submission_locked(*fence);
        batch_runtime->submit_compute_queue(submit_info, *fence);
        batch_runtime->finish_queue_submission_locked(submission);
        if (diagnostic_begin) {
          diagnostic_submitted = execution_diagnostic_now_nanoseconds();
          diagnostic_sequence = submission.diagnostic_sequence();
        }
        for (auto *transfer : transfers) {
          auto &resources = *transfer->resources_;
          if (resources.state.load(std::memory_order_acquire) !=
              PreparedVulkanTransferState::Cancelled)
            resources.queue_submission = submission;
        }
      }
    }
    if (last_active) {
      for (auto *transfer : transfers) {
        auto &resources = *transfer->resources_;
        if (resources.state.load(std::memory_order_acquire) ==
            PreparedVulkanTransferState::Cancelled)
          continue;
        if (!resources.contiguous_batch && resources.device_timing)
          resources.device_timing.mark_submitted(&resources.queue_submission);
        after_submit(resources);
      }
    }
    if (diagnostic_sequence)
      execution_diagnostic_trace(stderr,
                   "diagnostic_transfer_submit runtime=%llu sequence=%llu "
                   "members=%zu begin_ns=%llu staged_ns=%llu locked_ns=%llu "
                   "submitted_ns=%llu end_ns=%llu\n",
                   static_cast<unsigned long long>(batch_runtime->runtime_identity()),
                   static_cast<unsigned long long>(diagnostic_sequence),
                   transfers.size(),
                   static_cast<unsigned long long>(diagnostic_begin),
                   static_cast<unsigned long long>(diagnostic_staged),
                   static_cast<unsigned long long>(diagnostic_locked),
                   static_cast<unsigned long long>(diagnostic_submitted),
                   static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
    return outcome;
  } catch (...) {
    admitted_transfer_fault();
  }
}

PreparedVulkanTransferBatchCompletion
PreparedVulkanTransfer::complete_submitted_batch_impl(
    std::span<PreparedVulkanTransfer *> transfers,
    const VulkanQueueCompletionAuthority *covering_completion,
    ExecutionDiagnosticFenceRole covering_role) noexcept {
  if (transfers.empty())
    return {};
  const auto batch_runtime = transfers.front() && transfers.front()->resources_
                                 ? transfers.front()->resources_->runtime
                                 : nullptr;
  const auto contiguous_batch = transfers.front()->resources_->contiguous_batch;
  const bool grouped = static_cast<bool>(contiguous_batch);
  TransferResources *last_active = nullptr;
  std::size_t active_count = 0;
  auto outcome = PreparedVulkanTransferOutcome::Success;
  VulkanQueueCompletionAuthority queue_completion;
  for (auto *transfer : transfers) {
    if (!transfer || !transfer->resources_ ||
        transfer->resources_->runtime != batch_runtime ||
        static_cast<bool>(transfer->resources_->contiguous_batch) != grouped)
      admitted_transfer_fault();
    auto &resources = *transfer->resources_;
    // A covering-only member has no independent command or fence; only the
    // parent's typed completed prefix may retire it and permit publication.
    if (resources.request.physical_binding ==
            PreparedVulkanPhysicalBinding::CoveringCommandMember &&
        !covering_completion)
      admitted_transfer_fault();
    const auto state = resources.state.load(std::memory_order_acquire);
    if (state == PreparedVulkanTransferState::Cancelled) {
      outcome = PreparedVulkanTransferOutcome::Cancelled;
      continue;
    }
    if (state != PreparedVulkanTransferState::Submitted &&
        state != PreparedVulkanTransferState::CancellationRequested)
      admitted_transfer_fault();
    last_active = &resources;
    ++active_count;
  }
  try {
    if (grouped) {
      for (auto *transfer : transfers) {
        auto &batch = *transfer->resources_->contiguous_batch;
        if (batch.state == ContiguousBatchState::Completed ||
            batch.state == ContiguousBatchState::Cancelled)
          continue;
        if (batch.state != ContiguousBatchState::Submitted ||
            !batch.queue_submission)
          admitted_transfer_fault();
        if (covering_completion) {
          if (!covering_completion->covers(batch.queue_submission))
            admitted_transfer_fault();
          queue_completion = *covering_completion;
          if (covering_role == ExecutionDiagnosticFenceRole::TransformerUnit)
            batch_runtime->instrumentation()
                .transfer_completions_covered_by_transformer.fetch_add(
                    1, std::memory_order_relaxed);
        } else {
          queue_completion = batch_runtime->wait_for_queue_submission(
              batch.queue_submission,
              batch.host_to_device
                  ? ExecutionDiagnosticFenceRole::TransferHostToDevice
                  : ExecutionDiagnosticFenceRole::TransferDeviceToHost,
              batch.active_transfers, batch.observation.logical_segments);
        }
        batch.command_buffer.mark_settled();
        if (batch.device_timing)
          batch.device_timing.consume_after_completion();
        if (batch.host_to_device)
          batch_runtime->instrumentation().staging_upload_count.fetch_add(
              1, std::memory_order_relaxed);
        else
          batch_runtime->instrumentation().staging_download_count.fetch_add(
              1, std::memory_order_relaxed);
        const auto &resources = *transfer->resources_;
        record_execution_diagnostic_transfer(
            {batch.host_to_device
                 ? ExecutionDiagnosticTransferDirection::HostToDevice
                 : ExecutionDiagnosticTransferDirection::DeviceToHost,
             static_cast<std::uint32_t>(resources.request.bridge.contract.kind),
             batch.observation.batch_identity, batch.observation.transfer_bytes,
             true, false});
        batch.state = ContiguousBatchState::Completed;
      }
      for (auto *transfer : transfers) {
        auto &resources = *transfer->resources_;
        if (resources.state.load(std::memory_order_acquire) ==
            PreparedVulkanTransferState::Cancelled)
          continue;
        if (complete_transfer(resources, true) ==
            PreparedVulkanTransferOutcome::Cancelled)
          outcome = PreparedVulkanTransferOutcome::Cancelled;
      }
      return {outcome, queue_completion};
    }
    if (last_active) {
      if (!last_active->queue_submission)
        admitted_transfer_fault();
      if (covering_completion) {
        if (!covering_completion->covers(last_active->queue_submission))
          admitted_transfer_fault();
        queue_completion = *covering_completion;
        if (covering_role == ExecutionDiagnosticFenceRole::TransformerUnit)
          batch_runtime->instrumentation()
              .transfer_completions_covered_by_transformer.fetch_add(
                  active_count, std::memory_order_relaxed);
      } else {
        queue_completion = batch_runtime->wait_for_queue_submission(
            last_active->queue_submission,
            last_active->host_to_device
                ? ExecutionDiagnosticFenceRole::TransferHostToDevice
                : ExecutionDiagnosticFenceRole::TransferDeviceToHost,
            active_count, active_count);
      }
    }
    for (auto *transfer : transfers) {
      auto &resources = *transfer->resources_;
      if (resources.state.load(std::memory_order_acquire) ==
          PreparedVulkanTransferState::Cancelled)
        continue;
      if (resources.request.physical_binding !=
          PreparedVulkanPhysicalBinding::CoveringCommandMember)
        resources.command_buffer.mark_settled();
      // Mapped covering uploads were written/flushed before the segment. They
      // still retain their bindings until this exact GPU completion.
      if (complete_transfer(resources, !resources.staged) ==
          PreparedVulkanTransferOutcome::Cancelled)
        outcome = PreparedVulkanTransferOutcome::Cancelled;
    }
    return {outcome, queue_completion};
  } catch (...) {
    admitted_transfer_fault();
  }
}

PreparedVulkanTransferOutcome PreparedVulkanTransfer::complete_submitted_batch(
    std::span<PreparedVulkanTransfer *> transfers) noexcept {
  return complete_submitted_batch_impl(transfers, nullptr).outcome;
}

PreparedVulkanTransferBatchCompletion
PreparedVulkanTransfer::complete_submitted_batch_with_completion(
    std::span<PreparedVulkanTransfer *> transfers) noexcept {
  return complete_submitted_batch_impl(transfers, nullptr);
}

PreparedVulkanTransferOutcome
PreparedVulkanTransfer::complete_submitted_batch_covered(
    std::span<PreparedVulkanTransfer *> transfers,
    const VulkanQueueCompletionAuthority &covering_completion,
    ExecutionDiagnosticFenceRole covering_role) noexcept {
  if (!covering_completion)
    admitted_transfer_fault();
  return complete_submitted_batch_impl(transfers, &covering_completion,
                                       covering_role)
      .outcome;
}

VulkanTransferCompletion PreparedVulkanTransfer::take_completion() noexcept {
  if (!resources_)
    admitted_transfer_fault();
  auto expected = PreparedVulkanTransferState::Completed;
  if (!resources_->state.compare_exchange_strong(
          expected, PreparedVulkanTransferState::CompletionTaken,
          std::memory_order_acq_rel))
    admitted_transfer_fault();
  return VulkanTransferCompletion(std::move(resources_));
}

VulkanTransferCompletion::VulkanTransferCompletion(
    std::shared_ptr<Resources> resources) noexcept
    : resources_(std::move(resources)) {
  live_completion_authorities.fetch_add(1, std::memory_order_relaxed);
}

VulkanTransferCompletion::VulkanTransferCompletion(
    VulkanTransferCompletion &&other) noexcept
    : resources_(std::move(other.resources_)) {}

VulkanTransferCompletion &
VulkanTransferCompletion::operator=(VulkanTransferCompletion &&other) noexcept {
  if (this != &other) {
    if (resources_)
      admitted_transfer_fault();
    resources_ = std::move(other.resources_);
  }
  return *this;
}

VulkanTransferCompletion::~VulkanTransferCompletion() {
  if (!resources_)
    return;
  live_completion_authorities.fetch_sub(1, std::memory_order_relaxed);
  if (resources_->state.load(std::memory_order_acquire) !=
      PreparedVulkanTransferState::Acknowledged)
    admitted_transfer_fault();
}

VulkanTransferCompletion::operator bool() const noexcept {
  return static_cast<bool>(resources_);
}

std::uint64_t VulkanTransferCompletion::semantic_identity() const noexcept {
  if (!resources_)
    admitted_transfer_fault();
  return resources_->request.semantic_identity;
}

std::uint64_t VulkanTransferCompletion::operation_identity() const noexcept {
  if (!resources_)
    admitted_transfer_fault();
  return resources_->request.operation_identity;
}

std::size_t VulkanTransferCompletion::size_bytes() const noexcept {
  if (!resources_)
    admitted_transfer_fault();
  return resources_->request.bridge.source.size_bytes;
}

void VulkanTransferCompletion::acknowledge() noexcept {
  if (!resources_)
    admitted_transfer_fault();
  auto expected = PreparedVulkanTransferState::CompletionTaken;
  if (!resources_->state.compare_exchange_strong(
          expected, PreparedVulkanTransferState::Acknowledged,
          std::memory_order_acq_rel))
    admitted_transfer_fault();
  live_completion_authorities.fetch_sub(1, std::memory_order_relaxed);
  resources_.reset();
}

RetainedVulkanTransferProgram::RetainedVulkanTransferProgram(
    std::shared_ptr<VulkanTransferCompletion::Resources> resources) noexcept
    : resources_(std::move(resources)) {}

RetainedVulkanTransferProgram
RetainedVulkanTransferProgram::prepare(PreparedVulkanTransferRequest request,
                                       vulformer::SourceLocation origin) {
  if (request.physical_binding !=
      PreparedVulkanPhysicalBinding::CoveringCommandMember)
    throw std::invalid_argument(
        "retained transfer requires a covering command");
  return from_prepared(
      PreparedVulkanTransfer::prepare(std::move(request), origin));
}

RetainedVulkanTransferProgram
RetainedVulkanTransferProgram::from_prepared(PreparedVulkanTransfer prepared) {
  if (!prepared.resources_ || prepared.resources_.use_count() != 1 ||
      prepared.state() != PreparedVulkanTransferState::Unsubmitted ||
      prepared.resources_->request.physical_binding !=
          PreparedVulkanPhysicalBinding::CoveringCommandMember)
    throw std::invalid_argument(
        "retained transfer requires an unsubmitted covering copy");
  // Query pairs are logical-operation claims and cannot live in an immutable
  // replay body. Preserve normal host timing on each bound invocation instead.
  if (prepared.resources_->device_timing)
    prepared.resources_->device_timing.cancel_before_submission();
  prepared.resources_->device_timing = {};
  return RetainedVulkanTransferProgram(std::move(prepared.resources_));
}

void RetainedVulkanTransferProgram::encode(vk::CommandBuffer command) {
  if (!resources_ || recorded_ || !command || resources_.use_count() != 1)
    throw std::logic_error("retained transfer cannot be encoded");
  encode_copy_body(*resources_, command);
  recorded_ = true;
}

PreparedVulkanTransfer RetainedVulkanTransferProgram::bind_invocation() {
  if (!resources_ || !recorded_ || resources_.use_count() != 1)
    throw std::logic_error("retained transfer still has invocation borrowers");
  const auto state = resources_->state.load(std::memory_order_acquire);
  if (state != PreparedVulkanTransferState::Unsubmitted &&
      state != PreparedVulkanTransferState::Acknowledged &&
      state != PreparedVulkanTransferState::Cancelled)
    throw std::logic_error("retained transfer invocation has not settled");
  resources_->device_timing = {};
  prepare_copy_timing(*resources_);
  if (resources_->device_timing)
    resources_->device_timing.adopt_retained_encoding();
  resources_->queue_submission = {};
  resources_->state.store(PreparedVulkanTransferState::Unsubmitted,
                          std::memory_order_release);
  return PreparedVulkanTransfer(resources_);
}

PreparedVulkanTransferOutcome RetainedVulkanTransferProgram::stage_invocation(
    PreparedVulkanTransfer &invocation) noexcept {
  if (!recorded_ || !resources_ || invocation.resources_ != resources_)
    admitted_transfer_fault();
  try {
    if (!begin_transfer(*resources_))
      return PreparedVulkanTransferOutcome::Cancelled;
    stage_upload(*resources_);
    return PreparedVulkanTransferOutcome::Success;
  } catch (...) {
    admitted_transfer_fault();
  }
}

VulkanTransferLiveOwnership vulkan_transfer_live_ownership() noexcept {
  return {live_prepared_resources.load(std::memory_order_relaxed),
          live_completion_authorities.load(std::memory_order_relaxed)};
}

} // namespace vulformer

#endif
