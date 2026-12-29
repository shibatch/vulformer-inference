#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"

#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/vulkan_provider/single_gpu_transformer_unit.hpp"
#include "execution/vulkan_provider/vulkan_timing.hpp"
#include "tensor_slice_lowering.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

namespace vulformer {

struct SingleGpuResidentRootAuthority::Impl {
  SingleGpuResidentRootKind kind =
      SingleGpuResidentRootKind::ImmutableModelTensor;
  VulkanBufferSlice destination;
  std::uint64_t runtime_identity = 0;
  std::string semantic_role;
  std::uint32_t representation_revision = 0;
  std::shared_ptr<const void> primary_owner;
  std::shared_ptr<const void> secondary_owner;
  std::shared_ptr<const TensorStorage> source_storage;
  std::uint64_t model_package_identity = 0;
  std::uint64_t tensor_identity = 0;
  std::uint64_t source_payload_identity = 0;
  std::uint64_t generation = 0;
  std::size_t source_offset_bytes = 0;
  std::size_t source_size_bytes = 0;
  QuantizedVulkanSourceAuthority quantized_source;
  QuantizedVulkanResidentAuthority quantized_resident;
  std::shared_ptr<const QuantizedVulkanGroupedExpertAtlas> grouped_expert_atlas;
  SingleGpuGroupedExpertAtlasRootKind grouped_expert_atlas_range =
      SingleGpuGroupedExpertAtlasRootKind::Payload0;
  RequestId request;
  ModelExecutionUnitIdentity unit;
  std::uint64_t operation_identity = 0;
  std::uint64_t request_epoch = 0;
};

struct SingleGpuRootRequirementAuthority::Impl {
  SingleGpuResidentRootKind kind =
      SingleGpuResidentRootKind::ImmutableModelTensor;
  Place destination_place;
  std::uint64_t destination_storage_identity = 0;
  std::size_t destination_offset_bytes = 0;
  std::size_t destination_size_bytes = 0;
  std::uint64_t runtime_identity = 0;
  std::string semantic_role;
  std::uint32_t representation_revision = 0;
  std::shared_ptr<const void> model_package_owner;
  std::shared_ptr<const TensorStorage> source_storage;
  std::uint64_t model_package_identity = 0;
  std::uint64_t tensor_identity = 0;
  std::uint64_t source_payload_identity = 0;
  std::uint64_t generation = 0;
  std::size_t source_offset_bytes = 0;
  std::size_t source_size_bytes = 0;
  QuantizedVulkanSourceAuthority quantized_source;
  QuantizedVulkanResidentAuthority quantized_resident;
  std::shared_ptr<const QuantizedVulkanGroupedExpertAtlas> grouped_expert_atlas;
  SingleGpuGroupedExpertAtlasRootKind grouped_expert_atlas_range =
      SingleGpuGroupedExpertAtlasRootKind::Payload0;
  RequestId request;
  ModelExecutionUnitIdentity unit;
  std::uint64_t operation_identity = 0;
  std::uint64_t request_epoch = 0;
  std::shared_ptr<const void> manifest_owner;
};

struct SingleGpuHostRootAuthority::Impl {
  std::shared_ptr<const void> model_package_owner;
  std::shared_ptr<const TensorStorage> source_storage;
  std::string root_key;
  std::uint64_t model_package_identity = 0;
  std::uint64_t tensor_identity = 0;
  std::uint64_t source_payload_identity = 0;
  std::uint64_t generation = 0;
  std::size_t source_offset_bytes = 0;
  std::size_t source_size_bytes = 0;
  std::uint32_t representation_revision = 0;
  QuantizedVulkanSourceAuthority quantized_source;
  QuantizedVulkanResidentAuthority quantized_resident;
  std::shared_ptr<const QuantizedVulkanGroupedExpertAtlas> grouped_expert_atlas;
  SingleGpuGroupedExpertAtlasRootKind grouped_expert_atlas_range =
      SingleGpuGroupedExpertAtlasRootKind::Payload0;
};

struct SingleGpuManifestPredecessorEntry {
  std::string root_key;
  Place destination_place;
  std::uint64_t destination_storage_identity = 0;
  std::size_t destination_offset_bytes = 0;
  std::size_t destination_size_bytes = 0;
  std::uint64_t runtime_identity = 0;
  RequestId request;
  ModelExecutionUnitIdentity unit;
  std::uint64_t operation_identity = 0;
  std::uint64_t request_epoch = 0;
  std::uint64_t storage_generation = 0;
  std::string semantic_role;
  std::uint32_t representation_revision = 0;
};

struct SingleGpuManifestImmutableBinding {
  std::string binding_key;
  std::string root_key;
  std::size_t source_index = 0;
  Place destination_place;
  std::uint64_t destination_storage_identity = 0;
  std::size_t destination_offset_bytes = 0;
  std::size_t destination_size_bytes = 0;
  std::uint64_t runtime_identity = 0;
  std::size_t source_relative_offset = 0;
  std::string semantic_role;
  std::uint32_t representation_revision = 0;
};

struct SingleGpuRootManifestAuthority::Impl {
  std::shared_ptr<const void> model_package_owner;
  std::uint64_t model_package_identity = 0;
  // Built once at issue; invocation manifests share the inventory and key index.
  using Inventory =
      std::vector<std::shared_ptr<const SingleGpuHostRootAuthority::Impl>>;
  std::shared_ptr<const Inventory> inventory;
  std::shared_ptr<const std::map<std::string, std::size_t>> inventory_index;
  struct ImmutableGroup {
    std::shared_ptr<const std::vector<SingleGpuManifestImmutableBinding>> bindings;
    std::vector<SingleGpuRootRequirementAuthority> requirements;
  };
  // Groups contain no predecessor state. Requirement issuers point to bindings,
  // not their containing group, so cached requirements cannot create a cycle.
  std::vector<std::shared_ptr<const ImmutableGroup>> immutable_groups;
  bool has_binding_key(std::string_view key) const {
    for (const auto &group : immutable_groups)
      for (const auto &entry : *group->bindings)
        if (entry.binding_key == key)
          return true;
    return false;
  }
  bool has_root_key(std::string_view key) const {
    for (const auto &group : immutable_groups)
      for (const auto &entry : *group->bindings)
        if (entry.root_key == key)
          return true;
    return false;
  }
  std::vector<SingleGpuManifestPredecessorEntry> predecessors;
};

namespace {

struct SealedImmutableResidentCacheEntry {
  std::uint64_t runtime_identity = 0;
  std::uint64_t destination_storage_identity = 0;
  std::uint64_t generation = 0;
};

[[noreturn]] void
unit_invariant_fault(const vulformer::SourceLocation location =
                         vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("single-GPU Transformer unit", location);
}

bool same_unit(const ModelExecutionUnitIdentity &left,
               const ModelExecutionUnitIdentity &right) noexcept {
  return left == right;
}

void require_capacity(std::size_t actual, std::size_t limit,
                      const char *message) {
  if (actual > limit)
    throw std::length_error(std::string(message) + ": actual=" +
                            std::to_string(actual) +
                            " limit=" + std::to_string(limit));
}

bool diagnostic_ffn_up_deferred_batch_enabled() {
  const auto *value = std::getenv("VULFORMER_VULKAN_DIAGNOSTIC_FFN_UP_BATCH");
  if (!value || std::string_view(value) == "1")
    return true;
  if (std::string_view(value) == "0")
    return false;
  throw std::invalid_argument(
      "VULFORMER_VULKAN_DIAGNOSTIC_FFN_UP_BATCH must be 0 or 1");
}

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

void validate_resident_destination(const VulkanBufferSlice &destination) {
  if (!destination.buffer.is_valid() || !destination.place.is_gpu() ||
      !destination.place.is_local_only() ||
      destination.place != destination.buffer.place() ||
      destination.offset_bytes > destination.buffer.size() ||
      destination.size_bytes == 0 ||
      destination.size_bytes >
          destination.buffer.size() - destination.offset_bytes ||
      !(destination.buffer.usage() & vk::BufferUsageFlagBits::eStorageBuffer))
    throw std::invalid_argument("invalid M19.3 resident root destination");
}

struct GroupedExpertAtlasRootData {
  VulkanBufferSlice destination;
  std::uint64_t payload_identity = 0;
  std::uint64_t generation = 0;
};

// Resolves one exact immutable atlas-owned range. The retained atlas object
// pins every contributing resident and its offset table; its pointer and range
// kind are compared directly, so a derived hash would add no lifetime proof.
GroupedExpertAtlasRootData
grouped_expert_atlas_root_data(const QuantizedVulkanGroupedExpertAtlas &atlas,
                               SingleGpuGroupedExpertAtlasRootKind range_kind) {
  if (!atlas)
    throw std::invalid_argument("grouped expert atlas root is absent");
  VulkanBufferSlice destination;
  switch (range_kind) {
  case SingleGpuGroupedExpertAtlasRootKind::Payload0:
    destination = atlas.payload_range(0);
    break;
  case SingleGpuGroupedExpertAtlasRootKind::Payload1:
    if (atlas.payload_count() < 2)
      throw std::invalid_argument(
          "grouped expert atlas payload root is absent");
    destination = atlas.payload_range(1);
    break;
  case SingleGpuGroupedExpertAtlasRootKind::Bias:
    destination = atlas.bias_range();
    break;
  case SingleGpuGroupedExpertAtlasRootKind::OffsetTable:
    destination = atlas.device_offset_table();
    break;
  }
  validate_resident_destination(destination);
  const auto payload_identity =
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&atlas));
  // An atlas is immutable after construction. A replacement is a different
  // retained object, not another generation of this object's ranges.
  return {std::move(destination), payload_identity, 1};
}

// Settles a submitted transfer batch after a typed later queue completion has
// already proved that its copy commands finished.
void complete_covered_transfer_batch(
    std::span<PreparedVulkanTransfer *> transfers,
    const VulkanQueueCompletionAuthority &covering_completion) noexcept {
  if (transfers.empty() ||
      PreparedVulkanTransfer::complete_submitted_batch_covered(
          transfers, covering_completion) !=
          PreparedVulkanTransferOutcome::Success)
    unit_invariant_fault();
  for (auto *transfer : transfers) {
    auto completion = transfer->take_completion();
    if (!completion)
      unit_invariant_fault();
    completion.acknowledge();
  }
}

void cancel_transfer(PreparedVulkanTransfer &transfer) noexcept {
  if (!transfer)
    unit_invariant_fault();
  transfer.request_cancel();
  if (transfer.execute() != PreparedVulkanTransferOutcome::Cancelled)
    unit_invariant_fault();
}

// Attribute actual submitted matrix geometry even when composition bypasses
// the selector and per-dispatch timestamps. Call once per physical command,
// never once per logical peer; pointwise dispatches have no GEMM geometry.
void record_submitted_matrix_geometry(const VulkanRecordedDispatch &record,
                                      std::size_t members) noexcept {
  const auto &workload = record.detail.workload;
  if (workload.k && workload.n)
    record_execution_diagnostic_batch(
        {ExecutionDiagnosticBatchKind::SingleGpuGemm,
         static_cast<std::uint64_t>(record.kernel.id()), members,
         workload.rows, members, workload.rows});
}

void cancel_dispatch(PreparedSingleGpuTransformerGemm &dispatch) noexcept {
  if (!dispatch)
    unit_invariant_fault();
  dispatch.cancel_before_submission();
}

constexpr std::array<VulkanKernelId, 13> kStageKernels{
    VulkanKernelId::Float32RmsNorm,       VulkanKernelId::PreparedFloat32Gemm,
    VulkanKernelId::PreparedFloat32Gemm,  VulkanKernelId::PreparedFloat32Gemm,
    VulkanKernelId::Float32SplitHalfRope, VulkanKernelId::PreparedFloat32Gemm,
    VulkanKernelId::Float32ResidualAdd,   VulkanKernelId::Float32RmsNorm,
    VulkanKernelId::PreparedFloat32Gemm,  VulkanKernelId::PreparedFloat32Gemm,
    VulkanKernelId::Float32SiluMultiply,  VulkanKernelId::PreparedFloat32Gemm,
    VulkanKernelId::Float32ResidualAdd};

constexpr std::array<std::uint64_t, 13> kStageOperationOffsets{
    0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13};

} // namespace

SingleGpuResidentRootAuthority::SingleGpuResidentRootAuthority(
    std::shared_ptr<const Impl> impl) noexcept
    : impl_(std::move(impl)) {}

SingleGpuResidentRootAuthority::operator bool() const noexcept {
  return static_cast<bool>(impl_);
}

SingleGpuResidentRootKind
SingleGpuResidentRootAuthority::kind() const noexcept {
  if (!impl_)
    unit_invariant_fault();
  return impl_->kind;
}

const VulkanBufferSlice &
SingleGpuResidentRootAuthority::destination() const noexcept {
  if (!impl_)
    unit_invariant_fault();
  return impl_->destination;
}

std::uint64_t
SingleGpuResidentRootAuthority::runtime_identity() const noexcept {
  if (!impl_)
    unit_invariant_fault();
  return impl_->runtime_identity;
}

const std::string &
SingleGpuResidentRootAuthority::semantic_role() const noexcept {
  if (!impl_)
    unit_invariant_fault();
  return impl_->semantic_role;
}

std::uint32_t
SingleGpuResidentRootAuthority::representation_revision() const noexcept {
  if (!impl_)
    unit_invariant_fault();
  return impl_->representation_revision;
}

bool SingleGpuResidentRootAuthority::authenticates(
    const SingleGpuTransformerUnitIdentity &identity,
    const VulkanRuntime &runtime) const noexcept {
  if (!impl_ || impl_->runtime_identity != runtime.runtime_identity() ||
      impl_->destination.place != runtime.place() || !impl_->primary_owner ||
      !impl_->generation || impl_->semantic_role.empty() ||
      !impl_->representation_revision)
    return false;
  if (impl_->kind == SingleGpuResidentRootKind::ImmutableModelTensor)
    return impl_->secondary_owner &&
           (impl_->source_storage ||
            (impl_->quantized_source && impl_->quantized_resident) ||
            impl_->grouped_expert_atlas) &&
           impl_->model_package_identity && impl_->tensor_identity &&
           impl_->source_payload_identity;
  // Request-local unit order is stable even when ahead-of-time preparation
  // reserves globally unique operation identities out of execution order.
  return impl_->request == identity.request &&
         impl_->unit.request_id == identity.unit.request_id &&
         impl_->unit.unit_index < identity.unit.unit_index &&
         impl_->request_epoch == identity.request_epoch;
}

SingleGpuResidentRootAuthority seal_single_gpu_quantized_resident_root(
    std::shared_ptr<const void> model_package_owner,
    std::uint64_t model_package_identity, QuantizedVulkanSourceAuthority source,
    QuantizedVulkanResidentAuthority resident,
    const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanBufferSlice destination, std::string semantic_role,
    std::uint32_t representation_revision) {
  validate_resident_destination(destination);
  if (!model_package_owner || !model_package_identity || !source || !resident ||
      !runtime || semantic_role.empty() || !representation_revision ||
      model_package_identity !=
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(model_package_owner.get())) ||
      !resident.authenticates(source, representation_revision, *runtime) ||
      source.payload_count() != 1 ||
      destination.buffer.storage_identity() !=
          resident.device_buffer(0).storage_identity() ||
      destination.offset_bytes != resident.destination_offset(0) ||
      destination.size_bytes != resident.physical_payload_bytes(0))
    throw std::invalid_argument("invalid quantized M19.3 resident authority");
  auto impl = std::make_shared<SingleGpuResidentRootAuthority::Impl>();
  impl->kind = SingleGpuResidentRootKind::ImmutableModelTensor;
  impl->destination = std::move(destination);
  impl->runtime_identity = runtime->runtime_identity();
  impl->semantic_role = std::move(semantic_role);
  impl->representation_revision = representation_revision;
  impl->primary_owner = std::move(model_package_owner);
  impl->secondary_owner = runtime;
  impl->model_package_identity = model_package_identity;
  impl->tensor_identity = static_cast<std::uint64_t>(
      reinterpret_cast<std::uintptr_t>(source.payload_data(0)));
  impl->source_payload_identity = impl->tensor_identity;
  impl->generation = resident.destination_generation(0);
  impl->source_size_bytes = resident.physical_payload_bytes(0);
  impl->quantized_source = std::move(source);
  impl->quantized_resident = std::move(resident);
  return SingleGpuResidentRootAuthority(std::move(impl));
}

// Seals model-static grouped descriptor storage after atlas construction has
// validated all contributing packed residents and optional bias rows.
SingleGpuResidentRootAuthority seal_single_gpu_grouped_expert_atlas_root(
    std::shared_ptr<const void> model_package_owner,
    std::uint64_t model_package_identity,
    std::shared_ptr<const QuantizedVulkanGroupedExpertAtlas> atlas,
    SingleGpuGroupedExpertAtlasRootKind range_kind, std::string semantic_role,
    std::uint32_t representation_revision) {
  if (!model_package_owner || !model_package_identity || !atlas ||
      semantic_role.empty() || !representation_revision ||
      model_package_identity !=
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(model_package_owner.get())))
    throw std::invalid_argument("invalid grouped expert atlas resident root");
  auto data = grouped_expert_atlas_root_data(*atlas, range_kind);
  auto impl = std::make_shared<SingleGpuResidentRootAuthority::Impl>();
  impl->kind = SingleGpuResidentRootKind::ImmutableModelTensor;
  impl->destination = std::move(data.destination);
  impl->runtime_identity =
      impl->destination.buffer.runtime()->runtime_identity();
  impl->semantic_role = std::move(semantic_role);
  impl->representation_revision = representation_revision;
  impl->primary_owner = std::move(model_package_owner);
  impl->secondary_owner = atlas;
  impl->model_package_identity = model_package_identity;
  impl->tensor_identity =
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(atlas.get()));
  impl->source_payload_identity = data.payload_identity;
  impl->generation = data.generation;
  impl->source_size_bytes = impl->destination.size_bytes;
  impl->grouped_expert_atlas = std::move(atlas);
  impl->grouped_expert_atlas_range = range_kind;
  return SingleGpuResidentRootAuthority(std::move(impl));
}

// Validates the immutable source/destination binding before either an
// individual submission or a layer-batched submission may consume it.
void validate_single_gpu_immutable_upload(
    const PreparedVulkanTransfer &transfer,
    const SingleGpuImmutableResidentUploadSpec &spec,
    PreparedVulkanTransferState expected_state) {
  validate_resident_destination(spec.destination);
  if (!transfer || transfer.state() != expected_state ||
      transfer.bridge().contract.kind != PhysicalBridgeKind::HostToDevice ||
      !spec.model_package_owner || !spec.source_storage ||
      !spec.model_package_identity || !spec.tensor_identity ||
      !spec.source_payload_identity || !spec.upload_generation ||
      spec.semantic_role.empty() || !spec.representation_revision ||
      !spec.source_storage->is_host_storage() ||
      spec.source_offset_bytes > spec.source_storage->capacity_bytes() ||
      spec.destination.size_bytes >
          spec.source_storage->capacity_bytes() - spec.source_offset_bytes ||
      transfer.bridge().source.storage_identity !=
          spec.source_storage->storage_identity() ||
      transfer.bridge().source.offset_bytes != spec.source_offset_bytes ||
      transfer.bridge().source.size_bytes != spec.destination.size_bytes ||
      transfer.device_buffer_identity() !=
          spec.destination.buffer.storage_identity() ||
      transfer.bridge().destination.offset_bytes !=
          spec.destination.offset_bytes ||
      transfer.bridge().destination.size_bytes != spec.destination.size_bytes ||
      transfer.runtime_identity() !=
          spec.destination.buffer.runtime()->runtime_identity() ||
      spec.model_package_identity !=
          static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
              spec.model_package_owner.get())) ||
      spec.tensor_identity != spec.source_storage->storage_identity() ||
      spec.source_payload_identity !=
          static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
              spec.source_storage->host_ptr() + spec.source_offset_bytes)))
    throw std::invalid_argument("invalid M19.3 immutable resident authority");
}

SingleGpuResidentRootAuthority execute_single_gpu_immutable_upload_and_seal(
    PreparedVulkanTransfer transfer,
    SingleGpuImmutableResidentUploadSpec spec) {
  validate_single_gpu_immutable_upload(
      transfer, spec, PreparedVulkanTransferState::Unsubmitted);
  if (transfer.execute() != PreparedVulkanTransferOutcome::Success)
    unit_invariant_fault();
  return seal_single_gpu_completed_immutable_upload(std::move(transfer),
                                                    std::move(spec));
}

SingleGpuResidentRootAuthority seal_single_gpu_completed_immutable_upload(
    PreparedVulkanTransfer transfer,
    SingleGpuImmutableResidentUploadSpec spec) {
  validate_single_gpu_immutable_upload(transfer, spec,
                                       PreparedVulkanTransferState::Completed);
  auto completion = transfer.take_completion();
  if (!completion || completion.size_bytes() != spec.destination.size_bytes)
    unit_invariant_fault();
  completion.acknowledge();
  auto impl = std::make_shared<SingleGpuResidentRootAuthority::Impl>();
  impl->kind = SingleGpuResidentRootKind::ImmutableModelTensor;
  impl->destination = std::move(spec.destination);
  impl->runtime_identity =
      impl->destination.buffer.runtime()->runtime_identity();
  impl->semantic_role = std::move(spec.semantic_role);
  impl->representation_revision = spec.representation_revision;
  impl->primary_owner = std::move(spec.model_package_owner);
  impl->secondary_owner =
      std::make_shared<const SealedImmutableResidentCacheEntry>(
          SealedImmutableResidentCacheEntry{
              impl->runtime_identity,
              impl->destination.buffer.storage_identity(),
              spec.upload_generation});
  impl->source_storage = std::move(spec.source_storage);
  impl->model_package_identity = spec.model_package_identity;
  impl->tensor_identity = spec.tensor_identity;
  impl->source_payload_identity = spec.source_payload_identity;
  impl->generation = spec.upload_generation;
  impl->source_offset_bytes = spec.source_offset_bytes;
  impl->source_size_bytes = impl->destination.size_bytes;
  return SingleGpuResidentRootAuthority(std::move(impl));
}

// Exact observations must still belong to a prepared dispatch. Completion
// consumes those observations, so validation cannot be postponed until sealing.
void SingleGpuResidentRootAuthority::validate_predecessor_dispatch(
    const PreparedSingleGpuFloat32Dispatch &dispatch,
    const SingleGpuPredecessorCompletionSpec &spec) {
  validate_resident_destination(spec.destination);
  if (!dispatch ||
      !dispatch.ready_for_composed_batch(spec.destination.buffer.runtime()) ||
      spec.request.value == 0 || !spec.unit.request_id.is_valid() ||
      spec.unit.request_id.raw_id() != spec.request.value ||
      !spec.operation_identity || !spec.request_epoch ||
      !spec.storage_generation || spec.semantic_role.empty() ||
      !spec.representation_revision)
    throw std::invalid_argument("invalid M19.3 predecessor resident authority");
  const auto &outputs = dispatch.observation().outputs;
  const auto same_slice = [&](const VulkanBufferSlice &value) {
    return value.place == spec.destination.place &&
           value.buffer.storage_identity() ==
               spec.destination.buffer.storage_identity() &&
           value.offset_bytes == spec.destination.offset_bytes &&
           value.size_bytes == spec.destination.size_bytes;
  };
  if (std::find_if(outputs.begin(), outputs.end(), same_slice) == outputs.end())
    throw std::invalid_argument("predecessor dispatch output mismatch");
}

// Allocates retained producer-publication state. The caller keeps it private
// until its dispatch completes or a copied input is ordered before consumers
// on the same queue; an acknowledged transfer can publish it directly.
SingleGpuResidentRootAuthority
SingleGpuResidentRootAuthority::prepare_predecessor_root(
    SingleGpuPredecessorCompletionSpec spec) {
  auto impl = std::make_shared<SingleGpuResidentRootAuthority::Impl>();
  impl->kind = SingleGpuResidentRootKind::PredecessorOutput;
  impl->destination = std::move(spec.destination);
  impl->runtime_identity =
      impl->destination.buffer.runtime()->runtime_identity();
  impl->semantic_role = std::move(spec.semantic_role);
  impl->representation_revision = spec.representation_revision;
  impl->primary_owner = impl->destination.buffer.runtime();
  impl->request = spec.request;
  impl->unit = spec.unit;
  impl->operation_identity = spec.operation_identity;
  impl->request_epoch = spec.request_epoch;
  impl->generation = spec.storage_generation;
  return SingleGpuResidentRootAuthority(std::move(impl));
}

// Singleton shares root validation/publication without allocating a batch.
SingleGpuResidentRootAuthority execute_single_gpu_predecessor_dispatch_and_seal(
    PreparedSingleGpuFloat32Dispatch dispatch,
    SingleGpuPredecessorCompletionSpec spec) {
  SingleGpuResidentRootAuthority::validate_predecessor_dispatch(dispatch, spec);
  auto root =
      SingleGpuResidentRootAuthority::prepare_predecessor_root(std::move(spec));
  dispatch.submit();
  dispatch.complete();
  return root;
}

PreparedSingleGpuPredecessorCohort PreparedSingleGpuPredecessorCohort::prepare(
    PreparedSingleGpuFloat32Dispatch dispatch,
    std::span<SingleGpuPredecessorCompletionSpec> members) {
  if (!dispatch || members.empty())
    throw std::invalid_argument("invalid predecessor cohort dispatch");
  const auto &outputs = dispatch.observation().outputs;
  if (outputs.size() != 1)
    throw std::invalid_argument("predecessor cohort output is ambiguous");
  const auto &cover = outputs.front();
  PreparedSingleGpuPredecessorCohort result;
  result.roots_.reserve(members.size());
  for (auto &spec : members) {
    validate_resident_destination(spec.destination);
    const auto relative_offset =
        spec.destination.offset_bytes >= cover.offset_bytes
            ? spec.destination.offset_bytes - cover.offset_bytes
            : std::numeric_limits<std::size_t>::max();
    if (spec.request.value == 0 || !spec.unit.request_id.is_valid() ||
        spec.unit.request_id.raw_id() != spec.request.value ||
        !spec.operation_identity || !spec.request_epoch ||
        !spec.storage_generation || spec.semantic_role.empty() ||
        !spec.representation_revision ||
        cover.place != spec.destination.place ||
        cover.buffer.storage_identity() !=
            spec.destination.buffer.storage_identity() ||
        relative_offset > cover.size_bytes ||
        spec.destination.size_bytes > cover.size_bytes - relative_offset)
      throw std::invalid_argument("invalid predecessor cohort member");
    result.roots_.push_back(
        SingleGpuResidentRootAuthority::prepare_predecessor_root(
            std::move(spec)));
  }
  result.dispatch_ = std::move(dispatch);
  return result;
}

PreparedSingleGpuPredecessorCohort::operator bool() const noexcept {
  return static_cast<bool>(dispatch_) && !roots_.empty();
}

std::span<const SingleGpuResidentRootAuthority>
PreparedSingleGpuPredecessorCohort::roots() const noexcept {
  return roots_;
}

PreparedSingleGpuFloat32Dispatch
PreparedSingleGpuPredecessorCohort::release_to_covering_submission() {
  if (!*this)
    throw std::logic_error("predecessor cohort has no pending dispatch");
  return std::move(dispatch_);
}

// Submit once without consuming the dispatch's completion or root lifetime.
void PreparedSingleGpuPredecessorCohort::submit() {
  if (!*this)
    throw std::logic_error("predecessor cohort has no pending dispatch");
  dispatch_.submit();
}

// Publish roots only after the exact submitted dispatch has completed.
std::vector<SingleGpuResidentRootAuthority>
PreparedSingleGpuPredecessorCohort::complete_and_seal() {
  if (!*this)
    throw std::logic_error("predecessor cohort has no submitted dispatch");
  dispatch_.complete();
  dispatch_ = {};
  return std::move(roots_);
}

std::vector<SingleGpuResidentRootAuthority>
PreparedSingleGpuPredecessorCohort::execute_and_seal() {
  submit();
  return complete_and_seal();
}

std::vector<SingleGpuResidentRootAuthority>
PreparedSingleGpuPredecessorCohort::seal_after_compiled_completion(
    const VulkanQueueSubmissionIdentity &submission,
    const VulkanQueueCompletionAuthority &completion) noexcept {
  if (!*this || !submission || !completion.covers(submission))
    unit_invariant_fault();
  dispatch_.adopt_retained_composed_command();
  dispatch_.mark_secondary_composed_batch_submitted(submission);
  dispatch_.complete_secondary_composed_batch_without_wait();
  dispatch_ = {};
  return std::move(roots_);
}

void PreparedSingleGpuPredecessorCohort::cancel_before_submission() noexcept {
  if (dispatch_)
    dispatch_.cancel_before_submission();
  dispatch_ = {};
  roots_.clear();
}

std::vector<SingleGpuResidentRootAuthority>
execute_single_gpu_predecessor_cohort_dispatch_and_seal(
    PreparedSingleGpuFloat32Dispatch dispatch,
    std::span<SingleGpuPredecessorCompletionSpec> members) {
  return PreparedSingleGpuPredecessorCohort::prepare(std::move(dispatch),
                                                     members)
      .execute_and_seal();
}

// A frozen independent cohort shares completion, not root identity. Validate
// all members first; no partial submission or root publication can precede a
// malformed later member or publication-state allocation failure.
std::vector<SingleGpuResidentRootAuthority>
execute_single_gpu_predecessor_dispatch_batch_and_seal(
    std::span<SingleGpuPredecessorDispatchCompletion> members,
    std::vector<vk::CommandBuffer> &command_scratch) {
  if (members.empty() || command_scratch.capacity() < members.size())
    throw std::invalid_argument("invalid M19.3 predecessor dispatch cohort");
  std::shared_ptr<VulkanRuntime> runtime;
  for (const auto &member : members) {
    SingleGpuResidentRootAuthority::validate_predecessor_dispatch(
        member.dispatch, member.spec);
    if (!runtime)
      runtime = member.spec.destination.buffer.runtime();
    else if (member.spec.destination.buffer.runtime() != runtime)
      throw std::invalid_argument(
          "predecessor dispatch cohort runtime mismatch");
  }
  std::vector<PreparedSingleGpuFloat32Dispatch *> dispatches;
  std::vector<SingleGpuResidentRootAuthority> roots;
  dispatches.reserve(members.size());
  roots.reserve(members.size());
  for (auto &member : members) {
    roots.push_back(SingleGpuResidentRootAuthority::prepare_predecessor_root(
        std::move(member.spec)));
    dispatches.push_back(&member.dispatch);
  }
  PreparedSingleGpuFloat32Dispatch::submit_batch(dispatches, command_scratch);
  PreparedSingleGpuFloat32Dispatch::complete_batch(dispatches);
  return roots;
}

SingleGpuResidentRootAuthority
SingleGpuResidentRootAuthority::immutable_subrange(
    VulkanBufferSlice destination, std::size_t source_relative_offset,
    std::string semantic_role) const {
  validate_resident_destination(destination);
  if (!impl_ ||
      impl_->kind != SingleGpuResidentRootKind::ImmutableModelTensor ||
      semantic_role.empty() ||
      destination.buffer.storage_identity() !=
          impl_->destination.buffer.storage_identity() ||
      destination.offset_bytes < impl_->destination.offset_bytes ||
      source_relative_offset > impl_->destination.size_bytes ||
      source_relative_offset !=
          destination.offset_bytes - impl_->destination.offset_bytes ||
      destination.size_bytes >
          impl_->destination.size_bytes - source_relative_offset)
    throw std::invalid_argument("invalid immutable resident subrange");
  auto derived = std::make_shared<Impl>(*impl_);
  derived->destination = std::move(destination);
  derived->semantic_role = std::move(semantic_role);
  derived->source_offset_bytes =
      checked_add(derived->source_offset_bytes, source_relative_offset,
                  "immutable resident subrange source offset overflow");
  derived->source_size_bytes = derived->destination.size_bytes;
  if (derived->source_storage)
    derived->source_payload_identity = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(derived->source_storage->host_ptr() +
                                         derived->source_offset_bytes));
  return SingleGpuResidentRootAuthority(std::move(derived));
}

SingleGpuRootRequirementAuthority
SingleGpuRootManifestAuthority::immutable_requirement(
    const std::string &binding_key) const {
  if (!impl_ || binding_key.empty())
    throw std::invalid_argument("invalid immutable root requirement");
  for (const auto &group : impl_->immutable_groups)
    for (std::size_t index = 0; index < group->bindings->size(); ++index)
      if ((*group->bindings)[index].binding_key == binding_key) {
        record_execution_diagnostic_timing(
            ExecutionDiagnosticStage::VulkanImmutableRootRequirementReuse, 0);
        return group->requirements[index];
      }
  throw std::invalid_argument("immutable root binding is absent");
}

SingleGpuRootRequirementAuthority
SingleGpuRootManifestAuthority::immutable_requirement_at(
    std::size_t group_index, std::size_t binding_index) const {
  const auto &group = impl_->immutable_groups[group_index];
  const auto &binding = (*group->bindings)[binding_index];
  const auto &source = *(*impl_->inventory)[binding.source_index];
  const auto source_offset =
      checked_add(source.source_offset_bytes, binding.source_relative_offset,
                  "immutable root requirement source offset overflow");
  if ((!source.source_storage && !source.quantized_source &&
       !source.grouped_expert_atlas) ||
      binding.source_relative_offset > source.source_size_bytes ||
      binding.destination_size_bytes >
          source.source_size_bytes - binding.source_relative_offset)
    throw std::invalid_argument("immutable root requirement exceeds source");
  auto requirement =
      std::make_shared<SingleGpuRootRequirementAuthority::Impl>();
  requirement->kind = SingleGpuResidentRootKind::ImmutableModelTensor;
  requirement->destination_place = binding.destination_place;
  requirement->destination_storage_identity =
      binding.destination_storage_identity;
  requirement->destination_offset_bytes = binding.destination_offset_bytes;
  requirement->destination_size_bytes = binding.destination_size_bytes;
  requirement->runtime_identity = binding.runtime_identity;
  requirement->semantic_role = binding.semantic_role;
  requirement->representation_revision = binding.representation_revision;
  requirement->model_package_owner = source.model_package_owner;
  requirement->source_storage = source.source_storage;
  requirement->model_package_identity = source.model_package_identity;
  requirement->tensor_identity = source.tensor_identity;
  requirement->source_payload_identity =
      source.source_storage
          ? static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
                source.source_storage->host_ptr() + source_offset))
          : source.source_payload_identity;
  requirement->generation = source.generation;
  requirement->source_offset_bytes = source_offset;
  requirement->source_size_bytes = binding.destination_size_bytes;
  requirement->quantized_source = source.quantized_source;
  requirement->quantized_resident = source.quantized_resident;
  requirement->grouped_expert_atlas = source.grouped_expert_atlas;
  requirement->grouped_expert_atlas_range = source.grouped_expert_atlas_range;
  requirement->manifest_owner = group->bindings;
  record_execution_diagnostic_timing(
      ExecutionDiagnosticStage::VulkanImmutableRootRequirementBuild, 0);
  return SingleGpuRootRequirementAuthority(std::move(requirement));
}

std::vector<SingleGpuRootRequirementAuthority>
SingleGpuRootManifestAuthority::immutable_requirements() const {
  if (!impl_)
    throw std::invalid_argument("invalid immutable root manifest");
  std::vector<SingleGpuRootRequirementAuthority> requirements;
  std::size_t count = 0;
  for (const auto &group : impl_->immutable_groups)
    count += group->requirements.size();
  requirements.reserve(count);
  for (const auto &group : impl_->immutable_groups)
    for (const auto &requirement : group->requirements) {
      requirements.push_back(requirement);
      record_execution_diagnostic_timing(
          ExecutionDiagnosticStage::VulkanImmutableRootRequirementReuse, 0);
    }
  return requirements;
}

SingleGpuRootManifestAuthority
SingleGpuRootManifestAuthority::with_immutable_bindings(
    std::vector<SingleGpuImmutableRootBindingSpec> bindings) const {
  if (!impl_ || bindings.empty())
    throw std::invalid_argument("invalid immutable root bindings");
  auto derived = std::make_shared<Impl>(*impl_);
  auto selected = std::make_shared<std::vector<SingleGpuManifestImmutableBinding>>();
  selected->reserve(bindings.size());
  for (auto &binding : bindings) {
    validate_resident_destination(binding.destination);
    const auto &inventory = *derived->inventory;
    const auto source = derived->inventory_index->find(binding.root_key);
    if (binding.binding_key.empty() || binding.root_key.empty() ||
        binding.semantic_role.empty() || !binding.representation_revision ||
        source == derived->inventory_index->end() ||
        binding.representation_revision != inventory[source->second]->representation_revision ||
        binding.source_relative_offset > inventory[source->second]->source_size_bytes ||
        binding.destination.size_bytes >
            inventory[source->second]->source_size_bytes - binding.source_relative_offset ||
        derived->has_binding_key(binding.binding_key) ||
        derived->has_root_key(binding.root_key) ||
        std::any_of(selected->begin(), selected->end(),
                    [&](const auto &entry) {
                      return entry.binding_key == binding.binding_key ||
                             entry.root_key == binding.root_key;
                    }) ||
        std::any_of(derived->predecessors.begin(), derived->predecessors.end(),
                    [&](const auto &entry) {
                      return entry.root_key == binding.binding_key;
                    }))
      throw std::invalid_argument("invalid immutable root binding");
    selected->push_back(
        {std::move(binding.binding_key), std::move(binding.root_key),
         source->second,
         binding.destination.place,
         binding.destination.buffer.storage_identity(),
         binding.destination.offset_bytes, binding.destination.size_bytes,
         binding.destination.buffer.runtime()->runtime_identity(),
         binding.source_relative_offset, std::move(binding.semantic_role),
         binding.representation_revision});
  }
  auto group = std::make_shared<Impl::ImmutableGroup>();
  group->bindings = std::move(selected);
  derived->immutable_groups.push_back(group);
  SingleGpuRootManifestAuthority result(std::move(derived));
  group->requirements.reserve(group->bindings->size());
  for (std::size_t index = 0; index < group->bindings->size(); ++index)
    group->requirements.push_back(result.immutable_requirement_at(
        result.impl_->immutable_groups.size() - 1, index));
  return result;
}

// Attach already validated fixed model bindings to this invocation. The exact
// inventory must agree; a template must never import another request's roots.
SingleGpuRootManifestAuthority
SingleGpuRootManifestAuthority::with_immutable_template(
    const SingleGpuRootManifestAuthority &fixed) const {
  if (!impl_ || !fixed.impl_ || impl_->inventory != fixed.impl_->inventory ||
      !impl_->immutable_groups.empty() || !fixed.impl_->predecessors.empty())
    throw std::invalid_argument("invalid immutable root template");
  for (const auto &predecessor : impl_->predecessors)
    if (fixed.impl_->has_binding_key(predecessor.root_key))
      throw std::invalid_argument("immutable template conflicts with predecessor");
  auto derived = std::make_shared<Impl>(*impl_);
  derived->immutable_groups = fixed.impl_->immutable_groups;
  return SingleGpuRootManifestAuthority(std::move(derived));
}

SingleGpuRootManifestAuthority SingleGpuRootManifestAuthority::with_predecessor(
    std::string root_key, VulkanBufferSlice destination, RequestId request,
    ModelExecutionUnitIdentity unit, std::uint64_t operation_identity,
    std::uint64_t request_epoch, std::uint64_t storage_generation,
    std::string semantic_role, std::uint32_t representation_revision) const {
  validate_resident_destination(destination);
  if (!impl_ || root_key.empty() || request.value == 0 ||
      !unit.request_id.is_valid() ||
      unit.request_id.raw_id() != request.value || !operation_identity ||
      !request_epoch || !storage_generation || semantic_role.empty() ||
      !representation_revision ||
      std::any_of(
          impl_->predecessors.begin(), impl_->predecessors.end(),
          [&](const auto &entry) { return entry.root_key == root_key; }) ||
      impl_->has_binding_key(root_key))
    throw std::invalid_argument("invalid predecessor root inventory");
  auto derived = std::make_shared<Impl>(*impl_);
  derived->predecessors.push_back(
      {std::move(root_key), destination.place,
       destination.buffer.storage_identity(), destination.offset_bytes,
       destination.size_bytes, destination.buffer.runtime()->runtime_identity(),
       request, std::move(unit), operation_identity, request_epoch,
       storage_generation, std::move(semantic_role), representation_revision});
  return SingleGpuRootManifestAuthority(std::move(derived));
}

SingleGpuRootRequirementAuthority
SingleGpuRootManifestAuthority::predecessor_requirement(
    const std::string &root_key) const {
  if (!impl_ || root_key.empty())
    throw std::invalid_argument("invalid predecessor root requirement");
  const auto found = std::find_if(
      impl_->predecessors.begin(), impl_->predecessors.end(),
      [&](const auto &entry) { return entry.root_key == root_key; });
  if (found == impl_->predecessors.end())
    throw std::invalid_argument("predecessor root key is absent");
  auto requirement =
      std::make_shared<SingleGpuRootRequirementAuthority::Impl>();
  requirement->kind = SingleGpuResidentRootKind::PredecessorOutput;
  requirement->destination_place = found->destination_place;
  requirement->destination_storage_identity =
      found->destination_storage_identity;
  requirement->destination_offset_bytes = found->destination_offset_bytes;
  requirement->destination_size_bytes = found->destination_size_bytes;
  requirement->runtime_identity = found->runtime_identity;
  requirement->semantic_role = found->semantic_role;
  requirement->representation_revision = found->representation_revision;
  requirement->generation = found->storage_generation;
  requirement->request = found->request;
  requirement->unit = found->unit;
  requirement->operation_identity = found->operation_identity;
  requirement->request_epoch = found->request_epoch;
  requirement->manifest_owner = impl_;
  return SingleGpuRootRequirementAuthority(std::move(requirement));
}

SingleGpuHostRootAuthority SingleGpuHostRootAuthority::issue(
    std::shared_ptr<const void> model_package_owner,
    std::uint64_t model_package_identity, std::string root_key,
    std::shared_ptr<const TensorStorage> source_storage,
    std::size_t source_offset_bytes, std::size_t source_size_bytes,
    std::uint64_t generation, std::uint32_t representation_revision) {
  if (!model_package_owner || !model_package_identity ||
      model_package_identity !=
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(model_package_owner.get())) ||
      root_key.empty() || !source_storage ||
      !source_storage->is_host_storage() ||
      source_offset_bytes > source_storage->capacity_bytes() ||
      source_size_bytes == 0 ||
      source_size_bytes >
          source_storage->capacity_bytes() - source_offset_bytes ||
      !generation || !representation_revision)
    throw std::invalid_argument("invalid single-GPU host root authority");
  auto impl = std::make_shared<Impl>();
  impl->model_package_owner = std::move(model_package_owner);
  impl->source_storage = std::move(source_storage);
  impl->root_key = std::move(root_key);
  impl->model_package_identity = model_package_identity;
  impl->tensor_identity = impl->source_storage->storage_identity();
  impl->source_payload_identity =
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
          impl->source_storage->host_ptr() + source_offset_bytes));
  impl->generation = generation;
  impl->source_offset_bytes = source_offset_bytes;
  impl->source_size_bytes = source_size_bytes;
  impl->representation_revision = representation_revision;
  return SingleGpuHostRootAuthority(std::move(impl));
}

SingleGpuHostRootAuthority SingleGpuHostRootAuthority::issue_quantized(
    std::shared_ptr<const void> model_package_owner,
    std::uint64_t model_package_identity, std::string root_key,
    QuantizedVulkanSourceAuthority source,
    QuantizedVulkanResidentAuthority resident,
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::uint32_t representation_revision) {
  if (!model_package_owner || !model_package_identity || root_key.empty() ||
      !source || !resident || !runtime || !representation_revision ||
      model_package_identity !=
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(model_package_owner.get())) ||
      source.payload_count() != 1 ||
      !resident.authenticates(source, representation_revision, *runtime))
    throw std::invalid_argument("invalid quantized single-GPU host root");
  auto impl = std::make_shared<Impl>();
  impl->model_package_owner = std::move(model_package_owner);
  impl->root_key = std::move(root_key);
  impl->model_package_identity = model_package_identity;
  impl->tensor_identity = static_cast<std::uint64_t>(
      reinterpret_cast<std::uintptr_t>(source.payload_data(0)));
  impl->source_payload_identity = impl->tensor_identity;
  impl->generation = resident.destination_generation(0);
  impl->source_size_bytes = resident.physical_payload_bytes(0);
  impl->representation_revision = representation_revision;
  impl->quantized_source = std::move(source);
  impl->quantized_resident = std::move(resident);
  return SingleGpuHostRootAuthority(std::move(impl));
}

// Adds one exact atlas-owned range to the immutable model manifest. This is
// derived device metadata, not a new upload: the matching resident root must
// retain the same atlas object and range kind.
SingleGpuHostRootAuthority
SingleGpuHostRootAuthority::issue_grouped_expert_atlas(
    std::shared_ptr<const void> model_package_owner,
    std::uint64_t model_package_identity, std::string root_key,
    std::shared_ptr<const QuantizedVulkanGroupedExpertAtlas> atlas,
    SingleGpuGroupedExpertAtlasRootKind range_kind,
    std::uint32_t representation_revision) {
  if (!model_package_owner || !model_package_identity || root_key.empty() ||
      !atlas || !representation_revision ||
      model_package_identity !=
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(model_package_owner.get())))
    throw std::invalid_argument("invalid grouped expert atlas host root");
  const auto data = grouped_expert_atlas_root_data(*atlas, range_kind);
  auto impl = std::make_shared<Impl>();
  impl->model_package_owner = std::move(model_package_owner);
  impl->root_key = std::move(root_key);
  impl->model_package_identity = model_package_identity;
  impl->tensor_identity =
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(atlas.get()));
  impl->source_payload_identity = data.payload_identity;
  impl->generation = data.generation;
  impl->source_size_bytes = data.destination.size_bytes;
  impl->representation_revision = representation_revision;
  impl->grouped_expert_atlas = std::move(atlas);
  impl->grouped_expert_atlas_range = range_kind;
  return SingleGpuHostRootAuthority(std::move(impl));
}

SingleGpuHostRootAuthority::SingleGpuHostRootAuthority(
    std::shared_ptr<const Impl> impl) noexcept
    : impl_(std::move(impl)) {}

SingleGpuHostRootAuthority::operator bool() const noexcept {
  return static_cast<bool>(impl_);
}

SingleGpuRootManifestAuthority SingleGpuRootManifestAuthority::issue(
    std::shared_ptr<const void> model_package_owner,
    std::uint64_t model_package_identity,
    std::vector<SingleGpuHostRootAuthority> inventory) {
  if (!model_package_owner || !model_package_identity || inventory.empty() ||
      model_package_identity !=
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(model_package_owner.get())))
    throw std::invalid_argument("invalid single-GPU root manifest owner");
  auto impl = std::make_shared<Impl>();
  impl->model_package_owner = std::move(model_package_owner);
  impl->model_package_identity = model_package_identity;
  auto shared_inventory = std::make_shared<Impl::Inventory>();
  shared_inventory->reserve(inventory.size());
  auto index = std::make_shared<std::map<std::string, std::size_t>>();
  for (auto &entry : inventory) {
    if (!entry.impl_ ||
        entry.impl_->model_package_owner != impl->model_package_owner ||
        entry.impl_->model_package_identity != impl->model_package_identity ||
        !index->emplace(entry.impl_->root_key, shared_inventory->size()).second)
      throw std::invalid_argument("invalid single-GPU root inventory");
    shared_inventory->push_back(std::move(entry.impl_));
  }
  // O(W log W) construction; invocation copies share both immutable owners.
  // map::find also avoids Debug lower_bound's linear partition validation.
  impl->inventory_index = std::move(index);
  impl->inventory = std::move(shared_inventory);
  return SingleGpuRootManifestAuthority(std::move(impl));
}

SingleGpuRootManifestAuthority::SingleGpuRootManifestAuthority(
    std::shared_ptr<const Impl> impl) noexcept
    : impl_(std::move(impl)) {}

SingleGpuRootManifestAuthority::operator bool() const noexcept {
  return static_cast<bool>(impl_);
}

bool SingleGpuRootManifestAuthority::authorizes(
    const SingleGpuRootRequirementAuthority &requirement) const noexcept {
  if (!impl_ || !requirement.impl_)
    return false;
  if (requirement.impl_->kind == SingleGpuResidentRootKind::PredecessorOutput)
    return requirement.impl_->manifest_owner.get() == impl_.get();
  return std::any_of(impl_->immutable_groups.begin(), impl_->immutable_groups.end(),
                     [&](const auto &group) {
                       return requirement.impl_->manifest_owner == group->bindings;
                     });
}

SingleGpuRootRequirementAuthority::SingleGpuRootRequirementAuthority(
    std::shared_ptr<const Impl> impl) noexcept
    : impl_(std::move(impl)) {}

SingleGpuRootRequirementAuthority::operator bool() const noexcept {
  return static_cast<bool>(impl_);
}

SingleGpuRootRequirementAuthority::Diagnostic
SingleGpuRootRequirementAuthority::diagnostic() const {
  if (!impl_)
    throw std::logic_error("root requirement diagnostic is absent");
  return {impl_->kind, impl_->semantic_role,
          impl_->destination_storage_identity, impl_->destination_offset_bytes,
          impl_->destination_size_bytes};
}

std::string SingleGpuRootRequirementAuthority::provider_mismatch_diagnostic(
    const SingleGpuResidentRootAuthority &resident) const {
  if (!impl_ || !resident.impl_)
    return "absent root authority";
  const auto same = [](bool value) { return value ? "1" : "0"; };
  return "same_place=" +
         std::string(same(impl_->destination_place ==
                          resident.impl_->destination.place)) +
         " same_runtime=" +
         same(impl_->runtime_identity == resident.impl_->runtime_identity) +
         " same_generation=" +
         same(impl_->generation == resident.impl_->generation) +
         " same_revision=" +
         same(impl_->representation_revision ==
              resident.impl_->representation_revision) +
         " same_request=" + same(impl_->request == resident.impl_->request) +
         " same_unit=" + same(impl_->unit == resident.impl_->unit) +
         " same_operation=" +
         same(impl_->operation_identity == resident.impl_->operation_identity) +
         " same_epoch=" +
         same(impl_->request_epoch == resident.impl_->request_epoch);
}

bool SingleGpuRootRequirementAuthority::authenticates_stage(
    const VulkanBufferSlice &destination, const std::string &semantic_role,
    const SingleGpuTransformerUnitIdentity &identity,
    const VulkanRuntime &runtime) const noexcept {
  if (!impl_ || impl_->runtime_identity != runtime.runtime_identity() ||
      impl_->destination_place != destination.place ||
      impl_->destination_storage_identity !=
          destination.buffer.storage_identity() ||
      impl_->destination_offset_bytes != destination.offset_bytes ||
      impl_->destination_size_bytes != destination.size_bytes ||
      impl_->semantic_role != semantic_role ||
      !impl_->representation_revision || !impl_->generation)
    return false;
  if (impl_->kind == SingleGpuResidentRootKind::ImmutableModelTensor)
    return impl_->model_package_owner &&
           (impl_->source_storage || impl_->quantized_source ||
            impl_->grouped_expert_atlas) &&
           impl_->model_package_identity && impl_->tensor_identity &&
           impl_->source_payload_identity &&
           impl_->source_size_bytes == destination.size_bytes;
  // Unit indices are the request-local execution order. Operation identities
  // only make independently reserved work unique: ahead-of-time preparation
  // may reserve a consumer before its predecessor is physically published.
  return impl_->request == identity.request &&
         impl_->unit.request_id == identity.unit.request_id &&
         impl_->unit.unit_index < identity.unit.unit_index &&
         impl_->request_epoch == identity.request_epoch;
}

bool SingleGpuRootRequirementAuthority::accepts(
    const PreparedVulkanTransfer &transfer) const noexcept {
  return impl_ &&
         impl_->kind == SingleGpuResidentRootKind::ImmutableModelTensor &&
         transfer &&
         transfer.bridge().contract.kind == PhysicalBridgeKind::HostToDevice &&
         transfer.runtime_identity() == impl_->runtime_identity &&
         transfer.bridge().source.storage_identity == impl_->tensor_identity &&
         transfer.bridge().source.offset_bytes == impl_->source_offset_bytes &&
         transfer.bridge().source.size_bytes == impl_->source_size_bytes &&
         transfer.device_buffer_identity() ==
             impl_->destination_storage_identity &&
         transfer.bridge().destination.offset_bytes ==
             impl_->destination_offset_bytes &&
         transfer.bridge().destination.size_bytes ==
             impl_->destination_size_bytes;
}

bool SingleGpuRootRequirementAuthority::accepts(
    const SingleGpuResidentRootAuthority &resident) const noexcept {
  if (!impl_ || !resident.impl_ || impl_->kind != resident.impl_->kind ||
      impl_->runtime_identity != resident.impl_->runtime_identity ||
      impl_->destination_place != resident.impl_->destination.place ||
      impl_->destination_storage_identity !=
          resident.impl_->destination.buffer.storage_identity() ||
      impl_->destination_offset_bytes !=
          resident.impl_->destination.offset_bytes ||
      impl_->destination_size_bytes != resident.impl_->destination.size_bytes ||
      impl_->generation != resident.impl_->generation ||
      impl_->semantic_role != resident.impl_->semantic_role ||
      impl_->representation_revision != resident.impl_->representation_revision)
    return false;
  if (impl_->kind == SingleGpuResidentRootKind::ImmutableModelTensor &&
      impl_->quantized_source)
    return resident.impl_->quantized_source &&
           impl_->quantized_source.same_identity(
               resident.impl_->quantized_source) &&
           impl_->quantized_resident.destination_generation(0) ==
               resident.impl_->quantized_resident.destination_generation(0);
  if (impl_->kind == SingleGpuResidentRootKind::ImmutableModelTensor &&
      impl_->grouped_expert_atlas)
    return impl_->grouped_expert_atlas ==
               resident.impl_->grouped_expert_atlas &&
           impl_->grouped_expert_atlas_range ==
               resident.impl_->grouped_expert_atlas_range &&
           impl_->model_package_owner == resident.impl_->primary_owner &&
           impl_->model_package_identity ==
               resident.impl_->model_package_identity &&
           impl_->tensor_identity == resident.impl_->tensor_identity &&
           impl_->source_payload_identity ==
               resident.impl_->source_payload_identity &&
           impl_->source_offset_bytes == resident.impl_->source_offset_bytes &&
           impl_->source_size_bytes == resident.impl_->source_size_bytes;
  if (impl_->kind == SingleGpuResidentRootKind::ImmutableModelTensor)
    return impl_->model_package_owner == resident.impl_->primary_owner &&
           impl_->source_storage == resident.impl_->source_storage &&
           impl_->model_package_identity ==
               resident.impl_->model_package_identity &&
           impl_->tensor_identity == resident.impl_->tensor_identity &&
           impl_->source_payload_identity ==
               resident.impl_->source_payload_identity &&
           impl_->source_offset_bytes == resident.impl_->source_offset_bytes &&
           impl_->source_size_bytes == resident.impl_->source_size_bytes;
  return impl_->request == resident.impl_->request &&
         impl_->unit == resident.impl_->unit &&
         impl_->operation_identity == resident.impl_->operation_identity &&
         impl_->request_epoch == resident.impl_->request_epoch;
}

struct PreparedSingleGpuTransformerGemm::Impl {
  // A packed direct stage has the same split physical/logical lifetime as a
  // complete-M quantized stage. The shared owner prevents layer composition
  // from expanding one cohort RMSNorm or binary operation back into one
  // dispatch per request merely to preserve request-local settlement.
  struct DirectBatch {
    PreparedSingleGpuFloat32Dispatch physical;
    std::atomic<std::size_t> active_members{0};
    std::atomic<bool> composed_completed{false};
    bool physical_resumed = false;
    // A graph-direct physical dispatch is already the final private command;
    // logical unit suspension must not reset its generation-pinned command
    // lease. Batches formed later from suspended logical members retain the
    // ordinary suspendable behavior.
    bool suspend_physical_with_members = true;
  };

  // Retains one complete-M physical operation shared by the logical members
  // of a pre-attention cohort.  Logical handles never own a second dispatch.
  struct QuantizedBatch {
    PreparedQuantizedVulkanGemm physical;
    std::atomic<std::size_t> active_members{0};
    std::atomic<bool> composed_completed{false};
    // Distinct settled logical handles may attempt the same idle handoff.
    // Only one may move the physical owner after the last logical completion.
    std::atomic_flag reusable_resources_taken = ATOMIC_FLAG_INIT;
    bool physical_resumed = false;
  };

  bool selected = false;
  bool selected_batch = false;
  bool batch_prepared = false;
  PreparedSingleGpuFloat32Dispatch dispatch;
  std::shared_ptr<DirectBatch> direct_batch;
  bool direct_batch_member_active = false;
  std::optional<VulkanRecordedDispatch> logical_direct_record;
  PreparedQuantizedVulkanGemm quantized_dispatch;
  std::shared_ptr<QuantizedBatch> quantized_batch;
  std::shared_ptr<QuantizedBatch> quantized_batch_candidate;
  bool quantized_batch_member_active = false;
  std::optional<VulkanRecordedDispatch> logical_quantized_record;
  SingleGpuFloat32DispatchObservation observation;
  PhysicalGemmReadyBuckets *ready = nullptr;
  SingleGpuGemmSelector *selector = nullptr;
  SchedulerVisibleVulkanTransferAuthority *dependencies = nullptr;
  ServingOperationId expected_operation;
  PhysicalGemmOperation operation;
  PreparedSchedulerVulkanTransferChain dependency_chain;
  std::unique_ptr<SingleGpuExecutionAuthority> execution;
  std::vector<SchedulerVulkanComputeClaim> claims;
  std::vector<PhysicalGemmOperation> batch_operations;
  std::vector<PreparedSchedulerVulkanTransferChain> batch_chains;
  std::vector<ServingOperationId> batch_expected_operations;
  std::size_t batch_rows = 0;
  SingleGpuSelectionCoordinator *selection_coordinator = nullptr;
  std::unique_lock<std::mutex> selection_lock;
  std::uint64_t selection_ticket = 0;
  PreparedSingleGpuFloat32Dispatch *prepared_batch_dispatch = nullptr;
};

PreparedSingleGpuTransformerGemm::PreparedSingleGpuTransformerGemm() noexcept =
    default;
PreparedSingleGpuTransformerGemm::PreparedSingleGpuTransformerGemm(
    PreparedSingleGpuFloat32Dispatch direct)
    : impl_(std::make_unique<Impl>()) {
  impl_->observation = direct.observation();
  impl_->observation.shared_fixed_descriptor_table =
      direct.uses_fixed_storage_table();
  impl_->dispatch = std::move(direct);
}
PreparedSingleGpuTransformerGemm::PreparedSingleGpuTransformerGemm(
    PreparedQuantizedVulkanGemm direct,
    SingleGpuFloat32DispatchObservation stage_observation,
    bool deferred_batch_candidate)
    : impl_(std::make_unique<Impl>()) {
  if (!direct)
    throw std::invalid_argument("empty quantized Transformer stage");
  impl_->observation = std::move(stage_observation);
  impl_->quantized_dispatch = std::move(direct);
  if (deferred_batch_candidate)
    impl_->quantized_batch_candidate = std::make_shared<Impl::QuantizedBatch>();
}
PreparedSingleGpuTransformerGemm::PreparedSingleGpuTransformerGemm(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
PreparedSingleGpuTransformerGemm::PreparedSingleGpuTransformerGemm(
    PreparedSingleGpuTransformerGemm &&) noexcept = default;
PreparedSingleGpuTransformerGemm &PreparedSingleGpuTransformerGemm::operator=(
    PreparedSingleGpuTransformerGemm &&other) noexcept {
  // Cancellation consumes the physical operation but deliberately leaves its
  // diagnostic holder allocated. Permit that inert state to be reset during
  // graph-construction unwind; replacing any live operation remains fatal.
  if (*this)
    unit_invariant_fault();
  impl_ = std::move(other.impl_);
  return *this;
}
PreparedSingleGpuTransformerGemm::~PreparedSingleGpuTransformerGemm() {
  // Assembly may throw before this operation reaches the unit's rejection
  // guard. Retire only this still-live preparation; submitted work remains a
  // fatal lost-completion error in its underlying dispatch owner.
  if (impl_ && (impl_->dispatch ||
                (impl_->direct_batch && impl_->direct_batch->physical &&
                 impl_->direct_batch_member_active) ||
                impl_->quantized_dispatch ||
                (impl_->quantized_batch && impl_->quantized_batch->physical &&
                 impl_->quantized_batch_member_active)))
    cancel_before_submission();
}
PreparedSingleGpuTransformerGemm::operator bool() const noexcept {
  return impl_ &&
         (impl_->dispatch ||
          (impl_->direct_batch && impl_->direct_batch->physical) ||
          impl_->quantized_dispatch ||
          (impl_->quantized_batch && impl_->quantized_batch->physical));
}
// Completion retires current readers in the physical owner. The facade only
// transfers that already-idle metadata; a shared batch first drains every
// logical consumer and then performs one atomic ownership handoff.
PreparedQuantizedVulkanGemm PreparedSingleGpuTransformerGemm::
    try_take_reusable_quantized_resources() noexcept {
  if (!impl_)
    return {};
  if (impl_->quantized_dispatch.has_reusable_resources())
    return std::move(impl_->quantized_dispatch);
  if (auto &batch = impl_->quantized_batch;
      batch && batch->active_members.load(std::memory_order_acquire) == 0 &&
      !batch->reusable_resources_taken.test_and_set(
          std::memory_order_acq_rel)) {
    if (batch->physical.has_reusable_resources())
      return std::move(batch->physical);
  }
  return {};
}

const VulkanRecordedDispatch &
PreparedSingleGpuTransformerGemm::record() const noexcept {
  if (!*this)
    unit_invariant_fault();
  if (impl_->dispatch)
    return impl_->dispatch.record();
  if (impl_->logical_direct_record)
    return *impl_->logical_direct_record;
  if (impl_->quantized_dispatch)
    return impl_->quantized_dispatch.record();
  if (impl_->logical_quantized_record)
    return *impl_->logical_quantized_record;
  return impl_->quantized_batch->physical.record();
}
const SingleGpuFloat32DispatchObservation &
PreparedSingleGpuTransformerGemm::observation() const noexcept {
  if (!impl_)
    unit_invariant_fault();
  return impl_->observation;
}
std::size_t
PreparedSingleGpuTransformerGemm::invocation_argument_frames() const noexcept {
  if (!*this)
    unit_invariant_fault();
  if (impl_->dispatch)
    return impl_->dispatch.uses_invocation_argument_bank();
  if (impl_->direct_batch)
    return impl_->direct_batch->physical.uses_invocation_argument_bank();
  if (impl_->quantized_dispatch)
    return impl_->quantized_dispatch.observation().invocation_argument_frames;
  return impl_->quantized_batch->physical.observation()
      .invocation_argument_frames;
}
void PreparedSingleGpuTransformerGemm::set_transformer_stage(
    VulkanTransformerStage stage) noexcept {
  if (!impl_)
    unit_invariant_fault();
  if (impl_->dispatch)
    impl_->dispatch.set_transformer_stage(stage);
  else if (impl_->direct_batch && impl_->direct_batch->physical) {
    impl_->direct_batch->physical.set_transformer_stage(stage);
    if (impl_->logical_direct_record)
      impl_->logical_direct_record->detail.transformer_stage = stage;
  } else if (impl_->quantized_dispatch)
    impl_->quantized_dispatch.set_transformer_stage(stage);
  else if (impl_->quantized_batch && impl_->quantized_batch->physical) {
    impl_->quantized_batch->physical.set_transformer_stage(stage);
    if (impl_->logical_quantized_record)
      impl_->logical_quantized_record->detail.transformer_stage = stage;
  } else
    unit_invariant_fault();
}
bool PreparedSingleGpuTransformerGemm::retains_storage(
    std::uint64_t storage_identity) const noexcept {
  return impl_ &&
         (impl_->dispatch.retains_storage(storage_identity) ||
          (impl_->direct_batch &&
           impl_->direct_batch->physical.retains_storage(storage_identity)) ||
          impl_->quantized_dispatch.retains_storage(storage_identity) ||
          (impl_->quantized_batch &&
           impl_->quantized_batch->physical.retains_storage(storage_identity)));
}
void PreparedSingleGpuTransformerGemm::suspend_execution_authority() noexcept {
  if (!*this)
    unit_invariant_fault();
  if (impl_->dispatch)
    impl_->dispatch.suspend_execution_authority();
  else if (impl_->direct_batch) {
    if (!impl_->direct_batch_member_active)
      unit_invariant_fault();
    if (impl_->direct_batch->suspend_physical_with_members &&
        impl_->direct_batch->physical_resumed) {
      impl_->direct_batch->physical.suspend_execution_authority();
      impl_->direct_batch->physical_resumed = false;
    }
  } else if (impl_->quantized_dispatch)
    impl_->quantized_dispatch.suspend_execution_authority();
  else if (impl_->quantized_batch) {
    if (!impl_->quantized_batch_member_active)
      unit_invariant_fault();
    if (impl_->quantized_batch->physical_resumed) {
      impl_->quantized_batch->physical.suspend_execution_authority();
      impl_->quantized_batch->physical_resumed = false;
    }
  } else
    unit_invariant_fault();
}
void PreparedSingleGpuTransformerGemm::resume_execution_authority() noexcept {
  if (!*this)
    unit_invariant_fault();
  if (impl_->dispatch)
    impl_->dispatch.resume_execution_authority();
  else if (impl_->direct_batch) {
    if (!impl_->direct_batch_member_active)
      unit_invariant_fault();
    if (!impl_->direct_batch->physical_resumed) {
      impl_->direct_batch->physical.resume_execution_authority();
      impl_->direct_batch->physical_resumed = true;
    }
  } else if (impl_->quantized_dispatch)
    impl_->quantized_dispatch.resume_execution_authority();
  else if (impl_->quantized_batch) {
    if (!impl_->quantized_batch_member_active)
      unit_invariant_fault();
    if (!impl_->quantized_batch->physical_resumed) {
      impl_->quantized_batch->physical.resume_execution_authority();
      impl_->quantized_batch->physical_resumed = true;
    }
  } else
    unit_invariant_fault();
}
void PreparedSingleGpuTransformerGemm::
    resume_execution_authority_for_secondary_recording() noexcept {
  if (!*this)
    unit_invariant_fault();
  if (impl_->dispatch)
    impl_->dispatch.resume_execution_authority_for_secondary_recording();
  else if (impl_->direct_batch) {
    if (!impl_->direct_batch_member_active)
      unit_invariant_fault();
    if (!impl_->direct_batch->physical_resumed) {
      impl_->direct_batch->physical
          .resume_execution_authority_for_secondary_recording();
      impl_->direct_batch->physical_resumed = true;
    }
  } else if (impl_->quantized_dispatch)
    impl_->quantized_dispatch
        .resume_execution_authority_for_secondary_recording();
  else if (impl_->quantized_batch) {
    if (!impl_->quantized_batch_member_active)
      unit_invariant_fault();
    if (!impl_->quantized_batch->physical_resumed) {
      impl_->quantized_batch->physical
          .resume_execution_authority_for_secondary_recording();
      impl_->quantized_batch->physical_resumed = true;
    }
  } else
    unit_invariant_fault();
}
void PreparedSingleGpuTransformerGemm::submit() noexcept {
  if (!*this)
    unit_invariant_fault();
  if (impl_->quantized_dispatch) {
    impl_->quantized_dispatch.submit();
    return;
  }
  if (impl_->quantized_batch) {
    if (!impl_->quantized_batch_member_active ||
        impl_->quantized_batch->active_members.load(
            std::memory_order_acquire) != 1)
      unit_invariant_fault();
    impl_->quantized_batch->physical.submit();
    return;
  }
  if (!impl_->selected) {
    impl_->dispatch.submit();
    return;
  }
  try {
    const auto published = impl_->dependencies->try_publish(impl_->dependency_chain);
    if (published != SchedulerVulkanPublishStatus::Published) {
      // Diagnostic observation after refusal, with no consistency assertion
      // against the earlier publication attempt.
      const auto observed = impl_->dependencies->snapshot();
      const ProcessFatalContextValue context[]{
          {"publish_status", static_cast<std::uint64_t>(published)},
          {"observed_operations", observed.operations},
          {"observed_prepared_transfers", observed.prepared_transfers},
          {"observed_compute_ready", observed.compute_ready},
          {"observed_compute_claimed", observed.compute_claimed}};
      process_fatal_invariant_with_context(
          "single-GPU Transformer dependency publication", context);
    }
    impl_->ready->publish(std::move(impl_->operation));
    auto selected = impl_->selector->claim_next();
    if (!selected || selected->members().size() != 1 ||
        selected->members().front().operation.operation !=
            impl_->expected_operation)
      unit_invariant_fault();
    auto claim = std::move(*selected);
    const auto operation = claim.members().front().operation.operation;
    impl_->claims.push_back(
        impl_->dependencies->claim_compute_exact(operation));
    impl_->execution->prepare_selected(*impl_->selector, std::move(claim),
                                       impl_->claims,
                                       std::move(impl_->dispatch));
    impl_->execution->submit();
  } catch (...) {
    unit_invariant_fault();
  }
}
void PreparedSingleGpuTransformerGemm::complete() noexcept {
  if (!impl_)
    unit_invariant_fault();
  if (impl_->quantized_dispatch) {
    if (impl_->quantized_dispatch.complete() !=
        QuantizedVulkanGemmOutcome::Published)
      unit_invariant_fault();
  } else if (impl_->quantized_batch) {
    if (!impl_->quantized_batch_member_active ||
        impl_->quantized_batch->active_members.load(
            std::memory_order_acquire) != 1 ||
        impl_->quantized_batch->physical.complete() !=
            QuantizedVulkanGemmOutcome::Published)
      unit_invariant_fault();
  } else if (impl_->direct_batch) {
    if (!impl_->direct_batch_member_active ||
        impl_->direct_batch->active_members.load(std::memory_order_acquire) !=
            1)
      unit_invariant_fault();
    impl_->direct_batch->physical.complete();
  } else if (impl_->selected)
    impl_->execution->complete();
  else
    impl_->dispatch.complete();
}
void PreparedSingleGpuTransformerGemm::cancel_before_submission() noexcept {
  if (!*this)
    unit_invariant_fault();
  if (impl_->quantized_dispatch) {
    impl_->quantized_dispatch.cancel_before_submission();
  } else if (impl_->quantized_batch) {
    if (!impl_->quantized_batch_member_active)
      unit_invariant_fault();
    impl_->quantized_batch_member_active = false;
    if (impl_->quantized_batch->active_members.fetch_sub(
            1, std::memory_order_acq_rel) == 1)
      impl_->quantized_batch->physical.cancel_before_submission();
  } else if (impl_->direct_batch) {
    if (!impl_->direct_batch_member_active)
      unit_invariant_fault();
    impl_->direct_batch_member_active = false;
    if (impl_->direct_batch->active_members.fetch_sub(
            1, std::memory_order_acq_rel) == 1)
      impl_->direct_batch->physical.cancel_before_submission();
  } else {
    impl_->dispatch.cancel_before_submission();
  }
}

std::vector<PreparedSingleGpuTransformerGemm>
prepare_single_gpu_quantized_transformer_batch(
    PreparedQuantizedVulkanGemm physical,
    std::vector<VulkanRecordedDispatch> records,
    std::vector<SingleGpuFloat32DispatchObservation> observations) {
  if (!physical || observations.empty() ||
      records.size() != observations.size())
    throw std::invalid_argument("invalid quantized Transformer batch");
  auto batch = std::make_shared<
      PreparedSingleGpuTransformerGemm::Impl::QuantizedBatch>();
  batch->physical = std::move(physical);
  // This direct builder receives a newly prepared physical operation. Logical
  // members therefore begin with active execution authority and must suspend
  // that shared physical owner exactly once when a post-attention continuation
  // is parked. Deferred-batch formation below starts from suspended members
  // and deliberately retains its default false state.
  batch->physical_resumed = true;
  batch->active_members.store(observations.size(), std::memory_order_relaxed);
  std::vector<PreparedSingleGpuTransformerGemm> result;
  result.reserve(observations.size());
  for (std::size_t index = 0; index < observations.size(); ++index) {
    auto impl = std::make_unique<PreparedSingleGpuTransformerGemm::Impl>();
    impl->observation = std::move(observations[index]);
    impl->logical_quantized_record = std::move(records[index]);
    impl->quantized_batch = batch;
    impl->quantized_batch_member_active = true;
    result.push_back(PreparedSingleGpuTransformerGemm(std::move(impl)));
  }
  return result;
}

std::vector<PreparedSingleGpuTransformerGemm>
prepare_single_gpu_float32_transformer_batch(
    PreparedSingleGpuFloat32Dispatch physical,
    std::vector<VulkanDispatchCorrelation> correlations,
    std::vector<SingleGpuFloat32DispatchObservation> observations) {
  if (!physical || observations.empty() ||
      correlations.size() != observations.size())
    throw std::invalid_argument("invalid Float32 Transformer batch");
  auto batch =
      std::make_shared<PreparedSingleGpuTransformerGemm::Impl::DirectBatch>();
  batch->physical = std::move(physical);
  batch->physical_resumed = true;
  batch->suspend_physical_with_members = false;
  batch->active_members.store(observations.size(), std::memory_order_relaxed);
  std::vector<PreparedSingleGpuTransformerGemm> result;
  result.reserve(observations.size());
  for (std::size_t index = 0; index < observations.size(); ++index) {
    auto record = batch->physical.record();
    record.correlation = std::move(correlations[index]);
    // Timing authority belongs to the one physical dispatch. Logical handles
    // retain attribution and settlement identity, never duplicate its query.
    record.timestamp_query_slot.reset();
    record.timestamp_query_generation = 0;
    auto impl = std::make_unique<PreparedSingleGpuTransformerGemm::Impl>();
    impl->observation = std::move(observations[index]);
    impl->logical_direct_record = std::move(record);
    impl->direct_batch = batch;
    impl->direct_batch_member_active = true;
    result.push_back(PreparedSingleGpuTransformerGemm(std::move(impl)));
  }
  return result;
}

bool PreparedSingleGpuTransformerGemm::try_reuse_converted_input(
    PreparedSingleGpuTransformerGemm &producer,
    PreparedSingleGpuTransformerGemm &consumer) noexcept {
  const auto physical = [](PreparedSingleGpuTransformerGemm &value)
      -> PreparedQuantizedVulkanGemm * {
    if (!value.impl_)
      return nullptr;
    if (value.impl_->quantized_dispatch)
      return &value.impl_->quantized_dispatch;
    return value.impl_->quantized_batch
               ? &value.impl_->quantized_batch->physical
               : nullptr;
  };
  auto *source = physical(producer);
  auto *destination = physical(consumer);
  return source && destination && source != destination &&
         PreparedQuantizedVulkanGemm::try_reuse_converted_input(*source,
                                                                *destination);
}

bool PreparedSingleGpuTransformerGemm::has_quantized_batch_candidates(
    std::span<PreparedSingleGpuTransformerGemm *> dispatches) noexcept {
  // This is a route selector, not a recoverable formation attempt. The final
  // physical compatibility check belongs to form_deferred_batch and is fatal
  // if a selected batch violates its admitted contract.
  if (dispatches.size() < 2 || dispatches.size() > 32)
    return false;
  for (std::size_t index = 0; index < dispatches.size(); ++index) {
    auto *dispatch = dispatches[index];
    if (!dispatch || !dispatch->impl_ || !dispatch->impl_->quantized_dispatch ||
        !dispatch->impl_->quantized_batch_candidate)
      return false;
  }
  if (!diagnostic_ffn_up_deferred_batch_enabled() &&
      dispatches.front()->impl_->quantized_dispatch.observation().deferred_batch_role ==
          QuantizedVulkanDeferredBatchRole::FfnUp)
    return false;
  return true;
}

void PreparedSingleGpuTransformerGemm::form_quantized_batch(
    std::span<PreparedSingleGpuTransformerGemm *> dispatches,
    const SingleGpuPostAttentionQuantizedBatchScratch &scratch) noexcept {
  if (!has_quantized_batch_candidates(dispatches))
    unit_invariant_fault();
  std::array<PreparedQuantizedVulkanGemm *, 32> members{};
  std::array<std::optional<VulkanRecordedDispatch>, 32> records{};
  for (std::size_t index = 0; index < dispatches.size(); ++index) {
    members[index] = &dispatches[index]->impl_->quantized_dispatch;
    records[index].emplace(members[index]->record());
  }
  PreparedQuantizedVulkanGemm physical;
  // The observed immutable variant carries each side's actual dtype. The
  // attention-output input is Float32 even when its result and later FFN
  // stages use selected-width storage; both views share one physical bank.
  const auto &storage = members.front()->observation().variant;
  const auto &packed_input =
      storage.activation_storage == ActivationStorageMode::Float32
          ? scratch.input
          : scratch.selected_input;
  const auto &packed_output =
      storage.output_activation_storage == ActivationStorageMode::Float32
          ? scratch.output
          : scratch.selected_output;
  PreparedQuantizedVulkanGemm::form_deferred_batch(
      std::span(members).first(dispatches.size()), packed_input,
      packed_output, physical);
  auto batch = dispatches.front()->impl_->quantized_batch_candidate;
  batch->physical = std::move(physical);
  batch->active_members.store(dispatches.size(), std::memory_order_relaxed);
  for (std::size_t index = 0; index < dispatches.size(); ++index) {
    auto *dispatch = dispatches[index];
    auto &impl = *dispatch->impl_;
    impl.logical_quantized_record = std::move(*records[index]);
    impl.quantized_dispatch = {};
    impl.quantized_batch = batch;
    impl.quantized_batch_candidate.reset();
    impl.quantized_batch_member_active = true;
  }
}

bool PreparedSingleGpuTransformerGemm::try_form_direct_batch(
    std::span<PreparedSingleGpuTransformerGemm *> dispatches,
    bool resume_members) noexcept {
  if (dispatches.size() < 2 || dispatches.size() > 32)
    return false;
  std::array<PreparedSingleGpuFloat32Dispatch *, 32> members{};
  std::array<std::optional<VulkanRecordedDispatch>, 32> records{};
  for (std::size_t index = 0; index < dispatches.size(); ++index) {
    auto *dispatch = dispatches[index];
    if (!dispatch || !dispatch->impl_ || dispatch->impl_->selected ||
        !dispatch->impl_->dispatch || dispatch->impl_->direct_batch ||
        dispatch->impl_->quantized_dispatch || dispatch->impl_->quantized_batch)
      return false;
    members[index] = &dispatch->impl_->dispatch;
    records[index].emplace(dispatch->impl_->dispatch.record());
  }
  const auto member_span = std::span(members).first(dispatches.size());
  const bool rmsnorm =
      can_prepare_single_gpu_float32_rmsnorm_batch(member_span);
  const bool binary = can_prepare_single_gpu_float32_binary_batch(member_span);
  const bool rope = can_prepare_single_gpu_float32_rope_batch(member_span);
  if (!rmsnorm && !binary && !rope)
    return false;
  if (resume_members)
    for (auto *member : member_span)
      member->resume_execution_authority();
  auto physical =
      rmsnorm  ? try_prepare_single_gpu_float32_rmsnorm_batch(member_span)
      : binary ? try_prepare_single_gpu_float32_binary_batch(member_span)
               : try_prepare_single_gpu_float32_rope_batch(member_span);
  if (!physical)
    unit_invariant_fault();
  auto batch = std::make_shared<Impl::DirectBatch>();
  batch->physical = std::move(physical);
  batch->physical_resumed = resume_members;
  batch->active_members.store(dispatches.size(), std::memory_order_relaxed);
  for (std::size_t index = 0; index < dispatches.size(); ++index) {
    auto &impl = *dispatches[index]->impl_;
    impl.logical_direct_record = std::move(*records[index]);
    impl.direct_batch = batch;
    impl.direct_batch_member_active = true;
  }
  return true;
}

PreparedSingleGpuTransformerGemm prepare_single_gpu_selected_transformer_gemm(
    SingleGpuSelectedGemmPreparation preparation) {
  if (!preparation.ready || !preparation.selector ||
      !preparation.dependencies || !preparation.dependency_chain ||
      !preparation.dispatch || preparation.maximum_member_claims == 0 ||
      (preparation.dispatch.record().kernel.id() !=
           VulkanKernelId::PreparedFloat32Gemm &&
       preparation.dispatch.record().kernel.id() !=
           VulkanKernelId::Bf16WeightFloat32Gemm) ||
      preparation.dispatch.observation().physical_claims != 1)
    throw std::invalid_argument("invalid selected Transformer GEMM authority");
  auto impl = std::make_unique<PreparedSingleGpuTransformerGemm::Impl>();
  impl->selected = true;
  impl->observation = preparation.dispatch.observation();
  impl->ready = preparation.ready;
  impl->selector = preparation.selector;
  impl->dependencies = preparation.dependencies;
  impl->expected_operation = preparation.operation.operation;
  impl->operation = std::move(preparation.operation);
  impl->dependency_chain = std::move(preparation.dependency_chain);
  impl->dispatch = std::move(preparation.dispatch);
  impl->execution = std::make_unique<SingleGpuExecutionAuthority>(
      *impl->dependencies, preparation.maximum_member_claims);
  impl->claims.reserve(preparation.maximum_member_claims);
  return PreparedSingleGpuTransformerGemm(std::move(impl));
}

PreparedSingleGpuTransformerGemm prepare_single_gpu_selected_transformer_gemm_batch(
    SingleGpuSelectedGemmBatchPreparation preparation,
    SingleGpuSelectionCoordinator &selection_coordinator) {
  const auto members = preparation.operations.size();
  if (!preparation.ready || !preparation.selector ||
      !preparation.dependencies || members < 2 ||
      preparation.dependency_chains.size() != members ||
      !preparation.dispatch || !preparation.total_packed_rows ||
      (preparation.dispatch.record().kernel.id() !=
           VulkanKernelId::PreparedFloat32Gemm &&
       preparation.dispatch.record().kernel.id() !=
           VulkanKernelId::Bf16WeightFloat32Gemm) ||
      preparation.dispatch.observation().physical_claims != 1 ||
      preparation.dispatch.observation().packed_members != members)
    throw std::invalid_argument(
        "invalid selected Transformer GEMM batch authority");
  auto impl = std::make_unique<PreparedSingleGpuTransformerGemm::Impl>();
  impl->selected = true;
  impl->selected_batch = true;
  impl->observation = preparation.dispatch.observation();
  impl->ready = preparation.ready;
  impl->selector = preparation.selector;
  impl->dependencies = preparation.dependencies;
  impl->dispatch = std::move(preparation.dispatch);
  impl->batch_rows = preparation.total_packed_rows;
  impl->batch_operations = std::move(preparation.operations);
  impl->batch_chains = std::move(preparation.dependency_chains);
  impl->batch_expected_operations.reserve(members);
  for (const auto &operation : impl->batch_operations)
    impl->batch_expected_operations.push_back(operation.operation);
  impl->execution = std::make_unique<SingleGpuExecutionAuthority>(
      *impl->dependencies, members);
  impl->claims.reserve(members);
  impl->selection_coordinator = &selection_coordinator;
  return PreparedSingleGpuTransformerGemm(std::move(impl));
}

void PreparedSingleGpuTransformerGemm::prepare_selected_batch_for_submission()
    noexcept {
  if (!impl_)
    unit_invariant_fault();
  if (!impl_->selected_batch)
    return;
  if (impl_->batch_prepared || !impl_->selection_coordinator)
    unit_invariant_fault();
  auto &value = *impl_;
  value.selection_lock =
      std::unique_lock<std::mutex>(value.selection_coordinator->mutex_);
  value.selection_ticket = value.selection_coordinator->admit_locked();
  try {
    for (auto &chain : value.batch_chains)
      if (value.dependencies->try_publish(chain) !=
          SchedulerVulkanPublishStatus::Published)
        unit_invariant_fault();
    for (auto &operation : value.batch_operations)
      value.ready->publish(std::move(operation));
    auto selected = value.selector->claim_next();
    if (!selected ||
        selected->members().size() != value.batch_expected_operations.size() ||
        selected->total_packed_rows() != value.batch_rows)
      unit_invariant_fault();
    for (std::size_t index = 0; index < value.batch_expected_operations.size();
         ++index) {
      const auto operation = selected->members()[index].operation.operation;
      if (operation != value.batch_expected_operations[index])
        unit_invariant_fault();
      value.claims.push_back(value.dependencies->claim_compute_exact(operation));
    }
    value.execution->prepare_selected(*value.selector, std::move(*selected),
                                      value.claims, std::move(value.dispatch));
    value.prepared_batch_dispatch =
        value.execution->prepared_dispatch_for_batch();
    value.batch_prepared = true;
  } catch (...) {
    unit_invariant_fault();
  }
}

void PreparedSingleGpuTransformerGemm::execute_selected_batch_coordinated()
    noexcept {
  prepare_selected_batch_for_submission();
  auto &value = *impl_;
  value.prepared_batch_dispatch->submit();
  value.selection_lock.unlock();
  value.selection_coordinator->test_only_pause_submitted_batch();
  value.prepared_batch_dispatch->complete();
  value.selection_coordinator->wait_for_settlement_locked(
      value.selection_lock, value.selection_ticket);
  value.execution->complete_precompleted_batch_dispatch();
  value.selection_coordinator->settle_locked(value.selection_ticket);
  value.selection_lock.unlock();
  value.prepared_batch_dispatch = nullptr;
  value.batch_prepared = false;
}

void PreparedSingleGpuTransformerGemm::prepare_selected_singleton_for_retained(
    SingleGpuSelectionCoordinator &selection_coordinator) {
  if (!impl_ || !impl_->selected || impl_->selected_batch ||
      !impl_->dispatch || !impl_->ready || !impl_->selector ||
      !impl_->dependencies)
    unit_invariant_fault();
  auto &value = *impl_;
  value.selected_batch = true;
  value.selection_coordinator = &selection_coordinator;
  value.batch_rows = value.operation.rows;
  value.batch_expected_operations.push_back(value.expected_operation);
  value.batch_operations.push_back(std::move(value.operation));
  value.batch_chains.push_back(std::move(value.dependency_chain));
}

bool PreparedSingleGpuTransformerGemm::can_retain_quantized_projection(
    const PreparedQuantizedVulkanGemm &projection,
    const std::shared_ptr<VulkanRuntime> &runtime) noexcept {
  return projection.ready_for_composed_batch(runtime) &&
         projection.retained_composed_command_compatible();
}

bool PreparedSingleGpuTransformerGemm::can_retain_direct_projection(
    const PreparedSingleGpuFloat32Dispatch &projection,
    const std::shared_ptr<VulkanRuntime> &runtime) noexcept {
  return projection.ready_for_composed_batch(runtime) &&
         projection.retained_composed_command_compatible();
}

void execute_single_gpu_selected_transformer_gemm_batch(
    SingleGpuSelectedGemmBatchPreparation preparation,
    SingleGpuSelectionCoordinator &selection_coordinator) {
  auto selected = prepare_single_gpu_selected_transformer_gemm_batch(
      std::move(preparation), selection_coordinator);
  selected.execute_selected_batch_coordinated();
}

std::uint64_t SingleGpuSelectionCoordinator::admit_locked() noexcept {
  const auto ticket = next_admission_++;
  if (!ticket || !next_admission_)
    unit_invariant_fault();
  return ticket;
}

void SingleGpuSelectionCoordinator::wait_for_settlement_locked(
    std::unique_lock<std::mutex> &lock, std::uint64_t ticket) noexcept {
  try {
    if (!lock.owns_lock())
      lock.lock();
    const auto ready = [&] { return ticket == next_settlement_; };
    CpuAsyncExecutionRuntime::blocking_wait_current(
        ready, [&] { cv_.wait(lock, ready); });
  } catch (...) {
    unit_invariant_fault();
  }
}

void SingleGpuSelectionCoordinator::settle_locked(
    std::uint64_t ticket) noexcept {
  if (ticket != next_settlement_ || next_settlement_ == next_admission_)
    unit_invariant_fault();
  if (!++next_settlement_)
    unit_invariant_fault();
  cv_.notify_all();
}

SingleGpuGemmSelectorSnapshot SingleGpuSelectionCoordinator::snapshot(
    const SingleGpuGemmSelector &selector) noexcept {
  std::lock_guard lock(mutex_);
  return selector.snapshot();
}

void SingleGpuSelectionCoordinator::test_only_hold_submitted_batches(
    bool hold) {
  std::lock_guard lock(test_submitted_batch_mutex_);
  test_hold_submitted_batches_.store(hold, std::memory_order_release);
  test_submitted_batch_cv_.notify_all();
}

void SingleGpuSelectionCoordinator::test_only_wait_submitted_batches(
    std::size_t count) {
  std::unique_lock lock(test_submitted_batch_mutex_);
  test_submitted_batch_cv_.wait(
      lock, [&] { return test_submitted_batches_blocked_ >= count; });
}

void SingleGpuSelectionCoordinator::test_only_pause_submitted_batch() {
  if (!test_hold_submitted_batches_.load(std::memory_order_acquire))
    return;
  std::unique_lock lock(test_submitted_batch_mutex_);
  if (!test_hold_submitted_batches_.load(std::memory_order_relaxed))
    return;
  ++test_submitted_batches_blocked_;
  test_submitted_batch_cv_.notify_all();
  test_submitted_batch_cv_.wait(lock, [&] {
    return !test_hold_submitted_batches_.load(std::memory_order_relaxed);
  });
}

void PreparedSingleGpuTransformerGemm::execute_batch(
    std::span<PreparedSingleGpuTransformerGemm *> dispatches,
    std::vector<PreparedSingleGpuFloat32Dispatch *> &float32_scratch,
    std::vector<vk::CommandBuffer> &command_scratch,
    std::vector<SchedulerVulkanComputeClaim> &claim_scratch,
    SingleGpuExecutionAuthority *batch_execution,
    SingleGpuSelectionCoordinator *selection_coordinator) noexcept {
  if (dispatches.empty())
    unit_invariant_fault();
  try {
    const auto execute_one = [&](PreparedSingleGpuTransformerGemm *dispatch) {
      if (!dispatch || !dispatch->impl_)
        unit_invariant_fault();
      if (!dispatch->impl_->selected) {
        dispatch->submit();
        dispatch->complete();
        return;
      }
      if (!selection_coordinator || !dispatch->impl_->execution)
        unit_invariant_fault();
      std::unique_lock<std::mutex> selection_lock;
      std::uint64_t ticket = 0;
      {
        ExecutionDiagnosticTimingScope timing(
            ExecutionDiagnosticStage::SchedulerClaim);
        selection_lock =
            std::unique_lock<std::mutex>(selection_coordinator->mutex_);
        ticket = selection_coordinator->admit_locked();
      }
      dispatch->submit();
      selection_lock.unlock();
      dispatch->impl_->execution->wait_for_completion();
      {
        ExecutionDiagnosticTimingScope timing(
            ExecutionDiagnosticStage::SchedulerWait);
        selection_coordinator->wait_for_settlement_locked(selection_lock,
                                                          ticket);
      }
      dispatch->impl_->execution->settle_completed();
      selection_coordinator->settle_locked(ticket);
    };
    if (dispatches.size() == 1) {
      execute_one(dispatches.front());
      return;
    }
    const auto *first_impl = dispatches.front()->impl_.get();
    if (float32_scratch.capacity() < dispatches.size() ||
        command_scratch.capacity() < dispatches.size())
      unit_invariant_fault();
    const auto shared_quantized =
        first_impl && first_impl->quantized_batch &&
        first_impl->quantized_batch->active_members.load(
            std::memory_order_acquire) == dispatches.size() &&
        std::all_of(
            dispatches.begin(), dispatches.end(), [&](const auto *dispatch) {
              const auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
              return impl &&
                     impl->quantized_batch == first_impl->quantized_batch &&
                     impl->quantized_batch_member_active;
            });
    if (shared_quantized) {
      if (!try_execute_composed_commands(
              1, [&](std::size_t) { return dispatches.front(); },
              command_scratch, {}))
        unit_invariant_fault();
      return;
    }
    const auto direct_float32 =
        first_impl && !first_impl->selected &&
        !first_impl->quantized_dispatch && !first_impl->quantized_batch &&
        std::all_of(
            dispatches.begin(), dispatches.end(), [](const auto *dispatch) {
              const auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
              return impl && !impl->selected && !impl->quantized_dispatch &&
                     !impl->quantized_batch;
            });
    if (direct_float32) {
      float32_scratch.clear();
      for (auto *dispatch : dispatches)
        float32_scratch.push_back(&dispatch->impl_->dispatch);
      PreparedSingleGpuFloat32Dispatch::submit_batch(float32_scratch,
                                                     command_scratch);
      PreparedSingleGpuFloat32Dispatch::complete_batch(float32_scratch);
      return;
    }
    const auto eligible =
        first_impl && first_impl->selected &&
        std::all_of(
            dispatches.begin(), dispatches.end(), [&](const auto *dispatch) {
              const auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
              return impl && impl->selected &&
                     impl->ready == first_impl->ready &&
                     impl->selector == first_impl->selector &&
                     impl->dependencies == first_impl->dependencies &&
                     impl->operation.compatibility ==
                         first_impl->operation.compatibility;
            });
    if (!eligible) {
      for (auto *dispatch : dispatches)
        execute_one(dispatch);
      return;
    }

    auto &first = *dispatches.front()->impl_;
    float32_scratch.clear();
    for (auto *dispatch : dispatches)
      float32_scratch.push_back(&dispatch->impl_->dispatch);
    auto combined = try_prepare_single_gpu_float32_gemm_batch(float32_scratch);
    if (!combined) {
      for (auto *dispatch : dispatches)
        execute_one(dispatch);
      return;
    }
    if (!batch_execution || !selection_coordinator)
      unit_invariant_fault();
    const auto packed_rows = combined.record().correlation.packed_rows;

    std::unique_lock<std::mutex> selection_lock;
    std::uint64_t ticket = 0;
    {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::SchedulerClaim);
      selection_lock =
          std::unique_lock<std::mutex>(selection_coordinator->mutex_);
      ticket = selection_coordinator->admit_locked();
    }
    claim_scratch.clear();
    if (claim_scratch.capacity() < dispatches.size())
      unit_invariant_fault();
    for (auto *dispatch : dispatches) {
      auto &impl = *dispatch->impl_;
      if (impl.dependencies->try_publish(impl.dependency_chain) !=
          SchedulerVulkanPublishStatus::Published)
        unit_invariant_fault();
      impl.ready->publish(std::move(impl.operation));
    }
    auto selected = first.selector->claim_next();
    if (!selected || selected->members().size() != dispatches.size() ||
        selected->total_packed_rows() != packed_rows)
      unit_invariant_fault();
    for (std::size_t index = 0; index < dispatches.size(); ++index)
      if (selected->members()[index].operation.operation !=
          dispatches[index]->impl_->expected_operation)
        unit_invariant_fault();
    for (const auto &member : selected->members())
      claim_scratch.push_back(
          first.dependencies->claim_compute_exact(member.operation.operation));
    batch_execution->prepare_selected(*first.selector, std::move(*selected),
                                      claim_scratch, std::move(combined));
    batch_execution->submit();
    selection_lock.unlock();
    batch_execution->wait_for_completion();
    {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::SchedulerWait);
      selection_coordinator->wait_for_settlement_locked(selection_lock, ticket);
    }
    batch_execution->settle_completed();
    selection_coordinator->settle_locked(ticket);
    for (auto *dispatch : dispatches)
      dispatch->impl_.reset();
  } catch (...) {
    unit_invariant_fault();
  }
}

void PreparedSingleGpuTransformerGemm::execute_coordinated(
    SingleGpuSelectionCoordinator &selection_coordinator) noexcept {
  std::array dispatches{this};
  std::vector<PreparedSingleGpuFloat32Dispatch *> float32_scratch;
  std::vector<vk::CommandBuffer> command_scratch;
  std::vector<SchedulerVulkanComputeClaim> claim_scratch;
  execute_batch(dispatches, float32_scratch, command_scratch, claim_scratch,
                nullptr, &selection_coordinator);
}

void PreparedSingleGpuTransformerGemm::execute_coordinated_batch(
    std::span<PreparedSingleGpuTransformerGemm> dispatches,
    SingleGpuSelectionCoordinator &selection_coordinator) {
  if (dispatches.size() < 2)
    throw std::invalid_argument("invalid coordinated Transformer GEMM batch");

  std::vector<PreparedSingleGpuTransformerGemm *> dispatch_scratch;
  std::vector<PreparedSingleGpuFloat32Dispatch *> float32_scratch;
  std::vector<vk::CommandBuffer> command_scratch;
  std::vector<SchedulerVulkanComputeClaim> claim_scratch;
  dispatch_scratch.reserve(dispatches.size());
  float32_scratch.reserve(dispatches.size());
  command_scratch.reserve(dispatches.size());
  claim_scratch.reserve(dispatches.size());
  for (auto &dispatch : dispatches)
    dispatch_scratch.push_back(&dispatch);

  auto *first = dispatches.front().impl_.get();
  if (!first || !first->dependencies)
    throw std::invalid_argument("invalid coordinated Transformer GEMM member");
  SingleGpuExecutionAuthority batch_execution(*first->dependencies,
                                              dispatches.size());
  execute_batch(dispatch_scratch, float32_scratch, command_scratch,
                claim_scratch, &batch_execution, &selection_coordinator);
}

std::optional<PreparedSingleGpuTransformerGemm>
PreparedSingleGpuTransformerGemm::prepare_coordinated_batch_for_retained(
    std::span<PreparedSingleGpuTransformerGemm> dispatches,
    SingleGpuSelectionCoordinator &selection_coordinator) {
  if (dispatches.size() < 2 || !dispatches.front().impl_)
    return std::nullopt;
  const auto &first = *dispatches.front().impl_;
  if (!first.selected || !first.ready || !first.selector ||
      !first.dependencies)
    return std::nullopt;
  std::vector<PreparedSingleGpuFloat32Dispatch *> members;
  members.reserve(dispatches.size());
  for (auto &dispatch : dispatches) {
    if (!dispatch.impl_ || !dispatch.impl_->selected ||
        dispatch.impl_->ready != first.ready ||
        dispatch.impl_->selector != first.selector ||
        dispatch.impl_->dependencies != first.dependencies ||
        dispatch.impl_->operation.compatibility !=
            first.operation.compatibility)
      return std::nullopt;
    members.push_back(&dispatch.impl_->dispatch);
  }
  auto combined = try_prepare_single_gpu_float32_gemm_batch(members);
  if (!combined)
    return std::nullopt;
  const auto packed_rows = combined.record().correlation.packed_rows;
  SingleGpuSelectedGemmBatchPreparation preparation;
  preparation.ready = first.ready;
  preparation.selector = first.selector;
  preparation.dependencies = first.dependencies;
  preparation.operations.reserve(dispatches.size());
  preparation.dependency_chains.reserve(dispatches.size());
  for (auto &dispatch : dispatches) {
    preparation.operations.push_back(std::move(dispatch.impl_->operation));
    preparation.dependency_chains.push_back(
        std::move(dispatch.impl_->dependency_chain));
  }
  preparation.dispatch = std::move(combined);
  preparation.total_packed_rows = packed_rows;
  return prepare_single_gpu_selected_transformer_gemm_batch(
      std::move(preparation), selection_coordinator);
}

void PreparedSingleGpuTransformerGemm::complete_decode_epilogue(
    PreparedSingleGpuFloat32Dispatch *embedding,
    PreparedSingleGpuFloat32Dispatch &final_norm,
    PreparedSingleGpuTransformerGemm &final_projection,
    PreparedSingleGpuFloat32Dispatch *softcap,
    PreparedSingleGpuFloat32Dispatch &argmax, bool replayed_commands,
    std::span<PreparedSingleGpuFloat32Dispatch> sampling) noexcept {
  if (!final_norm || !final_projection || (!argmax && sampling.empty()))
    unit_invariant_fault();
  if (embedding) {
    if (replayed_commands)
      embedding->complete_secondary_composed_batch_without_wait();
    else
      embedding->complete_composed_batch_without_wait();
  }
  if (replayed_commands)
    final_norm.complete_secondary_composed_batch_without_wait();
  else
    final_norm.complete_composed_batch_without_wait();
  auto &projection = *final_projection.impl_;
  if (projection.dispatch)
    replayed_commands
        ? projection.dispatch.complete_secondary_composed_batch_without_wait()
        : projection.dispatch.complete_composed_batch_without_wait();
  else if (projection.quantized_dispatch) {
    if (!(replayed_commands
              ? projection.quantized_dispatch
                    .complete_secondary_composed_batch_without_wait()
              : projection.quantized_dispatch
                    .complete_composed_batch_without_wait()))
      unit_invariant_fault();
  } else if (projection.direct_batch && projection.direct_batch->physical) {
    if (replayed_commands)
      projection.direct_batch->physical
          .complete_secondary_composed_batch_without_wait();
    else
      projection.direct_batch->physical.complete_composed_batch_without_wait();
  } else if (projection.quantized_batch &&
             projection.quantized_batch->physical) {
    if (!(replayed_commands
              ? projection.quantized_batch->physical
                    .complete_secondary_composed_batch_without_wait()
              : projection.quantized_batch->physical
                    .complete_composed_batch_without_wait()))
      unit_invariant_fault();
  } else {
    unit_invariant_fault();
  }
  final_projection.impl_.reset();
  if (softcap) {
    if (replayed_commands)
      softcap->complete_secondary_composed_batch_without_wait();
    else
      softcap->complete_composed_batch_without_wait();
  }
  const auto retire_selection = [replayed_commands](auto &dispatch) {
    if (replayed_commands)
      dispatch.complete_secondary_composed_batch_without_wait();
    else
      dispatch.complete_composed_batch_without_wait();
  };
  if (argmax) retire_selection(argmax);
  for (auto &dispatch : sampling) retire_selection(dispatch);
}

void PreparedSingleGpuTransformerGemm::complete_decode_prefix(
    std::span<PreparedSingleGpuTransformerGemm> prefix,
    bool replayed_commands) noexcept {
  for (auto &stage : prefix) {
    auto *value = stage.impl_.get();
    if (!value || value->selected)
      unit_invariant_fault();
    auto *quantized = value->quantized_dispatch ? &value->quantized_dispatch
                      : value->quantized_batch
                          ? &value->quantized_batch->physical
                          : nullptr;
    if (quantized) {
      const auto published =
          replayed_commands
              ? quantized->complete_secondary_composed_batch_without_wait()
              : quantized->complete_composed_batch_without_wait();
      if (!published)
        unit_invariant_fault();
    } else if (value->dispatch) {
      if (replayed_commands)
        value->dispatch.complete_secondary_composed_batch_without_wait();
      else
        value->dispatch.complete_composed_batch_without_wait();
    } else {
      unit_invariant_fault();
    }
    stage.impl_.reset();
  }
}

// Submit an already dependency-ordered mixture of direct and quantized
// commands under one fence without changing any member's completion owner.
template <class DispatchAt>
bool PreparedSingleGpuTransformerGemm::try_execute_composed_commands(
    std::size_t dispatch_count, DispatchAt &&dispatch_at,
    std::vector<vk::CommandBuffer> &command_scratch,
    SequenceContinuations continuations) noexcept {
  if (!dispatch_count || command_scratch.capacity() < dispatch_count)
    unit_invariant_fault();
  auto *first_dispatch = dispatch_at(0);
  const auto *first = first_dispatch ? first_dispatch->impl_.get() : nullptr;
  if (!first || first->selected)
    return false;
  const auto quantized_physical =
      [](const Impl *impl) -> const PreparedQuantizedVulkanGemm * {
    if (impl->quantized_dispatch)
      return &impl->quantized_dispatch;
    return impl->quantized_batch ? &impl->quantized_batch->physical : nullptr;
  };
  const auto mutable_quantized_physical =
      [](Impl *impl) -> PreparedQuantizedVulkanGemm * {
    if (impl->quantized_dispatch)
      return &impl->quantized_dispatch;
    return impl->quantized_batch ? &impl->quantized_batch->physical : nullptr;
  };
  const auto *first_quantized = quantized_physical(first);
  const auto runtime = first_quantized
                           ? first_quantized->runtime_for_composed_batch()
                           : first->dispatch.runtime_for_composed_batch();
  if (!runtime)
    unit_invariant_fault();
  command_scratch.clear();
  for (std::size_t index = 0; index < dispatch_count; ++index) {
    auto *dispatch = dispatch_at(index);
    const auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
    if (!impl || impl->selected)
      return false;
    const auto *quantized = quantized_physical(impl);
    const auto ready = quantized
                           ? quantized->ready_for_composed_batch(runtime)
                           : impl->dispatch.ready_for_composed_batch(runtime);
    if (!ready)
      return false;
    command_scratch.push_back(
        quantized ? quantized->command_for_composed_batch()
                  : impl->dispatch.command_for_composed_batch());
  }
  auto *last = dispatch_at(dispatch_count - 1)->impl_.get();
  auto *last_quantized = mutable_quantized_physical(last);
  const auto fence = last_quantized ? last_quantized->fence_for_composed_batch()
                                    : last->dispatch.fence_for_composed_batch();
  for (std::size_t index = 0; index < dispatch_count; ++index) {
    auto &impl = *dispatch_at(index)->impl_;
    auto *quantized = mutable_quantized_physical(&impl);
    if (quantized)
      quantized->mark_composed_batch_command_pending();
    else
      impl.dispatch.mark_composed_batch_command_pending();
  }
  // All physical commands are now immutable and dependency ordered. Record
  // this boundary before queue-lock acquisition so diagnostics can separate
  // recording delay from a ready submission waiting on host queue authority.
  mark_current_execution_diagnostic_cohort_recorded();
  try {
    VulkanQueueSubmissionIdentity queue_submission;
    {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::VulkanQueueSubmission);
      std::lock_guard lock(runtime->queue_mutex());
      if (last_quantized)
        last_quantized->reset_fence_for_composed_batch();
      else
        last->dispatch.reset_fence_for_composed_batch();
      queue_submission = runtime->prepare_queue_submission_locked(fence);
      runtime->submit_compute_queue(vk::SubmitInfo({}, {}, command_scratch),
                                    fence);
      runtime->finish_queue_submission_locked(queue_submission);
    }
    runtime->instrumentation().batched_queue_submission_count.fetch_add(
        1, std::memory_order_relaxed);
    runtime->instrumentation().batched_command_buffer_count.fetch_add(
        command_scratch.size(), std::memory_order_relaxed);
    auto maximum =
        runtime->instrumentation().maximum_batched_command_buffer_count.load(
            std::memory_order_relaxed);
    while (maximum < command_scratch.size() &&
           !runtime->instrumentation()
                .maximum_batched_command_buffer_count.compare_exchange_weak(
                    maximum, command_scratch.size(), std::memory_order_relaxed,
                    std::memory_order_relaxed)) {
    }
    for (std::size_t index = 0; index < dispatch_count; ++index) {
      auto &impl = *dispatch_at(index)->impl_;
      auto *quantized = mutable_quantized_physical(&impl);
      if (quantized)
        quantized->mark_composed_batch_submitted(queue_submission);
      else
        impl.dispatch.mark_composed_batch_submitted(queue_submission);
      record_submitted_matrix_geometry(
          quantized ? quantized->record() : impl.dispatch.record(),
          impl.quantized_batch
              ? impl.quantized_batch->active_members.load(std::memory_order_acquire)
              : impl.direct_batch
                    ? impl.direct_batch->active_members.load(std::memory_order_acquire)
                    : std::size_t{1});
    }
    VulkanQueueCompletionAuthority queue_completion;
    if (continuations.after_submit) {
      const auto covering = continuations.after_submit(continuations.context);
      if (covering) {
        if (!covering.covers(queue_submission))
          unit_invariant_fault();
        queue_completion = covering;
        runtime->instrumentation()
            .transformer_completions_covered_by_transfer.fetch_add(
                1, std::memory_order_relaxed);
      }
    }
    if (!queue_completion)
      queue_completion = runtime->wait_for_queue_submission(
          queue_submission, ExecutionDiagnosticFenceRole::TransformerUnit,
          dispatch_count, 1);
    if (!queue_completion)
      unit_invariant_fault();
    for (std::size_t index = 0; index < dispatch_count; ++index) {
      auto &impl = *dispatch_at(index)->impl_;
      auto *quantized = mutable_quantized_physical(&impl);
      if (quantized) {
        if (!quantized->complete_composed_batch_without_wait())
          unit_invariant_fault();
      } else {
        impl.dispatch.complete_composed_batch_without_wait();
      }
    }
    if (continuations.after_completion)
      continuations.after_completion(continuations.context, queue_completion);
    return true;
  } catch (...) {
    unit_invariant_fault();
  }
}

// Records immutable physical stage bodies independently, then submits one
// ordered primary while preserving every member's original publication owner.
template <class DispatchAt>
bool PreparedSingleGpuTransformerGemm::try_execute_secondary_composed_commands(
    std::size_t dispatch_count, DispatchAt &&dispatch_at,
    SingleGpuSecondaryCommandBatchScratch &secondary_scratch,
    SingleGpuPhaseCommandRecordingExecutor &recording_executor,
    SequenceContinuations continuations) noexcept {
  if (!dispatch_count)
    unit_invariant_fault();
  const auto quantized_physical =
      [](const Impl *impl) -> const PreparedQuantizedVulkanGemm * {
    if (impl->quantized_dispatch)
      return &impl->quantized_dispatch;
    return impl->quantized_batch ? &impl->quantized_batch->physical : nullptr;
  };
  const auto mutable_quantized_physical =
      [](Impl *impl) -> PreparedQuantizedVulkanGemm * {
    if (impl->quantized_dispatch)
      return &impl->quantized_dispatch;
    return impl->quantized_batch ? &impl->quantized_batch->physical : nullptr;
  };
  auto *first_dispatch = dispatch_at(0);
  auto *first = first_dispatch ? first_dispatch->impl_.get() : nullptr;
  if (!first || first->selected)
    return false;
  const auto *first_quantized = quantized_physical(first);
  const auto runtime = first_quantized
                           ? first_quantized->runtime_for_composed_batch()
                           : first->dispatch.runtime_for_composed_batch();
  if (!runtime)
    unit_invariant_fault();

  const auto record_stage = [](void *opaque,
                               vk::CommandBuffer command) noexcept {
    auto *dispatch = static_cast<PreparedSingleGpuTransformerGemm *>(opaque);
    auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
    if (!impl || impl->selected)
      unit_invariant_fault();
    auto *quantized = impl->quantized_dispatch ? &impl->quantized_dispatch
                      : impl->quantized_batch ? &impl->quantized_batch->physical
                                              : nullptr;
    if (quantized)
      quantized->replay_into_composed_command(command);
    else
      impl->dispatch.replay_into_composed_command(command);
  };
  for (std::size_t index = 0; index < dispatch_count; ++index) {
    auto *dispatch = dispatch_at(index);
    auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
    if (!impl || impl->selected)
      return false;
    const auto *quantized = quantized_physical(impl);
    const auto ready = quantized
                           ? quantized->ready_for_composed_batch(runtime)
                           : impl->dispatch.ready_for_composed_batch(runtime);
    if (!ready)
      return false;
  }
  secondary_scratch.begin(dispatch_count);
  for (std::size_t index = 0; index < dispatch_count; ++index) {
    auto *dispatch = dispatch_at(index);
    secondary_scratch.configure_task(index, dispatch, record_stage);
  }

  recording_executor.record(secondary_scratch);
  secondary_scratch.wait_until_recorded(secondary_scratch.generation());
  const auto command = secondary_scratch.record_primary();
  auto *last = dispatch_at(dispatch_count - 1)->impl_.get();
  auto *last_quantized = mutable_quantized_physical(last);
  const auto fence = last_quantized ? last_quantized->fence_for_composed_batch()
                                    : last->dispatch.fence_for_composed_batch();
  mark_current_execution_diagnostic_cohort_recorded();
  try {
    secondary_scratch.mark_submitted();
    VulkanQueueSubmissionIdentity queue_submission;
    {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::VulkanQueueSubmission);
      std::lock_guard lock(runtime->queue_mutex());
      if (last_quantized)
        last_quantized->reset_fence_for_composed_batch();
      else
        last->dispatch.reset_fence_for_composed_batch();
      queue_submission = runtime->prepare_queue_submission_locked(fence);
      runtime->submit_compute_queue(vk::SubmitInfo({}, {}, command), fence);
      runtime->finish_queue_submission_locked(queue_submission);
    }
    runtime->instrumentation().batched_queue_submission_count.fetch_add(
        1, std::memory_order_relaxed);
    runtime->instrumentation().batched_command_buffer_count.fetch_add(
        1, std::memory_order_relaxed);
    for (std::size_t index = 0; index < dispatch_count; ++index) {
      auto &impl = *dispatch_at(index)->impl_;
      auto *quantized = mutable_quantized_physical(&impl);
      if (quantized)
        quantized->mark_secondary_composed_batch_submitted(queue_submission);
      else
        impl.dispatch.mark_secondary_composed_batch_submitted(queue_submission);
      record_submitted_matrix_geometry(
          quantized ? quantized->record() : impl.dispatch.record(),
          impl.quantized_batch
              ? impl.quantized_batch->active_members.load(std::memory_order_acquire)
              : impl.direct_batch
                    ? impl.direct_batch->active_members.load(std::memory_order_acquire)
                    : std::size_t{1});
    }
    VulkanQueueCompletionAuthority queue_completion;
    if (continuations.after_submit) {
      const auto covering = continuations.after_submit(continuations.context);
      if (covering) {
        if (!covering.covers(queue_submission))
          unit_invariant_fault();
        queue_completion = covering;
        runtime->instrumentation()
            .transformer_completions_covered_by_transfer.fetch_add(
                1, std::memory_order_relaxed);
      }
    }
    if (!queue_completion)
      queue_completion = runtime->wait_for_queue_submission(
          queue_submission, ExecutionDiagnosticFenceRole::TransformerUnit,
          dispatch_count, 1);
    if (!queue_completion)
      unit_invariant_fault();
    for (std::size_t index = 0; index < dispatch_count; ++index) {
      auto &impl = *dispatch_at(index)->impl_;
      auto *quantized = mutable_quantized_physical(&impl);
      if (quantized) {
        if (!quantized->complete_secondary_composed_batch_without_wait())
          unit_invariant_fault();
      } else {
        impl.dispatch.complete_secondary_composed_batch_without_wait();
      }
    }
    secondary_scratch.mark_settled();
    if (continuations.after_completion)
      continuations.after_completion(continuations.context, queue_completion);
    return true;
  } catch (...) {
    unit_invariant_fault();
  }
}

void PreparedSingleGpuTransformerGemm::execute_sequence(
    std::span<PreparedSingleGpuTransformerGemm> dispatches,
    std::vector<PreparedSingleGpuFloat32Dispatch *> &dispatch_scratch,
    std::vector<vk::CommandBuffer> &command_scratch,
    SingleGpuSelectionCoordinator *selection_coordinator,
    SequenceContinuations continuations) noexcept {
  if (dispatches.empty() || dispatch_scratch.capacity() < dispatches.size() ||
      command_scratch.capacity() < dispatches.size())
    unit_invariant_fault();
  if (std::any_of(dispatches.begin(), dispatches.end(),
                  [](const auto &value) {
                    return value.impl_ && (value.impl_->quantized_dispatch ||
                                           value.impl_->quantized_batch);
                  }) &&
      try_execute_composed_commands(
          dispatches.size(),
          [&](std::size_t index) { return &dispatches[index]; },
          command_scratch, continuations))
    return;
  for (const auto &dispatch : dispatches)
    if (!dispatch.impl_ || dispatch.impl_->quantized_dispatch ||
        dispatch.impl_->quantized_batch)
      goto fallback;
  try {
    std::unique_lock<std::mutex> selection_lock;
    std::uint64_t ticket = 0;
    if (selection_coordinator) {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::SchedulerClaim);
      selection_lock =
          std::unique_lock<std::mutex>(selection_coordinator->mutex_);
      ticket = selection_coordinator->admit_locked();
    }
    dispatch_scratch.clear();
    for (auto &dispatch : dispatches) {
      auto &impl = *dispatch.impl_;
      if (impl.selected) {
        if (impl.dependencies->try_publish(impl.dependency_chain) !=
            SchedulerVulkanPublishStatus::Published)
          unit_invariant_fault();
        const auto expected_operation = impl.operation.operation;
        impl.ready->publish(std::move(impl.operation));
        auto selected = impl.selector->claim_next();
        if (!selected || selected->members().size() != 1 ||
            selected->members().front().operation.operation !=
                expected_operation)
          unit_invariant_fault();
        auto claim = std::move(*selected);
        const auto operation = claim.members().front().operation.operation;
        impl.claims.push_back(
            impl.dependencies->claim_compute_exact(operation));
        impl.execution->prepare_selected(*impl.selector, std::move(claim),
                                         impl.claims, std::move(impl.dispatch));
        dispatch_scratch.push_back(
            impl.execution->prepared_dispatch_for_batch());
      } else {
        dispatch_scratch.push_back(&impl.dispatch);
      }
      impl.batch_prepared = true;
    }
    PreparedSingleGpuFloat32Dispatch::submit_batch(dispatch_scratch,
                                                   command_scratch);
    if (selection_coordinator)
      selection_lock.unlock();
    if (continuations.after_submit)
      (void)continuations.after_submit(continuations.context);
    else if (continuations.fallback_after_submit)
      (void)continuations.fallback_after_submit(continuations.context);
    PreparedSingleGpuFloat32Dispatch::complete_batch(dispatch_scratch);
    if (selection_coordinator) {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::SchedulerWait);
      selection_coordinator->wait_for_settlement_locked(selection_lock, ticket);
    }
    for (auto &dispatch : dispatches) {
      auto &impl = *dispatch.impl_;
      if (!impl.batch_prepared)
        unit_invariant_fault();
      if (impl.selected)
        impl.execution->complete_precompleted_batch_dispatch();
      impl.batch_prepared = false;
    }
    if (selection_coordinator)
      selection_coordinator->settle_locked(ticket);
    return;
  } catch (...) {
    unit_invariant_fault();
  }

fallback:
  for (auto &dispatch : dispatches) {
    if (!dispatch)
      unit_invariant_fault();
    dispatch.submit();
  }
  if (continuations.after_submit)
    (void)continuations.after_submit(continuations.context);
  else if (continuations.fallback_after_submit)
    (void)continuations.fallback_after_submit(continuations.context);
  for (auto &dispatch : dispatches)
    dispatch.complete();
}

class SingleGpuTransformerEvaluationCommandScratch::Impl {
public:
  explicit Impl(std::shared_ptr<VulkanRuntime> selected_runtime)
      : runtime(std::move(selected_runtime)) {
    if (!runtime)
      throw std::invalid_argument("evaluation command runtime is missing");
    command_scratch.reserve(1);
    primary_command = runtime->acquire_command_buffer();
    fence = runtime->acquire_fence();
  }

  std::shared_ptr<VulkanRuntime> runtime;
  VulkanCommandBufferLease primary_command;
  std::vector<vk::CommandBuffer> command_scratch;
  VulkanFenceLease fence;
  VulkanQueueSubmissionIdentity submission;
  bool submitted = false;
  PreparedSingleGpuFloat32Dispatch ingress;

  // Both semantic settlement and bounded command recycling have an exact
  // covering completion. Retire the input and primary together so a recycled
  // generation cannot leave its former input dispatch pending.
  void settle(const VulkanQueueCompletionAuthority &completion) noexcept {
    if (!submitted || !completion.covers(submission))
      unit_invariant_fault();
    if (ingress) {
      ingress.complete_secondary_composed_batch_without_wait();
      ingress = {};
    }
    primary_command.mark_settled();
    submission = {};
    submitted = false;
  }
};

SingleGpuTransformerEvaluationCommandScratch::
    SingleGpuTransformerEvaluationCommandScratch(
        std::shared_ptr<VulkanRuntime> runtime)
    : impl_(std::make_unique<Impl>(std::move(runtime))) {}

SingleGpuTransformerEvaluationCommandScratch::
    SingleGpuTransformerEvaluationCommandScratch(
        SingleGpuTransformerEvaluationCommandScratch &&) noexcept = default;

SingleGpuTransformerEvaluationCommandScratch &
SingleGpuTransformerEvaluationCommandScratch::operator=(
    SingleGpuTransformerEvaluationCommandScratch &&other) noexcept {
  if (this == &other)
    return *this;
  if (impl_ && impl_->submitted)
    unit_invariant_fault();
  impl_ = std::move(other.impl_);
  return *this;
}

SingleGpuTransformerEvaluationCommandScratch::
    ~SingleGpuTransformerEvaluationCommandScratch() {
  if (impl_ && impl_->submitted)
    unit_invariant_fault();
}

VulkanQueueSubmissionIdentity
SingleGpuTransformerEvaluationCommandScratch::submitted_queue_identity()
    const noexcept {
  return impl_ && impl_->submitted ? impl_->submission
                                  : VulkanQueueSubmissionIdentity{};
}

SingleGpuRetainedDecodeCommandLayout
SingleGpuRetainedDecodeCommandLayout::resolve(std::size_t layers,
                                              bool diagnostic_timestamps) {
  if (!layers)
    throw std::invalid_argument("retained decode command shape is missing");
  SingleGpuRetainedDecodeCommandLayout layout;
  if (diagnostic_timestamps) {
    const auto count = checked_add(
        checked_multiply(layers, std::size_t{3},
                         "compiled decode timing query count overflows"),
        std::size_t{3}, "compiled decode timing query count overflows");
    const auto narrowed = checked::try_narrow<std::uint32_t>(count);
    if (!narrowed)
      throw std::overflow_error("compiled decode timing query count overflows");
    layout.program_timestamp_queries_ = narrowed.value();
    const auto total = checked_add(count,
        checked_multiply(layers,
                         std::size_t{SingleGpuCompiledDecodeAttention::diagnostic_point_count},
                         "compiled attention phase query count overflows"),
        "compiled decode total query count overflows");
    const auto total_narrowed = checked::try_narrow<std::uint32_t>(total);
    if (!total_narrowed)
      throw std::overflow_error("compiled decode total query count overflows");
    layout.timestamp_queries_ = total_narrowed.value();
  }
  return layout;
}

std::uint32_t SingleGpuRetainedDecodeCommandLayout::attention_phase_query_base(
    std::size_t layer) const {
  const auto base = checked_add(std::size_t{program_timestamp_queries_},
      checked_multiply(layer,
                       std::size_t{SingleGpuCompiledDecodeAttention::diagnostic_point_count},
                       "compiled attention phase offset overflows"),
      "compiled attention phase offset overflows");
  if (!program_timestamp_queries_ ||
      base >= timestamp_queries_)
    throw std::out_of_range("compiled attention phase layer is outside layout");
  return static_cast<std::uint32_t>(base);
}

SingleGpuRetainedDecodeCommandLayout
SingleGpuRetainedDecodeCommandLayout::resolve_layer_span(
    std::size_t layers, bool diagnostic_timestamps) {
  auto layout = resolve(layers, diagnostic_timestamps);
  layout.prefix_primaries_ = 1;
  return layout;
}

SingleGpuRetainedDecodeCommandLayout
SingleGpuRetainedDecodeCommandLayout::resolve_standalone_ingress() {
  SingleGpuRetainedDecodeCommandLayout layout;
  layout.whole_primaries_ = 0;
  layout.prefix_primaries_ = 1;
  return layout;
}

SingleGpuRetainedDecodeCommandLayout
SingleGpuRetainedDecodeCommandLayout::resolve_cpu_attention(
    std::size_t layers) {
  if (!layers)
    throw std::invalid_argument("retained CPU attention needs layers");
  SingleGpuRetainedDecodeCommandLayout layout;
  layout.whole_primaries_ = 0;
  layout.cpu_attention_primaries_ = checked_add(
      layers, std::size_t{1}, "CPU attention segment count overflows");
  return layout;
}

SingleGpuRetainedDecodeCommandLayout
SingleGpuRetainedDecodeCommandLayout::resolve_gpu_segments(std::size_t layers) {
  if (!layers)
    throw std::invalid_argument("retained GPU segments need layers");
  SingleGpuRetainedDecodeCommandLayout layout;
  layout.whole_primaries_ = 0;
  // A cached segment command does not own a fence across idle generations.
  // Its covering fence belongs to each submitted execution instead.
  layout.fences_ = 0;
  return layout;
}

SingleGpuRetainedDecodeCommandResources::
    SingleGpuRetainedDecodeCommandResources(
        std::shared_ptr<VulkanRuntime> runtime,
        SingleGpuRetainedDecodeCommandLayout layout)
    : runtime_(runtime), layout_(std::move(layout)) {
  if (!runtime)
    throw std::invalid_argument("retained decode command runtime is missing");
  // Acquisition consumes the canonical whole-token inventory resolved above.
  if (layout_.whole_primaries())
    whole_evaluation_command =
        runtime->acquire_command_buffer(VulkanCommandBufferKind::Primary);
  if (layout_.prefix_primaries())
    prefix_evaluation_command =
        runtime->acquire_command_buffer(VulkanCommandBufferKind::Primary);
  cpu_attention_commands.reserve(layout_.cpu_attention_primaries());
  for (std::size_t index = 0; index < layout_.cpu_attention_primaries();
       ++index)
    cpu_attention_commands.push_back(
        runtime->acquire_command_buffer(VulkanCommandBufferKind::Primary));
  // Prepared expert/phase owners may number in the thousands. Only submitted
  // owners need a driver fence; reserve a logical completion slot until then.
  if (layout_.fences())
    whole_evaluation_fence = runtime->acquire_deferred_fence();
  diagnostic_query_count = layout_.timestamp_queries();
  if (diagnostic_query_count) {
    const auto &capability = runtime->capability_snapshot();
    if (capability.timestamp_availability !=
        VulkanTimestampAvailability::Supported)
      throw std::invalid_argument("retained decode timestamps are unsupported");
    diagnostic_queries =
        runtime->device().createQueryPoolUnique(vk::QueryPoolCreateInfo(
            {}, vk::QueryType::eTimestamp, diagnostic_query_count));
    diagnostic_timestamp_period = capability.timestamp_period;
    diagnostic_timestamp_valid_bits = capability.timestamp_valid_bits;
  }
}

// The body and its compute recordings have one physical completion.
void SingleGpuRetainedDecodeCommandResources::mark_body_submitted() noexcept {
  whole_evaluation_command.mark_submitted();
  for (auto &command : body_compute_commands)
    command->mark_submitted();
}

void SingleGpuRetainedDecodeCommandResources::mark_body_settled() noexcept {
  whole_evaluation_command.mark_settled();
  for (auto &command : body_compute_commands)
    command->mark_settled();
}

void SingleGpuRetainedDecodeCommandResources::mark_prefix_submitted() noexcept {
  prefix_evaluation_command.mark_submitted();
  for (auto &command : prefix_compute_commands)
    command->mark_submitted();
}

void SingleGpuRetainedDecodeCommandResources::mark_prefix_settled() noexcept {
  prefix_evaluation_command.mark_settled();
  for (auto &command : prefix_compute_commands)
    command->mark_settled();
}

template <class Encode>
void record_retained_segment_primary(VulkanCommandBufferLease &lease,
                                     const std::shared_ptr<VulkanRuntime> &runtime,
                                     std::size_t maximum_dispatches,
                                     const Encode &encode) {
  auto timing = VulkanRetainedKernelQueryScope::for_primary_recording(
      runtime, lease, maximum_dispatches);
  auto access = lease.acquire_host_access();
  access.reset_command_buffer();
  const auto command = access.command_buffer();
  command.begin(vk::CommandBufferBeginInfo(
      vk::CommandBufferUsageFlagBits::eSimultaneousUse));
  encode(command);
  command.end();
}

namespace {
constexpr auto retained_metadata_usage =
    vk::BufferUsageFlagBits::eStorageBuffer |
    vk::BufferUsageFlagBits::eTransferSrc;
constexpr auto retained_metadata_properties =
    vk::MemoryPropertyFlagBits::eHostVisible |
    vk::MemoryPropertyFlagBits::eHostCoherent;

struct RetainedMetadataAtlasLayout {
  std::array<std::size_t, 2> strides;
  std::array<std::size_t, 2> totals;
};

RetainedMetadataAtlasLayout retained_metadata_atlas_layout(
    const VulkanRuntime &runtime,
    const SingleGpuRetainedSegmentBankPool::MetadataPlan &metadata,
    std::size_t bank_count) {
  if (!bank_count)
    throw std::invalid_argument("retained metadata atlas has no banks");
  const auto alignment = checked::try_narrow<std::size_t>(
      runtime.capability_snapshot().min_storage_buffer_offset_alignment);
  if (!alignment)
    throw std::overflow_error("retained metadata alignment overflows");
  RetainedMetadataAtlasLayout result;
  const std::array bytes{metadata.row_bytes(), metadata.page_bytes()};
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    const auto stride = checked::try_align_up(
        bytes[i], std::max<std::size_t>(1, alignment.value()));
    if (!stride)
      throw std::overflow_error("retained metadata stride overflows");
    result.strides[i] = stride.value();
    result.totals[i] = checked_multiply(
        result.strides[i], bank_count, "retained metadata atlas overflows");
  }
  return result;
}
} // namespace

SingleGpuRetainedSegmentBankPool::MetadataPlan::MetadataPlan(
    std::size_t maximum_rows, std::size_t page_input_bytes)
    : bytes_{checked_multiply(maximum_rows, sizeof(SingleGpuRetainedSegmentRow),
                              "retained segment row metadata overflows"),
             page_input_bytes} {
  if (!maximum_rows || !page_input_bytes)
    throw std::invalid_argument("retained segment metadata is empty");
}

std::size_t
SingleGpuRetainedSegmentBankPool::MetadataPlan::payload_bytes() const {
  return checked_add(bytes_[0], bytes_[1],
                     "retained metadata payload overflows");
}

std::array<VulkanBufferAllocationRequirement, 2>
SingleGpuRetainedSegmentBankPool::MetadataPlan::allocation_requirements(
    const VulkanRuntime &runtime) const {
  std::array<VulkanBufferAllocationRequirement, 2> result;
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = runtime.buffer_allocation_requirement(
        bytes_[i], retained_metadata_usage, retained_metadata_properties);
  return result;
}

std::array<VulkanDeviceBuffer, 2>
SingleGpuRetainedSegmentBankPool::MetadataPlan::allocate(
    VulkanRuntime &runtime) const {
  std::array<VulkanDeviceBuffer, 2> result;
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = runtime.create_buffer(
        bytes_[i], retained_metadata_usage, retained_metadata_properties, false,
        i == 1 ? VulkanBufferMappingMode::Persistent
               : VulkanBufferMappingMode::Unmapped);
  return result;
}

std::array<VulkanBufferAllocationRequirement, 2>
SingleGpuRetainedSegmentBankPool::MetadataAtlas::allocation_requirements(
    const VulkanRuntime &runtime, std::size_t maximum_rows,
    std::size_t page_input_bytes, std::size_t bank_count,
    const MetadataAtlas *quiescent_source) {
  const MetadataPlan metadata(maximum_rows, page_input_bytes);
  const auto layout =
      retained_metadata_atlas_layout(runtime, metadata, bank_count);
  std::array<VulkanBufferAllocationRequirement, 2> result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    if (!quiescent_source || quiescent_source->runtime_.get() != &runtime ||
        quiescent_source->buffers_[i]->capacity_bytes() < layout.totals[i])
      result[i] = runtime.buffer_allocation_requirement(
          layout.totals[i], retained_metadata_usage, retained_metadata_properties);
  return result;
}

SingleGpuRetainedSegmentBankPool::MetadataAtlas::MetadataAtlas(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t maximum_rows,
    std::size_t page_input_bytes, std::size_t bank_count,
    const MetadataAtlas *quiescent_source)
    : runtime_(std::move(runtime)), bank_count_(bank_count) {
  if (!runtime_)
    throw std::invalid_argument("retained metadata atlas runtime is absent");
  const MetadataPlan metadata(maximum_rows, page_input_bytes);
  const auto layout =
      retained_metadata_atlas_layout(*runtime_, metadata, bank_count_);
  strides_ = layout.strides;
  bytes_ = {metadata.row_bytes(), metadata.page_bytes()};
  for (std::size_t i = 0; i < buffers_.size(); ++i) {
    // Slices are written only by a subsequent lease. Preparing a replacement
    // therefore leaves the old atlas usable if another device rejects the plan.
    if (quiescent_source && quiescent_source->runtime_ == runtime_ &&
        quiescent_source->buffers_[i]->capacity_bytes() >= layout.totals[i]) {
      buffers_[i] = quiescent_source->buffers_[i];
      continue;
    }
    buffers_[i] = TensorStorage::serving_storage(
        *runtime_, TensorMemoryKind::GpuHostVisible, layout.totals[i],
        retained_metadata_usage, retained_metadata_properties,
        i == 1 ? VulkanBufferMappingMode::Persistent
               : VulkanBufferMappingMode::Unmapped);
  }
}

std::array<VulkanBufferSlice, 2>
SingleGpuRetainedSegmentBankPool::MetadataAtlas::slices(
    std::size_t bank) const {
  if (bank >= bank_count_)
    throw std::out_of_range("retained metadata bank is absent");
  std::array<VulkanBufferSlice, 2> result;
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = {runtime_->place(), buffers_[i]->vulkan_buffer(),
                 buffers_[i]->vulkan_base_offset_bytes() + checked_multiply(bank, strides_[i],
                                  "retained metadata offset overflows"),
                 bytes_[i], buffers_[i]};
  return result;
}

class SingleGpuRetainedSegmentBankPool::Impl {
public:
  struct Bank {
    VulkanDeviceBuffer activation;
    VulkanBufferSlice rows;
    VulkanBufferSlice pages;
    std::uint64_t generation = 0;
    bool claimed = false;
    bool submitted = false;
  };

  Impl(std::shared_ptr<VulkanRuntime> selected_runtime, Geometry selected,
       std::span<const VulkanDeviceBuffer> activation_buffers = {},
       std::span<const std::array<VulkanBufferSlice, 2>> metadata_slices = {})
      : runtime(std::move(selected_runtime)), geometry(selected) {
    if (!runtime || !geometry.banks || !geometry.maximum_rows ||
        !geometry.activation_bytes || !geometry.page_input_bytes)
      throw std::invalid_argument("retained segment bank geometry is empty");
    const MetadataPlan metadata(geometry.maximum_rows,
                                geometry.page_input_bytes);
    const auto activation_usage = vk::BufferUsageFlagBits::eStorageBuffer |
                                  vk::BufferUsageFlagBits::eTransferSrc |
                                  vk::BufferUsageFlagBits::eTransferDst;
    if (!activation_buffers.empty()) {
      if (activation_buffers.size() != geometry.banks)
        throw std::invalid_argument(
            "retained segment activation inventory differs from banks");
      for (std::size_t index = 0; index < activation_buffers.size(); ++index) {
        const auto &activation = activation_buffers[index];
        if (!activation.is_valid() || activation.runtime() != runtime ||
            activation.size() < geometry.activation_bytes ||
            (activation.usage() & activation_usage) != activation_usage)
          throw std::invalid_argument(
              "retained segment external activation is incompatible");
        for (std::size_t prior = 0; prior < index; ++prior)
          if (activation.storage_identity() ==
              activation_buffers[prior].storage_identity())
            throw std::invalid_argument(
                "retained segment banks share one activation buffer");
      }
    }
    if (!metadata_slices.empty()) {
      if (metadata_slices.size() != geometry.banks)
        throw std::invalid_argument(
            "retained metadata slices differ from banks");
      const std::array sizes{metadata.row_bytes(), metadata.page_bytes()};
      const auto alignment = std::max<std::uint64_t>(
          1, runtime->capability_snapshot().min_storage_buffer_offset_alignment);
      const auto row_identity =
          metadata_slices.front()[0].buffer.storage_identity();
      const auto page_identity =
          metadata_slices.front()[1].buffer.storage_identity();
      if (!row_identity || !page_identity)
        throw std::invalid_argument("retained metadata backing is absent");
      for (std::size_t index = 0; index < metadata_slices.size(); ++index) {
        const auto &pair = metadata_slices[index];
        for (std::size_t role = 0; role < pair.size(); ++role) {
          const auto &slice = pair[role];
          if (!slice.buffer.is_valid() || slice.place != runtime->place() ||
              slice.buffer.runtime() != runtime ||
              slice.buffer.storage_identity() !=
                  (role == 0 ? row_identity : page_identity) ||
              (slice.buffer.usage() & retained_metadata_usage) !=
                  retained_metadata_usage ||
              (slice.buffer.memory_properties() &
               retained_metadata_properties) !=
                  retained_metadata_properties ||
              slice.size_bytes != sizes[role] ||
              slice.offset_bytes % alignment != 0 ||
              slice.offset_bytes > slice.buffer.size() ||
              slice.size_bytes > slice.buffer.size() - slice.offset_bytes ||
              (index && slice.offset_bytes <
                            metadata_slices[index - 1][role].offset_bytes +
                                metadata_slices[index - 1][role].size_bytes) ||
              (role == 1 && !slice.buffer.persistently_mapped()))
            throw std::invalid_argument(
                "retained metadata slice is incompatible");
        }
      }
      // Rows and pages may be distinct ranges of the same mapped arena.
      // Both sequences are now validated and ordered, so a merge scan suffices.
      if (row_identity == page_identity) {
        std::size_t row = 0, page = 0;
        while (row < metadata_slices.size() && page < metadata_slices.size()) {
          const auto &a = metadata_slices[row][0];
          const auto &b = metadata_slices[page][1];
          if (a.offset_bytes + a.size_bytes <= b.offset_bytes)
            ++row;
          else if (b.offset_bytes + b.size_bytes <= a.offset_bytes)
            ++page;
          else
            throw std::invalid_argument("retained metadata roles overlap");
        }
      }
    }
    banks.reserve(geometry.banks);
    for (std::size_t index = 0; index < geometry.banks; ++index) {
      Bank bank;
      bank.activation = activation_buffers.empty()
                            ? runtime->create_buffer(
                                  geometry.activation_bytes, activation_usage,
                                  vk::MemoryPropertyFlagBits::eDeviceLocal)
                            : activation_buffers[index];
      if (metadata_slices.empty()) {
        auto buffers = metadata.allocate(*runtime);
        bank.rows = {runtime->place(), std::move(buffers[0]), 0,
                     metadata.row_bytes()};
        bank.pages = {runtime->place(), std::move(buffers[1]), 0,
                      metadata.page_bytes()};
      } else {
        bank.rows = metadata_slices[index][0];
        bank.pages = metadata_slices[index][1];
      }
      banks.push_back(std::move(bank));
    }
  }

  ~Impl() {
    for (const auto &bank : banks)
      if (bank.claimed || bank.submitted)
        unit_invariant_fault();
  }

  std::shared_ptr<VulkanRuntime> runtime;
  Geometry geometry;
  std::mutex mutex;
  std::vector<Bank> banks;
};

SingleGpuRetainedSegmentBankPool::SingleGpuRetainedSegmentBankPool(
    std::shared_ptr<VulkanRuntime> runtime, Geometry geometry)
    : impl_(std::make_shared<Impl>(std::move(runtime), geometry)) {}

SingleGpuRetainedSegmentBankPool::SingleGpuRetainedSegmentBankPool(
    std::shared_ptr<VulkanRuntime> runtime, Geometry geometry,
    std::span<const VulkanDeviceBuffer> activation_buffers)
    : impl_(std::make_shared<Impl>(std::move(runtime), geometry,
                                   activation_buffers)) {}

SingleGpuRetainedSegmentBankPool::SingleGpuRetainedSegmentBankPool(
    std::shared_ptr<VulkanRuntime> runtime, Geometry geometry,
    std::span<const VulkanDeviceBuffer> activation_buffers,
    std::span<const std::array<VulkanBufferSlice, 2>> metadata_slices)
    : impl_(std::make_shared<Impl>(std::move(runtime), geometry,
                                   activation_buffers, metadata_slices)) {}

SingleGpuRetainedSegmentBankPool::Lease
SingleGpuRetainedSegmentBankPool::acquire() {
  std::lock_guard lock(impl_->mutex);
  for (std::size_t index = 0; index < impl_->banks.size(); ++index) {
    auto &bank = impl_->banks[index];
    if (bank.claimed)
      continue;
    if (bank.generation == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("retained segment bank generation exhausted");
    bank.claimed = true;
    ++bank.generation;
    return Lease(impl_, index, bank.generation);
  }
  throw std::length_error("retained segment activation banks are occupied");
}

std::size_t SingleGpuRetainedSegmentBankPool::bank_count() const noexcept {
  return impl_->banks.size();
}

std::size_t SingleGpuRetainedSegmentBankPool::maximum_rows() const noexcept {
  return impl_->geometry.maximum_rows;
}

VulkanDeviceBuffer
SingleGpuRetainedSegmentBankPool::activation(std::size_t bank) const {
  return impl_->banks.at(bank).activation;
}

VulkanBufferSlice
SingleGpuRetainedSegmentBankPool::row_metadata(std::size_t bank) const {
  return impl_->banks.at(bank).rows;
}

VulkanBufferSlice
SingleGpuRetainedSegmentBankPool::page_inputs(std::size_t bank) const {
  return impl_->banks.at(bank).pages;
}

SingleGpuRetainedSegmentBankPool::Lease::Lease(
    std::shared_ptr<Impl> owner, std::size_t bank,
    std::uint64_t generation) noexcept
    : owner_(std::move(owner)), bank_(bank), generation_(generation) {}

SingleGpuRetainedSegmentBankPool::Lease::Lease(Lease &&other) noexcept
    : owner_(std::move(other.owner_)), bank_(other.bank_), rows_(other.rows_),
      page_bytes_(other.page_bytes_), generation_(other.generation_),
      staged_rows_(std::move(other.staged_rows_)),
      page_views_(std::move(other.page_views_)) {
  other.rows_ = 0;
  other.page_bytes_ = 0;
  other.generation_ = 0;
}

SingleGpuRetainedSegmentBankPool::Lease &
SingleGpuRetainedSegmentBankPool::Lease::operator=(Lease &&other) noexcept {
  if (this == &other)
    return *this;
  release();
  owner_ = std::move(other.owner_);
  bank_ = other.bank_;
  rows_ = other.rows_;
  page_bytes_ = other.page_bytes_;
  generation_ = other.generation_;
  staged_rows_ = std::move(other.staged_rows_);
  page_views_ = std::move(other.page_views_);
  other.rows_ = 0;
  other.page_bytes_ = 0;
  other.generation_ = 0;
  return *this;
}

SingleGpuRetainedSegmentBankPool::Lease::~Lease() { release(); }

void SingleGpuRetainedSegmentBankPool::Lease::release() noexcept {
  if (!owner_)
    return;
  auto owner = std::move(owner_);
  {
    std::lock_guard lock(owner->mutex);
    auto &bank = owner->banks[bank_];
    if (!bank.claimed || bank.submitted || bank.generation != generation_)
      unit_invariant_fault();
    bank.claimed = false;
  }
}

VulkanDeviceBuffer SingleGpuRetainedSegmentBankPool::Lease::activation() const {
  if (!owner_)
    throw std::logic_error("retained segment bank lease is absent");
  return owner_->banks[bank_].activation;
}

VulkanBufferSlice SingleGpuRetainedSegmentBankPool::Lease::row_metadata() const {
  if (!owner_)
    throw std::logic_error("retained segment bank lease is absent");
  return owner_->banks[bank_].rows;
}

VulkanBufferSlice SingleGpuRetainedSegmentBankPool::Lease::page_inputs() const {
  if (!owner_)
    throw std::logic_error("retained segment bank lease is absent");
  return owner_->banks[bank_].pages;
}

void SingleGpuRetainedSegmentBankPool::Lease::stage(
    std::span<const SingleGpuRetainedSegmentRow> rows,
    std::span<const std::byte> pages,
    std::span<const std::shared_ptr<const VulkanKvPhysicalPage>> page_views) {
  if (!owner_ || rows.empty() || rows.size() > owner_->geometry.maximum_rows ||
      pages.size() > owner_->geometry.page_input_bytes)
    throw std::invalid_argument("retained segment bank input exceeds geometry");
  std::lock_guard lock(owner_->mutex);
  auto &bank = owner_->banks[bank_];
  if (!bank.claimed || bank.submitted || bank.generation != generation_)
    throw std::logic_error("retained segment bank is in use");
  std::vector<bool> destinations(rows.size(), false);
  for (const auto &row : rows) {
    if (!row.request || !row.request_epoch || row.position < 0 ||
        row.destination_row >= rows.size() ||
        destinations[row.destination_row] || row.cpu_attention > 1)
      throw std::invalid_argument("retained segment row map is invalid");
    destinations[row.destination_row] = true;
  }
  if (std::any_of(page_views.begin(), page_views.end(),
                  [](const auto &view) { return !view; }))
    throw std::invalid_argument("retained segment page view is absent");
  std::vector<SingleGpuRetainedSegmentRow> next(rows.begin(), rows.end());
  std::vector<std::shared_ptr<const VulkanKvPhysicalPage>> next_pages(
      page_views.begin(), page_views.end());
  // A failed upload cannot leave the old shape eligible against partially
  // changed coherent contents. The caller may restage this claimed bank.
  rows_ = 0;
  page_bytes_ = 0;
  staged_rows_.clear();
  page_views_.clear();
  bank.rows.buffer.upload(rows.data(), rows.size_bytes(),
                          bank.rows.offset_bytes);
  if (!pages.empty())
    bank.pages.buffer.upload(pages.data(), pages.size(),
                             bank.pages.offset_bytes);
  staged_rows_ = std::move(next);
  page_views_ = std::move(next_pages);
  rows_ = rows.size();
  page_bytes_ = pages.size();
}

std::vector<vk::BufferCopy>
SingleGpuRetainedSegmentBankPool::Lease::gather_regions(
    std::size_t bytes_per_row, std::size_t source_bytes) const {
  if (!owner_ || staged_rows_.empty() || !bytes_per_row)
    throw std::logic_error("retained segment gather has no staged rows");
  std::vector<vk::BufferCopy> regions;
  regions.reserve(staged_rows_.size());
  for (const auto &row : staged_rows_) {
    const auto source = checked_multiply(
        static_cast<std::size_t>(row.source_row), bytes_per_row,
        "retained segment gather source overflows");
    const auto destination = checked_multiply(
        static_cast<std::size_t>(row.destination_row), bytes_per_row,
        "retained segment gather destination overflows");
    if (source > source_bytes || bytes_per_row > source_bytes - source ||
        destination > owner_->geometry.activation_bytes ||
        bytes_per_row > owner_->geometry.activation_bytes - destination)
      throw std::length_error("retained segment gather exceeds buffer");
    regions.emplace_back(source, destination, bytes_per_row);
  }
  return regions;
}

std::vector<vk::BufferCopy>
SingleGpuRetainedSegmentBankPool::Lease::scatter_regions(
    std::size_t bytes_per_row, std::size_t destination_bytes) const {
  if (!owner_ || staged_rows_.empty() || !bytes_per_row)
    throw std::logic_error("retained segment scatter has no staged rows");
  std::vector<std::uint32_t> destinations;
  destinations.reserve(staged_rows_.size());
  for (const auto &row : staged_rows_)
    destinations.push_back(row.source_row);
  std::sort(destinations.begin(), destinations.end());
  if (std::adjacent_find(destinations.begin(), destinations.end()) !=
      destinations.end())
    throw std::invalid_argument("retained segment scatter overlaps rows");
  std::vector<vk::BufferCopy> regions;
  regions.reserve(staged_rows_.size());
  for (const auto &row : staged_rows_) {
    const auto source = checked_multiply(
        static_cast<std::size_t>(row.destination_row), bytes_per_row,
        "retained segment scatter source overflows");
    const auto destination = checked_multiply(
        static_cast<std::size_t>(row.source_row), bytes_per_row,
        "retained segment scatter destination overflows");
    if (source > owner_->geometry.activation_bytes ||
        bytes_per_row > owner_->geometry.activation_bytes - source ||
        destination > destination_bytes ||
        bytes_per_row > destination_bytes - destination)
      throw std::length_error("retained segment scatter exceeds buffer");
    regions.emplace_back(source, destination, bytes_per_row);
  }
  return regions;
}

bool SingleGpuRetainedSegmentBankPool::Lease::try_mark_submitted() noexcept {
  if (!owner_ || !rows_)
    unit_invariant_fault();
  std::lock_guard lock(owner_->mutex);
  auto &bank = owner_->banks[bank_];
  if (!bank.claimed || bank.generation != generation_)
    unit_invariant_fault();
  if (bank.submitted)
    return false;
  bank.submitted = true;
  return true;
}

class SingleGpuTransformerRetainedDecodeCommands::Impl {
public:
  Impl(std::shared_ptr<VulkanRuntime> selected_runtime, std::size_t layer_count,
       bool cpu_attention = false, bool segments = false,
       bool separate = false)
      : runtime(std::move(selected_runtime)), layers(layer_count),
        cpu_attention_boundaries(cpu_attention), gpu_segments(segments),
        separate_prefix(separate),
        compiled_attention(cpu_attention || segments ? 0 : layer_count),
        compiled_attention_writes_candidate(
            cpu_attention || segments ? 0 : layer_count, false) {
    if (cpu_attention)
      recorded_cpu_segments.resize(
          SingleGpuRetainedDecodeCommandLayout::resolve_cpu_attention(layers)
              .cpu_attention_primaries(),
          false);
    if (!runtime || !layers || (cpu_attention && segments) ||
        (separate && (cpu_attention || segments)))
      throw std::invalid_argument("retained decode command shape is missing");
  }

  // All retained bindings are validated before allocating the generation's
  // immutable command inventory. No alternate topology can accumulate here.
  void resolve_resources() {
    if (resources)
      return;
    const auto &capability = runtime->capability_snapshot();
    const auto layout =
        (standalone_ingress || standalone_finalization)
            ? SingleGpuRetainedDecodeCommandLayout::resolve_standalone_ingress()
        : gpu_segments
            ? SingleGpuRetainedDecodeCommandLayout::resolve_gpu_segments(layers)
        : cpu_attention_boundaries
            ? SingleGpuRetainedDecodeCommandLayout::resolve_cpu_attention(
                  layers)
            : separate_prefix
                ? SingleGpuRetainedDecodeCommandLayout::resolve_layer_span(
                      layers, execution_diagnostic_timing_enabled() &&
                          capability.timestamp_availability ==
                              VulkanTimestampAvailability::Supported)
                : SingleGpuRetainedDecodeCommandLayout::resolve(
                      layers, execution_diagnostic_timing_enabled() &&
                          capability.timestamp_availability ==
                              VulkanTimestampAvailability::Supported);
    command_scratch.reserve(layout.whole_primaries() + layout.prefix_primaries());
    resources = std::make_unique<SingleGpuRetainedDecodeCommandResources>(
        runtime, layout);
  }

  ~Impl() {
    if (!resources || !resources->diagnostic_queries ||
        diagnostic_executions == 0)
      return;
    execution_diagnostic_trace(
        stderr,
        "diagnostic_compiled_decode_program executions=%llu layers=%zu "
        "embedding_ticks=%llu pre_attention_ticks=%llu attention_ticks=%llu "
        "post_attention_ticks=%llu epilogue_ticks=%llu "
        "attention_query_count=%llu attention_query_unavailable=%llu "
        "attention_input_barrier_ticks=%llu "
        "attention_candidate_ticks=%llu "
        "attention_candidate_barrier_ticks=%llu attention_kernel_ticks=%llu "
        "attention_split_count=%llu attention_partial_ticks=%llu "
        "attention_reduction_ticks=%llu "
        "attention_output_barrier_ticks=%llu timestamp_period=%.9g\n",
        static_cast<unsigned long long>(diagnostic_executions), layers,
        static_cast<unsigned long long>(diagnostic_embedding_ticks),
        static_cast<unsigned long long>(diagnostic_pre_attention_ticks),
        static_cast<unsigned long long>(diagnostic_attention_ticks),
        static_cast<unsigned long long>(diagnostic_post_attention_ticks),
        static_cast<unsigned long long>(diagnostic_epilogue_ticks),
        static_cast<unsigned long long>(diagnostic_attention_query_count),
        static_cast<unsigned long long>(diagnostic_attention_query_unavailable),
        static_cast<unsigned long long>(diagnostic_attention_input_barrier_ticks),
        static_cast<unsigned long long>(diagnostic_attention_candidate_ticks),
        static_cast<unsigned long long>(diagnostic_attention_candidate_barrier_ticks),
        static_cast<unsigned long long>(diagnostic_attention_kernel_ticks),
        static_cast<unsigned long long>(diagnostic_attention_split_count),
        static_cast<unsigned long long>(diagnostic_attention_partial_ticks),
        static_cast<unsigned long long>(diagnostic_attention_reduction_ticks),
        static_cast<unsigned long long>(diagnostic_attention_output_barrier_ticks),
        resources->diagnostic_timestamp_period);
  }

  std::shared_ptr<VulkanRuntime> runtime;
  std::size_t layers = 0;
  bool cpu_attention_boundaries = false;
  bool gpu_segments = false;
  bool separate_prefix = false;
  // A primary embeds its packet bytes. A changed invocation can reuse its
  // compute secondaries, but must record a new primary before submission.
  std::vector<std::byte> recorded_root_addresses;
  bool standalone_ingress = false;
  bool standalone_finalization = false;
  std::vector<SingleGpuRetainedCommandBinding> finalization_bindings;
  std::shared_ptr<SingleGpuRetainedCommandCache> gemm_cache;
  struct Segment {
    SingleGpuRetainedSegmentShape shape;
    std::shared_ptr<SingleGpuRetainedSegmentBankPool> banks;
    std::vector<VulkanCommandBufferLease> commands;
    std::vector<std::vector<VulkanRetainedComputeCommand>> compute_commands;
  };
  std::vector<Segment> segments;
  std::vector<std::vector<VulkanRetainedComputeCommand>> cpu_compute_commands;

  // Children share the exact primary submission and completion. Other cached
  // segments remain unsubmitted and must not be marked with this invocation.
  void mark_segment_compute(VulkanCommandBufferLease &primary, bool submitted) {
    const auto mark = [&](auto &commands) {
      for (auto &command : commands)
        if (submitted)
          command->mark_submitted();
        else
          command->mark_settled();
    };
    for (std::size_t i = 0; i < cpu_compute_commands.size(); ++i)
      if (&primary == &resources->cpu_attention_commands[i]) {
        mark(cpu_compute_commands[i]);
        return;
      }
    for (auto &segment : segments)
      for (std::size_t i = 0; i < segment.commands.size(); ++i)
        if (&primary == &segment.commands[i]) {
          mark(segment.compute_commands[i]);
          return;
        }
  }
  std::atomic<bool> cpu_invocation_active{false};
  std::vector<bool> recorded_cpu_segments;
  // No command objects precede complete cold binding validation. The owner
  // retains one inventory through the generation's drained lifetime.
  std::unique_ptr<SingleGpuRetainedDecodeCommandResources> resources;
  std::vector<vk::CommandBuffer> command_scratch;
  VulkanQueueSubmissionIdentity submission;
  // Attention descriptors, parameters, and commands use the same generation
  // ring as the surrounding stable phases. Fresh logical providers adopt the
  // retained physical command while preserving per-token publication state.
  std::vector<SingleGpuCompiledDecodeAttention> compiled_attention;
  // Records the physical KV-write topology captured with each attention
  // command. Shared semantic aliases execute attention but reuse their
  // owner's candidate and therefore must not be counted as writers.
  std::vector<bool> compiled_attention_writes_candidate;
  // Frozen when the whole primary is compiled; warm accounting is O(1) and
  // still distinguishes physical writers from shared-KV semantic aliases.
  std::uint64_t compiled_candidate_writer_count = 0;
  bool whole_evaluation_recorded = false;
  bool whole_evaluation_has_epilogue = false;
  bool whole_evaluation_has_embedding = false;
  std::size_t whole_evaluation_prefix_count = 0;
  // Captured after the cold encoder writes descriptors. A descriptor write
  // invalidates the enclosing primary even if A->B->A restores its tuple.
  std::vector<std::optional<SingleGpuRetainedFloat32CommandBinding>> ingress_bindings;
  bool ingress_invocation_required = false;
  std::atomic<bool> submitted{false};
  // Diagnostic-only query points bracket the completed program's broad
  // physical phases without reintroducing per-operation timestamp ownership.
  // They are present only for an explicit diagnostic timing session.
  std::uint64_t diagnostic_executions = 0;
  std::uint64_t diagnostic_embedding_ticks = 0;
  std::uint64_t diagnostic_pre_attention_ticks = 0;
  std::uint64_t diagnostic_attention_ticks = 0;
  std::uint64_t diagnostic_post_attention_ticks = 0;
  std::uint64_t diagnostic_epilogue_ticks = 0;
  std::uint64_t diagnostic_attention_query_count = 0;
  std::uint64_t diagnostic_attention_query_unavailable = 0;
  std::uint64_t diagnostic_attention_input_barrier_ticks = 0;
  std::uint64_t diagnostic_attention_candidate_ticks = 0;
  std::uint64_t diagnostic_attention_candidate_barrier_ticks = 0;
  std::uint64_t diagnostic_attention_kernel_ticks = 0;
  std::uint64_t diagnostic_attention_split_count = 0;
  std::uint64_t diagnostic_attention_partial_ticks = 0;
  std::uint64_t diagnostic_attention_reduction_ticks = 0;
  std::uint64_t diagnostic_attention_output_barrier_ticks = 0;
};

SingleGpuTransformerRetainedDecodeCommands::
    SingleGpuTransformerRetainedDecodeCommands(
        std::shared_ptr<VulkanRuntime> runtime, std::size_t layer_count,
        std::shared_ptr<SingleGpuRetainedCommandCache> cache,
        std::span<const std::shared_ptr<SingleGpuCompiledDecodeAttention::Cache>> attention_caches)
    : impl_(std::make_unique<Impl>(std::move(runtime), layer_count)) {
  impl_->gemm_cache = std::move(cache);
  if (!attention_caches.empty() && attention_caches.size() != layer_count)
    throw std::invalid_argument("compiled attention cache layer count differs");
  for (std::size_t layer = 0; layer < attention_caches.size(); ++layer)
    impl_->compiled_attention[layer] = SingleGpuCompiledDecodeAttention(attention_caches[layer]);
}

SingleGpuTransformerRetainedDecodeCommands::
    SingleGpuTransformerRetainedDecodeCommands(
        std::shared_ptr<VulkanRuntime> runtime, std::size_t layers,
        bool cpu_attention, bool gpu_segments, bool separate_prefix)
    : impl_(std::make_unique<Impl>(std::move(runtime), layers, cpu_attention,
                                   gpu_segments, separate_prefix)) {}

SingleGpuTransformerRetainedDecodeCommands
SingleGpuTransformerRetainedDecodeCommands::for_layer_span(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t layers,
    std::shared_ptr<SingleGpuRetainedCommandCache> cache,
    std::span<const std::shared_ptr<SingleGpuCompiledDecodeAttention::Cache>> attention_caches) {
  auto owner = SingleGpuTransformerRetainedDecodeCommands(
      std::move(runtime), layers, false, false, true);
  owner.impl_->gemm_cache = std::move(cache);
  if (!attention_caches.empty() && attention_caches.size() != layers)
    throw std::invalid_argument("compiled attention cache layer count differs");
  for (std::size_t layer = 0; layer < attention_caches.size(); ++layer)
    owner.impl_->compiled_attention[layer] = SingleGpuCompiledDecodeAttention(attention_caches[layer]);
  return owner;
}

SingleGpuTransformerRetainedDecodeCommands
SingleGpuTransformerRetainedDecodeCommands::for_standalone_ingress(
    std::shared_ptr<VulkanRuntime> runtime,
    std::shared_ptr<SingleGpuRetainedCommandCache> cache) {
  auto owner = SingleGpuTransformerRetainedDecodeCommands(
      std::move(runtime), 1, false, false, true);
  owner.impl_->standalone_ingress = true;
  owner.impl_->gemm_cache = std::move(cache);
  owner.impl_->resolve_resources();
  return owner;
}

SingleGpuTransformerRetainedDecodeCommands
SingleGpuTransformerRetainedDecodeCommands::for_standalone_finalization(
    std::shared_ptr<VulkanRuntime> runtime,
    std::shared_ptr<SingleGpuRetainedCommandCache> cache) {
  auto owner = SingleGpuTransformerRetainedDecodeCommands(
      std::move(runtime), 1, false, false, true);
  owner.impl_->standalone_finalization = true;
  owner.impl_->gemm_cache = std::move(cache);
  owner.impl_->resolve_resources();
  return owner;
}

SingleGpuTransformerRetainedDecodeCommands
SingleGpuTransformerRetainedDecodeCommands::for_cpu_attention(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t layers) {
  return SingleGpuTransformerRetainedDecodeCommands(std::move(runtime), layers,
                                                    true);
}

SingleGpuTransformerRetainedDecodeCommands
SingleGpuTransformerRetainedDecodeCommands::for_gpu_segments(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t layers) {
  return SingleGpuTransformerRetainedDecodeCommands(std::move(runtime), layers,
                                                    false, true);
}

// This primary owns current ingress copies and calls its compute secondaries.
// Rebuilding it after settlement leaves the separate layer body intact.
void SingleGpuTransformerRetainedDecodeCommands::record_prefix(
    std::span<PreparedSingleGpuFloat32Dispatch *const> prefix) {
  if (!impl_ || !impl_->separate_prefix || impl_->submitted || prefix.empty())
    throw std::logic_error("retained span prefix cannot be recorded");
  for (auto *stage : prefix)
    if (!stage || !stage->ready_for_composed_batch(impl_->runtime) ||
        !stage->retained_composed_command_compatible())
      throw std::invalid_argument("retained span prefix is not ready");
  impl_->resolve_resources();
  std::vector<std::pair<PreparedSingleGpuFloat32Dispatch *,
                        PreparedQuantizedVulkanGemm *>> operations;
  operations.reserve(prefix.size());
  for (auto *stage : prefix)
    operations.emplace_back(stage, nullptr);
  std::vector<SingleGpuRetainedCommandBinding> previous;
  previous.reserve(impl_->ingress_bindings.size());
  for (const auto &binding : impl_->ingress_bindings) {
    if (!binding) {
      previous.clear();
      break;
    }
    previous.emplace_back(*binding);
  }
  // Share the compute recorder with whole/local and finalization owners.
  // All secondary pool accesses finish before the primary acquires its lane.
  const auto secondary_handles =
      PreparedSingleGpuTransformerGemm::prepare_retained_compute_secondaries(
          operations, impl_->runtime, impl_->resources->prefix_compute_commands,
          previous, impl_->gemm_cache.get());
  auto timing = VulkanRetainedKernelQueryScope::for_primary_recording(
      impl_->runtime, impl_->resources->prefix_evaluation_command,
      secondary_handles.size());
  auto access = impl_->resources->prefix_evaluation_command.acquire_host_access();
  access.reset_command_buffer();
  const auto command = access.command_buffer();
  command.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eSimultaneousUse));
  if (impl_->resources->diagnostic_queries) {
    command.resetQueryPool(*impl_->resources->diagnostic_queries, 0,
                           impl_->resources->diagnostic_query_count);
    command.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader,
                           *impl_->resources->diagnostic_queries, 0);
  }
  for (std::size_t index = 0; index < prefix.size(); ++index)
    prefix[index]->record_retained_compute_call(
        command, secondary_handles[index]);
  if (impl_->resources->diagnostic_queries)
    command.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader,
                           *impl_->resources->diagnostic_queries, 1);
  command.end();
  impl_->ingress_bindings.clear();
  impl_->ingress_bindings.reserve(prefix.size());
  impl_->ingress_invocation_required = false;
  for (auto *stage : prefix) {
    auto binding = stage->capture_retained_command_binding();
    impl_->ingress_invocation_required |=
        stage->has_invocation_arguments() || !binding.has_value();
    // A stage without a complete binding snapshot forces a new prefix
    // recording next time, while leaving the layer body intact.
    impl_->ingress_bindings.push_back(std::move(binding));
  }
}

void SingleGpuTransformerRetainedDecodeCommands::record_layer_span(
    std::span<PreparedSingleGpuFloat32Dispatch *const> prefix,
    const std::function<void(vk::CommandBuffer)> &encode_body) {
  if (!impl_ || !impl_->separate_prefix || impl_->standalone_ingress ||
      impl_->standalone_finalization ||
      impl_->submitted ||
      impl_->whole_evaluation_recorded || !encode_body)
    throw std::logic_error("retained span body cannot be recorded");
  record_prefix(prefix);
  auto timing = VulkanRetainedKernelQueryScope::for_primary_recording(
      impl_->runtime, impl_->resources->whole_evaluation_command,
      impl_->resources->body_compute_commands.size());
  auto access = impl_->resources->whole_evaluation_command.acquire_host_access();
  access.reset_command_buffer();
  const auto command = access.command_buffer();
  command.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eSimultaneousUse));
  encode_body(command);
  if (impl_->resources->diagnostic_queries)
    command.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader,
                           *impl_->resources->diagnostic_queries,
                           impl_->resources->layout().program_timestamp_queries() - 1);
  command.end();
  impl_->whole_evaluation_recorded = true;
  impl_->whole_evaluation_has_embedding = false;
  impl_->whole_evaluation_has_epilogue = false;
  impl_->whole_evaluation_prefix_count = prefix.size();
}

bool SingleGpuTransformerRetainedDecodeCommands::record_gpu_segment(
    const SingleGpuRetainedSegmentShape &shape,
    std::shared_ptr<SingleGpuRetainedSegmentBankPool> banks,
    const std::function<void(vk::CommandBuffer, VulkanDeviceBuffer,
                             VulkanBufferSlice, VulkanBufferSlice)> &encode,
    const std::function<void(std::vector<VulkanRetainedComputeCommand> &)> &prepare) {
  if (!impl_ || !impl_->gpu_segments || impl_->submitted || !banks || !encode ||
      !shape.model_instance || shape.layer >= impl_->layers || !shape.rows ||
      shape.rows > banks->maximum_rows() ||
      shape.page_input_bytes > banks->impl_->geometry.page_input_bytes ||
      (shape.phase == SingleGpuRetainedSegmentPhase::ResidentAttention &&
       !shape.page_input_bytes) ||
      banks->activation(0).runtime() != impl_->runtime)
    throw std::invalid_argument("retained segment shape or bank is invalid");
  for (const auto &segment : impl_->segments)
    if (segment.shape == shape) {
      if (segment.banks != banks)
        throw std::logic_error("retained segment bank identity changed");
      return false;
    }
  Impl::Segment selected{shape, std::move(banks), {}, {}};
  selected.commands.reserve(selected.banks->bank_count());
  selected.compute_commands.resize(selected.banks->bank_count());
  for (std::size_t index = 0; index < selected.banks->bank_count(); ++index) {
    auto command = impl_->runtime->acquire_command_buffer(
        VulkanCommandBufferKind::Primary);
    if (prepare)
      prepare(selected.compute_commands[index]);
    record_retained_segment_primary(command, impl_->runtime,
                                   selected.compute_commands[index].size(),
                                   [&](vk::CommandBuffer buffer) {
      encode(buffer, selected.banks->activation(index),
             selected.banks->row_metadata(index),
             selected.banks->page_inputs(index));
    });
    selected.commands.push_back(std::move(command));
  }
  impl_->segments.push_back(std::move(selected));
  return true;
}

bool SingleGpuTransformerRetainedDecodeCommands::has_gpu_segment(
    const SingleGpuRetainedSegmentShape &shape) const noexcept {
  return impl_ && impl_->gpu_segments &&
         std::any_of(
             impl_->segments.begin(), impl_->segments.end(),
             [&](const auto &segment) { return segment.shape == shape; });
}

SingleGpuTransformerRetainedDecodeCommands::PendingExecution
SingleGpuTransformerRetainedDecodeCommands::submit_recorded_gpu_segment(
    const SingleGpuRetainedSegmentShape &shape,
    SingleGpuRetainedSegmentBankPool::Lease &bank, std::size_t request_count) {
  if (!impl_ || !impl_->gpu_segments || impl_->submitted || !request_count ||
      !bank.owner_ || bank.rows_ != shape.rows ||
      (shape.page_input_bytes && bank.page_bytes_ != shape.page_input_bytes))
    throw std::logic_error("retained segment invocation is not ready");
  const auto found =
      std::find_if(impl_->segments.begin(), impl_->segments.end(),
                   [&](const auto &segment) { return segment.shape == shape; });
  if (found == impl_->segments.end() || found->banks->impl_ != bank.owner_)
    throw std::logic_error("retained segment shape or bank does not match");
  impl_->resolve_resources();
  auto owner = bank.owner_;
  const auto index = bank.bank_;
  const auto generation = bank.generation_;
  std::function<void()> after_complete = [owner = std::move(owner), index,
                                          generation] {
    std::lock_guard lock(owner->mutex);
    auto &selected = owner->banks[index];
    if (!selected.claimed || !selected.submitted ||
        selected.generation != generation)
      unit_invariant_fault();
    selected.submitted = false;
  };
  if (!bank.try_mark_submitted())
    throw std::logic_error("retained segment bank still has a GPU reader");
  // A queue-submit failure after admission cannot prove that no GPU reader
  // exists. Follow the existing retained owner's admitted-fault boundary.
  PendingExecution pending = [&]() {
    try {
      return submit_recorded_command(*impl_, found->commands.at(bank.bank_),
                                     request_count, 1);
    } catch (...) {
      unit_invariant_fault();
    }
  }();
  pending.after_complete_ = std::move(after_complete);
  return pending;
}

void SingleGpuTransformerRetainedDecodeCommands::record_cpu_attention_segment(
    std::size_t segment, const std::function<void(vk::CommandBuffer)> &encode,
    const std::function<void(std::vector<VulkanRetainedComputeCommand> &)> &prepare) {
  if (!impl_ || !impl_->cpu_attention_boundaries || impl_->submitted ||
      !encode || segment >= impl_->recorded_cpu_segments.size() ||
      impl_->recorded_cpu_segments[segment])
    throw std::logic_error("retained CPU attention segment cannot be recorded");
  impl_->resolve_resources();
  impl_->cpu_compute_commands.resize(impl_->recorded_cpu_segments.size());
  if (prepare)
    prepare(impl_->cpu_compute_commands[segment]);
  record_retained_segment_primary(
      impl_->resources->cpu_attention_commands[segment], impl_->runtime,
      impl_->cpu_compute_commands[segment].size(), [&](auto command) {
        // Each compute call publishes its own current root before execution.
        encode(command);
      });
  impl_->recorded_cpu_segments[segment] = true;
}

bool SingleGpuTransformerRetainedDecodeCommands::
    has_recorded_cpu_attention_segments() const noexcept {
  return impl_ && impl_->cpu_attention_boundaries && !impl_->submitted &&
         !impl_->cpu_invocation_active &&
         std::all_of(impl_->recorded_cpu_segments.begin(),
                     impl_->recorded_cpu_segments.end(),
                     [](bool value) { return value; });
}

SingleGpuTransformerRetainedDecodeCommands::PendingExecution
SingleGpuTransformerRetainedDecodeCommands::
    submit_recorded_cpu_attention_segment(std::size_t segment,
                                          std::size_t request_count) {
  if (!has_recorded_cpu_attention_segments() ||
      segment >= impl_->recorded_cpu_segments.size() || !request_count ||
      request_count > 32)
    throw std::logic_error("retained CPU attention segments are not ready");
  return submit_recorded_command(
      *impl_, impl_->resources->cpu_attention_commands[segment], request_count,
      1);
}

SingleGpuTransformerRetainedDecodeCommands::
    SingleGpuTransformerRetainedDecodeCommands(
        SingleGpuTransformerRetainedDecodeCommands &&) noexcept = default;

SingleGpuTransformerRetainedDecodeCommands &
SingleGpuTransformerRetainedDecodeCommands::operator=(
    SingleGpuTransformerRetainedDecodeCommands &&other) noexcept {
  if (this == &other)
    return *this;
  if (impl_ && (impl_->submitted || impl_->cpu_invocation_active))
    unit_invariant_fault();
  impl_ = std::move(other.impl_);
  return *this;
}

SingleGpuTransformerRetainedDecodeCommands::
    ~SingleGpuTransformerRetainedDecodeCommands() {
  if (impl_ && (impl_->submitted || impl_->cpu_invocation_active))
    unit_invariant_fault();
}

bool SingleGpuTransformerRetainedDecodeCommands::has_pending_execution()
    const noexcept {
  return impl_ && (impl_->submitted || impl_->cpu_invocation_active);
}

bool SingleGpuTransformerRetainedDecodeCommands::has_recorded_whole_token()
    const noexcept {
  return impl_ && impl_->whole_evaluation_recorded &&
         impl_->whole_evaluation_has_epilogue && !impl_->submitted;
}

// A hot replay bypasses attention preparation, so retain its capacity check
// at the covering command owner as well as at ordinary cohort formation.
bool SingleGpuTransformerRetainedDecodeCommands::covers_attention_token_end(
    std::size_t token_end) const noexcept {
  return impl_ && std::all_of(
      impl_->compiled_attention.begin(), impl_->compiled_attention.end(),
      [token_end](const auto &attention) {
        return attention.covers_token_end(token_end);
      });
}

bool SingleGpuTransformerRetainedDecodeCommands::has_recorded_layer_span()
    const noexcept {
  return impl_ && impl_->whole_evaluation_recorded &&
         !impl_->whole_evaluation_has_epilogue &&
         !impl_->whole_evaluation_has_embedding && !impl_->submitted;
}

// Submit the validated immutable generation and transfer its existing
// in-flight obligation to a pending phase before waiting for physical completion.
SingleGpuTransformerRetainedDecodeCommands::PendingExecution
SingleGpuTransformerRetainedDecodeCommands::submit_recorded_whole_token(
    std::size_t request_count, std::size_t layer_count) {
  return submit_recorded_evaluation(request_count, layer_count, true);
}

SingleGpuTransformerRetainedDecodeCommands::PendingExecution
SingleGpuTransformerRetainedDecodeCommands::submit_recorded_layer_span(
    std::size_t request_count, std::size_t layer_count,
    std::vector<PreparedSingleGpuFloat32Dispatch> prefix,
    std::span<PreparedVulkanTransfer *> downloads) {
  if (impl_ && impl_->ingress_invocation_required && prefix.empty())
    throw std::invalid_argument("recorded span requires current ingress owners");
  if (!prefix.empty()) {
    if (!has_recorded_layer_span() || (!impl_->separate_prefix &&
        (prefix.size() != impl_->whole_evaluation_prefix_count ||
         prefix.size() != impl_->ingress_bindings.size())))
      throw std::invalid_argument("recorded span ingress shape differs");
    // Validate all current claims before recording or adopting any of them.
    bool matches = prefix.size() == impl_->ingress_bindings.size();
    for (std::size_t i = 0; i < prefix.size(); ++i)
      if (!prefix[i].ready_for_composed_batch(impl_->runtime) ||
          !prefix[i].retained_composed_command_compatible())
        throw std::invalid_argument("recorded span ingress is not ready");
      else if (matches)
        matches = impl_->ingress_bindings[i].has_value() &&
                  prefix[i].matches_retained_command_binding(
                      *impl_->ingress_bindings[i]);
    if (!matches) {
      if (!impl_->separate_prefix)
        throw std::invalid_argument("recorded span ingress binding differs");
      std::vector<PreparedSingleGpuFloat32Dispatch *> stages;
      stages.reserve(prefix.size());
      for (auto &stage : prefix)
        stages.push_back(&stage);
      record_prefix(stages);
      impl_->whole_evaluation_prefix_count = prefix.size();
    } else {
      for (auto &stage : prefix)
        stage.adopt_retained_composed_command();
    }
  }
  auto pending = submit_recorded_evaluation(request_count, layer_count, false, downloads);
  for (auto &stage : prefix)
    stage.mark_secondary_composed_batch_submitted(pending.submission());
  pending.prefix_ = std::move(prefix);
  return pending;
}

SingleGpuTransformerRetainedDecodeCommands::PendingExecution
SingleGpuTransformerRetainedDecodeCommands::submit_recorded_prefix_only(
    std::vector<PreparedSingleGpuFloat32Dispatch> prefix, bool *reused) {
  if (!can_submit_recorded_prefix_only(prefix))
    throw std::invalid_argument("standalone retained ingress is not ready");
  bool matches = prefix.size() == impl_->ingress_bindings.size();
  for (std::size_t index = 0; index < prefix.size(); ++index) {
    auto &stage = prefix[index];
    if (matches)
      matches = impl_->ingress_bindings[index].has_value() &&
                stage.matches_retained_command_binding(
                    *impl_->ingress_bindings[index]);
  }
  if (matches) {
    for (auto &stage : prefix)
      stage.adopt_retained_composed_command();
  } else {
    std::vector<PreparedSingleGpuFloat32Dispatch *> stages;
    stages.reserve(prefix.size());
    for (auto &stage : prefix)
      stages.push_back(&stage);
    record_prefix(stages);
  }
  if (reused)
    *reused = matches;
  auto pending = submit_recorded_command(
      *impl_, impl_->resources->prefix_evaluation_command, 1, 1);
  for (auto &stage : prefix)
    stage.mark_secondary_composed_batch_submitted(pending.submission());
  pending.prefix_ = std::move(prefix);
  return pending;
}

bool SingleGpuTransformerRetainedDecodeCommands::can_submit_recorded_prefix_only(
    std::span<const PreparedSingleGpuFloat32Dispatch> prefix) const noexcept {
  return impl_ && impl_->standalone_ingress && !impl_->submitted &&
      !impl_->whole_evaluation_recorded && !prefix.empty() &&
      std::all_of(prefix.begin(), prefix.end(), [&](const auto &stage) {
        return stage.ready_for_composed_batch(impl_->runtime) &&
               stage.retained_composed_command_compatible();
      });
}

SingleGpuTransformerRetainedDecodeCommands::PendingExecution
SingleGpuTransformerRetainedDecodeCommands::submit_recorded_standalone_sequence(
    std::vector<PreparedSingleGpuTransformerGemm> stages, bool *reused,
    std::span<PreparedVulkanTransfer *> uploads,
    std::span<PreparedVulkanTransfer *> downloads) {
  if (!impl_ || (!impl_->standalone_finalization && !impl_->standalone_ingress) ||
      impl_->submitted ||
      stages.empty())
    throw std::invalid_argument("standalone retained Transformer sequence is not ready");
  std::vector<PreparedSingleGpuTransformerGemm *> pointers;
  pointers.reserve(stages.size());
  for (auto &stage : stages)
    pointers.push_back(&stage);
  if (!PreparedSingleGpuTransformerGemm::retained_cohort_phase_compatible(
          pointers, 1, impl_->runtime))
    throw std::invalid_argument("standalone retained Transformer stage is invalid");
  for (auto &stage : stages)
    stage.prepare_selected_batch_for_submission();
  const bool matches = !impl_->finalization_bindings.empty() &&
      PreparedSingleGpuTransformerGemm::retained_cohort_phase_matches(
          pointers, impl_->finalization_bindings, 1, impl_->runtime);
  if (matches) {
    PreparedSingleGpuTransformerGemm::adopt_retained_cohort_phase(
        pointers, impl_->finalization_bindings, 1, impl_->runtime);
  } else {
    PreparedSingleGpuTransformerGemm::record_retained_cohort_secondaries(
        pointers, 1, impl_->runtime,
        impl_->resources->prefix_evaluation_command,
        impl_->resources->prefix_compute_commands,
        impl_->finalization_bindings, impl_->gemm_cache.get());
    auto binding = PreparedSingleGpuTransformerGemm::
        capture_retained_cohort_phase_binding(pointers, 1, impl_->runtime);
    impl_->finalization_bindings = binding ? std::move(*binding)
                                           : std::vector<SingleGpuRetainedCommandBinding>{};
  }
  if (reused)
    *reused = matches;
  auto pending = submit_recorded_command(
      *impl_, impl_->resources->prefix_evaluation_command, 1, 1, nullptr,
      uploads, downloads);
  PreparedSingleGpuTransformerGemm::mark_retained_cohort_phase_submitted(
      pointers, 1, pending.submission());
  pending.finalization_ = std::move(stages);
  return pending;
}

SingleGpuTransformerRetainedDecodeCommands::PendingExecution
SingleGpuTransformerRetainedDecodeCommands::submit_recorded_evaluation(
    std::size_t request_count, std::size_t layer_count, bool whole_token,
    std::span<PreparedVulkanTransfer *> downloads) {
  if (!impl_ || !impl_->runtime || !impl_->whole_evaluation_recorded ||
      (whole_token ? !has_recorded_whole_token()
                   : !has_recorded_layer_span()) ||
      layer_count != impl_->layers || request_count == 0 ||
      request_count > 32)
    throw std::logic_error("compiled decode evaluation is not ready");

  auto pending = submit_recorded_command(
      *impl_, impl_->resources->whole_evaluation_command, request_count,
      layer_count, impl_->separate_prefix
                       ? &impl_->resources->prefix_evaluation_command : nullptr,
      {}, downloads);
  if (whole_token)
    impl_->runtime->instrumentation()
        .transformer_retained_decode_whole_primary_reuse_count.fetch_add(
            1, std::memory_order_relaxed);
  impl_->runtime->instrumentation()
      .transformer_compiled_decode_attention_reuse_count.fetch_add(
          layer_count, std::memory_order_relaxed);
  impl_->runtime->instrumentation()
      .transformer_compiled_decode_kv_write_reuse_count.fetch_add(
          impl_->compiled_candidate_writer_count, std::memory_order_relaxed);
  return pending;
}

SingleGpuTransformerRetainedDecodeCommands::PendingExecution
SingleGpuTransformerRetainedDecodeCommands::submit_recorded_command(
    Impl &impl, VulkanCommandBufferLease &selected_command,
    std::size_t request_count, std::size_t covered_layers,
    VulkanCommandBufferLease *prefix,
    std::span<PreparedVulkanTransfer *> uploads,
    std::span<PreparedVulkanTransfer *> downloads) {
  if (impl.submitted)
    unit_invariant_fault();
  VulkanQueueSubmissionIdentity submission;
  VulkanFenceLease submission_fence;
  auto *fence = &impl.resources->whole_evaluation_fence;
  if (impl.gpu_segments) {
    submission_fence = impl.runtime->acquire_fence();
    fence = &submission_fence;
  }
  impl.runtime->reset_fence_for_submission(*fence);
  const auto body_command = selected_command.submission_handle();
  const std::array ordinary_commands{
      prefix ? prefix->submission_handle() : body_command, body_command};
  std::vector<vk::CommandBuffer> transfer_commands;
  std::array<VulkanCommandBufferLease, 2> transfer_leases;
  auto command_data = ordinary_commands.data();
  auto command_count = prefix ? std::uint32_t{2} : std::uint32_t{1};
  if (!uploads.empty() || !downloads.empty()) {
    transfer_commands.reserve(command_count + 2);
    const auto record_copies = [&](auto members, std::size_t index) {
      if (members.empty())
        return;
      auto &lease = transfer_leases[index];
      lease = impl.runtime->acquire_command_buffer();
      {
        auto access = lease.acquire_host_access();
        access.reset_command_buffer();
        const auto command = access.command_buffer();
        command.begin(vk::CommandBufferBeginInfo(
            vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
        if (PreparedVulkanTransfer::encode_composed_batch_commands(
                members, impl.runtime->runtime_identity(), command) !=
            PreparedVulkanTransferOutcome::Success)
          unit_invariant_fault();
        command.end();
      }
      transfer_commands.push_back(lease.submission_handle());
    };
    record_copies(uploads, 0);
    if (prefix)
      transfer_commands.push_back(prefix->submission_handle());
    transfer_commands.push_back(body_command);
    record_copies(downloads, 1);
    command_data = transfer_commands.data();
    command_count = static_cast<std::uint32_t>(transfer_commands.size());
  }
  // Replay still finishes host preparation before entering queue authority;
  // this records no GPU work and never becomes an admission predicate.
  mark_current_execution_diagnostic_cohort_recorded();
  {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::VulkanQueueSubmission);
    std::lock_guard queue_lock(impl.runtime->queue_mutex());
    submission = impl.runtime->prepare_queue_submission_locked(**fence);
    if (prefix)
      impl.resources->mark_prefix_submitted();
    if (&selected_command == &impl.resources->prefix_evaluation_command)
      impl.resources->mark_prefix_submitted();
    else if (&selected_command == &impl.resources->whole_evaluation_command)
      impl.resources->mark_body_submitted();
    else {
      selected_command.mark_submitted();
      impl.mark_segment_compute(selected_command, true);
    }
    for (auto &lease : transfer_leases)
      if (lease)
        lease.mark_submitted();
    impl.submission = submission;
    impl.submitted = true;
    impl.runtime->submit_compute_queue(
        vk::SubmitInfo(0, nullptr, nullptr, command_count, command_data), **fence);
    impl.runtime->finish_queue_submission_locked(submission);
    impl.submission = submission;
  }
  if (execution_diagnostic_queue_timing_enabled()) {
    const auto state = current_execution_diagnostic_pipeline_state();
    execution_diagnostic_trace(
        stderr,
        "diagnostic_retained_submit runtime=%llu submission=%llu request=%llu "
        "epoch=%llu unit=%llu layer=%llu first_position=%lld representative_rows=%llu "
        "members=%zu covered_layers=%zu gpu_segments=%d timestamp_ns=%llu\n",
        static_cast<unsigned long long>(impl.runtime->runtime_identity()),
        static_cast<unsigned long long>(submission.diagnostic_sequence()),
        static_cast<unsigned long long>(state.representative_request),
        static_cast<unsigned long long>(state.representative_request_epoch),
        static_cast<unsigned long long>(state.representative_execution_unit),
        static_cast<unsigned long long>(state.representative_layer),
        static_cast<long long>(state.representative_first_position),
        static_cast<unsigned long long>(state.representative_position_count),
        request_count, covered_layers, impl.gpu_segments,
        static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
  }
  PreparedVulkanTransfer::mark_composed_batch_submitted(uploads, submission);
  PreparedVulkanTransfer::mark_composed_batch_submitted(downloads, submission);
  impl.runtime->instrumentation().batched_queue_submission_count.fetch_add(
      1, std::memory_order_relaxed);
  impl.runtime->instrumentation().batched_command_buffer_count.fetch_add(
      command_count, std::memory_order_relaxed);
  auto pending = PendingExecution(
      impl, request_count,
      impl.runtime->compiled_program_submission_identity(submission),
      selected_command, covered_layers, std::move(submission_fence));
  pending.prefix_command_ = prefix;
  pending.transfer_commands_ = std::move(transfer_leases);
  return pending;
}

SingleGpuTransformerRetainedDecodeCommands::PendingExecution::PendingExecution(
    Impl &impl, std::size_t request_count,
    CompiledProgramSubmissionIdentity identity,
    VulkanCommandBufferLease &command, std::size_t covered_layers,
    VulkanFenceLease submission_fence) noexcept
    : impl_(&impl), command_(&command), covered_layers_(covered_layers),
      request_count_(request_count), identity_(std::move(identity)),
      submission_fence_(std::move(submission_fence)) {}

// Moving preserves the one existing command-owner settlement obligation.
SingleGpuTransformerRetainedDecodeCommands::PendingExecution::PendingExecution(
    PendingExecution &&other) noexcept
    : impl_(std::exchange(other.impl_, nullptr)), command_(other.command_),
      prefix_command_(other.prefix_command_),
      transfer_commands_(std::move(other.transfer_commands_)),
      covered_layers_(other.covered_layers_),
      request_count_(other.request_count_),
      identity_(std::move(other.identity_)),
      submission_fence_(std::move(other.submission_fence_)),
      prefix_(std::move(other.prefix_)),
      finalization_(std::move(other.finalization_)),
      after_complete_(std::move(other.after_complete_)) {}

// An admitted pending phase cannot release borrowed resources without settling.
SingleGpuTransformerRetainedDecodeCommands::PendingExecution::~PendingExecution() {
  if (impl_)
    process_fatal_invariant("retained decode pending execution was not settled");
}

// Wait for the exact submitted generation, resolve diagnostics, then release
// the command lease. Existing slot authority keeps all borrowed bindings alive.
const VulkanQueueSubmissionIdentity &
SingleGpuTransformerRetainedDecodeCommands::PendingExecution::submission()
    const noexcept {
  if (!impl_ || !impl_->submitted)
    process_fatal_invariant("retained decode pending submission is absent");
  return impl_->submission;
}

SingleGpuTransformerRetainedDecodeCommands::CompletedExecution
SingleGpuTransformerRetainedDecodeCommands::PendingExecution::complete() {
  if (!impl_ || !impl_->submitted ||
      identity_ != impl_->runtime->compiled_program_submission_identity(
                       impl_->submission))
    process_fatal_invariant("retained decode pending execution identity");
  const auto submission = impl_->submission;
  const auto request_count = request_count_;
  const auto layer_count = covered_layers_;
  auto completion = impl_->runtime->wait_for_queue_submission(
      submission,
      impl_->gpu_segments ? ExecutionDiagnosticFenceRole::TransformerUnit
                          : ExecutionDiagnosticFenceRole::CompiledWholeToken,
      checked_multiply(request_count, layer_count,
                       "compiled decode covered operation count overflows"),
      request_count);
  if (!completion || !completion.covers(impl_->submission))
    unit_invariant_fault();
  if (impl_->resources->diagnostic_queries) {
    std::vector<std::uint64_t> values(
        static_cast<std::size_t>(impl_->resources->diagnostic_query_count) * 2);
    const auto result = vkGetQueryPoolResults(
        static_cast<VkDevice>(impl_->runtime->device()),
        static_cast<VkQueryPool>(*impl_->resources->diagnostic_queries), 0,
        impl_->resources->diagnostic_query_count,
        values.size() * sizeof(std::uint64_t), values.data(),
        2 * sizeof(std::uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    // Ordinary-attention layers and unsplit bodies leave optional phase
    // points unwritten. Availability, not WAIT_BIT, distinguishes those from
    // the required broad points after the authoritative covering completion.
    if (result != VK_SUCCESS && result != VK_NOT_READY)
      unit_invariant_fault();
    for (std::uint32_t query = 0;
         query < impl_->resources->layout().program_timestamp_queries(); ++query)
      if (values[query * 2 + 1] == 0)
        unit_invariant_fault();
    // The retained primary has a query at each end. Keep its exact queue
    // submission identity beside the device timestamps: per-kernel timing
    // alone cannot show whether independent whole-token commands left the
    // queue empty between submissions. This is diagnostic-only and never
    // changes command selection or synchronization.
    execution_diagnostic_trace(
        stderr,
        "diagnostic_compiled_decode_queue runtime=%llu program=%p submission=%llu "
        "device_begin_tick=%llu device_end_tick=%llu valid_bits=%u "
        "timestamp_period=%.9g host_submit_begin_ns=%llu "
        "host_submit_end_ns=%llu host_completion_observed_ns=%llu\n",
        static_cast<unsigned long long>(impl_->runtime->runtime_identity()),
        static_cast<const void *>(impl_),
        static_cast<unsigned long long>(submission.diagnostic_sequence()),
        static_cast<unsigned long long>(values[0]),
        static_cast<unsigned long long>(
            values[(impl_->resources->layout().program_timestamp_queries() - 1) * 2]),
        impl_->resources->diagnostic_timestamp_valid_bits,
        impl_->resources->diagnostic_timestamp_period,
        static_cast<unsigned long long>(
            submission.diagnostic_submit_begin_host_nanoseconds()),
        static_cast<unsigned long long>(
            submission.diagnostic_submit_end_host_nanoseconds()),
        static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
    const auto delta = [&](std::uint32_t begin, std::uint32_t end) {
      return vulkan_elapsed_timestamp_ticks(
          values[begin * 2], values[end * 2],
          impl_->resources->diagnostic_timestamp_valid_bits);
    };
    impl_->diagnostic_embedding_ticks =
        checked_add(impl_->diagnostic_embedding_ticks, delta(0, 1),
                    "compiled decode embedding timing overflows");
    for (std::size_t layer = 0; layer < impl_->layers; ++layer) {
      const auto before = checked::try_narrow<std::uint32_t>(layer * 3 + 1);
      if (!before)
        unit_invariant_fault();
      impl_->diagnostic_pre_attention_ticks =
          checked_add(impl_->diagnostic_pre_attention_ticks,
                      delta(before.value(), before.value() + 1),
                      "compiled decode pre-attention timing overflows");
      impl_->diagnostic_attention_ticks =
          checked_add(impl_->diagnostic_attention_ticks,
                      delta(before.value() + 1, before.value() + 2),
                      "compiled decode attention timing overflows");
      impl_->diagnostic_post_attention_ticks =
          checked_add(impl_->diagnostic_post_attention_ticks,
                      delta(before.value() + 2, before.value() + 3),
                      "compiled decode post-attention timing overflows");
    }
    impl_->diagnostic_epilogue_ticks =
        checked_add(impl_->diagnostic_epilogue_ticks,
                    delta(impl_->resources->layout().program_timestamp_queries() - 2,
                          impl_->resources->layout().program_timestamp_queries() - 1),
                    "compiled decode epilogue timing overflows");
    for (std::size_t layer = 0; layer < impl_->compiled_attention.size(); ++layer) {
      const auto base = impl_->resources->layout().attention_phase_query_base(layer);
      using Point = SingleGpuCompiledDecodeAttention::DiagnosticPoint;
      const auto index = [&](Point point) {
        return base + static_cast<std::uint32_t>(point);
      };
      const auto available = [&](Point point) {
        return values[index(point) * 2 + 1] != 0;
      };
      const auto phase = [&](Point begin, Point end) {
        return delta(index(begin), index(end));
      };
      if (!available(Point::InputBegin) || !available(Point::InputVisible) ||
          !available(Point::CandidatePublished) || !available(Point::AttentionBegin) ||
          !available(Point::AttentionEnd) || !available(Point::OutputVisible)) {
        ++impl_->diagnostic_attention_query_unavailable;
        continue;
      }
      // Kernel aggregates settle through the primary's generic query range.
      // This batch supplies only the existing barrier/phase breakdown.
      ++impl_->diagnostic_attention_query_count;
      impl_->diagnostic_attention_input_barrier_ticks = checked_add(
          impl_->diagnostic_attention_input_barrier_ticks,
          phase(Point::InputBegin, Point::InputVisible),
          "compiled input barrier timing overflows");
      impl_->diagnostic_attention_candidate_ticks = checked_add(
          impl_->diagnostic_attention_candidate_ticks,
          phase(Point::InputVisible, Point::CandidatePublished),
          "compiled candidate timing overflows");
      impl_->diagnostic_attention_candidate_barrier_ticks = checked_add(
          impl_->diagnostic_attention_candidate_barrier_ticks,
          phase(Point::CandidatePublished, Point::AttentionBegin),
          "compiled candidate barrier timing overflows");
      impl_->diagnostic_attention_kernel_ticks = checked_add(
          impl_->diagnostic_attention_kernel_ticks,
          phase(Point::AttentionBegin, Point::AttentionEnd),
          "compiled attention kernel timing overflows");
      impl_->diagnostic_attention_output_barrier_ticks = checked_add(
          impl_->diagnostic_attention_output_barrier_ticks,
          phase(Point::AttentionEnd, Point::OutputVisible),
          "compiled attention output barrier timing overflows");
      if (impl_->compiled_attention[layer].has_split_reduction()) {
        if (!available(Point::SplitPartialEnd) || !available(Point::SplitReductionBegin)) {
          ++impl_->diagnostic_attention_query_unavailable;
          continue;
        }
        ++impl_->diagnostic_attention_split_count;
        impl_->diagnostic_attention_partial_ticks = checked_add(
            impl_->diagnostic_attention_partial_ticks,
            phase(Point::AttentionBegin, Point::SplitPartialEnd),
            "compiled split partial timing overflows");
        impl_->diagnostic_attention_reduction_ticks = checked_add(
            impl_->diagnostic_attention_reduction_ticks,
            phase(Point::SplitPartialEnd, Point::AttentionEnd),
            "compiled split reduction timing overflows");
      }
    }
    impl_->diagnostic_executions =
        checked_add(impl_->diagnostic_executions, std::uint64_t{1},
                    "compiled decode timing execution count overflows");
  }
  auto settlement =
      impl_->runtime->compiled_program_completion(submission, completion);
  if (command_ == &impl_->resources->prefix_evaluation_command)
    impl_->resources->mark_prefix_settled();
  else if (command_ == &impl_->resources->whole_evaluation_command)
    impl_->resources->mark_body_settled();
  else {
    command_->mark_settled();
    impl_->mark_segment_compute(*command_, false);
  }
  if (prefix_command_)
    impl_->resources->mark_prefix_settled();
  for (auto &lease : transfer_commands_)
    if (lease)
      lease.mark_settled();
  for (auto &stage : prefix_)
    stage.complete_secondary_composed_batch_without_wait();
  prefix_.clear();
  if (!finalization_.empty()) {
    std::vector<PreparedSingleGpuTransformerGemm *> stages;
    stages.reserve(finalization_.size());
    for (auto &stage : finalization_)
      stages.push_back(&stage);
    PreparedSingleGpuTransformerGemm::complete_retained_cohort_phase(
        stages, completion, submission);
    finalization_.clear();
  }
  impl_->submission = {};
  impl_->submitted = false;
  impl_ = nullptr;
  submission_fence_ = {};
  if (after_complete_)
    after_complete_();
  return {submission, completion, std::move(settlement)};
}

class SingleGpuTransformerRetainedDecodeCommands::PendingCpuAttentionExecution::
    State {
public:
  struct Layer {
    CpuAttentionLayer bindings;
    std::vector<PreparedVulkanTransfer> inputs, outputs;
    std::vector<PreparedVulkanTransfer *> input_members, output_members;

    explicit Layer(CpuAttentionLayer selected) : bindings(selected) {
      inputs.reserve(bindings.inputs.size());
      outputs.reserve(bindings.outputs.size());
      input_members.reserve(bindings.inputs.size());
      output_members.reserve(bindings.outputs.size());
      for (auto &program : bindings.inputs) {
        inputs.push_back(program.bind_invocation());
        input_members.push_back(&inputs.back());
        if (inputs.back().bridge().contract.kind !=
            PhysicalBridgeKind::DeviceToHost)
          throw std::invalid_argument("CPU decode input bridge is not D2H");
      }
      for (auto &program : bindings.outputs) {
        outputs.push_back(program.bind_invocation());
        output_members.push_back(&outputs.back());
        if (outputs.back().bridge().contract.kind !=
            PhysicalBridgeKind::HostToDevice)
          throw std::invalid_argument("CPU decode output bridge is not H2D");
      }
    }
  };

  State(Impl &selected, std::span<const CpuAttentionLayer> selected_layers,
        std::size_t requests, std::span<const CpuAttentionColdPhase> phases)
      : owner(&selected), request_count(requests),
        cold_phases(phases.begin(), phases.end()) {
    layers.reserve(selected_layers.size());
    for (const auto &layer : selected_layers)
      layers.emplace_back(layer);
  }

  void submit_segment(std::size_t segment) {
    const auto stage = [](auto &programs, auto &invocations) {
      for (std::size_t i = 0; i < programs.size(); ++i)
        if (programs[i].stage_invocation(invocations[i]) !=
            PreparedVulkanTransferOutcome::Success)
          unit_invariant_fault();
    };
    if (segment)
      stage(layers[segment - 1].bindings.outputs, layers[segment - 1].outputs);
    if (segment < layers.size())
      stage(layers[segment].bindings.inputs, layers[segment].inputs);
    pending.emplace(submit_recorded_command(
        *owner, owner->resources->cpu_attention_commands[segment],
        request_count, 1));
    if (segment == 0) {
      first_submission = pending->submission();
      identity = pending->identity();
    }
    if (segment)
      PreparedVulkanTransfer::mark_composed_batch_submitted(
          layers[segment - 1].output_members, pending->submission());
    if (segment < layers.size())
      PreparedVulkanTransfer::mark_composed_batch_submitted(
          layers[segment].input_members, pending->submission());
    for (const auto &phase : cold_phases)
      if (phase.segment == segment)
        PreparedSingleGpuTransformerGemm::mark_retained_cohort_phase_submitted(
            phase.dispatches, phase.cohort_width, pending->submission());
  }

  Impl *owner;
  std::size_t request_count;
  std::vector<Layer> layers;
  std::vector<CpuAttentionColdPhase> cold_phases;
  std::optional<PendingExecution> pending;
  VulkanQueueSubmissionIdentity first_submission;
  CompiledProgramSubmissionIdentity identity;
};

SingleGpuTransformerRetainedDecodeCommands::PendingCpuAttentionExecution::
    PendingCpuAttentionExecution(std::unique_ptr<State> state) noexcept
    : state_(std::move(state)) {}
SingleGpuTransformerRetainedDecodeCommands::PendingCpuAttentionExecution::
    PendingCpuAttentionExecution(PendingCpuAttentionExecution &&) noexcept =
        default;
SingleGpuTransformerRetainedDecodeCommands::PendingCpuAttentionExecution::
    ~PendingCpuAttentionExecution() {
  if (state_ && state_->owner)
    process_fatal_invariant("retained CPU decode invocation was not settled");
}
const CompiledProgramSubmissionIdentity &
SingleGpuTransformerRetainedDecodeCommands::PendingCpuAttentionExecution::
    identity() const noexcept {
  if (!state_)
    unit_invariant_fault();
  return state_->identity;
}

SingleGpuTransformerRetainedDecodeCommands::PendingCpuAttentionExecution
SingleGpuTransformerRetainedDecodeCommands::submit_cpu_attention_decode(
    std::span<const CpuAttentionLayer> layers, std::size_t request_count,
    std::span<const CpuAttentionColdPhase> cold_phases) {
  if (!has_recorded_cpu_attention_segments() || !request_count ||
      request_count > 32 || layers.size() != impl_->layers)
    throw std::logic_error("retained CPU decode invocation is not ready");
  for (const auto &layer : layers) {
    if (layer.inputs.empty() || layer.outputs.empty() ||
        layer.providers.size() != request_count)
      throw std::invalid_argument("retained CPU decode layer is incomplete");
    for (const auto &provider : layer.providers)
      if (!provider || provider.observation().kind !=
                           TransformerAttentionProviderKind::CpuResidentM9M17)
        throw std::invalid_argument("retained CPU decode provider is not CPU");
  }
  for (const auto &phase : cold_phases)
    if (phase.segment > layers.size() ||
        !PreparedSingleGpuTransformerGemm::retained_cohort_phase_compatible(
            phase.dispatches, phase.cohort_width, impl_->runtime))
      throw std::invalid_argument("retained CPU decode cold phase is invalid");
  // All fallible binding acquisition precedes physical submission. The parent
  // execution lease retains providers/programs and serializes their producer.
  auto state = std::make_unique<PendingCpuAttentionExecution::State>(
      *impl_, layers, request_count, cold_phases);
  impl_->cpu_invocation_active = true;
  state->submit_segment(0);
  return PendingCpuAttentionExecution(std::move(state));
}

SingleGpuTransformerRetainedDecodeCommands::CompletedExecution
SingleGpuTransformerRetainedDecodeCommands::PendingCpuAttentionExecution::
    complete() {
  if (!state_ || !state_->owner || !state_->owner->cpu_invocation_active ||
      !state_->pending)
    unit_invariant_fault();
  auto &state = *state_;
  VulkanQueueCompletionAuthority last_completion;
  for (std::size_t segment = 0; segment <= state.layers.size(); ++segment) {
    const auto completed = state.pending->complete();
    state.pending.reset();
    for (const auto &phase : state.cold_phases)
      if (phase.segment == segment)
        PreparedSingleGpuTransformerGemm::complete_retained_cohort_phase(
            phase.dispatches, completed.completion, completed.submission);
    if (segment) {
      auto &previous = state.layers[segment - 1];
      complete_covered_transfer_batch(previous.output_members,
                                      completed.completion);
      // Publication still reads the old host candidates. Do this before next
      // D2H delivery, even though that GPU copy shares this completed segment.
      for (auto &provider : previous.bindings.providers)
        provider.publish_and_acknowledge();
    }
    if (segment < state.layers.size()) {
      auto &next = state.layers[segment];
      complete_covered_transfer_batch(next.input_members, completed.completion);
      // Independent members have disjoint summaries and candidates. The
      // provider owner routes completions by group, so a private producer
      // does not require serial submit/wait pairs across the cohort.
      PreparedTransformerAttentionProvider::execute_cpu_cohort(
          next.bindings.providers);
      state.submit_segment(segment + 1);
    } else {
      last_completion = completed.completion;
    }
  }
  auto settlement = state.owner->runtime->compiled_program_completion(
      state.first_submission, last_completion);
  if (!settlement.settles(state.identity))
    unit_invariant_fault();
  state.owner->cpu_invocation_active = false;
  state.owner = nullptr;
  return {state.first_submission, last_completion, std::move(settlement)};
}

bool PreparedSingleGpuTransformerGemm::try_submit_transformer_layer(
    std::span<PreparedSingleGpuTransformerGemm> dispatches,
    std::size_t pre_attention_dispatches,
    PreparedTransformerAttentionProvider &attention_provider,
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::vector<vk::CommandBuffer> &command_scratch,
    VulkanQueueSubmissionIdentity &submission,
    SingleGpuCompiledDecodeAttention *compiled_prefill,
    const TensorHandle *compiled_prefill_parameters,
    SingleGpuTransformerEvaluationCommandScratch *compiled_command) noexcept {
  std::array<TransformerLayerComposition, 1> layers{{
      {dispatches, pre_attention_dispatches, &attention_provider},
  }};
  if (compiled_prefill) {
    std::array<PreparedTransformerAttentionProvider *, 1> providers{
        &attention_provider};
    if (!compiled_prefill_parameters ||
        !PreparedTransformerAttentionProvider::try_form_gpu_decode_cohort(
            providers, compiled_prefill, compiled_prefill_parameters))
      return false;
  }
  return try_submit_transformer_evaluation(layers, runtime, command_scratch,
                                           submission, compiled_command,
                                           compiled_prefill ? 1 : 0,
                                           compiled_prefill != nullptr);
}

std::pair<PreparedSingleGpuFloat32Dispatch *, PreparedQuantizedVulkanGemm *>
PreparedSingleGpuTransformerGemm::physical_dispatch(
    PreparedSingleGpuTransformerGemm &stage) noexcept {
  auto *value = stage.impl_.get();
  if (!value)
    return {};
  if (value->selected) {
    if (!value->selected_batch)
      return {};
    return {value->batch_prepared ? value->prepared_batch_dispatch
                                  : &value->dispatch,
            nullptr};
  }
  if (value->dispatch)
    return {&value->dispatch, nullptr};
  if (value->direct_batch && value->direct_batch_member_active)
    return {&value->direct_batch->physical, nullptr};
  if (value->quantized_dispatch)
    return {nullptr, &value->quantized_dispatch};
  if (value->quantized_batch && value->quantized_batch_member_active)
    return {nullptr, &value->quantized_batch->physical};
  return {};
}

// Visit each physical operation once, preserving first-member order. A stage
// can contain one complete-M operation or independent subgroups (including
// singletons with distinct rotary parameters). Every active logical consumer
// of a shared operation must belong to this covering submission.
template <class MemberAt, class Visit>
void PreparedSingleGpuTransformerGemm::visit_physical_cohort_stage(
    std::size_t cohort_width, const MemberAt &member_at, const Visit &visit) {
  for (std::size_t member = 0; member < cohort_width; ++member) {
    const auto physical = physical_dispatch(member_at(member));
    auto [direct, quantized] = physical;
    if (bool(direct) == bool(quantized))
      unit_invariant_fault();
    bool visited = false;
    std::size_t consumers = 0;
    for (std::size_t peer = 0; peer < cohort_width; ++peer)
      if (physical_dispatch(member_at(peer)) == physical) {
        visited = visited || peer < member;
        ++consumers;
      }
    if (visited)
      continue;
    const auto &value = *member_at(member).impl_;
    const auto active_consumers =
        value.direct_batch
            ? value.direct_batch->active_members.load(std::memory_order_acquire)
        : value.quantized_batch
            ? value.quantized_batch->active_members.load(std::memory_order_acquire)
            : std::size_t{1};
    if (consumers != active_consumers)
      unit_invariant_fault();
    visit(direct, quantized);
  }
}

bool PreparedSingleGpuTransformerGemm::retained_cohort_phase_compatible(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::size_t cohort_width,
    const std::shared_ptr<VulkanRuntime> &runtime) noexcept {
  if (!runtime || !cohort_width || stages.empty() ||
      stages.size() % cohort_width != 0)
    return false;
  for (std::size_t index = 0; index < stages.size(); ++index) {
    auto *stage = stages[index];
    if (!stage || !stage->impl_ ||
        std::find(stages.begin(), stages.begin() + index, stage) !=
            stages.begin() + index)
      return false;
    const auto [direct, quantized] = physical_dispatch(*stage);
    if ((!direct && !quantized) ||
        (quantized ? !quantized->ready_for_composed_batch(runtime) ||
                         !quantized->retained_composed_command_compatible()
                   : !direct->ready_for_composed_batch(runtime) ||
                         !direct->retained_composed_command_compatible()))
      return false;
    const auto &first = *stages[index / cohort_width * cohort_width]->impl_;
    const auto &value = *stage->impl_;
    if (first.direct_batch || value.direct_batch) {
      if (!first.direct_batch || value.direct_batch != first.direct_batch ||
          !value.direct_batch_member_active ||
          first.direct_batch->active_members.load(std::memory_order_acquire) !=
              cohort_width)
        return false;
    } else if (first.quantized_batch || value.quantized_batch) {
      if (!first.quantized_batch ||
          value.quantized_batch != first.quantized_batch ||
          !value.quantized_batch_member_active ||
          first.quantized_batch->active_members.load(
              std::memory_order_acquire) != cohort_width)
        return false;
    } else if (static_cast<bool>(first.quantized_dispatch) !=
               static_cast<bool>(value.quantized_dispatch)) {
      return false;
    }
  }
  return true;
}

void PreparedSingleGpuTransformerGemm::record_retained_cohort_phase(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime,
    vk::CommandBuffer command) {
  if (!command ||
      !retained_cohort_phase_compatible(stages, cohort_width, runtime))
    throw std::invalid_argument("invalid retained Transformer phase");
  for (std::size_t begin = 0; begin < stages.size(); begin += cohort_width)
    visit_physical_cohort_stage(
        cohort_width,
        [&](std::size_t member) -> PreparedSingleGpuTransformerGemm & {
          return *stages[begin + member];
        },
        [&](auto *direct, auto *quantized) {
          if (quantized)
            quantized->record_into_retained_composed_command(command);
          else
            direct->record_into_retained_composed_command(command);
        });
}

SingleGpuRetainedCommandCache::SingleGpuRetainedCommandCache(
    std::string diagnostic_name, std::size_t entries)
    : capacity_(entries) {
  (void)diagnostic_name;
  if (!capacity_)
    throw std::invalid_argument("retained command cache capacity must be positive");
}

SingleGpuRetainedCommandCache::Statistics
SingleGpuRetainedCommandCache::statistics() noexcept {
  // O(1): copy counters without visiting keys or recorded commands.
  std::lock_guard lock(mutex_);
  return statistics_;
}

std::optional<SingleGpuRetainedCommandCache::Statistics>
SingleGpuRetainedCommandCache::try_statistics() noexcept {
  // O(1) copy. Live observation never waits for a record lookup or insertion.
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock())
    return std::nullopt;
  return statistics_;
}

void SingleGpuRetainedCommandCache::clear() {
  decltype(entries_) retired;
  {
    // Release map ownership in O(1) and discard the O(C) recency tickets.
    // Command retirement happens after unlocking.
    std::lock_guard lock(mutex_);
    ++generation_;
    queued_.clear();
    planned_cohorts_.clear();
    compute_bodies_.clear();
    retired.swap(entries_);
    recency_.clear();
  }
}

std::size_t
SingleGpuRetainedCommandCache::test_only_entry_count() {
  std::lock_guard lock(mutex_);
  return entries_.size();
}

std::string SingleGpuRetainedCommandCache::RecordingKey::to_string() const {
  static constexpr std::array kinds{
      "direct", "quantized", "ordinary_attention", "compiled_attention"};
  std::ostringstream out;
  out << "runtime_owner=" << group.runtime
      << " kind=" << kinds.at(static_cast<std::size_t>(group.kind))
      << " token_capacity=" << token_capacity << group.encoding.to_string();
  return out.str();
}

bool SingleGpuRetainedCommandCache::command_available_for_pinning(
    const VulkanRetainedComputeCommand &command) noexcept {
  return command.use_count() == 1 ||
      command->simultaneous_compute_recording_available();
}

bool SingleGpuRetainedCommandCache::ComputeRecording::available_for_pinning() const noexcept {
  return std::all_of(commands.begin(), commands.end(),
                     SingleGpuRetainedCommandCache::command_available_for_pinning);
}

SingleGpuRetainedCommandCache::RecordingKey
SingleGpuRetainedCommandCache::direct_key(
    const VulkanRuntime &runtime, const SingleGpuRetainedFloat32CommandBinding &binding) {
  VulkanRecordedCommandKey encoding;
  encoding.append_dispatch(binding.pipeline, binding.kernel, binding.kernel_revision,
                           binding.workgroups, binding.push_constants);
  return RecordingKey{{reinterpret_cast<std::uintptr_t>(&runtime), RecordingKind::Direct,
                       std::move(encoding)}};
}

void SingleGpuRetainedCommandCache::learn_compute_body(const VulkanRuntime &runtime, ComputeBody body) {
  body.set_cohort({1, 1});
  auto key = direct_key(runtime, body.binding);
  // One template per encoding family, independent of request count and width.
  std::lock_guard lock(mutex_);
  if (compute_bodies_.size() < capacity_ &&
      compute_bodies_.try_emplace(std::move(key), std::move(body)).second)
    planned_cohorts_.clear();
}

std::size_t SingleGpuRetainedCommandCache::plan_recordings(
    const VulkanRuntime &runtime, std::span<const VulkanCommandRecordingCohort> cohorts) {
  // For W distinct cohort shapes and N known compute families: O(W*N*log C)
  // on a change. Repeated widths take O(W). No Vulkan calls under this lock.
  std::lock_guard lock(mutex_);
  if (std::ranges::equal(cohorts, planned_cohorts_) && !cohorts.empty())
    return 0;
  ++generation_;
  planned_cohorts_.assign(cohorts.begin(), cohorts.end());
  const auto previous = queued_.size();
  queued_.clear();
  const auto &limits = runtime.capability_snapshot();
  for (const auto cohort : cohorts) {
    for (const auto &[family, prototype] : compute_bodies_) {
      if (entries_.size() + queued_.size() + recording_.size() >= capacity_)
        break;
      auto body = prototype;
      body.set_cohort(cohort);
      const auto &groups = body.binding.workgroups;
      if (groups.x > limits.max_workgroup_count_x ||
          groups.z > limits.max_workgroup_count_z)
        continue;
      auto key = direct_key(runtime, body.binding);
      if (!entries_.contains(key) && !recording_.contains(key))
        queued_.try_emplace(std::move(key), std::move(body));
    }
  }
  // Previously issued notifications can claim the replacement work.
  return queued_.size() - std::min(previous, queued_.size());
}

bool SingleGpuRetainedCommandCache::record_one(const std::shared_ptr<VulkanRuntime> &runtime) {
  decltype(queued_)::node_type task;
  std::uint64_t generation;
  std::size_t concurrency;
  {
    // Claim one exact key in O(log C). Demand never joins an in-flight task.
    std::lock_guard lock(mutex_);
    if (queued_.empty())
      return false;
    task = queued_.extract(queued_.begin());
    if (entries_.contains(task.key()) || entries_.size() >= capacity_) {
      ++statistics_.discarded;
      return true;
    }
    generation = generation_;
    recording_.emplace(task.key(), generation);
    concurrency = recording_.size();
    statistics_.peak_recorders = std::max<std::uint64_t>(statistics_.peak_recorders,
                                                        concurrency);
  }
  const auto start = execution_diagnostic_command_trace_enabled()
      ? execution_diagnostic_now_nanoseconds() : 0;
  auto lease = std::make_shared<VulkanCommandBufferLease>(
      runtime->acquire_secondary_command_buffer());
  {
    auto access = lease->acquire_host_access();
    access.reset_command_buffer();
    const auto command = access.command_buffer();
    const vk::CommandBufferInheritanceInfo inheritance;
    command.begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eSimultaneousUse, &inheritance));
    task.mapped().encode(command);
    command.end();
  }
  lease->retain_kernel_queries({}, 0, 0);
  lease->publish_simultaneous_compute_recording();
  remember_entry(task.key(), {runtime, 0, ComputeRecording{{std::move(lease)}, false}},
                 generation);
  {
    std::lock_guard lock(mutex_);
    recording_.erase(task.key());
  }
  if (start) {
    const auto end = execution_diagnostic_now_nanoseconds();
    const auto counts = statistics();
    emit_diagnostic_printf(
        "KCR_PREPARE steady_ns=%llu runtime=%llu kernel=%u groups_x=%u groups_z=%u "
        "active=%zu elapsed_ns=%llu published=%llu used=%llu discarded=%llu peak=%llu\n",
        static_cast<unsigned long long>(end),
        static_cast<unsigned long long>(runtime->runtime_identity()),
        static_cast<unsigned>(task.mapped().binding.kernel),
        task.mapped().binding.workgroups.x,
        task.mapped().binding.workgroups.z, concurrency,
        static_cast<unsigned long long>(end - start),
        static_cast<unsigned long long>(counts.prerecorded),
        static_cast<unsigned long long>(counts.first_uses),
        static_cast<unsigned long long>(counts.discarded),
        static_cast<unsigned long long>(counts.peak_recorders));
  }
  return true;
}

std::optional<SingleGpuRetainedCommandCache::RecordingKey>
SingleGpuRetainedCommandCache::compute_recording_key(
    const VulkanRuntime &runtime, const PreparedSingleGpuFloat32Dispatch *direct,
    const PreparedQuantizedVulkanGemm *quantized) {
  using Field = VulkanRecordedCommandKey::Field;
  VulkanRecordedCommandKey encoding;
  if (quantized) {
    auto binding = quantized->capture_retained_command_binding(true);
    if (!binding)
      return std::nullopt;
    encoding.append(Field::DispatchCount, binding->tiles.size());
    for (const auto &tile : binding->tiles) {
      encoding.append_dispatch(tile.pipeline, tile.kernel, tile.kernel_revision,
                               tile.workgroups, tile.push_constants);
      encoding.append(Field::ConvertedInputReuse, tile.reused_converted_input);
      encoding.append_bytes(Field::ActiveRows, tile.device_active_push
          ? std::as_bytes(std::span{*tile.device_active_push})
          : std::span<const std::byte>{});
      encoding.append_bytes(Field::Palette, tile.palette_push
          ? std::as_bytes(std::span{*tile.palette_push})
          : std::span<const std::byte>{});
      encoding.append(Field::Conversion, tile.conversion.has_value());
      if (!tile.conversion)
        continue;
      const auto &conversion = *tile.conversion;
      encoding.append_dispatch(conversion.pipeline, conversion.kernel,
                               conversion.kernel_revision, conversion.workgroups,
                               std::as_bytes(std::span{conversion.push_constants}));
      encoding.append(Field::ConversionRoot, conversion.fixed_argument_address.has_value());
      if (conversion.fixed_argument_address)
        encoding.append(Field::ConversionRoot, *conversion.fixed_argument_address);
      encoding.append(Field::ConversionDependency,
                      conversion.global_compute_dependency);
    }
  } else {
    auto binding = direct->capture_retained_command_binding(true);
    if (!binding)
      return std::nullopt;
    return direct_key(runtime, *binding);
  }
  return RecordingKey{{reinterpret_cast<std::uintptr_t>(&runtime), RecordingKind::Quantized,
                       std::move(encoding)}};
}

void SingleGpuRetainedCommandCache::trace_miss(
    const VulkanRuntime &runtime, const RecordingKey *key,
    std::size_t operation, bool covering_entry) {
  if (!execution_diagnostic_command_trace_enabled())
    return;
  const auto now = execution_diagnostic_now_nanoseconds();
  const auto *reason =
      !key ? "no_encoding" : covering_entry ? "unavailable" : "absent";
  const auto identity = key ? key->to_string() : std::string{};
  emit_diagnostic_printf(
      "KCR_MISS steady_ns=%llu runtime=%llu operation=%zu reason=%s %.3600s\n",
      static_cast<unsigned long long>(now),
      static_cast<unsigned long long>(runtime.runtime_identity()),
      operation, reason, identity.c_str());
}

bool SingleGpuRetainedCommandCache::pin_recording(
    const VulkanRuntime &runtime, const std::optional<RecordingKey> &key,
    std::size_t operation, std::span<VulkanRetainedComputeCommand> commands) {
  // Build the complete immutable key before taking the cache lock. Compute
  // entries have capacity zero and only one value per key.
  bool covering_entry = false;
  {
    std::lock_guard lock(mutex_);
    ++statistics_.lookups;
    const auto found = key ? entries_.find(*key) : entries_.end();
    covering_entry = found != entries_.end();
    if (covering_entry) {
      auto &entry = found->second;
      const auto &record = std::get<ComputeRecording>(entry.recording);
      if (commands.size() != record.commands.size())
        process_fatal_invariant("retained compute recording command count");
      if (record.available_for_pinning()) {
        mark_used(entry);
        std::copy(record.commands.begin(), record.commands.end(), commands.begin());
        ++statistics_.hits;
        return true;
      }
    }
    ++statistics_.misses;
  }
  trace_miss(runtime, key ? &*key : nullptr, operation, covering_entry);
  return false;
}

void SingleGpuRetainedCommandCache::remember(
    RecordingKey key, std::size_t operation, bool gemm,
    std::span<const VulkanRetainedComputeCommand> commands,
    const std::shared_ptr<VulkanRuntime> &runtime) {
  for (const auto &command : commands)
    command->publish_simultaneous_compute_recording();
  remember_entry(std::move(key),
                 {runtime, operation, ComputeRecording{{commands.begin(), commands.end()}, gemm}});
}

// Reuse the deque's live prefix. Its element addresses stay stable when only
// the suffix is popped.
void SingleGpuRetainedCommandCache::compact_recency() {
  auto out = recency_.begin();
  std::size_t live_count = 0;
  for (auto *entry : recency_) {
    if (!entry)
      continue;
    *out = entry;
    entry->recency_ticket = &*out++;
    ++live_count;
  }
  while (recency_.size() > live_count)
    recency_.pop_back();
}

void SingleGpuRetainedCommandCache::mark_used(Entry &entry) {
  if (entry.awaiting_first_use) {
    entry.awaiting_first_use = false;
    ++statistics_.first_uses;
  }
  if (!recency_.empty() && recency_.back() == &entry)
    return;
  // Each refresh obsoletes at most one ticket. Compact once there are at
  // least as many obsolete tickets as live entries, charging that O(C) pass
  // to the updates that created them. Space stays proportional to live entries.
  const auto live = entries_.size();
  if (recency_.size() >= live && recency_.size() - live >= live)
    compact_recency();
  recency_.push_back(&entry);
  if (entry.recency_ticket)
    *entry.recency_ticket = nullptr;
  entry.recency_ticket = &recency_.back();
}

// One insertion/eviction owner for every recording kind. Lookup eviction does
// not revoke any command, query or pipeline pin held by a current generation.
void SingleGpuRetainedCommandCache::remember_entry(
    RecordingKey key, Entry entry, std::optional<std::uint64_t> preparation) {
  std::optional<Entry> retired;
  {
    // At most two O(log C) exact-key searches plus amortized O(1) deque work.
    // Each comparison reads at most the key's encoded words. Driver-resource
    // retirement happens after unlocking, including duplicate recordings.
    std::lock_guard lock(mutex_);
    if (preparation && (*preparation != generation_ || entries_.size() >= capacity_)) {
      ++statistics_.discarded;
      return;
    }
    const auto [inserted, added_new_key] =
        entries_.try_emplace(std::move(key), std::move(entry));
    if (!added_new_key) {
      if (preparation)
        ++statistics_.discarded;
      else if (!inserted->second.awaiting_first_use)
        mark_used(inserted->second);
      return;
    }
    auto &added = inserted->second;
    added.key = &inserted->first;
    try {
      if (preparation) {
        // Until the first actual pin, evict this body ahead of demand entries.
        recency_.push_front(&added);
        added.recency_ticket = &recency_.front();
        added.awaiting_first_use = true;
        ++statistics_.prerecorded;
      } else {
        mark_used(added);
      }
    } catch (...) {
      retired.emplace(std::move(added));
      entries_.erase(inserted);
      throw;
    }
    if (entries_.size() > capacity_) {
      while (!recency_.front())
        recency_.pop_front();
      auto &victim = *recency_.front();
      recency_.pop_front();
      const auto position = entries_.find(*victim.key);
      if (position == entries_.end() || &position->second != &victim)
        process_fatal_invariant("retained command cache eviction index");
      auto &stats = victim.runtime->instrumentation();
      if (const auto *compute = std::get_if<ComputeRecording>(&victim.recording)) {
        (compute->gemm ? stats.retained_gemm_cache_evictions
                       : stats.retained_other_cache_evictions).fetch_add(
                  1, std::memory_order_relaxed);
      } else {
        stats.retained_attention_cache_evictions.fetch_add(
            1, std::memory_order_relaxed);
      }
      ++statistics_.evictions;
      retired.emplace(std::move(victim));
      entries_.erase(position);
    }
    ++statistics_.insertions;
  }
}

// Preserve physical stage/tile order while moving only computation into
// callable secondaries. Current copies and producer/publication dependencies
// remain in the same primary, without introducing another queue submission.
// Record or adopt each physical compute body before a covering primary owns
// its command-pool lane. Current copies stay with that primary's encoder.
std::vector<vk::CommandBuffer>
PreparedSingleGpuTransformerGemm::prepare_retained_compute_secondaries(
    std::span<const std::pair<PreparedSingleGpuFloat32Dispatch *,
                              PreparedQuantizedVulkanGemm *>> operations,
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::vector<VulkanRetainedComputeCommand> &secondaries,
    std::span<const SingleGpuRetainedCommandBinding> previous,
    SingleGpuRetainedCommandCache *cache, std::size_t operation_offset) {
  std::size_t count = 0;
  for (const auto &[direct, quantized] : operations)
    count += quantized ? quantized->retained_compute_command_count() : 1;
  // Flat leases retain their meaning only while every preceding operation has
  // the same number of physical dispatches. A shifted offset must never adopt
  // another tile's conversion or GEMM body.
  bool same_partition = previous.size() == operations.size() &&
                        secondaries.size() == count;
  for (std::size_t i = 0; same_partition && i < operations.size(); ++i) {
    const auto &[direct, quantized] = operations[i];
    if (quantized) {
      const auto *saved =
          std::get_if<QuantizedVulkanRetainedCommandBinding>(&previous[i]);
      same_partition = saved &&
          saved->command_count() == quantized->retained_compute_command_count();
    } else {
      same_partition =
          std::holds_alternative<SingleGpuRetainedFloat32CommandBinding>(previous[i]);
    }
  }
  secondaries.resize(count);
  std::vector<vk::CommandBuffer> handles;
  handles.reserve(count);
  for (std::size_t i = 0; i < operations.size(); ++i) {
    const auto &[direct, quantized] = operations[i];
    const auto tiles = quantized ? quantized->retained_compute_command_count() : 1;
    const bool reuse = same_partition &&
        (quantized
             ? quantized->matches_retained_command_binding(
                   std::get<QuantizedVulkanRetainedCommandBinding>(previous[i]), true)
             : direct->matches_retained_compute_binding(
                   std::get<SingleGpuRetainedFloat32CommandBinding>(previous[i])));
    if (reuse) {
      if (quantized)
        quantized->adopt_retained_composed_command(true);
      else
        direct->adopt_retained_compute();
      for (std::size_t tile = 0; tile < tiles; ++tile)
        handles.push_back(secondaries[handles.size()]->submission_handle());
      continue;
    }
    const auto first_command = handles.size();
    const auto selected = std::span(secondaries).subspan(first_command, tiles);
    const auto kernel = direct ? direct->record().kernel.id()
                               : VulkanKernelId::PreparedFloat32Gemm;
    const bool gemm = quantized || kernel == VulkanKernelId::PreparedFloat32Gemm ||
                      kernel == VulkanKernelId::Bf16WeightFloat32Gemm;
    auto key = cache ? cache->compute_recording_key(*runtime, direct, quantized)
                     : std::nullopt;
    if (cache && cache->pin_recording(*runtime, key, operation_offset + i, selected)) {
      (gemm ? runtime->instrumentation().retained_gemm_cache_hits
            : runtime->instrumentation().retained_other_cache_hits).fetch_add(
          1, std::memory_order_relaxed);
      if (quantized)
        quantized->adopt_retained_composed_command(true);
      else
        direct->adopt_retained_compute();
      for (const auto &lease : selected)
        handles.push_back(lease->submission_handle());
      continue;
    }
    const auto record_begin = execution_diagnostic_timing_enabled()
        ? execution_diagnostic_now_nanoseconds() : 0;
    for (std::size_t tile = 0; tile < tiles; ++tile) {
      auto &lease = secondaries[handles.size()];
      if (!lease || lease.use_count() != 1)
        lease = std::make_shared<VulkanCommandBufferLease>(
            runtime->acquire_command_buffer(VulkanCommandBufferKind::Secondary));
      vk::CommandBuffer command;
      {
        auto access = lease->acquire_host_access();
        access.reset_command_buffer();
        command = access.command_buffer();
        const vk::CommandBufferInheritanceInfo inheritance;
        command.begin(vk::CommandBufferBeginInfo(
            vk::CommandBufferUsageFlagBits::eSimultaneousUse, &inheritance));
        if (quantized)
          quantized->record_retained_compute_command(tile, command);
        else
          direct->record_retained_compute(command);
        command.end();
      }
      lease->retain_kernel_queries({}, 0, 0);
      handles.push_back(command);
    }
    if (record_begin)
      record_execution_diagnostic_host_recording_interval(
          {gemm ? ExecutionDiagnosticRecordingKind::GemmSecondary
                : ExecutionDiagnosticRecordingKind::OtherSecondary,
           record_begin, execution_diagnostic_now_nanoseconds()});
    if (key) {
      (gemm ? runtime->instrumentation().retained_gemm_cache_misses
            : runtime->instrumentation().retained_other_cache_misses).fetch_add(
          1, std::memory_order_relaxed);
      if (direct) {
        if (auto body = direct->rooted_compute_body())
          cache->learn_compute_body(*runtime, std::move(*body));
      }
      cache->remember(std::move(*key), operation_offset + i, gemm, selected,
                      runtime);
    }
  }
  return handles;
}

std::vector<std::pair<PreparedSingleGpuFloat32Dispatch *,
                      PreparedQuantizedVulkanGemm *>>
PreparedSingleGpuTransformerGemm::retained_cohort_operations(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime) {
  if (!retained_cohort_phase_compatible(stages, cohort_width, runtime))
    throw std::invalid_argument("invalid retained Transformer secondary phase");
  std::vector<std::pair<PreparedSingleGpuFloat32Dispatch *,
                        PreparedQuantizedVulkanGemm *>> operations;
  for (std::size_t begin = 0; begin < stages.size(); begin += cohort_width)
    visit_physical_cohort_stage(
        cohort_width,
        [&](std::size_t member) -> PreparedSingleGpuTransformerGemm & {
          return *stages[begin + member];
        },
        [&](auto *direct, auto *quantized) {
          operations.emplace_back(direct, quantized);
        });
  return operations;
}

std::vector<vk::CommandBuffer>
PreparedSingleGpuTransformerGemm::append_retained_cohort_secondaries(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime,
    std::vector<VulkanRetainedComputeCommand> &secondaries,
    SingleGpuRetainedCommandCache *cache, std::size_t operation_offset) {
  const auto operations = retained_cohort_operations(stages, cohort_width, runtime);
  std::vector<VulkanRetainedComputeCommand> prepared;
  auto handles = prepare_retained_compute_secondaries(
      operations, runtime, prepared, {}, cache, operation_offset);
  for (auto &lease : prepared)
    secondaries.push_back(std::move(lease));
  return handles;
}

void PreparedSingleGpuTransformerGemm::record_retained_cohort_calls(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime,
    vk::CommandBuffer command, std::span<const vk::CommandBuffer> handles) {
  if (!command || !retained_cohort_phase_compatible(stages, cohort_width, runtime))
    throw std::invalid_argument("invalid retained Transformer secondary calls");
  std::size_t offset = 0;
  for (std::size_t begin = 0; begin < stages.size(); begin += cohort_width)
    visit_physical_cohort_stage(
        cohort_width,
        [&](std::size_t member) -> PreparedSingleGpuTransformerGemm & {
          return *stages[begin + member];
        },
        [&](auto *direct, auto *quantized) {
          const auto tiles = quantized ? quantized->retained_compute_command_count() : 1;
          if (offset > handles.size() || tiles > handles.size() - offset)
            throw std::logic_error("retained phase secondary inventory is short");
          if (quantized)
            quantized->record_retained_compute_calls(command, handles.subspan(offset, tiles));
          else
            direct->record_retained_compute_call(command, handles[offset]);
          offset += tiles;
        });
  if (offset != handles.size())
    throw std::logic_error("retained phase secondary inventory has unused commands");
}

void PreparedSingleGpuTransformerGemm::record_retained_cohort_secondaries(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime,
    VulkanCommandBufferLease &primary,
    std::vector<VulkanRetainedComputeCommand> &secondaries,
    std::span<const SingleGpuRetainedCommandBinding> previous,
    SingleGpuRetainedCommandCache *cache) {
  if (!primary)
    throw std::invalid_argument("retained Transformer primary is absent");
  const auto operations = retained_cohort_operations(stages, cohort_width, runtime);
  const auto handles = prepare_retained_compute_secondaries(
      operations, runtime, secondaries, previous, cache);
  auto timing = VulkanRetainedKernelQueryScope::for_primary_recording(
      runtime, primary, handles.size());
  auto access = primary.acquire_host_access();
  access.reset_command_buffer();
  const auto command = access.command_buffer();
  command.begin(vk::CommandBufferBeginInfo(
      vk::CommandBufferUsageFlagBits::eSimultaneousUse));
  record_retained_cohort_calls(stages, cohort_width, runtime, command, handles);
  command.end();
}

std::optional<std::vector<SingleGpuRetainedCommandBinding>>
PreparedSingleGpuTransformerGemm::capture_retained_cohort_phase_binding(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::size_t cohort_width, const std::shared_ptr<VulkanRuntime> &runtime) {
  if (!retained_cohort_phase_compatible(stages, cohort_width, runtime))
    return std::nullopt;
  std::vector<SingleGpuRetainedCommandBinding> bindings;
  bindings.reserve(stages.size());
  bool supported = true;
  for (std::size_t begin = 0; begin < stages.size(); begin += cohort_width)
    visit_physical_cohort_stage(
        cohort_width,
        [&](std::size_t member) -> PreparedSingleGpuTransformerGemm & {
          return *stages[begin + member];
        },
        [&](auto *direct, auto *quantized) {
          auto binding = quantized
                             ? std::optional<SingleGpuRetainedCommandBinding>(
                                   quantized->capture_retained_command_binding())
                             : std::optional<SingleGpuRetainedCommandBinding>(
                                   direct->capture_retained_command_binding());
          if (!binding)
            supported = false;
          else
            bindings.push_back(std::move(*binding));
        });
  if (!supported)
    return std::nullopt;
  return bindings;
}

bool PreparedSingleGpuTransformerGemm::retained_cohort_phase_matches(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::span<const SingleGpuRetainedCommandBinding> bindings,
    std::size_t cohort_width,
    const std::shared_ptr<VulkanRuntime> &runtime) noexcept {
  if (!retained_cohort_phase_compatible(stages, cohort_width, runtime))
    return false;
  std::size_t binding_index = 0;
  bool matches = true;
  for (std::size_t begin = 0; begin < stages.size(); begin += cohort_width)
    visit_physical_cohort_stage(
        cohort_width,
        [&](std::size_t member) -> PreparedSingleGpuTransformerGemm & {
          return *stages[begin + member];
        },
        [&](auto *direct, auto *quantized) {
          if (binding_index >= bindings.size() ||
              (quantized
                   ? (!std::holds_alternative<QuantizedVulkanRetainedCommandBinding>(
                          bindings[binding_index]) ||
                      !quantized->matches_retained_command_binding(
                          std::get<QuantizedVulkanRetainedCommandBinding>(
                              bindings[binding_index])))
                   : (!std::holds_alternative<SingleGpuRetainedFloat32CommandBinding>(
                          bindings[binding_index]) ||
                      !direct->matches_retained_command_binding(
                          std::get<SingleGpuRetainedFloat32CommandBinding>(
                              bindings[binding_index])))))
            matches = false;
          ++binding_index;
        });
  matches = matches && binding_index == bindings.size();
  return matches;
}

void PreparedSingleGpuTransformerGemm::adopt_retained_cohort_phase(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::span<const SingleGpuRetainedCommandBinding> bindings,
    std::size_t cohort_width,
    const std::shared_ptr<VulkanRuntime> &runtime) noexcept {
  if (!retained_cohort_phase_matches(stages, bindings, cohort_width, runtime))
    unit_invariant_fault();
  for (std::size_t begin = 0; begin < stages.size(); begin += cohort_width)
    visit_physical_cohort_stage(
        cohort_width,
        [&](std::size_t member) -> PreparedSingleGpuTransformerGemm & {
          return *stages[begin + member];
        },
        [&](auto *direct, auto *quantized) {
          if (quantized)
            quantized->adopt_retained_composed_command();
          else
            direct->adopt_retained_composed_command();
        });
}

void PreparedSingleGpuTransformerGemm::mark_retained_cohort_phase_submitted(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    std::size_t cohort_width,
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (!submission || !cohort_width || stages.empty() ||
      stages.size() % cohort_width != 0)
    unit_invariant_fault();
  for (std::size_t begin = 0; begin < stages.size(); begin += cohort_width)
    visit_physical_cohort_stage(
        cohort_width,
        [&](std::size_t member) -> PreparedSingleGpuTransformerGemm & {
          if (!stages[begin + member])
            unit_invariant_fault();
          return *stages[begin + member];
        },
        [&](auto *direct, auto *quantized) {
          if (quantized)
            quantized->mark_secondary_composed_batch_submitted(submission);
          else
            direct->mark_secondary_composed_batch_submitted(submission);
          record_submitted_matrix_geometry(
              quantized ? quantized->record() : direct->record(), cohort_width);

        });
  for (auto *stage : stages)
    if (stage->impl_->selected_batch) {
      auto &value = *stage->impl_;
      if (!value.batch_prepared || !value.selection_lock.owns_lock())
        unit_invariant_fault();
      value.selection_lock.unlock();
      value.selection_coordinator->test_only_pause_submitted_batch();
    }
}

void PreparedSingleGpuTransformerGemm::complete_retained_cohort_phase(
    std::span<PreparedSingleGpuTransformerGemm *const> stages,
    const VulkanQueueCompletionAuthority &completion,
    const VulkanQueueSubmissionIdentity &submission) noexcept {
  if (stages.empty() || !completion.covers(submission))
    unit_invariant_fault();
  for (auto *stage : stages) {
    if (!stage)
      unit_invariant_fault();
    if (stage->impl_->selected_batch) {
      auto &value = *stage->impl_;
      if (!value.batch_prepared || value.selection_lock.owns_lock() ||
          !value.prepared_batch_dispatch)
        unit_invariant_fault();
      value.prepared_batch_dispatch
          ->complete_secondary_composed_batch_without_wait();
      value.selection_coordinator->wait_for_settlement_locked(
          value.selection_lock, value.selection_ticket);
      value.execution->complete_precompleted_batch_dispatch();
      value.selection_coordinator->settle_locked(value.selection_ticket);
      value.selection_lock.unlock();
      value.prepared_batch_dispatch = nullptr;
      value.batch_prepared = false;
      continue;
    }
    complete_transformer_layer({stage, 1}, completion, submission, true);
  }
}

bool PreparedSingleGpuTransformerGemm::try_submit_transformer_evaluation(
    std::span<TransformerLayerComposition> layers,
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::vector<vk::CommandBuffer> &command_scratch,
    VulkanQueueSubmissionIdentity &submission,
    SingleGpuTransformerEvaluationCommandScratch *evaluation_command,
    std::size_t cohort_width, bool decode_cohort,
    PreparedSingleGpuFloat32Dispatch *embedding,
    PreparedSingleGpuFloat32Dispatch *final_norm,
    PreparedSingleGpuTransformerGemm *final_projection,
    PreparedSingleGpuFloat32Dispatch *softcap,
    PreparedSingleGpuFloat32Dispatch *argmax,
    SingleGpuTransformerRetainedDecodeCommands *retained_commands,
    std::span<PreparedSingleGpuTransformerGemm> decode_prefix,
    std::span<const std::byte>
        compiled_root_addresses,
    std::span<PreparedSingleGpuFloat32Dispatch> sampling) noexcept {
  ExecutionDiagnosticTimingScope assembly(
      ExecutionDiagnosticStage::VulkanEvaluationAssemblySubmission);
  if (layers.empty() || !runtime || submission)
    unit_invariant_fault();
  const auto diagnostic_started = execution_diagnostic_timing_enabled()
                                      ? execution_diagnostic_now_nanoseconds()
                                      : 0;
  const bool cohort_members = cohort_width != 0;
  const bool replayed_commands = evaluation_command || retained_commands;
  if (cohort_members && layers.size() % cohort_width != 0)
    unit_invariant_fault();
  if (decode_cohort && !cohort_members)
    unit_invariant_fault();
  const bool decode_epilogue =
      final_norm || final_projection || softcap || argmax || !sampling.empty();
  if (decode_epilogue && (!cohort_members || !retained_commands ||
                          !final_norm || !final_projection ||
                          (!argmax && sampling.empty()))) {
    std::fprintf(stderr, "decode evaluation rejected: epilogue shape\n");
    return false;
  }
  if (embedding && ((!evaluation_command &&
                      (!cohort_members || !retained_commands)) ||
                    !embedding->ready_for_composed_batch(runtime))) {
    std::fprintf(stderr, "decode evaluation rejected: embedding readiness\n");
    return false;
  }
  if (!decode_prefix.empty() && !retained_commands) {
    std::fprintf(stderr,
                 "decode evaluation rejected: prefix requires retention\n");
    return false;
  }
  if (evaluation_command && cohort_members &&
      (decode_cohort ? cohort_width != 1 : cohort_width < 2))
    unit_invariant_fault();
  if (evaluation_command && (!evaluation_command->impl_ ||
                             evaluation_command->impl_->runtime != runtime ||
                             evaluation_command->impl_->submitted)) {
    const auto *scratch = evaluation_command->impl_.get();
    std::fprintf(stderr,
                 "evaluation command unavailable: runtime=%llu command=%p "
                 "has_impl=%d runtime_matches=%d submitted=%d previous_submit=%llu "
                 "layers=%zu cohort_width=%zu decode=%d\n",
                 static_cast<unsigned long long>(runtime->runtime_identity()),
                 static_cast<void *>(evaluation_command), scratch != nullptr,
                 scratch && scratch->runtime == runtime,
                 scratch && scratch->submitted,
                 static_cast<unsigned long long>(
                     scratch ? scratch->submission.diagnostic_sequence() : 0),
                 layers.size(), cohort_width, decode_cohort);
    for (std::size_t index = 0; index < layers.size(); ++index) {
      const auto *provider = layers[index].attention_provider;
      if (!provider)
        continue;
      const auto &value = provider->observation();
      std::fprintf(stderr,
                   "evaluation command member: index=%zu request=%llu "
                   "epoch=%llu layer=%d begin=%d end=%d rows=%d\n",
                   index, static_cast<unsigned long long>(value.request.value),
                   static_cast<unsigned long long>(value.request_epoch),
                   value.layer, value.candidate_begin, value.candidate_end,
                   value.query_rows);
    }
    unit_invariant_fault();
  }
  if (retained_commands &&
      (!cohort_members || evaluation_command || !retained_commands->impl_ ||
       retained_commands->impl_->runtime != runtime ||
       retained_commands->impl_->submitted))
    unit_invariant_fault();
  const auto physical = physical_dispatch;
  auto [final_projection_direct, final_projection_quantized] =
      decode_epilogue ? physical(*final_projection)
                      : std::pair<PreparedSingleGpuFloat32Dispatch *,
                                  PreparedQuantizedVulkanGemm *>{};
  if (decode_epilogue &&
      ((!final_projection_direct && !final_projection_quantized) ||
       !final_norm->ready_for_composed_batch(runtime) ||
       (argmax && !argmax->ready_for_composed_batch(runtime)) ||
       !std::all_of(sampling.begin(), sampling.end(), [&](const auto &stage) {
         return stage.ready_for_composed_batch(runtime);
       }) ||
       (softcap && !softcap->ready_for_composed_batch(runtime)) ||
       !(final_projection_quantized
             ? final_projection_quantized->ready_for_composed_batch(runtime)
             : final_projection_direct->ready_for_composed_batch(runtime)))) {
    std::fprintf(stderr, "decode evaluation rejected: epilogue readiness\n");
    return false;
  }

  // Prove fixed structure, capacity, and every provider before resuming any
  // post-attention authority. The later command-readiness pass restores every
  // resumed authority if one physical command cannot join the composition.
  std::size_t required_commands = 0;
  for (std::size_t layer_index = 0; layer_index < layers.size();
       ++layer_index) {
    auto &layer = layers[layer_index];
    const auto attention_commands =
        layer.attention_provider
            ? layer.attention_provider
                  ->gpu_transformer_composition_command_count()
            : 0;
    if (layer.dispatches.empty() || !layer.pre_attention_dispatches ||
        layer.pre_attention_dispatches >= layer.dispatches.size() ||
        !attention_commands ||
        layer.dispatches.size() >
            std::numeric_limits<std::size_t>::max() - attention_commands ||
        required_commands > std::numeric_limits<std::size_t>::max() -
                                (layer.dispatches.size() + attention_commands))
      unit_invariant_fault();
    required_commands += layer.dispatches.size() + attention_commands;
    if (cohort_members) {
      const auto cohort_begin = layer_index / cohort_width * cohort_width;
      if (layer.dispatches.size() != layers[cohort_begin].dispatches.size() ||
          layer.pre_attention_dispatches !=
              layers[cohort_begin].pre_attention_dispatches)
        unit_invariant_fault();
    }
  }
  const auto cohort_stage_count = [&](std::size_t cohort_begin) {
    return layers[cohort_begin].dispatches.size();
  };
  const auto cohort_pre_attention_dispatches = [&](std::size_t cohort_begin) {
    return layers[cohort_begin].pre_attention_dispatches;
  };
  if (!retained_commands &&
      command_scratch.capacity() <
          (replayed_commands ? std::size_t{1} : required_commands))
    unit_invariant_fault();
  for (auto &layer : layers) {
    if (!layer.attention_provider->ready_for_gpu_transformer_composition(
            runtime, layer.attention_provider
                         ->gpu_transformer_composition_command_count())) {
      std::fprintf(stderr, "decode evaluation rejected: provider readiness\n");
      return false;
    }
    for (auto &stage : layer.dispatches) {
      const auto [direct, quantized] = physical(stage);
      if (!direct && !quantized) {
        std::fprintf(
            stderr,
            "decode evaluation rejected: stage physical layer=%zu stage=%zu "
            "pre=%zu\n",
            static_cast<std::size_t>(&layer - layers.data()),
            static_cast<std::size_t>(&stage - layer.dispatches.data()),
            layer.pre_attention_dispatches);
        return false;
      }
    }
  }
  for (auto &stage : decode_prefix) {
    const auto [direct, quantized] = physical(stage);
    if ((!direct && !quantized) ||
        !(quantized ? quantized->ready_for_composed_batch(runtime)
                    : direct->ready_for_composed_batch(runtime))) {
      std::fprintf(stderr,
                   "decode evaluation rejected: prefix command readiness\n");
      return false;
    }
  }

  for (auto &layer : layers)
    for (std::size_t index = layer.pre_attention_dispatches;
         index < layer.dispatches.size(); ++index) {
      if (replayed_commands)
        layer.dispatches[index]
            .resume_execution_authority_for_secondary_recording();
      else
        layer.dispatches[index].resume_execution_authority();
    }

  const auto suspend_post_attention = [&] {
    for (auto &layer : layers)
      for (std::size_t index = layer.pre_attention_dispatches;
           index < layer.dispatches.size(); ++index)
        layer.dispatches[index].suspend_execution_authority();
  };
  for (auto &layer : layers)
    for (auto &stage : layer.dispatches) {
      const auto [direct, quantized] = physical(stage);
      if (!(quantized ? quantized->ready_for_composed_batch(runtime)
                      : direct->ready_for_composed_batch(runtime))) {
        std::fprintf(stderr,
                     "decode evaluation rejected: stage command readiness\n");
        suspend_post_attention();
        return false;
      }
    }

  const auto for_each_cohort_stage = [&](std::size_t cohort_begin,
                                         std::size_t stage, const auto &visit) {
    visit_physical_cohort_stage(
        cohort_width,
        [&](std::size_t member) -> PreparedSingleGpuTransformerGemm & {
          return layers[cohort_begin + member].dispatches[stage];
        },
        visit);
  };

  const auto append_stage = [&](PreparedSingleGpuTransformerGemm &stage) {
    auto [direct, quantized] = physical(stage);
    command_scratch.push_back(quantized
                                  ? quantized->command_for_composed_batch()
                                  : direct->command_for_composed_batch());
  };
  const auto diagnostic_commands_begin =
      diagnostic_started ? execution_diagnostic_now_nanoseconds() : 0;
  command_scratch.clear();
  if (replayed_commands) {
    try {
      const auto replay_to = [](vk::CommandBuffer command, auto *direct,
                                auto *quantized) {
        if (quantized)
          quantized->replay_into_composed_command(command);
        else
          direct->replay_into_composed_command(command);
      };
      if (retained_commands) {
        auto &retained = *retained_commands->impl_;
        const auto physical_layers = layers.size() / cohort_width;
        if (retained.layers != physical_layers || retained.submitted)
          unit_invariant_fault();
        const auto operation_compatible = [](auto *direct, auto *quantized) {
          return quantized ? quantized->retained_composed_command_compatible()
                           : direct->retained_composed_command_compatible();
        };
        const auto operation_matches = [](auto *direct, auto *quantized) {
          return quantized ? quantized->retained_composed_command_matches()
                           : direct->retained_composed_command_matches();
        };
        const auto adopt_operation = [](auto *direct, auto *quantized) {
          if (quantized)
            quantized->adopt_retained_composed_command();
          else
            direct->adopt_retained_composed_command();
        };
        const auto visit_phase = [&](std::size_t cohort_begin,
                                     std::size_t begin, std::size_t end,
                                     const auto &visit) {
          for (std::size_t stage = begin; stage < end; ++stage)
            for_each_cohort_stage(cohort_begin, stage, visit);
        };
        // A retained local layer span ends in activation rather than the
        // model's vocabulary projection. The same composition owner must
        // accept that boundary without manufacturing unused epilogue work.
        const auto projection_compatible =
            !decode_epilogue ||
            (final_projection_quantized
                 ? final_projection_quantized
                       ->retained_composed_command_compatible()
                 : final_projection_direct
                       ->retained_composed_command_compatible());
        const auto final_norm_compatible =
            !decode_epilogue ||
            final_norm->retained_composed_command_compatible();
        const auto softcap_compatible =
            !softcap || softcap->retained_composed_command_compatible();
        const auto argmax_compatible =
            !argmax || argmax->retained_composed_command_compatible();
        const auto sampling_compatible = std::all_of(
            sampling.begin(), sampling.end(), [](const auto &stage) {
              return stage.retained_composed_command_compatible();
            });
        const auto epilogue_compatible =
            final_norm_compatible && projection_compatible &&
            softcap_compatible && argmax_compatible && sampling_compatible;
        std::vector<PreparedTransformerAttentionProvider *> providers;
        providers.reserve(cohort_width);

        // Once every physical operation has a stable binding, encode the
        // finished decode shape as one primary. The hot path may only adopt
        // the exact recorded bindings and parameterized attention secondary;
        // it never repairs or partially rerecords this program.
        const auto embedding_compatible =
            !embedding || embedding->retained_composed_command_compatible();
        bool whole_compatible = epilogue_compatible && embedding_compatible;
        if (!whole_compatible)
          std::fprintf(stderr,
                       "decode evaluation retained boundary incompatible "
                       "embedding=%d final_norm=%d projection=%d softcap=%d "
                       "argmax=%d sampling=%d\n",
                       embedding_compatible ? 1 : 0,
                       final_norm_compatible ? 1 : 0,
                       projection_compatible ? 1 : 0,
                       softcap_compatible ? 1 : 0, argmax_compatible ? 1 : 0,
                       sampling_compatible ? 1 : 0);
        for (auto &stage : decode_prefix) {
          auto [direct, quantized] = physical(stage);
          const auto compatible = operation_compatible(direct, quantized);
          if (!compatible)
            std::fprintf(
                stderr, "decode evaluation prefix incompatible stage=%zu\n",
                static_cast<std::size_t>(&stage - decode_prefix.data()));
          whole_compatible = whole_compatible && compatible;
        }
        for (std::size_t layer = 0; layer < physical_layers; ++layer) {
          const auto cohort_begin = layer * cohort_width;
          std::size_t stage_index = 0;
          visit_phase(cohort_begin, 0, cohort_stage_count(cohort_begin),
                      [&](auto *direct, auto *quantized) {
                        const auto compatible =
                            operation_compatible(direct, quantized);
                        if (!compatible)
                          std::fprintf(
                              stderr,
                              "decode evaluation retained layer "
                              "incompatible layer=%zu stage=%zu quantized=%d\n",
                              layer, stage_index, quantized ? 1 : 0);
                        whole_compatible = whole_compatible && compatible;
                        ++stage_index;
                      });
          providers.clear();
          for (std::size_t member = 0; member < cohort_width; ++member)
            providers.push_back(
                layers[cohort_begin + member].attention_provider);
          const auto attention_compatible =
              decode_cohort &&
              PreparedTransformerAttentionProvider::
                  compiled_gpu_decode_cohort_matches(
                      providers, retained.compiled_attention[layer]);
          if (!attention_compatible)
            std::fprintf(stderr,
                         "decode evaluation retained attention incompatible "
                         "layer=%zu decode_cohort=%d\n",
                         layer, decode_cohort ? 1 : 0);
          whole_compatible = whole_compatible && attention_compatible;
        }
        // A completed decode program must compile every physical operation;
        // incompatible bindings cannot silently select a slower executable.
        if (!whole_compatible)
          return false;
        retained.resolve_resources();
        bool whole_matches = retained.whole_evaluation_recorded;
        if (whole_matches) {
          for (std::size_t layer = 0; layer < physical_layers; ++layer) {
            const auto cohort_begin = layer * cohort_width;
            visit_phase(cohort_begin, 0, cohort_stage_count(cohort_begin),
                        [&](auto *direct, auto *quantized) {
                          whole_matches = whole_matches &&
                                          operation_matches(direct, quantized);
                        });
          }
          const auto projection_matches =
              !decode_epilogue ||
              (final_projection_quantized
                   ? final_projection_quantized
                         ->retained_composed_command_matches()
                   : final_projection_direct
                         ->retained_composed_command_matches());
          whole_matches =
              whole_matches &&
              (!embedding || embedding->retained_composed_command_matches()) &&
              (!decode_epilogue ||
               final_norm->retained_composed_command_matches()) &&
              projection_matches &&
              (!softcap || softcap->retained_composed_command_matches()) &&
              (!argmax || argmax->retained_composed_command_matches()) &&
              std::all_of(sampling.begin(), sampling.end(), [](const auto &stage) {
                return stage.retained_composed_command_matches();
              });
          for (auto &stage : decode_prefix) {
            auto [direct, quantized] = physical(stage);
            whole_matches =
                whole_matches && operation_matches(direct, quantized);
          }
        }
        if (retained.whole_evaluation_recorded && !whole_matches)
          unit_invariant_fault();
        if (retained.whole_evaluation_recorded &&
            (retained.whole_evaluation_has_epilogue != decode_epilogue ||
             retained.whole_evaluation_has_embedding != bool(embedding) ||
             retained.whole_evaluation_prefix_count != decode_prefix.size()))
          unit_invariant_fault();
        const bool root_matches =
            retained.recorded_root_addresses.size() ==
                compiled_root_addresses.size() &&
            std::equal(retained.recorded_root_addresses.begin(),
                       retained.recorded_root_addresses.end(),
                       compiled_root_addresses.begin());
        if (retained.whole_evaluation_recorded && !root_matches) {
          // The old primary publishes old per-consumer frame addresses. Keep
          // its cached compute bodies and rerecord only the enclosing primary.
          retained.whole_evaluation_recorded = false;
          whole_matches = false;
        }
        if (whole_matches) {
          if (embedding)
            embedding->adopt_retained_composed_command();
          for (std::size_t layer = 0; layer < physical_layers; ++layer) {
            const auto cohort_begin = layer * cohort_width;
            visit_phase(cohort_begin, 0, cohort_stage_count(cohort_begin),
                        adopt_operation);
            providers.clear();
            for (std::size_t member = 0; member < cohort_width; ++member)
              providers.push_back(
                  layers[cohort_begin + member].attention_provider);
            PreparedTransformerAttentionProvider::
                adopt_retained_gpu_decode_cohort_composition(providers);
          }
          if (decode_epilogue) {
            final_norm->adopt_retained_composed_command();
            if (final_projection_quantized)
              final_projection_quantized->adopt_retained_composed_command();
            else
              final_projection_direct->adopt_retained_composed_command();
            if (softcap)
              softcap->adopt_retained_composed_command();
            if (argmax) argmax->adopt_retained_composed_command();
            for (auto &stage : sampling) stage.adopt_retained_composed_command();
          }
          for (auto &stage : decode_prefix) {
            auto [direct, quantized] = physical(stage);
            adopt_operation(direct, quantized);
          }
          if (decode_epilogue)
            runtime->instrumentation()
                .transformer_retained_decode_whole_primary_reuse_count.fetch_add(
                    1, std::memory_order_relaxed);
        } else {
          // Prepare every compute secondary outside the primary pool lane.
          // Preserve physical stage order, fused conversion and member M.
          std::vector<std::pair<PreparedSingleGpuFloat32Dispatch *,
                                PreparedQuantizedVulkanGemm *>> compute;
          const auto append_compute = [&](auto *direct, auto *quantized) {
            compute.emplace_back(direct, quantized);
          };
          if (embedding)
            compute.emplace_back(embedding, nullptr);
          if (!retained.separate_prefix)
            for (auto &stage : decode_prefix) {
              auto [direct, quantized] = physical(stage);
              append_compute(direct, quantized);
            }
          for (std::size_t layer = 0; layer < physical_layers; ++layer) {
            const auto begin = layer * cohort_width;
            visit_phase(begin, 0, cohort_stage_count(begin), append_compute);
          }
          if (decode_epilogue) {
            compute.emplace_back(final_norm, nullptr);
            append_compute(final_projection_direct, final_projection_quantized);
            if (softcap)
              compute.emplace_back(softcap, nullptr);
            if (argmax) compute.emplace_back(argmax, nullptr);
            for (auto &stage : sampling) compute.emplace_back(&stage, nullptr);
          }
          std::vector<vk::CommandBuffer> compute_handles;
          const auto prepare_compute = [&] {
            compute_handles = prepare_retained_compute_secondaries(
                compute, runtime, retained.resources->body_compute_commands, {},
                retained.gemm_cache.get());
            auto conversion_offset = compute.size();
            for (std::size_t index = 0; index < layers.size(); ++index)
              conversion_offset +=
                  layers[index].attention_provider->prepare_retained_gpu_compute(
                      retained.resources->body_compute_commands,
                      retained.compiled_attention[index / cohort_width].recording_cache(),
                      retained.gemm_cache.get(), conversion_offset);
          };
          prepare_compute();
          std::size_t compute_offset = 0;
          const auto record_operation = [&](vk::CommandBuffer command,
                                             auto *direct, auto *quantized) {
            const auto count = quantized ? quantized->retained_compute_command_count() : 1;
            if (quantized)
              quantized->record_retained_compute_calls(
                  command, std::span<const vk::CommandBuffer>(compute_handles)
                               .subspan(compute_offset, count));
            else
              direct->record_retained_compute_call(command,
                                                     compute_handles.at(compute_offset));
            compute_offset += count;
          };
          const auto encode_body = [&](vk::CommandBuffer command) {
            for (std::size_t layer = 0; layer < physical_layers; ++layer) {
              const auto cohort_begin = layer * cohort_width;
              visit_phase(cohort_begin, 0,
                          cohort_pre_attention_dispatches(cohort_begin),
                          [&](auto *direct, auto *quantized) {
                            record_operation(command, direct, quantized);
                          });
              if (retained.resources->diagnostic_queries)
                command.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader,
                                       *retained.resources->diagnostic_queries,
                                       static_cast<std::uint32_t>(layer * 3 + 2));
              providers.clear();
              for (std::size_t member = 0; member < cohort_width; ++member)
                providers.push_back(
                    layers[cohort_begin + member].attention_provider);
              if (!PreparedTransformerAttentionProvider::
                      replay_gpu_decode_cohort_composition(
                          providers, runtime, command,
                          retained.resources->diagnostic_queries
                              ? std::optional<SingleGpuCompiledDecodeAttention::DiagnosticQueries>(
                                    {*retained.resources->diagnostic_queries,
                                     retained.resources->layout().attention_phase_query_base(layer)})
                              : std::nullopt))
                unit_invariant_fault();
              if (retained.resources->diagnostic_queries)
                command.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader,
                                       *retained.resources->diagnostic_queries,
                                       static_cast<std::uint32_t>(layer * 3 + 3));
              visit_phase(cohort_begin,
                          cohort_pre_attention_dispatches(cohort_begin),
                          cohort_stage_count(cohort_begin),
                          [&](auto *direct, auto *quantized) {
                            record_operation(command, direct, quantized);
                          });
              if (retained.resources->diagnostic_queries)
                command.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader,
                                       *retained.resources->diagnostic_queries,
                                       static_cast<std::uint32_t>(layer * 3 + 4));
            }
            if (decode_epilogue) {
              record_operation(command, final_norm,
                               static_cast<PreparedQuantizedVulkanGemm *>(nullptr));
              record_operation(command, final_projection_direct,
                               final_projection_quantized);
              if (softcap)
                record_operation(command, softcap,
                                 static_cast<PreparedQuantizedVulkanGemm *>(nullptr));
              if (argmax)
                record_operation(command, argmax,
                                 static_cast<PreparedQuantizedVulkanGemm *>(nullptr));
              for (auto &stage : sampling)
                record_operation(command, &stage,
                                 static_cast<PreparedQuantizedVulkanGemm *>(nullptr));
            }
          };
          if (retained.separate_prefix) {
            std::vector<PreparedSingleGpuFloat32Dispatch *> prefix;
            prefix.reserve(decode_prefix.size());
            for (auto &stage : decode_prefix) {
              auto [direct, quantized] = physical(stage);
              if (!direct || quantized)
                unit_invariant_fault();
              prefix.push_back(direct);
            }
            retained_commands->record_layer_span(
                prefix, encode_body);
          } else {
            auto timing = VulkanRetainedKernelQueryScope::for_primary_recording(
                runtime, retained.resources->whole_evaluation_command,
                retained.resources->body_compute_commands.size());
            auto access = retained.resources->whole_evaluation_command
                              .acquire_host_access();
            access.reset_command_buffer();
            const auto command = access.command_buffer();
            command.begin(vk::CommandBufferBeginInfo(
                vk::CommandBufferUsageFlagBits::eSimultaneousUse));
            if (retained.resources->diagnostic_queries) {
              command.resetQueryPool(*retained.resources->diagnostic_queries, 0,
                                     retained.resources->diagnostic_query_count);
              command.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader,
                                     *retained.resources->diagnostic_queries, 0);
            }
            const auto encode_all = [&] {
              if (embedding)
                record_operation(command, embedding,
                                 static_cast<PreparedQuantizedVulkanGemm *>(nullptr));
              // Current-token architecture inputs precede every layer. The
              // same retained program serves greedy and prescribed ingress.
              for (auto &stage : decode_prefix) {
                auto [direct, quantized] = physical(stage);
                record_operation(command, direct, quantized);
              }
              if (retained.resources->diagnostic_queries)
                command.writeTimestamp(
                    vk::PipelineStageFlagBits::eComputeShader,
                    *retained.resources->diagnostic_queries, 1);
              encode_body(command);
            };
            retained.ingress_bindings.clear();
            retained.ingress_invocation_required = false;
            retained.ingress_bindings.reserve(decode_prefix.size());
            for (auto &stage : decode_prefix) {
              auto [direct, quantized] = physical(stage);
              retained.ingress_invocation_required |=
                  direct && direct->has_invocation_arguments();
              const auto binding = direct
                  ? direct->capture_retained_command_binding() : std::nullopt;
              if (!binding) {
                retained.ingress_bindings.clear();
                break;
              }
              retained.ingress_bindings.push_back(*binding);
            }
            encode_all();
            if (retained.resources->diagnostic_queries)
              command.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader,
                                     *retained.resources->diagnostic_queries,
                                     retained.resources->layout().program_timestamp_queries() - 1);
            command.end();
          }
          if (compute_offset != compute_handles.size())
            unit_invariant_fault();
          retained.compiled_candidate_writer_count =
              static_cast<std::uint64_t>(std::count(
                  retained.compiled_attention_writes_candidate.begin(),
                  retained.compiled_attention_writes_candidate.end(), true));
          retained.whole_evaluation_recorded = true;
          retained.recorded_root_addresses.assign(
              compiled_root_addresses.begin(),
              compiled_root_addresses.end());
          retained.whole_evaluation_has_epilogue = decode_epilogue;
          retained.whole_evaluation_has_embedding = bool(embedding);
          retained.whole_evaluation_prefix_count = decode_prefix.size();
          if (decode_epilogue)
            runtime->instrumentation()
                .transformer_retained_decode_whole_primary_build_count.fetch_add(
                    1, std::memory_order_relaxed);
        }
        if (retained.separate_prefix)
          command_scratch.push_back(
              retained.resources->prefix_evaluation_command.submission_handle());
        command_scratch.push_back(
            retained.resources->whole_evaluation_command.submission_handle());
      } else {
        auto &lease = evaluation_command->impl_->primary_command;
        // The ordinary evaluation re-records one primary; its operation
        // owners retain every descriptor through the covering completion.
        {
          auto access = lease.acquire_host_access();
          access.reset_command_buffer();
          const auto command = access.command_buffer();
          command.begin(vk::CommandBufferBeginInfo(
              vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
          // The same encoder retains the gather's operand dependencies. Its
          // writes precede every prepared layer reader in this primary.
          if (embedding)
            embedding->replay_into_composed_command(command);
          const auto replay_attention = [&](auto &layer) {
            std::array<PreparedTransformerAttentionProvider *, 1> providers{
                layer.attention_provider};
            if (!(decode_cohort || layer.compiled_prefill
                      ? PreparedTransformerAttentionProvider::
                            replay_gpu_decode_cohort_composition(
                                providers, runtime, command)
                      : layer.attention_provider
                            ->replay_gpu_transformer_composition(runtime,
                                                                 command)))
              unit_invariant_fault();
          };
          if (cohort_members) {
            for (std::size_t cohort_begin = 0; cohort_begin < layers.size();
                 cohort_begin += cohort_width) {
              for (std::size_t stage = 0;
                   stage < cohort_pre_attention_dispatches(cohort_begin);
                   ++stage)
                for_each_cohort_stage(cohort_begin, stage,
                                      [&](auto *direct, auto *quantized) {
                                        replay_to(command, direct, quantized);
                                      });
              for (std::size_t member = 0; member < cohort_width; ++member)
                replay_attention(layers[cohort_begin + member]);
              for (std::size_t stage =
                       cohort_pre_attention_dispatches(cohort_begin);
                   stage < cohort_stage_count(cohort_begin); ++stage)
                for_each_cohort_stage(cohort_begin, stage,
                                      [&](auto *direct, auto *quantized) {
                                        replay_to(command, direct, quantized);
                                      });
            }
          } else {
            for (auto &layer : layers) {
              for (std::size_t index = 0;
                   index < layer.pre_attention_dispatches; ++index) {
                auto [direct, quantized] = physical(layer.dispatches[index]);
                replay_to(command, direct, quantized);
              }
              replay_attention(layer);
              for (std::size_t index = layer.pre_attention_dispatches;
                   index < layer.dispatches.size(); ++index) {
                auto [direct, quantized] = physical(layer.dispatches[index]);
                replay_to(command, direct, quantized);
              }
            }
          }
          command.end();
        }
        command_scratch.push_back(lease.submission_handle());
      }
    } catch (...) {
      unit_invariant_fault();
    }
  } else if (cohort_members) {
    std::vector<PreparedTransformerAttentionProvider *> providers;
    providers.reserve(cohort_width);
    for (std::size_t cohort_begin = 0; cohort_begin < layers.size();
         cohort_begin += cohort_width) {
      for (std::size_t stage = 0;
           stage < cohort_pre_attention_dispatches(cohort_begin); ++stage)
        for_each_cohort_stage(
            cohort_begin, stage, [&](auto *direct, auto *quantized) {
              command_scratch.push_back(
                  quantized ? quantized->command_for_composed_batch()
                            : direct->command_for_composed_batch());
            });
      providers.clear();
      for (std::size_t member = 0; member < cohort_width; ++member)
        providers.push_back(layers[cohort_begin + member].attention_provider);
      if (decode_cohort) {
        if (!PreparedTransformerAttentionProvider::
                prepare_gpu_decode_cohort_composition(providers, runtime,
                                                      command_scratch))
          unit_invariant_fault();
      } else {
        for (auto *provider : providers)
          if (!provider->prepare_gpu_transformer_composition(runtime,
                                                             command_scratch))
            unit_invariant_fault();
      }
      for (std::size_t stage = cohort_pre_attention_dispatches(cohort_begin);
           stage < cohort_stage_count(cohort_begin); ++stage)
        for_each_cohort_stage(
            cohort_begin, stage, [&](auto *direct, auto *quantized) {
              command_scratch.push_back(
                  quantized ? quantized->command_for_composed_batch()
                            : direct->command_for_composed_batch());
            });
    }
  } else {
    for (auto &layer : layers) {
      for (std::size_t index = 0; index < layer.pre_attention_dispatches;
           ++index)
        append_stage(layer.dispatches[index]);
      if (!layer.attention_provider->prepare_gpu_transformer_composition(
              runtime, command_scratch))
        unit_invariant_fault();
      for (std::size_t index = layer.pre_attention_dispatches;
           index < layer.dispatches.size(); ++index)
        append_stage(layer.dispatches[index]);
    }
    if (command_scratch.size() != required_commands)
      unit_invariant_fault();
  }

  auto [last_direct, last_quantized] = physical(
      (cohort_members ? layers[layers.size() - cohort_width] : layers.back())
          .dispatches.back());
  if (retained_commands)
    runtime->materialize_fence_for_submission(
        retained_commands->impl_->resources->whole_evaluation_fence);
  const auto final_fence =
      retained_commands
          ? *retained_commands->impl_->resources->whole_evaluation_fence
      : evaluation_command ? *evaluation_command->impl_->fence
      : last_quantized     ? last_quantized->fence_for_composed_batch()
                           : last_direct->fence_for_composed_batch();
  const auto mark_pending = [&](auto *direct, auto *quantized) {
    if (!replayed_commands) {
      if (quantized)
        quantized->mark_composed_batch_command_pending();
      else
        direct->mark_composed_batch_command_pending();
    }
  };
  if (cohort_members) {
    for (std::size_t cohort_begin = 0; cohort_begin < layers.size();
         cohort_begin += cohort_width)
      for (std::size_t stage = 0; stage < cohort_stage_count(cohort_begin);
           ++stage)
        for_each_cohort_stage(cohort_begin, stage, mark_pending);
  } else {
    for (auto &layer : layers)
      for (auto &stage : layer.dispatches) {
        auto [direct, quantized] = physical(stage);
        mark_pending(direct, quantized);
      }
  }
  const auto diagnostic_recorded =
      diagnostic_started ? execution_diagnostic_now_nanoseconds() : 0;
  mark_current_execution_diagnostic_cohort_recorded();
  try {
    {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::VulkanQueueSubmission);
      std::lock_guard queue_lock(runtime->queue_mutex());
      if (retained_commands)
        runtime->reset_fence_for_submission(
            retained_commands->impl_->resources->whole_evaluation_fence);
      else if (evaluation_command)
        runtime->reset_fence_for_submission(evaluation_command->impl_->fence);
      else if (last_quantized)
        last_quantized->reset_fence_for_composed_batch();
      else
        last_direct->reset_fence_for_composed_batch();
      submission = runtime->prepare_queue_submission_locked(final_fence);
      if (evaluation_command)
        evaluation_command->impl_->primary_command.mark_submitted();
      if (retained_commands) {
        if (retained_commands->impl_->separate_prefix)
          retained_commands->impl_->resources->mark_prefix_submitted();
        retained_commands->impl_->resources->mark_body_submitted();
        retained_commands->impl_->submission = submission;
        retained_commands->impl_->submitted = true;
      }
      runtime->submit_compute_queue(vk::SubmitInfo({}, {}, command_scratch),
                                    final_fence);
      runtime->finish_queue_submission_locked(submission);
      if (retained_commands)
        retained_commands->impl_->submission = submission;
      if (evaluation_command) {
        evaluation_command->impl_->submission = submission;
        evaluation_command->impl_->submitted = true;
      }
    }
    const auto mark_submitted = [&](auto *direct, auto *quantized) {
      if (quantized) {
        if (replayed_commands)
          quantized->mark_secondary_composed_batch_submitted(submission);
        else
          quantized->mark_composed_batch_submitted(submission);
      } else if (replayed_commands) {
        direct->mark_secondary_composed_batch_submitted(submission);
      } else {
        direct->mark_composed_batch_submitted(submission);
      }
    };
    if (cohort_members) {
      for (std::size_t cohort_begin = 0; cohort_begin < layers.size();
           cohort_begin += cohort_width)
        for (std::size_t stage = 0; stage < cohort_stage_count(cohort_begin);
             ++stage)
          for_each_cohort_stage(cohort_begin, stage,
                                [&](auto *direct, auto *quantized) {
                                  mark_submitted(direct, quantized);
                                  record_submitted_matrix_geometry(
                                      quantized ? quantized->record()
                                                : direct->record(),
                                      cohort_width);
                                });
    } else {
      for (auto &layer : layers)
        for (auto &stage : layer.dispatches) {
          auto [direct, quantized] = physical(stage);
          mark_submitted(direct, quantized);
        }
    }
    if (decode_epilogue) {
      final_norm->mark_secondary_composed_batch_submitted(submission);
      if (final_projection_quantized)
        final_projection_quantized->mark_secondary_composed_batch_submitted(
            submission);
      else
        final_projection_direct->mark_secondary_composed_batch_submitted(
            submission);
      if (softcap)
        softcap->mark_secondary_composed_batch_submitted(submission);
      if (argmax) argmax->mark_secondary_composed_batch_submitted(submission);
      for (auto &stage : sampling) stage.mark_secondary_composed_batch_submitted(submission);
    }
    if (embedding)
      embedding->mark_secondary_composed_batch_submitted(submission);
    for (auto &stage : decode_prefix) {
      auto [direct, quantized] = physical(stage);
      mark_submitted(direct, quantized);
    }
    for (std::size_t layer_index = 0; layer_index < layers.size();
         ++layer_index) {
      auto &layer = layers[layer_index];
      // A retained local span has the same sole row-zero mailbox observer as
      // a whole-token graph, even though it has no vocabulary epilogue. Keep
      // covering-only members on their existing typed covering completion;
      // ordinary cohorts may still admit each prepared first-layer observer.
      layer.attention_provider->submit_gpu_transformer_composition(
          submission, layer.observe_cpu &&
                          !layer.attention_provider->observation()
                               .covering_completion_only &&
                          (decode_epilogue  ? layer_index == 0
                      : cohort_members ? layer_index < cohort_width
                                       : layer_index == 0));
    }
  } catch (...) {
    unit_invariant_fault();
  }
  if (diagnostic_started) {
    const auto submitted = execution_diagnostic_now_nanoseconds();
    if (submitted - diagnostic_started >= 10'000'000)
      execution_diagnostic_trace(stderr,
                   "diagnostic_evaluation_timeline runtime=%llu sequence=%llu "
                   "layers=%zu cohort_width=%zu replay=%d commands=%zu "
                   "begin_ns=%llu commands_begin_ns=%llu recorded_ns=%llu "
                   "submitted_ns=%llu\n",
                   static_cast<unsigned long long>(runtime->runtime_identity()),
                   static_cast<unsigned long long>(
                       submission.diagnostic_sequence()),
                   layers.size(), cohort_width, replayed_commands,
                   command_scratch.size(),
                   static_cast<unsigned long long>(diagnostic_started),
                   static_cast<unsigned long long>(diagnostic_commands_begin),
                   static_cast<unsigned long long>(diagnostic_recorded),
                   static_cast<unsigned long long>(submitted));
  }
  runtime->instrumentation().batched_queue_submission_count.fetch_add(
      1, std::memory_order_relaxed);
  runtime->instrumentation().batched_command_buffer_count.fetch_add(
      command_scratch.size(), std::memory_order_relaxed);
  runtime->instrumentation()
      .transformer_layer_composed_submission_count.fetch_add(
          layers.size(), std::memory_order_relaxed);
  if (layers.size() > 1)
    runtime->instrumentation()
        .transformer_evaluation_composed_submission_count.fetch_add(
            1, std::memory_order_relaxed);
  if (replayed_commands)
    runtime->instrumentation()
        .transformer_evaluation_replayed_primary_count.fetch_add(
            1, std::memory_order_relaxed);
  return true;
}

void PreparedSingleGpuTransformerGemm::complete_transformer_layer(
    std::span<PreparedSingleGpuTransformerGemm> dispatches,
    const VulkanQueueCompletionAuthority &completion,
    const VulkanQueueSubmissionIdentity &submission,
    bool replayed_commands) noexcept {
  if (dispatches.empty() || !completion.covers(submission))
    unit_invariant_fault();
  for (auto &stage : dispatches) {
    auto *value = stage.impl_.get();
    if (!value || value->selected)
      unit_invariant_fault();
    auto *quantized = value->quantized_dispatch ? &value->quantized_dispatch
                      : value->quantized_batch
                          ? &value->quantized_batch->physical
                          : nullptr;
    if (quantized) {
      if (value->quantized_batch) {
        if (!value->quantized_batch_member_active)
          unit_invariant_fault();
        if (!value->quantized_batch->composed_completed.exchange(
                true, std::memory_order_acq_rel)) {
          const auto published =
              replayed_commands
                  ? quantized->complete_secondary_composed_batch_without_wait()
                  : quantized->complete_composed_batch_without_wait();
          if (!published)
            unit_invariant_fault();
        }
        value->quantized_batch_member_active = false;
        if (!value->quantized_batch->active_members.fetch_sub(
                1, std::memory_order_acq_rel))
          unit_invariant_fault();
      } else {
        const auto published =
            replayed_commands
                ? quantized->complete_secondary_composed_batch_without_wait()
                : quantized->complete_composed_batch_without_wait();
        if (!published)
          unit_invariant_fault();
      }
    } else if (value->direct_batch) {
      if (!value->direct_batch_member_active)
        unit_invariant_fault();
      if (!value->direct_batch->composed_completed.exchange(
              true, std::memory_order_acq_rel)) {
        if (replayed_commands)
          value->direct_batch->physical
              .complete_secondary_composed_batch_without_wait();
        else
          value->direct_batch->physical.complete_composed_batch_without_wait();
      }
      value->direct_batch_member_active = false;
      if (!value->direct_batch->active_members.fetch_sub(
              1, std::memory_order_acq_rel))
        unit_invariant_fault();
    } else if (value->dispatch) {
      if (replayed_commands)
        value->dispatch.complete_secondary_composed_batch_without_wait();
      else
        value->dispatch.complete_composed_batch_without_wait();
    } else {
      unit_invariant_fault();
    }
  }
}

bool PreparedSingleGpuTransformerGemm::try_execute_phase_batch(
    std::span<PreparedSingleGpuTransformerGemm *> dispatches,
    std::size_t member_count,
    std::vector<PreparedSingleGpuFloat32Dispatch *> &member_scratch,
    std::vector<PreparedSingleGpuFloat32Dispatch *> &phase_scratch,
    std::vector<vk::CommandBuffer> &command_scratch,
    std::vector<SchedulerVulkanComputeClaim> &claim_scratch,
    std::span<SingleGpuExecutionAuthority *> batch_executions,
    std::vector<std::uint8_t> &selected_stage_scratch,
    SingleGpuSelectionCoordinator *selection_coordinator,
    SequenceContinuations continuations,
    SingleGpuSecondaryCommandBatchScratch *secondary_commands,
    SingleGpuPhaseCommandRecordingExecutor *recording_executor,
    SingleGpuPostAttentionQuantizedBatchScratch
        *post_attention_scratch) noexcept {
  if ((secondary_commands == nullptr) != (recording_executor == nullptr))
    unit_invariant_fault();
  if (member_count < 2 || dispatches.empty() ||
      dispatches.size() % member_count != 0)
    unit_invariant_fault();
  constexpr std::uint8_t kDirectStage = 0;
  constexpr std::uint8_t kSelectedGemmStage = 1;
  constexpr std::uint8_t kPackedRmsNormStage = 2;
  constexpr std::uint8_t kPackedBinaryStage = 3;
  constexpr std::uint8_t kQuantizedStage = 4;
  constexpr std::uint8_t kPackedQuantizedStage = 5;
  const auto stage_count = dispatches.size() / member_count;
  if (member_scratch.capacity() < member_count ||
      phase_scratch.capacity() < dispatches.size() ||
      command_scratch.capacity() < dispatches.size() ||
      claim_scratch.capacity() < member_count ||
      selected_stage_scratch.capacity() < stage_count)
    unit_invariant_fault();

  selected_stage_scratch.clear();
  std::size_t selected_stage_count = 0;
  std::size_t quantized_stage_count = 0;
  for (std::size_t stage = 0; stage < stage_count; ++stage) {
    const auto begin = stage * member_count;
    const auto *first =
        dispatches[begin] ? dispatches[begin]->impl_.get() : nullptr;
    if (!first)
      return false;
    if (first->quantized_batch) {
      const auto batch = first->quantized_batch;
      if (batch->active_members.load(std::memory_order_acquire) !=
              member_count ||
          !batch->physical ||
          !std::all_of(dispatches.begin() + begin,
                       dispatches.begin() + begin + member_count,
                       [&](const auto *dispatch) {
                         const auto *impl =
                             dispatch ? dispatch->impl_.get() : nullptr;
                         return impl && impl->quantized_batch == batch &&
                                impl->quantized_batch_member_active;
                       }))
        return false;
      selected_stage_scratch.push_back(kPackedQuantizedStage);
      ++quantized_stage_count;
      continue;
    }
    if (first->quantized_dispatch) {
      // The FFN-up commands remain per member after the unsafe physical batch
      // is rejected above. Do not fold that mixed boundary and the following
      // packed activation into one covering submit: stage-by-stage completion
      // supplies the visibility boundary required by the logical up outputs.
      if (first->quantized_dispatch.observation().deferred_batch_role ==
          QuantizedVulkanDeferredBatchRole::FfnUp)
        return false;
      if (!std::all_of(dispatches.begin() + begin,
                       dispatches.begin() + begin + member_count,
                       [](const auto *dispatch) {
                         const auto *impl =
                             dispatch ? dispatch->impl_.get() : nullptr;
                         return impl && impl->quantized_dispatch &&
                                !impl->selected;
                       }))
        return false;
      selected_stage_scratch.push_back(kQuantizedStage);
      ++quantized_stage_count;
      continue;
    }
    const auto direct =
        !first->selected &&
        std::all_of(
            dispatches.begin() + begin,
            dispatches.begin() + begin + member_count,
            [](const auto *dispatch) {
              const auto *impl = dispatch ? dispatch->impl_.get() : nullptr;
              return impl && !impl->selected && !impl->quantized_dispatch;
            });
    if (direct) {
      member_scratch.clear();
      for (std::size_t member = 0; member < member_count; ++member)
        member_scratch.push_back(&dispatches[begin + member]->impl_->dispatch);
      const auto stage_kind =
          can_prepare_single_gpu_float32_rmsnorm_batch(member_scratch)
              ? kPackedRmsNormStage
          : can_prepare_single_gpu_float32_binary_batch(member_scratch)
              ? kPackedBinaryStage
              : kDirectStage;
      selected_stage_scratch.push_back(stage_kind);
      continue;
    }
    const auto selected =
        first->selected && selection_coordinator &&
        std::all_of(dispatches.begin() + begin,
                    dispatches.begin() + begin + member_count,
                    [&](const auto *dispatch) {
                      const auto *impl =
                          dispatch ? dispatch->impl_.get() : nullptr;
                      return impl && impl->selected &&
                             !impl->quantized_dispatch &&
                             impl->ready == first->ready &&
                             impl->selector == first->selector &&
                             impl->dependencies == first->dependencies &&
                             impl->operation.compatibility ==
                                 first->operation.compatibility;
                    });
    if (!selected)
      return false;
    member_scratch.clear();
    for (std::size_t member = 0; member < member_count; ++member)
      member_scratch.push_back(&dispatches[begin + member]->impl_->dispatch);
    if (!can_prepare_single_gpu_float32_gemm_batch(member_scratch))
      return false;
    selected_stage_scratch.push_back(kSelectedGemmStage);
    ++selected_stage_count;
  }
  if (selected_stage_count > batch_executions.size())
    unit_invariant_fault();

  // Converts every compatible logical Float32 elementwise stage into its one
  // physical packed dispatch before the owning phase submits any command.
  const auto prepare_packed_direct_stages = [dispatches, member_count,
                                             stage_count,
                                             &selected_stage_scratch,
                                             &member_scratch]() {
    for (std::size_t stage = 0; stage < stage_count; ++stage) {
      const auto stage_kind = selected_stage_scratch[stage];
      if (stage_kind != kPackedRmsNormStage && stage_kind != kPackedBinaryStage)
        continue;
      const auto begin = stage * member_count;
      member_scratch.clear();
      for (std::size_t member = 0; member < member_count; ++member)
        member_scratch.push_back(&dispatches[begin + member]->impl_->dispatch);
      auto combined =
          stage_kind == kPackedRmsNormStage
              ? try_prepare_single_gpu_float32_rmsnorm_batch(member_scratch)
              : try_prepare_single_gpu_float32_binary_batch(
                    member_scratch);
      if (!combined)
        unit_invariant_fault();
      for (std::size_t member = 0; member < member_count; ++member)
        dispatches[begin + member]->impl_->batch_prepared = true;
      dispatches[begin]->impl_->dispatch = std::move(combined);
    }
  };

  // Quantized stages share the same dependency-ordered phase fence.  Packable
  // Float32 stages and complete-M quantized stages each contribute one
  // physical command; remaining formats retain one command per logical
  // member.  Cohort validation already froze one runtime, so a composition
  // failure after consuming logical elementwise commands is an invariant.
  if (quantized_stage_count != 0) {
    if (selected_stage_count != 0)
      return false;
    try {
      prepare_packed_direct_stages();

      const auto is_single_physical_stage = [](std::uint8_t stage_kind) {
        return stage_kind == kPackedQuantizedStage ||
               stage_kind == kPackedRmsNormStage ||
               stage_kind == kPackedBinaryStage;
      };
      std::size_t physical_dispatch_count = 0;
      for (const auto stage_kind : selected_stage_scratch)
        physical_dispatch_count =
            checked_add(physical_dispatch_count,
                        is_single_physical_stage(stage_kind) ? std::size_t{1}
                                                             : member_count,
                        "Vulkan quantized phase command count overflows");
      const auto physical_dispatch_at = [&](std::size_t physical_index) {
        std::size_t offset = 0;
        for (std::size_t stage = 0; stage < stage_count; ++stage) {
          const auto stage_members =
              is_single_physical_stage(selected_stage_scratch[stage])
                  ? std::size_t{1}
                  : member_count;
          if (physical_index < offset + stage_members)
            return dispatches[stage * member_count + (physical_index - offset)];
          offset += stage_members;
        }
        unit_invariant_fault();
      };
      const auto composed =
          secondary_commands
              ? try_execute_secondary_composed_commands(
                    physical_dispatch_count, physical_dispatch_at,
                    *secondary_commands, *recording_executor, continuations)
              : try_execute_composed_commands(physical_dispatch_count,
                                              physical_dispatch_at,
                                              command_scratch, continuations);
      if (!composed)
        unit_invariant_fault();
      for (std::size_t stage = 0; stage < stage_count; ++stage) {
        const auto stage_kind = selected_stage_scratch[stage];
        if (stage_kind != kPackedRmsNormStage &&
            stage_kind != kPackedBinaryStage)
          continue;
        const auto begin = stage * member_count;
        for (std::size_t member = 0; member < member_count; ++member) {
          auto &impl = *dispatches[begin + member]->impl_;
          if (!impl.batch_prepared)
            unit_invariant_fault();
          impl.batch_prepared = false;
        }
      }
      return true;
    } catch (...) {
      unit_invariant_fault();
    }
  }

  try {
    // Direct physical packing does not consume selector state.  Prepare it
    // before taking the selector mutex so independent cohorts can continue
    // assembling their commands while one cohort claims selected GEMMs.
    prepare_packed_direct_stages();

    std::unique_lock<std::mutex> selection_lock;
    std::uint64_t ticket = 0;
    if (selected_stage_count != 0) {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::SchedulerClaim);
      selection_lock =
          std::unique_lock<std::mutex>(selection_coordinator->mutex_);
      ticket = selection_coordinator->admit_locked();
    }

    phase_scratch.clear();
    std::size_t selected_index = 0;
    for (std::size_t stage = 0; stage < stage_count; ++stage) {
      const auto begin = stage * member_count;
      if (selected_stage_scratch[stage] == kDirectStage) {
        for (std::size_t member = 0; member < member_count; ++member) {
          auto &dispatch = *dispatches[begin + member];
          dispatch.impl_->batch_prepared = true;
          phase_scratch.push_back(&dispatch.impl_->dispatch);
        }
        continue;
      }

      if (selected_stage_scratch[stage] == kPackedRmsNormStage) {
        phase_scratch.push_back(&dispatches[begin]->impl_->dispatch);
        continue;
      }

      if (selected_stage_scratch[stage] == kPackedBinaryStage) {
        phase_scratch.push_back(&dispatches[begin]->impl_->dispatch);
        continue;
      }

      if (selected_stage_scratch[stage] != kSelectedGemmStage)
        unit_invariant_fault();

      member_scratch.clear();
      for (std::size_t member = 0; member < member_count; ++member)
        member_scratch.push_back(&dispatches[begin + member]->impl_->dispatch);
      auto combined = try_prepare_single_gpu_float32_gemm_batch(member_scratch);
      if (!combined)
        unit_invariant_fault();
      const auto packed_rows = combined.record().correlation.packed_rows;
      auto &first = *dispatches[begin]->impl_;
      claim_scratch.clear();
      for (std::size_t member = 0; member < member_count; ++member) {
        auto &impl = *dispatches[begin + member]->impl_;
        if (impl.dependencies->try_publish(impl.dependency_chain) !=
            SchedulerVulkanPublishStatus::Published)
          unit_invariant_fault();
        impl.ready->publish(std::move(impl.operation));
        impl.batch_prepared = true;
      }
      auto selected = first.selector->claim_next();
      if (!selected || selected->members().size() != member_count ||
          selected->total_packed_rows() != packed_rows)
        unit_invariant_fault();
      for (const auto &member : selected->members())
        claim_scratch.push_back(first.dependencies->claim_compute_exact(
            member.operation.operation));
      auto *execution = batch_executions[selected_index++];
      if (!execution)
        unit_invariant_fault();
      execution->prepare_selected(*first.selector, std::move(*selected),
                                  claim_scratch, std::move(combined));
      phase_scratch.push_back(execution->prepared_dispatch_for_batch());
    }

    PreparedSingleGpuFloat32Dispatch::submit_batch(phase_scratch,
                                                   command_scratch);
    if (selected_stage_count != 0)
      selection_lock.unlock();
    if (continuations.after_submit)
      (void)continuations.after_submit(continuations.context);
    else if (continuations.fallback_after_submit)
      (void)continuations.fallback_after_submit(continuations.context);
    PreparedSingleGpuFloat32Dispatch::complete_batch(phase_scratch);
    if (selected_stage_count != 0) {
      ExecutionDiagnosticTimingScope timing(
          ExecutionDiagnosticStage::SchedulerWait);
      selection_coordinator->wait_for_settlement_locked(selection_lock, ticket);
    }

    selected_index = 0;
    for (std::size_t stage = 0; stage < stage_count; ++stage) {
      const auto begin = stage * member_count;
      if (selected_stage_scratch[stage] == kSelectedGemmStage) {
        batch_executions[selected_index++]
            ->complete_precompleted_batch_dispatch();
        for (std::size_t member = 0; member < member_count; ++member)
          dispatches[begin + member]->impl_.reset();
      } else {
        for (std::size_t member = 0; member < member_count; ++member) {
          auto &impl = *dispatches[begin + member]->impl_;
          if (!impl.batch_prepared)
            unit_invariant_fault();
          impl.batch_prepared = false;
        }
      }
    }
    if (selected_stage_count != 0)
      selection_coordinator->settle_locked(ticket);
    return true;
  } catch (...) {
    unit_invariant_fault();
  }
}

void validate_single_gpu_transformer_unit_capacity(
    const SingleGpuTransformerUnitGeometry &geometry,
    const SingleGpuTransformerUnitResources &resources,
    const SingleGpuTransformerUnitLimits &limits) {
  require_capacity(1, limits.in_flight_units, "M19.3 unit capacity exceeded");
  require_capacity(geometry.rows, limits.rows, "M19.3 row capacity exceeded");
  require_capacity(geometry.hidden_width, limits.hidden_width,
                   "M19.3 hidden capacity exceeded");
  require_capacity(geometry.query_heads, limits.query_heads,
                   "M19.3 query-head capacity exceeded");
  require_capacity(geometry.kv_heads, limits.kv_heads,
                   "M19.3 KV-head capacity exceeded");
  require_capacity(geometry.key_head_dimension, limits.key_head_dimension,
                   "M19.3 key-head capacity exceeded");
  require_capacity(geometry.value_head_dimension, limits.value_head_dimension,
                   "M19.3 value-head capacity exceeded");
  require_capacity(geometry.ffn_width, limits.ffn_width,
                   "M19.3 FFN capacity exceeded");
  const auto position_end =
      checked::try_add(geometry.position_begin, geometry.rows);
  if (!position_end)
    throw std::overflow_error("M19.3 position range overflows");
  require_capacity(position_end.value(), limits.positions,
                   "M19.3 position capacity exceeded");

#define VULFORMER_REQUIRE_RESOURCE(FIELD)                                      \
  require_capacity(resources.FIELD, limits.resources.FIELD,                    \
                   "M19.3 " #FIELD " capacity exceeded")
  VULFORMER_REQUIRE_RESOURCE(visible_pages);
  VULFORMER_REQUIRE_RESOURCE(tiles);
  VULFORMER_REQUIRE_RESOURCE(summaries);
  VULFORMER_REQUIRE_RESOURCE(reductions);
  VULFORMER_REQUIRE_RESOURCE(compute_dispatches);
  VULFORMER_REQUIRE_RESOURCE(physical_claims);
  VULFORMER_REQUIRE_RESOURCE(packed_members);
  VULFORMER_REQUIRE_RESOURCE(prepared_transfers);
  VULFORMER_REQUIRE_RESOURCE(transferred_roots);
  VULFORMER_REQUIRE_RESOURCE(transfer_completions);
  VULFORMER_REQUIRE_RESOURCE(descriptor_sets);
  VULFORMER_REQUIRE_RESOURCE(descriptors);
  VULFORMER_REQUIRE_RESOURCE(command_buffers);
  VULFORMER_REQUIRE_RESOURCE(fences);
  VULFORMER_REQUIRE_RESOURCE(timestamp_query_pairs);
  VULFORMER_REQUIRE_RESOURCE(completion_routes);
  VULFORMER_REQUIRE_RESOURCE(attention_provider_groups);
  VULFORMER_REQUIRE_RESOURCE(attention_provider_runnables);
  VULFORMER_REQUIRE_RESOURCE(attention_provider_completions);
  VULFORMER_REQUIRE_RESOURCE(committed_page_h2d_transfers);
  VULFORMER_REQUIRE_RESOURCE(committed_page_h2d_bytes);
  VULFORMER_REQUIRE_RESOURCE(retained_host_bytes);
  VULFORMER_REQUIRE_RESOURCE(retained_device_bytes);
  VULFORMER_REQUIRE_RESOURCE(attention_clipped_page_bytes);
  VULFORMER_REQUIRE_RESOURCE(attention_workspace_bytes);
  VULFORMER_REQUIRE_RESOURCE(staging_bytes);
#undef VULFORMER_REQUIRE_RESOURCE
}

// Retains stage metadata and operand positions after graph validation. Positions
// are hints for current-slice checks, never retained buffers or execution grants.
// A different valid mapping rebuilds this one preparation result, not an LRU.
struct SingleGpuTransformerSequenceStructure {
  struct Operand {
    enum class Kind { Output, Root, Attention };
    Kind kind = Kind::Attention;
    std::size_t stage = 0;
    std::size_t index = 0;
  };
  struct Stage {
    std::string role;
    std::uint64_t operation_offset = 0;
    std::vector<std::string> roots;
    std::size_t outputs = 0;
    std::vector<Operand> producers;
  };
  std::size_t pre_attention_stages = 0;
  std::vector<Stage> stages;
  // Operand positions only; every invocation still validates current authority.
  std::vector<std::size_t> requirement_roots;
  std::vector<std::size_t> provider_requirements;
};

class PreparedSingleGpuTransformerUnit::Impl {
public:
  std::shared_ptr<const SingleGpuTransformerSequenceStructure> sequence_structure;
  SingleGpuTransformerUnitIdentity identity;
  std::shared_ptr<VulkanRuntime> runtime;
  std::vector<PreparedVulkanTransfer> initial_h2d;
  SingleGpuRootManifestAuthority root_manifest;
  std::vector<SingleGpuRootRequirementAuthority> root_requirements;
  std::vector<SingleGpuResidentRootAuthority> resident_roots;
  std::vector<PreparedSingleGpuTransformerGemm> dispatches;
  std::vector<PreparedSingleGpuFloat32Dispatch *> dispatch_scratch;
  std::vector<PreparedVulkanTransfer *> transfer_scratch;
  std::vector<vk::CommandBuffer> command_scratch;
  std::size_t pre_attention_dispatches = 0;
  std::vector<PreparedVulkanTransfer> attention_input_d2h;
  PreparedTransformerAttentionProvider attention_provider;
  TensorHandle compiled_prefill_parameters;
  SingleGpuCompiledDecodeAttention compiled_prefill_attention;
  std::shared_ptr<SingleGpuTransformerEvaluationCommandScratch>
      compiled_prefill_command;
  PreparedVulkanTransfer attention_output_h2d;
  PreparedVulkanTransfer final_output_d2h;
  std::shared_ptr<SingleGpuTransformerUnitCompletionRoute> completion_route;
  SingleGpuResidentRootAuthority output_root;
  bool gpu_composed_layer_submitted = false;
  bool gpu_composed_layer_replayed = false;
  VulkanQueueSubmissionIdentity gpu_composed_layer_submission;
  // Only the first logical layer retains the shared replay command until its
  // covering fence is observed; later layers retain operation-local state.
  std::shared_ptr<SingleGpuTransformerEvaluationCommandScratch>
      gpu_composed_evaluation_command;
  std::shared_ptr<SingleGpuTransformerRetainedDecodeCommands>
      gpu_composed_retained_decode_commands;
};

SingleGpuLayerBatchResourcePlan::SingleGpuLayerBatchResourcePlan(
    std::size_t members, const SingleGpuTransformerUnitResources &unit,
    std::size_t selected_stages, std::size_t recording_lanes)
    : members_(members),
      transfers_(
          checked_multiply(members, unit.prepared_transfers,
                           "Vulkan layer transfer scratch capacity overflows")),
      phase_stages_(unit.compute_dispatches),
      phase_commands_(
          checked_multiply(members, unit.compute_dispatches,
                           "Vulkan layer phase command capacity overflows")),
      commands_(checked_add(phase_commands_, transfers_,
                            "physical cohort command capacity overflows")),
      selected_stages_(selected_stages), recording_lanes_(recording_lanes) {}

SingleGpuLayerBatchResources::SingleGpuLayerBatchResources(
    SchedulerVisibleVulkanTransferAuthority &dependencies,
    const std::shared_ptr<VulkanRuntime> &runtime,
    const SingleGpuLayerBatchResourcePlan &plan, bool enable_secondary_commands)
    : execution(dependencies, plan.members()) {
  dispatches.reserve(plan.phase_commands());
  float32_dispatches.reserve(plan.members());
  phase_float32_dispatches.reserve(plan.phase_commands());
  transfer_dispatches.reserve(plan.transfers());
  commands.reserve(plan.commands());
  claims.reserve(plan.members());
  authorities.reserve(plan.members());
  cancelled_before.reserve(plan.members());
  selected_stages.reserve(plan.phase_stages());
  phase_execution_storage.reserve(plan.selected_stages());
  phase_executions.reserve(plan.selected_stages());
  for (std::size_t index = 0; index < plan.selected_stages(); ++index) {
    phase_execution_storage.push_back(
        std::make_unique<SingleGpuExecutionAuthority>(dependencies,
                                                      plan.members()));
    phase_executions.push_back(phase_execution_storage.back().get());
  }
  if (plan.primary_command_buffers(enable_secondary_commands))
    secondary_commands =
        std::make_unique<SingleGpuSecondaryCommandBatchScratch>(
            runtime, plan.secondary_command_buffers(enable_secondary_commands),
            plan.recording_lanes());
}

class SingleGpuSecondaryCommandBatchScratch::Impl {
public:
  enum class TaskState : std::uint8_t {
    Idle,
    Configured,
    Recording,
    Executable,
    Failed
  };

  struct Task {
    VulkanCommandBufferLease command;
    void *context = nullptr;
    RecordBody record = nullptr;
    std::atomic<TaskState> state{TaskState::Idle};
  };

  Impl(std::shared_ptr<VulkanRuntime> selected_runtime,
       std::size_t command_capacity, std::size_t recording_lane_count)
      : runtime(std::move(selected_runtime)), capacity(command_capacity),
        tasks(std::make_unique<Task[]>(command_capacity)),
        primary(runtime ? runtime->acquire_command_buffer()
                        : VulkanCommandBufferLease{}) {
    if (!runtime || !capacity || !recording_lane_count)
      throw std::invalid_argument(
          "secondary phase command capacity is invalid");
    secondary_handles.reserve(capacity);
    for (std::size_t index = 0; index < capacity; ++index)
      tasks[index].command = runtime->acquire_cohort_secondary_command_buffer(
          index % recording_lane_count);
  }

  std::shared_ptr<VulkanRuntime> runtime;
  std::size_t capacity = 0;
  std::unique_ptr<Task[]> tasks;
  VulkanCommandBufferLease primary;
  std::vector<vk::CommandBuffer> secondary_handles;
  std::mutex mutex;
  std::condition_variable completion;
  std::size_t active_tasks = 0;
  std::size_t completed_tasks = 0;
  std::uint64_t generation = 0;
  bool submitted = false;
  std::atomic<std::uint64_t> total_stage_recordings{0};
  std::atomic<std::uint64_t> total_primary_recordings{0};
  std::atomic<std::uint64_t> total_submissions{0};
};

SingleGpuSecondaryCommandBatchScratch::SingleGpuSecondaryCommandBatchScratch(
    std::shared_ptr<VulkanRuntime> runtime, std::size_t command_capacity,
    std::size_t recording_lane_count)
    : impl_(std::make_unique<Impl>(std::move(runtime), command_capacity,
                                   recording_lane_count)) {}

SingleGpuSecondaryCommandBatchScratch::SingleGpuSecondaryCommandBatchScratch(
    SingleGpuSecondaryCommandBatchScratch &&) noexcept = default;

SingleGpuSecondaryCommandBatchScratch &
SingleGpuSecondaryCommandBatchScratch::operator=(
    SingleGpuSecondaryCommandBatchScratch &&other) noexcept {
  if (this == &other)
    return *this;
  if (impl_) {
    std::lock_guard lock(impl_->mutex);
    if (impl_->active_tasks || impl_->completed_tasks || impl_->submitted)
      unit_invariant_fault();
  }
  impl_ = std::move(other.impl_);
  return *this;
}

SingleGpuSecondaryCommandBatchScratch::
    ~SingleGpuSecondaryCommandBatchScratch() {
  if (!impl_)
    return;
  std::lock_guard lock(impl_->mutex);
  if (impl_->active_tasks || impl_->completed_tasks || impl_->submitted)
    unit_invariant_fault();
}

std::size_t SingleGpuSecondaryCommandBatchScratch::task_count() const noexcept {
  return impl_ ? impl_->active_tasks : 0;
}

std::uint64_t
SingleGpuSecondaryCommandBatchScratch::generation() const noexcept {
  return impl_ ? impl_->generation : 0;
}

std::uint64_t
SingleGpuSecondaryCommandBatchScratch::stage_recordings() const noexcept {
  return impl_ ? impl_->total_stage_recordings.load(std::memory_order_relaxed)
               : 0;
}

std::uint64_t
SingleGpuSecondaryCommandBatchScratch::primary_recordings() const noexcept {
  return impl_ ? impl_->total_primary_recordings.load(std::memory_order_relaxed)
               : 0;
}

std::uint64_t
SingleGpuSecondaryCommandBatchScratch::submissions() const noexcept {
  return impl_ ? impl_->total_submissions.load(std::memory_order_relaxed) : 0;
}

void SingleGpuSecondaryCommandBatchScratch::begin(
    std::size_t task_count) noexcept {
  if (!impl_ || !task_count || task_count > impl_->capacity || impl_->submitted)
    unit_invariant_fault();
  std::lock_guard lock(impl_->mutex);
  if (impl_->active_tasks || impl_->completed_tasks)
    unit_invariant_fault();
  ++impl_->generation;
  if (!impl_->generation)
    unit_invariant_fault();
  impl_->active_tasks = task_count;
  for (std::size_t index = 0; index < task_count; ++index) {
    auto &task = impl_->tasks[index];
    if (task.state.load(std::memory_order_acquire) != Impl::TaskState::Idle ||
        task.context || task.record)
      unit_invariant_fault();
    task.state.store(Impl::TaskState::Configured, std::memory_order_release);
  }
}

void SingleGpuSecondaryCommandBatchScratch::configure_task(
    std::size_t index, void *context, RecordBody record) noexcept {
  if (!impl_ || index >= impl_->active_tasks || !context || !record)
    unit_invariant_fault();
  auto &task = impl_->tasks[index];
  if (task.state.load(std::memory_order_acquire) !=
          Impl::TaskState::Configured ||
      task.context || task.record)
    unit_invariant_fault();
  task.context = context;
  task.record = record;
}

void SingleGpuSecondaryCommandBatchScratch::record_task(
    std::size_t index, std::uint64_t generation) noexcept {
  if (!impl_ || generation != impl_->generation || index >= impl_->active_tasks)
    unit_invariant_fault();
  auto &task = impl_->tasks[index];
  auto expected = Impl::TaskState::Configured;
  if (!task.state.compare_exchange_strong(expected, Impl::TaskState::Recording,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire) ||
      !task.context || !task.record)
    unit_invariant_fault();
  try {
    auto access = task.command.acquire_host_access();
    access.reset_command_buffer();
    auto command = access.command_buffer();
    const vk::CommandBufferInheritanceInfo inheritance;
    command.begin(vk::CommandBufferBeginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit, &inheritance));
    task.record(task.context, command);
    command.end();
    impl_->total_stage_recordings.fetch_add(1, std::memory_order_relaxed);
    task.state.store(Impl::TaskState::Executable, std::memory_order_release);
  } catch (...) {
    task.state.store(Impl::TaskState::Failed, std::memory_order_release);
  }
  {
    std::lock_guard lock(impl_->mutex);
    ++impl_->completed_tasks;
  }
  impl_->completion.notify_one();
}

void SingleGpuSecondaryCommandBatchScratch::wait_until_recorded(
    std::uint64_t generation) noexcept {
  if (!impl_ || generation != impl_->generation || !impl_->active_tasks)
    unit_invariant_fault();
  std::unique_lock lock(impl_->mutex);
  const auto ready = [&] {
    return impl_->completed_tasks == impl_->active_tasks;
  };
  CpuAsyncExecutionRuntime::blocking_wait_current(
      ready, [&] { impl_->completion.wait(lock, ready); });
  for (std::size_t index = 0; index < impl_->active_tasks; ++index)
    if (impl_->tasks[index].state.load(std::memory_order_acquire) !=
        Impl::TaskState::Executable)
      unit_invariant_fault();
}

vk::CommandBuffer
SingleGpuSecondaryCommandBatchScratch::record_primary() noexcept {
  if (!impl_ || !impl_->active_tasks || impl_->submitted)
    unit_invariant_fault();
  impl_->secondary_handles.clear();
  for (std::size_t index = 0; index < impl_->active_tasks; ++index) {
    const auto &task = impl_->tasks[index];
    if (task.state.load(std::memory_order_acquire) !=
        Impl::TaskState::Executable)
      unit_invariant_fault();
    impl_->secondary_handles.push_back(task.command.submission_handle());
  }
  try {
    {
      auto access = impl_->primary.acquire_host_access();
      access.reset_command_buffer();
      auto command = access.command_buffer();
      command.begin(vk::CommandBufferBeginInfo(
          vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
      command.executeCommands(impl_->secondary_handles);
      command.end();
    }
    impl_->total_primary_recordings.fetch_add(1, std::memory_order_relaxed);
    return impl_->primary.submission_handle();
  } catch (...) {
    unit_invariant_fault();
  }
}

void SingleGpuSecondaryCommandBatchScratch::mark_submitted() noexcept {
  if (!impl_ || !impl_->active_tasks || impl_->submitted)
    unit_invariant_fault();
  impl_->primary.mark_submitted();
  for (std::size_t index = 0; index < impl_->active_tasks; ++index)
    impl_->tasks[index].command.mark_submitted();
  impl_->submitted = true;
  impl_->total_submissions.fetch_add(1, std::memory_order_relaxed);
}

void SingleGpuSecondaryCommandBatchScratch::mark_settled() noexcept {
  if (!impl_ || !impl_->submitted)
    unit_invariant_fault();
  impl_->primary.mark_settled();
  for (std::size_t index = 0; index < impl_->active_tasks; ++index) {
    auto &task = impl_->tasks[index];
    task.command.mark_settled();
    task.context = nullptr;
    task.record = nullptr;
    task.state.store(Impl::TaskState::Idle, std::memory_order_release);
  }
  impl_->secondary_handles.clear();
  impl_->active_tasks = 0;
  impl_->completed_tasks = 0;
  impl_->submitted = false;
}

SingleGpuPostAttentionQuantizedBatchScratch::
    SingleGpuPostAttentionQuantizedBatchScratch(
        TensorHandle input_value, TensorHandle selected_input_value,
        TensorHandle output_value, TensorHandle selected_output_value)
    : input(std::move(input_value)),
      selected_input(std::move(selected_input_value)),
      output(std::move(output_value)),
      selected_output(std::move(selected_output_value)) {}

SingleGpuPostAttentionQuantizedBatchScratch::
    SingleGpuPostAttentionQuantizedBatchScratch(
        SingleGpuPostAttentionQuantizedBatchScratch &&) noexcept = default;

SingleGpuPostAttentionQuantizedBatchScratch &
SingleGpuPostAttentionQuantizedBatchScratch::operator=(
    SingleGpuPostAttentionQuantizedBatchScratch &&) noexcept = default;

SingleGpuPostAttentionQuantizedBatchScratch::
    ~SingleGpuPostAttentionQuantizedBatchScratch() = default;

namespace {

void validate_dispatch(const PreparedSingleGpuTransformerGemm &dispatch,
                       VulkanKernelId kernel,
                       const SingleGpuTransformerUnitIdentity &identity,
                       const VulkanRuntime &runtime, std::uint64_t operation) {
  if (!dispatch)
    throw std::invalid_argument("M19.3 prepared dispatch is empty");
  const auto &record = dispatch.record();
  const auto &correlation = record.correlation;
  const auto actual_kernel = record.kernel.id();
  const bool quantized_projection =
      kernel == VulkanKernelId::PreparedFloat32Gemm &&
      is_quantized_vulkan_projection_kernel(actual_kernel);
  const bool bf16_projection =
      kernel == VulkanKernelId::PreparedFloat32Gemm &&
      actual_kernel == VulkanKernelId::Bf16WeightFloat32Gemm;
  const bool compiled_rope =
      (kernel == VulkanKernelId::Float32SplitHalfRope &&
       actual_kernel == VulkanKernelId::Float32CompiledSplitHalfRope) ||
      (kernel == VulkanKernelId::Float32InterleavedRope &&
       actual_kernel == VulkanKernelId::Float32CompiledInterleavedRope);
  if ((!quantized_projection && !bf16_projection && !compiled_rope &&
       record.kernel != vulkan_kernel_identity(kernel)) ||
      record.runtime_identity != runtime.runtime_identity() ||
      record.device != runtime.place() ||
      correlation.request_identity != identity.request.value ||
      correlation.job_identity != identity.job.value ||
      !same_unit(correlation.unit, identity.unit) ||
      correlation.operation_identity != operation ||
      correlation.request_epoch != identity.request_epoch)
    throw std::invalid_argument("M19.3 dispatch authority mismatch");
}

void validate_transfer(const PreparedVulkanTransfer &transfer,
                       const VulkanRuntime &runtime,
                       PhysicalBridgeKind expected_kind) {
  if (!transfer || transfer.runtime_identity() != runtime.runtime_identity() ||
      transfer.device() != runtime.place() ||
      transfer.semantic_identity() == 0 || transfer.operation_identity() == 0 ||
      transfer.bridge().contract.kind != expected_kind)
    throw std::invalid_argument("M19.3 transfer authority mismatch");
  const auto &contract = transfer.bridge().contract;
  const bool h2d = expected_kind == PhysicalBridgeKind::HostToDevice;
  if ((h2d && (contract.source_domain != ServingExecutionDomain::Cpu ||
               contract.destination_domain != ServingExecutionDomain::Device ||
               contract.destination_place != runtime.place())) ||
      (!h2d && (contract.source_domain != ServingExecutionDomain::Device ||
                contract.destination_domain != ServingExecutionDomain::Cpu ||
                contract.source_place != runtime.place())))
    throw std::invalid_argument("M19.3 transfer direction mismatch");
}

bool same_slice(const VulkanBufferSlice &left,
                const VulkanBufferSlice &right) noexcept {
  return left.place == right.place &&
         left.buffer.storage_identity() == right.buffer.storage_identity() &&
         left.offset_bytes == right.offset_bytes &&
         left.size_bytes == right.size_bytes;
}

// A selected prefix or rotary tail borrows its typed producer's allocation.
// This only establishes data provenance; the physical-access owner still
// validates partial aliases and orders writes before these reads.
bool contains_slice(const VulkanBufferSlice &producer,
                    const VulkanBufferSlice &consumer) noexcept {
  return producer.place == consumer.place &&
         producer.buffer.storage_identity() ==
             consumer.buffer.storage_identity() &&
         consumer.offset_bytes >= producer.offset_bytes &&
         consumer.offset_bytes - producer.offset_bytes <= producer.size_bytes &&
         consumer.size_bytes <= producer.size_bytes - (consumer.offset_bytes -
                                                       producer.offset_bytes);
}

// Operation offsets are part of the validated Transformer unit contract. This
// diagnostic mapping deliberately follows that typed contract rather than
// inferring phases from shader names or source spelling.
VulkanTransformerStage
transformer_stage_for_operation_offset(std::uint64_t offset) noexcept {
  switch (offset) {
  case 0:
  case 8:
  case 14:
  case 15:
  case 16:
  case 17:
  case 18:
    return VulkanTransformerStage::RmsNorm;
  case 1:
  case 2:
  case 3:
    return VulkanTransformerStage::QkvProjection;
  case 4:
    return VulkanTransformerStage::RopeKvPublication;
  case 6:
    return VulkanTransformerStage::OutputProjection;
  case 7:
  case 13:
  case 19:
    return VulkanTransformerStage::Residual;
  case 9:
  case 10:
  case 11:
  case 12:
    return VulkanTransformerStage::Ffn;
  default:
    return VulkanTransformerStage::Unattributed;
  }
}

bool same_device_range(const PreparedVulkanTransfer &transfer,
                       const PhysicalStorageRange &range,
                       const VulkanBufferSlice &slice) noexcept {
  return range.kind == PhysicalStorageKind::Device &&
         transfer.device_buffer_identity() == slice.buffer.storage_identity() &&
         range.place == slice.place &&
         range.offset_bytes == slice.offset_bytes &&
         range.size_bytes == slice.size_bytes;
}

bool same_h2d_destination(const PreparedVulkanTransfer &transfer,
                          const VulkanBufferSlice &slice) noexcept {
  if (!transfer)
    return false;
  const auto &destination = transfer.bridge().destination;
  return destination.kind == PhysicalStorageKind::Device &&
         transfer.device_buffer_identity() == slice.buffer.storage_identity() &&
         destination.place == slice.place &&
         destination.offset_bytes == slice.offset_bytes &&
         destination.size_bytes == slice.size_bytes;
}

// GPU attention publishes directly into the retained context slice, whereas
// CPU attention reaches the same consumer through its explicit H2D bridge.
bool same_attention_device_output(
    const SingleGpuTransformerUnitPreparation &preparation,
    const VulkanBufferSlice &slice) noexcept {
  const auto &attention = preparation.attention_provider.observation();
  if (attention.kind == TransformerAttentionProviderKind::GpuResidentPaged)
    return slice.place == preparation.runtime->place() &&
           slice.buffer.storage_identity() ==
               attention.output_storage_identity &&
           slice.offset_bytes == attention.output_offset_bytes &&
           slice.size_bytes == attention.output_size_bytes;
  return same_h2d_destination(preparation.attention_output_h2d, slice);
}

bool same_gpu_attention_input(const VulkanBufferSlice &slice,
                              std::uint64_t identity, std::size_t offset,
                              std::size_t bytes) noexcept {
  return slice.buffer.storage_identity() == identity &&
         slice.offset_bytes == offset && slice.size_bytes == bytes;
}

void require_nonempty_transfers(
    const SingleGpuTransformerUnitPreparation &preparation) {
  if (!preparation.attention_provider)
    throw std::invalid_argument("M19.3 attention provider is absent");
  const auto gpu = preparation.attention_provider.observation().kind ==
                   TransformerAttentionProviderKind::GpuResidentPaged;
  const auto expected_attention_inputs =
      gpu ? std::size_t{0}
      : preparation.attention_provider.observation().candidate_is_page_resident
          ? std::size_t{1}
          : std::size_t{3};
  if ((gpu ? !preparation.attention_input_d2h.empty()
           : preparation.attention_input_d2h.size() <
                 expected_attention_inputs) ||
      std::any_of(preparation.attention_input_d2h.begin(),
                  preparation.attention_input_d2h.end(),
                  [](const auto &transfer) { return !transfer; }) ||
      static_cast<bool>(preparation.attention_output_h2d) == gpu ||
      std::any_of(preparation.initial_h2d.begin(),
                  preparation.initial_h2d.end(),
                  [](const auto &transfer) { return !transfer; }))
    throw std::invalid_argument("M19.3 required transfer is absent");
}

void validate_initial_root_providers(
    const SingleGpuTransformerUnitPreparation &preparation,
    const std::array<const PreparedSingleGpuTransformerGemm *, 13> &stages,
    const VulkanRuntime &runtime) {
  struct ExpectedRoot {
    VulkanBufferSlice slice;
    std::string semantic_role;
  };
  std::vector<ExpectedRoot> expected;
  const auto add_input = [&](std::size_t stage, std::size_t index,
                             std::string role) {
    const auto &inputs = stages[stage]->observation().inputs;
    if (index >= inputs.size())
      throw std::invalid_argument("M19.3 stage root is absent");
    expected.push_back({inputs[index], std::move(role)});
  };
  const auto add_weight = [&](std::size_t stage, std::string role) {
    const auto &inputs = stages[stage]->observation().inputs;
    if (inputs.size() < 2 || inputs.size() > 3)
      throw std::invalid_argument("M19.3 weight root shape is invalid");
    add_input(stage, 1, role);
    if (inputs.size() == 3)
      add_input(stage, 2, role + "-bias");
  };
  add_input(0, 0, "unit-input");
  add_input(0, 1, "input-rmsnorm-weight");
  add_weight(1, "query-weight");
  add_weight(2, "key-weight");
  add_weight(3, "value-weight");
  add_input(4, 2, "rope-cosine");
  add_input(4, 3, "rope-sine");
  add_weight(5, "attention-output-weight");
  add_input(7, 1, "post-attention-rmsnorm-weight");
  add_weight(8, "gate-weight");
  add_weight(9, "up-weight");
  add_weight(11, "down-weight");
  std::sort(
      expected.begin(), expected.end(),
      [](const auto &left, const auto &right) {
        return std::tuple(left.slice.buffer.storage_identity(),
                          left.slice.offset_bytes, left.slice.size_bytes) <
               std::tuple(right.slice.buffer.storage_identity(),
                          right.slice.offset_bytes, right.slice.size_bytes);
      });
  const auto duplicate =
      std::adjacent_find(expected.begin(), expected.end(),
                         [](const auto &left, const auto &right) {
                           return same_slice(left.slice, right.slice);
                         });
  if (duplicate != expected.end())
    throw std::invalid_argument("M19.3 stage root identity is ambiguous");
  if (!preparation.root_manifest ||
      preparation.root_requirements.size() != expected.size() ||
      preparation.initial_h2d.size() + preparation.resident_roots.size() !=
          expected.size())
    throw std::invalid_argument("M19.3 initial root provider count mismatch");
  std::vector<bool> expected_manifested(expected.size(), false);
  for (const auto &requirement : preparation.root_requirements) {
    if (!preparation.root_manifest.authorizes(requirement))
      throw std::invalid_argument("M19.3 foreign root manifest requirement");
    const auto match =
        std::find_if(expected.begin(), expected.end(), [&](const auto &root) {
          const auto index = static_cast<std::size_t>(&root - expected.data());
          return !expected_manifested[index] &&
                 requirement.authenticates_stage(root.slice, root.semantic_role,
                                                 preparation.identity, runtime);
        });
    if (match == expected.end())
      throw std::invalid_argument(
          "M19.3 root requirement mismatch at index " +
          std::to_string(static_cast<std::size_t>(
              &requirement - preparation.root_requirements.data())));
    expected_manifested[static_cast<std::size_t>(&*match - expected.data())] =
        true;
  }
  if (std::find(expected_manifested.begin(), expected_manifested.end(),
                false) != expected_manifested.end())
    throw std::invalid_argument("M19.3 root requirement is absent");
  std::vector<bool> matched(preparation.root_requirements.size(), false);
  for (const auto &transfer : preparation.initial_h2d) {
    const auto match = std::find_if(
        preparation.root_requirements.begin(),
        preparation.root_requirements.end(), [&](const auto &requirement) {
          const auto index = static_cast<std::size_t>(
              &requirement - preparation.root_requirements.data());
          return !matched[index] && requirement.accepts(transfer);
        });
    if (match == preparation.root_requirements.end())
      throw std::invalid_argument("M19.3 initial root bridge mismatch");
    matched[static_cast<std::size_t>(
        &*match - preparation.root_requirements.data())] = true;
  }
  for (const auto &resident : preparation.resident_roots) {
    if (!resident || !resident.authenticates(preparation.identity, runtime))
      throw std::invalid_argument("M19.3 resident root authority mismatch");
    const auto match = std::find_if(
        preparation.root_requirements.begin(),
        preparation.root_requirements.end(), [&](const auto &requirement) {
          const auto index = static_cast<std::size_t>(
              &requirement - preparation.root_requirements.data());
          return !matched[index] && requirement.accepts(resident);
        });
    if (match == preparation.root_requirements.end()) {
      const auto &destination = resident.destination();
      std::fprintf(stderr,
                   "M19.3 resident root provider mismatch: role=%s kind=%u "
                   "runtime=%llu storage=%llu offset=%zu bytes=%zu\n",
                   resident.semantic_role().c_str(),
                   static_cast<unsigned>(resident.kind()),
                   static_cast<unsigned long long>(resident.runtime_identity()),
                   static_cast<unsigned long long>(
                       destination.buffer.storage_identity()),
                   destination.offset_bytes, destination.size_bytes);
      std::size_t printed = 0;
      for (std::size_t index = 0;
           index < preparation.root_requirements.size() && printed < 8;
           ++index) {
        if (matched[index])
          continue;
        const auto detail = preparation.root_requirements[index].diagnostic();
        if (detail.semantic_role != resident.semantic_role())
          continue;
        std::fprintf(stderr,
                     "  expected root=%zu role=%s kind=%u storage=%llu "
                     "offset=%zu bytes=%zu %s\n",
                     index, detail.semantic_role.c_str(),
                     static_cast<unsigned>(detail.kind),
                     static_cast<unsigned long long>(
                         detail.destination_storage_identity),
                     detail.destination_offset_bytes,
                     detail.destination_size_bytes,
                     preparation.root_requirements[index]
                         .provider_mismatch_diagnostic(resident)
                         .c_str());
        ++printed;
      }
      throw std::invalid_argument("M19.3 resident root provider mismatch");
    }
    matched[static_cast<std::size_t>(
        &*match - preparation.root_requirements.data())] = true;
  }
  if (std::find(matched.begin(), matched.end(), false) != matched.end())
    throw std::invalid_argument("M19.3 initial root is unsatisfied");
}

struct RetainedRange {
  std::uint64_t storage = 0;
  std::size_t begin = 0;
  std::size_t end = 0;
};

void retain_range(std::vector<RetainedRange> &ranges, std::uint64_t storage,
                  std::size_t offset, std::size_t size) {
  const auto end = checked::try_add(offset, size);
  if (storage == 0 || size == 0 || !end)
    throw std::invalid_argument("invalid M19.3 retained range");
  ranges.push_back({storage, offset, end.value()});
}

std::size_t unique_range_bytes(std::vector<RetainedRange> ranges) {
  std::sort(ranges.begin(), ranges.end(),
            [](const auto &left, const auto &right) {
              return std::tie(left.storage, left.begin, left.end) <
                     std::tie(right.storage, right.begin, right.end);
            });
  std::size_t result = 0;
  std::size_t index = 0;
  while (index < ranges.size()) {
    const auto storage = ranges[index].storage;
    auto begin = ranges[index].begin;
    auto end = ranges[index].end;
    ++index;
    while (index < ranges.size() && ranges[index].storage == storage) {
      if (ranges[index].begin <= end)
        end = std::max(end, ranges[index].end);
      else {
        result = checked_add(result, end - begin,
                             "M19.3 retained-byte count overflows");
        begin = ranges[index].begin;
        end = ranges[index].end;
      }
      ++index;
    }
    result =
        checked_add(result, end - begin, "M19.3 retained-byte count overflows");
  }
  return result;
}

void validate_stage_graph(
    const SingleGpuTransformerUnitPreparation &preparation,
    const std::array<const PreparedSingleGpuTransformerGemm *, 13> &stages) {
  const auto &s0 = stages[0]->observation();
  const auto &s1 = stages[1]->observation();
  const auto &s2 = stages[2]->observation();
  const auto &s3 = stages[3]->observation();
  const auto &s4 = stages[4]->observation();
  const auto &s5 = stages[5]->observation();
  const auto &s6 = stages[6]->observation();
  const auto &s7 = stages[7]->observation();
  const auto &s8 = stages[8]->observation();
  const auto &s9 = stages[9]->observation();
  const auto &s10 = stages[10]->observation();
  const auto &s11 = stages[11]->observation();
  const auto &s12 = stages[12]->observation();
  const auto counts = s0.inputs.size() == 2 && s0.outputs.size() == 1 &&
                      s1.inputs.size() >= 2 && s1.outputs.size() == 1 &&
                      s2.inputs.size() >= 2 && s2.outputs.size() == 1 &&
                      s3.inputs.size() >= 2 && s3.outputs.size() == 1 &&
                      s4.inputs.size() == 4 && s4.outputs.size() == 2 &&
                      s5.inputs.size() >= 2 && s5.outputs.size() == 1 &&
                      s6.inputs.size() == 2 && s6.outputs.size() == 1 &&
                      s7.inputs.size() == 2 && s7.outputs.size() == 1 &&
                      s8.inputs.size() >= 2 && s8.outputs.size() == 1 &&
                      s9.inputs.size() >= 2 && s9.outputs.size() == 1 &&
                      s10.inputs.size() == 2 && s10.outputs.size() == 1 &&
                      s11.inputs.size() >= 2 && s11.outputs.size() == 1 &&
                      s12.inputs.size() == 2 && s12.outputs.size() == 1;
  if (!counts || !same_slice(s0.outputs[0], s1.inputs[0]) ||
      !same_slice(s0.outputs[0], s2.inputs[0]) ||
      !same_slice(s0.outputs[0], s3.inputs[0]) ||
      !same_slice(s1.outputs[0], s4.inputs[0]) ||
      !same_slice(s2.outputs[0], s4.inputs[1]) ||
      !same_slice(s0.inputs[0], s6.inputs[0]) ||
      !same_slice(s5.outputs[0], s6.inputs[1]) ||
      !same_slice(s6.outputs[0], s7.inputs[0]) ||
      !same_slice(s7.outputs[0], s8.inputs[0]) ||
      !same_slice(s7.outputs[0], s9.inputs[0]) ||
      !same_slice(s8.outputs[0], s10.inputs[0]) ||
      !same_slice(s9.outputs[0], s10.inputs[1]) ||
      !same_slice(s10.outputs[0], s11.inputs[0]) ||
      !same_slice(s6.outputs[0], s12.inputs[0]) ||
      !same_slice(s11.outputs[0], s12.inputs[1]))
    throw std::invalid_argument("M19.3 typed stage graph mismatch");

  const bool gpu = preparation.attention_provider.observation().kind ==
                   TransformerAttentionProviderKind::GpuResidentPaged;
  const auto &attention = preparation.attention_provider.observation();
  if ((!gpu && preparation.attention_input_d2h.size() != 3) ||
      (gpu && !preparation.attention_input_d2h.empty()) ||
      (!gpu &&
       (!same_device_range(preparation.attention_input_d2h[0],
                           preparation.attention_input_d2h[0].bridge().source,
                           s4.outputs[0]) ||
        !same_device_range(preparation.attention_input_d2h[1],
                           preparation.attention_input_d2h[1].bridge().source,
                           s4.outputs[1]) ||
        !same_device_range(preparation.attention_input_d2h[2],
                           preparation.attention_input_d2h[2].bridge().source,
                           s3.outputs[0]) ||
        !same_device_range(
            preparation.attention_output_h2d,
            preparation.attention_output_h2d.bridge().destination,
            s5.inputs[0]))) ||
      (gpu && !same_attention_device_output(preparation, s5.inputs[0])) ||
      (gpu && (!same_gpu_attention_input(
                   s4.outputs[0], attention.query_storage_identity,
                   attention.query_offset_bytes, attention.query_size_bytes) ||
               (!attention.candidate_is_page_resident &&
                (!same_gpu_attention_input(
                     s4.outputs[1], attention.candidate_key_storage_identity,
                     attention.candidate_key_offset_bytes,
                     attention.candidate_key_size_bytes) ||
                 !same_gpu_attention_input(
                     s3.outputs[0], attention.candidate_value_storage_identity,
                     attention.candidate_value_offset_bytes,
                     attention.candidate_value_size_bytes))))) ||
      (preparation.final_output_d2h &&
       !same_device_range(preparation.final_output_d2h,
                          preparation.final_output_d2h.bridge().source,
                          s12.outputs[0])))
    throw std::invalid_argument("M19.3 typed transfer edge mismatch");
}

struct DeclaredSequenceRoot {
  VulkanBufferSlice slice;
  std::string semantic_role;
};

// Reuse only a structure whose metadata and every current producer edge match.
// The linear edge check deliberately reads today's buffers: an address change
// alone is harmless, while a disconnected edge must undergo full validation.
bool matches_sequence_structure(
    const SingleGpuTransformerUnitPreparation &preparation,
    const SingleGpuTransformerSequenceStructure &structure) {
  if (structure.pre_attention_stages != preparation.pre_attention_stage_count ||
      structure.stages.size() != preparation.sequence.size())
    return false;
  for (std::size_t index = 0; index < structure.stages.size(); ++index) {
    const auto &stage = preparation.sequence[index];
    const auto &cached = structure.stages[index];
    if (!stage.dispatch || stage.semantic_role != cached.role ||
        stage.operation_offset != cached.operation_offset ||
        stage.external_input_roles != cached.roots)
      return false;
    const auto &observation = stage.dispatch.observation();
    if (observation.inputs.size() != cached.roots.size() ||
        observation.outputs.size() != cached.outputs)
      return false;
  }
  for (std::size_t index = 0; index < structure.stages.size(); ++index) {
    const auto &stage = preparation.sequence[index];
    const auto &cached = structure.stages[index];
    const auto &inputs = stage.dispatch.observation().inputs;
    for (std::size_t input = 0; input < inputs.size(); ++input) {
      if (!cached.roots[input].empty())
        continue;
      const auto &producer = cached.producers[input];
      using Kind = SingleGpuTransformerSequenceStructure::Operand::Kind;
      if (producer.kind == Kind::Attention) {
        if (!same_attention_device_output(preparation, inputs[input]))
          return false;
      } else {
        const auto &source =
            preparation.sequence[producer.stage].dispatch.observation();
        if (producer.kind == Kind::Output
                ? !contains_slice(source.outputs[producer.index], inputs[input])
                : !same_slice(source.inputs[producer.index], inputs[input]))
          return false;
      }
    }
  }
  return true;
}

std::vector<DeclaredSequenceRoot> validate_sequence_graph(
    SingleGpuTransformerUnitPreparation &preparation) {
  if (preparation.sequence.empty() ||
      preparation.pre_attention_stage_count == 0 ||
      preparation.pre_attention_stage_count >= preparation.sequence.size())
    throw std::invalid_argument(
        "common Vulkan sequence phase boundary is invalid");
  const bool reuse =
      preparation.sequence_structure &&
      matches_sequence_structure(preparation, *preparation.sequence_structure);
  auto structure =
      reuse ? nullptr
            : std::make_shared<SingleGpuTransformerSequenceStructure>();
  if (structure) {
    structure->pre_attention_stages = preparation.pre_attention_stage_count;
    structure->stages.reserve(preparation.sequence.size());
  }
  using Operand = SingleGpuTransformerSequenceStructure::Operand;
  std::vector<Operand> produced_operands, root_operands;
  std::vector<VulkanBufferSlice> produced;
  std::vector<DeclaredSequenceRoot> roots;
  std::vector<std::string> roles;
  std::vector<std::uint64_t> offsets;
  bool attention_output_consumed = false;
  for (std::size_t index = 0; index < preparation.sequence.size(); ++index) {
    const auto &stage = preparation.sequence[index];
    if (!reuse &&
        (stage.semantic_role.empty() || !stage.dispatch ||
         stage.external_input_roles.size() !=
             stage.dispatch.observation().inputs.size() ||
         std::find(roles.begin(), roles.end(), stage.semantic_role) != roles.end() ||
         std::find(offsets.begin(), offsets.end(), stage.operation_offset) !=
             offsets.end())) {
      std::fprintf(stderr,
                   "common Vulkan sequence stage invalid: index=%zu role=%s "
                   "dispatch=%d observed_inputs=%zu declared_roles=%zu "
                   "operation_offset=%llu duplicate_role=%d "
                   "duplicate_offset=%d\n",
                   index, stage.semantic_role.c_str(), stage.dispatch ? 1 : 0,
                   stage.dispatch ? stage.dispatch.observation().inputs.size()
                                  : std::size_t{0},
                   stage.external_input_roles.size(),
                   static_cast<unsigned long long>(stage.operation_offset),
                   std::find(roles.begin(), roles.end(), stage.semantic_role) !=
                           roles.end()
                       ? 1
                       : 0,
                   std::find(offsets.begin(), offsets.end(),
                             stage.operation_offset) != offsets.end()
                       ? 1
                       : 0);
      throw std::invalid_argument("common Vulkan sequence stage is invalid");
    }
    const auto &observation = stage.dispatch.observation();
    if (!reuse) {
      roles.push_back(stage.semantic_role);
      offsets.push_back(stage.operation_offset);
      structure->stages.push_back(
          {stage.semantic_role, stage.operation_offset,
           stage.external_input_roles, observation.outputs.size(),
           std::vector<Operand>(observation.inputs.size())});
    }
    for (std::size_t input = 0; input < observation.inputs.size(); ++input) {
      const auto &slice = observation.inputs[input];
      const auto &root_role = stage.external_input_roles[input];
      if (!root_role.empty()) {
        roots.push_back({slice, root_role});
        if (!reuse)
          root_operands.push_back({Operand::Kind::Root, index, input});
        continue;
      }
      const bool attention = index >= preparation.pre_attention_stage_count &&
                             same_attention_device_output(preparation, slice);
      if (!reuse) {
        const auto predecessor = std::find_if(
            produced.begin(), produced.end(),
            [&](const auto &output) { return contains_slice(output, slice); });
        const auto retained_root = std::find_if(
            roots.begin(), roots.end(), [&](const auto &root) {
              return same_slice(root.slice, slice);
            });
        auto &source = structure->stages.back().producers[input];
        if (predecessor != produced.end())
          source = produced_operands[predecessor - produced.begin()];
        else if (retained_root != roots.end())
          source = root_operands[retained_root - roots.begin()];
        else if (!attention)
          throw std::invalid_argument(
              "common Vulkan sequence input has no typed producer: stage=" +
              stage.semantic_role + " input=" + std::to_string(input) +
              " offset=" + std::to_string(slice.offset_bytes) +
              " bytes=" + std::to_string(slice.size_bytes));
      }
      attention_output_consumed = attention_output_consumed || attention;
    }
    if (reuse)
      continue;
    for (std::size_t output_index = 0;
         output_index < observation.outputs.size(); ++output_index) {
      const auto &output = observation.outputs[output_index];
      const auto prior = std::find_if(
          produced.begin(), produced.end(),
          [&](const auto &value) { return same_slice(value, output); });
      // Exact arena slices are generation-local values in this ordered
      // program. A later stage may publish a new value after the earlier one
      // has served its preceding consumers; subsequent inputs then bind the
      // latest producer. Partial aliases remain distinct and are rejected by
      // the physical-access dependency owner rather than inferred here.
      if (prior == produced.end()) {
        produced.push_back(output);
        produced_operands.push_back({Operand::Kind::Output, index, output_index});
      }
    }
  }
  for (const auto &transfer : preparation.attention_input_d2h) {
    const auto &source = transfer.bridge().source;
    const bool from_pre_stage = std::any_of(
        preparation.sequence.begin(),
        preparation.sequence.begin() + preparation.pre_attention_stage_count,
        [&](const auto &stage) {
          return std::any_of(
              stage.dispatch.observation().outputs.begin(),
              stage.dispatch.observation().outputs.end(),
              [&](const auto &output) {
                // A canonical input may gather several exact
                // subviews of an already produced tensor.
                return source.kind == PhysicalStorageKind::Device &&
                       transfer.device_buffer_identity() ==
                           output.buffer.storage_identity() &&
                       source.place == output.place &&
                       source.offset_bytes >= output.offset_bytes &&
                       source.offset_bytes - output.offset_bytes <=
                           output.size_bytes &&
                       source.size_bytes <=
                           output.size_bytes -
                               (source.offset_bytes - output.offset_bytes);
              });
        });
    if (!from_pre_stage)
      throw std::invalid_argument(
          "common Vulkan attention input is not a pre-stage output");
  }
  if (preparation.attention_provider.observation().kind ==
      TransformerAttentionProviderKind::GpuResidentPaged) {
    const auto &attention = preparation.attention_provider.observation();
    const auto produced_input = [&](std::uint64_t identity, std::size_t offset,
                                    std::size_t bytes) {
      for (const auto &stage :
           std::span(preparation.sequence)
               .first(preparation.pre_attention_stage_count))
        for (const auto &output : stage.dispatch.observation().outputs)
          if (same_gpu_attention_input(output, identity, offset, bytes))
            return true;
      return false;
    };
    if (!produced_input(attention.query_storage_identity,
                        attention.query_offset_bytes,
                        attention.query_size_bytes) ||
        (!attention.candidate_is_page_resident &&
         (!produced_input(attention.candidate_key_storage_identity,
                          attention.candidate_key_offset_bytes,
                          attention.candidate_key_size_bytes) ||
          !produced_input(attention.candidate_value_storage_identity,
                          attention.candidate_value_offset_bytes,
                          attention.candidate_value_size_bytes))))
      throw std::invalid_argument(
          "common Vulkan GPU attention input has no pre-stage producer");
  }
  if (!attention_output_consumed)
    throw std::invalid_argument(
        "common Vulkan attention output has no post-stage consumer");
  const auto &final_outputs =
      preparation.sequence.back().dispatch.observation().outputs;
  if (final_outputs.size() != 1 ||
      (preparation.final_output_d2h &&
       !same_device_range(preparation.final_output_d2h,
                          preparation.final_output_d2h.bridge().source,
                          final_outputs.front())))
    throw std::invalid_argument(
        "common Vulkan sequence final output is invalid");
  std::sort(
      roots.begin(), roots.end(), [](const auto &left, const auto &right) {
        return std::tuple(left.slice.buffer.storage_identity(),
                          left.slice.offset_bytes, left.slice.size_bytes) <
               std::tuple(right.slice.buffer.storage_identity(),
                          right.slice.offset_bytes, right.slice.size_bytes);
      });
  if (std::adjacent_find(roots.begin(), roots.end(),
                         [](const auto &left, const auto &right) {
                           return same_slice(left.slice, right.slice);
                         }) != roots.end())
    throw std::invalid_argument("common Vulkan sequence root is ambiguous");
  if (structure)
    preparation.sequence_structure = std::move(structure);
  record_execution_diagnostic_timing(
      reuse ? ExecutionDiagnosticStage::VulkanSequenceStructureReuse
            : ExecutionDiagnosticStage::VulkanSequenceStructureBuild,
      0);
  return roots;
}

void validate_sequence_root_providers(
    SingleGpuTransformerUnitPreparation &preparation,
    const std::vector<DeclaredSequenceRoot> &roots,
    const VulkanRuntime &runtime) {
  if (!preparation.root_manifest ||
      preparation.root_requirements.size() != roots.size() ||
      preparation.initial_h2d.size() + preparation.resident_roots.size() !=
          roots.size()) {
    std::fprintf(stderr,
                 "common Vulkan root provider count mismatch: roots=%zu "
                 "requirements=%zu initial_h2d=%zu residents=%zu "
                 "manifest=%d\n",
                 roots.size(), preparation.root_requirements.size(),
                 preparation.initial_h2d.size(),
                 preparation.resident_roots.size(),
                 preparation.root_manifest ? 1 : 0);
    for (std::size_t stage_index = 0; stage_index < preparation.sequence.size();
         ++stage_index) {
      const auto &stage = preparation.sequence[stage_index];
      std::fprintf(
          stderr,
          "  stage=%zu role=%s observed_inputs=%zu declared_roles=%zu\n",
          stage_index, stage.semantic_role.c_str(),
          stage.dispatch ? stage.dispatch.observation().inputs.size()
                         : std::size_t{0},
          stage.external_input_roles.size());
      for (std::size_t input = 0; input < stage.external_input_roles.size();
           ++input)
        if (!stage.external_input_roles[input].empty())
          std::fprintf(stderr, "    input=%zu root_role=%s\n", input,
                       stage.external_input_roles[input].c_str());
    }
    throw std::invalid_argument("common Vulkan root provider count mismatch");
  }
  const auto previous = preparation.sequence_structure;
  std::shared_ptr<SingleGpuTransformerSequenceStructure> updated;
  const auto remember = [&](auto member, std::size_t index,
                            std::size_t value, std::size_t count) {
    if (!updated && (previous.get()->*member).size() == count &&
        (previous.get()->*member)[index] == value)
      return;
    if (!updated)
      updated = std::make_shared<SingleGpuTransformerSequenceStructure>(*previous);
    auto &positions = updated.get()->*member;
    positions.resize(count);
    positions[index] = value;
  };
  std::vector<bool> declared(roots.size(), false);
  for (const auto &requirement : preparation.root_requirements) {
    if (!preparation.root_manifest.authorizes(requirement))
      throw std::invalid_argument("common Vulkan root requirement is foreign");
    const auto requirement_index = static_cast<std::size_t>(
        &requirement - preparation.root_requirements.data());
    const auto matches = [&](const auto &root) {
      const auto index = static_cast<std::size_t>(&root - roots.data());
      return !declared[index] &&
             requirement.authenticates_stage(root.slice, root.semantic_role,
                                             preparation.identity, runtime);
    };
    auto match = roots.end();
    if (requirement_index < previous->requirement_roots.size()) {
      const auto index = previous->requirement_roots[requirement_index];
      if (index < roots.size() && matches(roots[index]))
        match = roots.begin() + index;
    }
    if (match == roots.end())
      match = std::find_if(roots.begin(), roots.end(), matches);
    if (match == roots.end()) {
      const auto requirement_index = static_cast<std::size_t>(
          &requirement - preparation.root_requirements.data());
      const auto detail = requirement.diagnostic();
      std::fprintf(
          stderr,
          "common Vulkan root mismatch: requirement=%zu role=%s storage=%llu "
          "offset=%zu bytes=%zu kind=%u candidates=%zu\n",
          requirement_index, detail.semantic_role.c_str(),
          static_cast<unsigned long long>(detail.destination_storage_identity),
          detail.destination_offset_bytes, detail.destination_size_bytes,
          static_cast<unsigned>(detail.kind), roots.size());
      for (std::size_t index = 0; index < roots.size(); ++index)
        std::fprintf(stderr,
                     "  candidate=%zu role=%s storage=%llu offset=%zu "
                     "bytes=%zu declared=%d\n",
                     index, roots[index].semantic_role.c_str(),
                     static_cast<unsigned long long>(
                         roots[index].slice.buffer.storage_identity()),
                     roots[index].slice.offset_bytes,
                     roots[index].slice.size_bytes, declared[index] ? 1 : 0);
      throw std::invalid_argument(
          "common Vulkan root requirement mismatch at index " +
          std::to_string(requirement_index));
    }
    const auto index = static_cast<std::size_t>(&*match - roots.data());
    declared[index] = true;
    remember(&SingleGpuTransformerSequenceStructure::requirement_roots,
             requirement_index, index, roots.size());
  }
  std::vector<bool> supplied(preparation.root_requirements.size(), false);
  std::size_t provider_index = 0;
  const auto accept = [&](const auto &provider) {
    const auto matches = [&](const auto &requirement) {
      const auto index = static_cast<std::size_t>(
          &requirement - preparation.root_requirements.data());
      return !supplied[index] && requirement.accepts(provider);
    };
    auto match = preparation.root_requirements.end();
    if (provider_index < previous->provider_requirements.size()) {
      const auto index = previous->provider_requirements[provider_index];
      if (index < preparation.root_requirements.size() &&
          matches(preparation.root_requirements[index]))
        match = preparation.root_requirements.begin() + index;
    }
    if (match == preparation.root_requirements.end())
      match = std::find_if(preparation.root_requirements.begin(),
                          preparation.root_requirements.end(), matches);
    if (match == preparation.root_requirements.end())
      throw std::invalid_argument("common Vulkan root provider mismatch");
    const auto index = static_cast<std::size_t>(
        &*match - preparation.root_requirements.data());
    supplied[index] = true;
    remember(&SingleGpuTransformerSequenceStructure::provider_requirements,
             provider_index++, index, roots.size());
  };
  for (const auto &transfer : preparation.initial_h2d)
    accept(transfer);
  for (const auto &resident : preparation.resident_roots) {
    if (!resident || !resident.authenticates(preparation.identity, runtime))
      throw std::invalid_argument("common Vulkan resident root mismatch");
    accept(resident);
  }
  if (std::find(supplied.begin(), supplied.end(), false) != supplied.end())
    throw std::invalid_argument("common Vulkan root is unsatisfied");
  record_execution_diagnostic_timing(
      updated ? ExecutionDiagnosticStage::VulkanRootCorrespondenceBuild
              : ExecutionDiagnosticStage::VulkanRootCorrespondenceReuse, 0);
  if (updated)
    preparation.sequence_structure = std::move(updated);
}

} // namespace

SingleGpuTransformerUnitResources inspect_single_gpu_transformer_unit_resources(
    const SingleGpuTransformerUnitPreparation &preparation) {
  require_nonempty_transfers(preparation);
  if (!preparation.attention_provider)
    throw std::invalid_argument("M19.3 attention provider is absent");
  const auto &attention = preparation.attention_provider.observation();
  std::vector<const PreparedSingleGpuTransformerGemm *> stages;
  if (preparation.sequence.empty()) {
    stages = {&preparation.input_rmsnorm,
              &preparation.query_projection,
              &preparation.key_projection,
              &preparation.value_projection,
              &preparation.rope,
              &preparation.attention_output_projection,
              &preparation.first_residual,
              &preparation.post_attention_rmsnorm,
              &preparation.gate_projection,
              &preparation.up_projection,
              &preparation.silu_multiply,
              &preparation.down_projection,
              &preparation.final_residual};
    const std::array<const PreparedSingleGpuTransformerGemm *, 13> fixed{
        {stages[0], stages[1], stages[2], stages[3], stages[4], stages[5],
         stages[6], stages[7], stages[8], stages[9], stages[10], stages[11],
         stages[12]}};
    validate_stage_graph(preparation, fixed);
  } else {
    stages.reserve(preparation.sequence.size());
    for (const auto &stage : preparation.sequence)
      stages.push_back(&stage.dispatch);
  }
  for (const auto *stage : stages)
    if (!*stage)
      throw std::invalid_argument("M19.3 prepared dispatch is empty");
  if (!preparation.runtime)
    throw std::invalid_argument("M19.3 runtime is absent");

  SingleGpuTransformerUnitResources result;
  result.visible_pages = attention.visible_pages;
  result.tiles = attention.tiles;
  result.summaries = attention.summaries;
  result.reductions = attention.reductions;
  result.compute_dispatches = stages.size();
  result.transferred_roots = preparation.initial_h2d.size();
  std::vector<RetainedRange> device_ranges;
  std::vector<RetainedRange> host_ranges;
  for (const auto *stage : stages) {
    const auto &observation = stage->observation();
    result.physical_claims =
        checked_add(result.physical_claims, observation.physical_claims,
                    "M19.3 physical-claim count overflows");
    result.packed_members =
        checked_add(result.packed_members, observation.packed_members,
                    "M19.3 packed-member count overflows");
    result.descriptor_sets =
        checked_add(result.descriptor_sets,
                    observation.shared_fixed_descriptor_table
                        ? 0 : observation.descriptor_sets,
                    "M19.3 descriptor-set count overflows");
    result.descriptors =
        checked_add(result.descriptors,
                    observation.shared_fixed_descriptor_table
                        ? 0 : observation.descriptors,
                    "M19.3 descriptor count overflows");
    result.timestamp_query_pairs = checked_add(
        result.timestamp_query_pairs,
        static_cast<std::size_t>(observation.timestamp_query_reserved) +
            observation.additional_timestamp_query_pairs,
        "M19.3 timestamp-query count overflows");
    for (const auto &range : observation.inputs)
      retain_range(device_ranges, range.buffer.storage_identity(),
                   range.offset_bytes, range.size_bytes);
    for (const auto &range : observation.outputs)
      retain_range(device_ranges, range.buffer.storage_identity(),
                   range.offset_bytes, range.size_bytes);
  }
  result.command_buffers = stages.size();
  result.fences = stages.size();
  result.completion_routes = 1;
  result.attention_provider_groups = attention.runnable_groups;
  result.attention_provider_runnables = attention.runnables;
  result.attention_provider_completions = attention.completion_records;
  result.committed_page_h2d_transfers = attention.committed_page_h2d_transfers;
  result.committed_page_h2d_bytes = attention.committed_page_h2d_bytes;
  result.attention_clipped_page_bytes = attention.retained_committed_page_bytes;
  result.attention_workspace_bytes = attention.summary_workspace_bytes;

  const auto transfer_count =
      preparation.initial_h2d.size() + preparation.attention_input_d2h.size() +
      static_cast<std::size_t>(
          static_cast<bool>(preparation.attention_output_h2d)) +
      static_cast<std::size_t>(static_cast<bool>(preparation.final_output_d2h));
  result.prepared_transfers = transfer_count;
  result.transfer_completions = transfer_count;
  const auto retain_transfer = [&](const PreparedVulkanTransfer &transfer) {
    const auto &bridge = transfer.bridge();
    const auto retain_physical = [&](const PhysicalStorageRange &range) {
      auto &ranges = range.kind == PhysicalStorageKind::Device ? device_ranges
                                                               : host_ranges;
      const auto storage = range.kind == PhysicalStorageKind::Device
                               ? transfer.device_buffer_identity()
                               : range.storage_identity;
      retain_range(ranges, storage, range.offset_bytes, range.size_bytes);
    };
    retain_physical(bridge.source);
    retain_physical(bridge.destination);
    if (transfer.uses_staging())
      result.staging_bytes =
          checked_add(result.staging_bytes, bridge.source.size_bytes,
                      "M19.3 staging-byte count overflows");
  };
  for (const auto &transfer : preparation.initial_h2d)
    retain_transfer(transfer);
  for (const auto &transfer : preparation.attention_input_d2h)
    retain_transfer(transfer);
  if (preparation.attention_output_h2d)
    retain_transfer(preparation.attention_output_h2d);
  if (preparation.final_output_d2h)
    retain_transfer(preparation.final_output_d2h);
  result.retained_device_bytes = unique_range_bytes(std::move(device_ranges));
  result.retained_host_bytes = unique_range_bytes(std::move(host_ranges));
  result.retained_host_bytes = checked_add(
      result.retained_host_bytes, attention.retained_committed_page_bytes,
      "M19.3 retained host byte count overflows");
  result.retained_host_bytes =
      checked_add(result.retained_host_bytes, attention.summary_workspace_bytes,
                  "M19.3 retained host byte count overflows");
  return result;
}

PreparedSingleGpuTransformerUnit prepare_single_gpu_transformer_unit(
    SingleGpuTransformerUnitPreparation preparation,
    const SingleGpuTransformerUnitLimits &limits) {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::VulkanHostPreparation);
  struct RejectionGuard {
    SingleGpuTransformerUnitPreparation &preparation;
    bool active = true;
    ~RejectionGuard() {
      if (!active)
        return;
      for (auto *dispatch :
           {&preparation.input_rmsnorm, &preparation.query_projection,
            &preparation.key_projection, &preparation.value_projection,
            &preparation.rope, &preparation.attention_output_projection,
            &preparation.first_residual, &preparation.post_attention_rmsnorm,
            &preparation.gate_projection, &preparation.up_projection,
            &preparation.silu_multiply, &preparation.down_projection,
            &preparation.final_residual})
        if (*dispatch)
          dispatch->cancel_before_submission();
      for (auto &stage : preparation.sequence)
        if (stage.dispatch)
          stage.dispatch.cancel_before_submission();
      if (preparation.attention_provider)
        preparation.attention_provider.cancel();
    }
  } rejection_guard{preparation};
  const auto &identity = preparation.identity;
  const auto &geometry = preparation.geometry;
  if (!preparation.runtime || identity.request.value == 0 ||
      identity.job.value == 0 || !identity.unit.request_id.is_valid() ||
      identity.operation_begin == 0 || identity.request_epoch == 0 ||
      identity.transaction == 0 || identity.layer < 0 ||
      !preparation.completion_route)
    throw std::invalid_argument("invalid M19.3 identity or route");
  const auto rows = checked::try_narrow<int>(geometry.rows);
  const auto query_heads = checked::try_narrow<int>(geometry.query_heads);
  const auto kv_heads = checked::try_narrow<int>(geometry.kv_heads);
  const auto key_head_dimension =
      checked::try_narrow<int>(geometry.key_head_dimension);
  const auto value_head_dimension =
      checked::try_narrow<int>(geometry.value_head_dimension);
  const auto position_begin = checked::try_narrow<int>(geometry.position_begin);
  const auto position_end_size =
      checked::try_add(geometry.position_begin, geometry.rows);
  const auto position_end =
      position_end_size ? checked::try_narrow<int>(position_end_size.value())
                        : checked::Result<int>::failure();
  if (identity.unit.request_id.raw_id() != identity.request.value ||
      geometry.rows == 0 || geometry.hidden_width == 0 ||
      geometry.query_heads == 0 || geometry.kv_heads == 0 ||
      geometry.key_head_dimension == 0 || geometry.value_head_dimension == 0 ||
      geometry.ffn_width == 0 || geometry.rotary_dimension == 0 ||
      (geometry.rope_kind != SingleGpuRopeKind::SplitHalf &&
       geometry.rope_kind != SingleGpuRopeKind::InterleavedPair) ||
      (!geometry.latent_rotary_dimension &&
       geometry.rotary_dimension > geometry.key_head_dimension) ||
      (geometry.latent_rotary_dimension &&
       (geometry.latent_rotary_dimension != geometry.rotary_dimension ||
        geometry.kv_heads != 1 ||
        geometry.key_head_dimension != geometry.value_head_dimension)) ||
      geometry.rotary_dimension % 2 != 0 ||
      geometry.query_heads % geometry.kv_heads != 0 || !rows || !query_heads ||
      !kv_heads || !key_head_dimension || !value_head_dimension ||
      !position_begin || !position_end)
    throw std::invalid_argument("invalid M19.3 geometry");

  if (!preparation.attention_provider)
    throw std::invalid_argument("M19.3 attention provider is absent");
  const auto &attention = preparation.attention_provider.observation();
  validate_transformer_attention_provider_for_production(attention);
  if (attention.request != identity.request ||
      attention.transaction != identity.transaction ||
      attention.request_epoch != identity.request_epoch ||
      attention.layer != identity.layer ||
      attention.candidate_begin != position_begin.value() ||
      attention.candidate_end != position_end.value() ||
      attention.query_rows != rows.value() ||
      attention.query_heads != query_heads.value() ||
      attention.kv_heads != kv_heads.value() ||
      attention.key_head_dimension != key_head_dimension.value() ||
      attention.value_head_dimension != value_head_dimension.value() ||
      static_cast<std::size_t>(attention.latent_rotary_dimension) !=
          geometry.latent_rotary_dimension ||
      identity.attention_group.value == 0 ||
      attention.group_identity.value != identity.attention_group.value)
    throw std::invalid_argument("M19.3 production attention provider mismatch");
  require_nonempty_transfers(preparation);
  std::vector<const PreparedSingleGpuTransformerGemm *> stage_dispatches;
  if (preparation.sequence.empty()) {
    preparation.sequence_structure.reset();
    stage_dispatches = {&preparation.input_rmsnorm,
                        &preparation.query_projection,
                        &preparation.key_projection,
                        &preparation.value_projection,
                        &preparation.rope,
                        &preparation.attention_output_projection,
                        &preparation.first_residual,
                        &preparation.post_attention_rmsnorm,
                        &preparation.gate_projection,
                        &preparation.up_projection,
                        &preparation.silu_multiply,
                        &preparation.down_projection,
                        &preparation.final_residual};
    const std::array<const PreparedSingleGpuTransformerGemm *, 13> fixed{
        {stage_dispatches[0], stage_dispatches[1], stage_dispatches[2],
         stage_dispatches[3], stage_dispatches[4], stage_dispatches[5],
         stage_dispatches[6], stage_dispatches[7], stage_dispatches[8],
         stage_dispatches[9], stage_dispatches[10], stage_dispatches[11],
         stage_dispatches[12]}};
    validate_stage_graph(preparation, fixed);
    validate_initial_root_providers(preparation, fixed, *preparation.runtime);
  } else {
    stage_dispatches.reserve(preparation.sequence.size());
    for (const auto &stage : preparation.sequence)
      stage_dispatches.push_back(&stage.dispatch);
    const auto roots = validate_sequence_graph(preparation);
    validate_sequence_root_providers(preparation, roots, *preparation.runtime);
  }
  if (preparation.sequence.empty()) {
    const std::array<PreparedSingleGpuTransformerGemm *, 13> mutable_stages{
        &preparation.input_rmsnorm,
        &preparation.query_projection,
        &preparation.key_projection,
        &preparation.value_projection,
        &preparation.rope,
        &preparation.attention_output_projection,
        &preparation.first_residual,
        &preparation.post_attention_rmsnorm,
        &preparation.gate_projection,
        &preparation.up_projection,
        &preparation.silu_multiply,
        &preparation.down_projection,
        &preparation.final_residual};
    for (std::size_t index = 0; index < mutable_stages.size(); ++index)
      mutable_stages[index]->set_transformer_stage(
          transformer_stage_for_operation_offset(
              kStageOperationOffsets[index]));
  } else {
    for (auto &stage : preparation.sequence) {
      const auto diagnostic_stage =
          transformer_stage_for_operation_offset(stage.operation_offset);
      if (diagnostic_stage != VulkanTransformerStage::Unattributed)
        stage.dispatch.set_transformer_stage(diagnostic_stage);
    }
  }
  const auto resources =
      inspect_single_gpu_transformer_unit_resources(preparation);
  if (resources.timestamp_query_pairs >
      limits.resources.timestamp_query_pairs) {
    const auto print_stage = [](std::size_t index, std::uint64_t offset,
                                const PreparedSingleGpuTransformerGemm &stage) {
      const auto &observed = stage.observation();
      std::fprintf(stderr,
                   "M19 query overrun stage=%zu operation_offset=%llu "
                   "reserved=%u additional=%zu\n",
                   index, static_cast<unsigned long long>(offset),
                   observed.timestamp_query_reserved,
                   observed.additional_timestamp_query_pairs);
    };
    if (preparation.sequence.empty()) {
      const std::array fixed{
          &preparation.input_rmsnorm,
          &preparation.query_projection,
          &preparation.key_projection,
          &preparation.value_projection,
          &preparation.rope,
          &preparation.attention_output_projection,
          &preparation.first_residual,
          &preparation.post_attention_rmsnorm,
          &preparation.gate_projection,
          &preparation.up_projection,
          &preparation.silu_multiply,
          &preparation.down_projection,
          &preparation.final_residual};
      for (std::size_t index = 0; index < fixed.size(); ++index)
        print_stage(index, kStageOperationOffsets[index], *fixed[index]);
    } else {
      for (std::size_t index = 0; index < preparation.sequence.size(); ++index)
        print_stage(index, preparation.sequence[index].operation_offset,
                    preparation.sequence[index].dispatch);
    }
  }
  validate_single_gpu_transformer_unit_capacity(geometry, resources, limits);
  const bool gpu_attention =
      attention.kind == TransformerAttentionProviderKind::GpuResidentPaged;
  const auto prepared_transfer_count =
      preparation.initial_h2d.size() + preparation.attention_input_d2h.size() +
      static_cast<std::size_t>(
          static_cast<bool>(preparation.attention_output_h2d)) +
      static_cast<std::size_t>(static_cast<bool>(preparation.final_output_d2h));
  if (resources.compute_dispatches != stage_dispatches.size() ||
      resources.prepared_transfers != prepared_transfer_count ||
      resources.committed_page_h2d_transfers != 0 ||
      resources.committed_page_h2d_bytes != 0 ||
      static_cast<bool>(preparation.attention_output_h2d) == gpu_attention)
    throw std::invalid_argument("invalid M19.3 fixed resource accounting");

  std::vector<std::uint64_t> transfer_identities;
  transfer_identities.reserve(prepared_transfer_count);
  const auto retain_transfer_identity = [&](const PreparedVulkanTransfer &value,
                                            PhysicalBridgeKind kind) {
    validate_transfer(value, *preparation.runtime, kind);
    const auto storage_identity = value.device_buffer_identity();
    if (std::none_of(stage_dispatches.begin(), stage_dispatches.end(),
                     [storage_identity](const auto *dispatch) {
                       return dispatch->retains_storage(storage_identity);
                     }))
      throw std::invalid_argument(
          "M19.3 transfer does not bind a retained stage buffer: operation=" +
          std::to_string(value.operation_identity()) +
          " storage=" + std::to_string(storage_identity));
    transfer_identities.push_back(value.operation_identity());
  };
  for (const auto &transfer : preparation.initial_h2d)
    retain_transfer_identity(transfer, PhysicalBridgeKind::HostToDevice);
  for (const auto &transfer : preparation.attention_input_d2h)
    retain_transfer_identity(transfer, PhysicalBridgeKind::DeviceToHost);
  if (preparation.attention_output_h2d)
    retain_transfer_identity(preparation.attention_output_h2d,
                             PhysicalBridgeKind::HostToDevice);
  if (preparation.final_output_d2h)
    retain_transfer_identity(preparation.final_output_d2h,
                             PhysicalBridgeKind::DeviceToHost);
  std::sort(transfer_identities.begin(), transfer_identities.end());
  if (std::adjacent_find(transfer_identities.begin(),
                         transfer_identities.end()) !=
      transfer_identities.end())
    throw std::invalid_argument("M19.3 transfer identity collision");

  std::size_t input_index = 0;
  // Each semantic input must be covered exactly once in order. A split query
  // uses several transfers; gaps, overlap, excess and wrong storage still fail
  // before command acquisition. This is independent of architecture/layout.
  const auto require_attention_destination = [&](std::uint64_t storage_identity,
                                                 std::size_t offset_bytes,
                                                 std::size_t size_bytes) {
    std::size_t covered = 0;
    while (covered < size_bytes) {
      if (input_index >= preparation.attention_input_d2h.size())
        throw std::invalid_argument(
            "M19.3 attention input bridge is incomplete");
      const auto &destination =
          preparation.attention_input_d2h[input_index++].bridge().destination;
      if (destination.storage_identity != storage_identity ||
          destination.offset_bytes < offset_bytes ||
          destination.offset_bytes - offset_bytes != covered ||
          destination.size_bytes == 0 ||
          destination.size_bytes > size_bytes - covered)
        throw std::invalid_argument("M19.3 attention input bridge mismatch");
      covered += destination.size_bytes;
    }
  };
  if (!gpu_attention) {
    require_attention_destination(attention.query_storage_identity,
                                  attention.query_offset_bytes,
                                  attention.query_size_bytes);
    if (!attention.candidate_is_page_resident) {
      require_attention_destination(attention.candidate_key_storage_identity,
                                    attention.candidate_key_offset_bytes,
                                    attention.candidate_key_size_bytes);
      require_attention_destination(attention.candidate_value_storage_identity,
                                    attention.candidate_value_offset_bytes,
                                    attention.candidate_value_size_bytes);
    }
  }
  if (input_index != preparation.attention_input_d2h.size())
    throw std::invalid_argument(
        "M19.3 attention input bridge has excess ranges");

  for (std::size_t index = 0; index < stage_dispatches.size(); ++index) {
    const auto offset = preparation.sequence.empty()
                            ? kStageOperationOffsets[index]
                            : preparation.sequence[index].operation_offset;
    const auto operation = identity.operation_begin + offset;
    if (operation < identity.operation_begin)
      throw std::overflow_error("M19.3 operation identity overflow");
    const auto kernel =
        preparation.sequence.empty()
            ? (index == 4 &&
                       geometry.rope_kind == SingleGpuRopeKind::InterleavedPair
                   ? VulkanKernelId::Float32InterleavedRope
                   : kStageKernels[index])
            : preparation.sequence[index].kernel;
    validate_dispatch(*stage_dispatches[index], kernel, identity,
                      *preparation.runtime, operation);
  }
  if (preparation.sequence.empty()) {
    const auto &rope_correlation = preparation.rope.record().correlation;
    if (rope_correlation.packed_rows != geometry.rows ||
        rope_correlation.logical_range_begin != geometry.position_begin ||
        rope_correlation.logical_range_end != position_end_size.value())
      throw std::invalid_argument("M19.3 RoPE logical mapping mismatch");
  }
  if (!gpu_attention) {
    const auto &attention_bridge =
        preparation.attention_output_h2d.bridge().source;
    if (attention_bridge.storage_identity !=
            attention.output_storage_identity ||
        attention_bridge.offset_bytes != attention.output_offset_bytes ||
        attention_bridge.size_bytes != attention.output_size_bytes)
      throw std::invalid_argument("M19.3 attention output bridge mismatch");
  }

  const auto &final_outputs =
      preparation.sequence.empty()
          ? preparation.final_residual.observation().outputs
          : preparation.sequence.back().dispatch.observation().outputs;
  if (final_outputs.size() != 1 || !preparation.output_storage_generation ||
      preparation.output_semantic_role.empty() ||
      !preparation.output_representation_revision)
    throw std::invalid_argument("M19.3 completed output authority is absent");
  auto output_impl = std::make_shared<SingleGpuResidentRootAuthority::Impl>();
  output_impl->kind = SingleGpuResidentRootKind::PredecessorOutput;
  output_impl->destination = final_outputs.front();
  output_impl->runtime_identity = preparation.runtime->runtime_identity();
  output_impl->semantic_role = preparation.output_semantic_role;
  output_impl->representation_revision =
      preparation.output_representation_revision;
  output_impl->primary_owner = preparation.runtime;
  output_impl->request = identity.request;
  output_impl->unit = identity.unit;
  const auto final_operation_offset =
      preparation.sequence.empty()
          ? std::uint64_t{13}
          : preparation.sequence.back().operation_offset;
  const auto final_operation =
      checked::try_add(identity.operation_begin, final_operation_offset);
  if (!final_operation)
    throw std::overflow_error("common Vulkan final operation overflows");
  output_impl->operation_identity = final_operation.value();
  output_impl->request_epoch = identity.request_epoch;
  output_impl->generation = preparation.output_storage_generation;

  if (preparation.sequence.empty()) {
    for (auto *dispatch :
         {&preparation.attention_output_projection, &preparation.first_residual,
          &preparation.post_attention_rmsnorm, &preparation.gate_projection,
          &preparation.up_projection, &preparation.silu_multiply,
          &preparation.down_projection, &preparation.final_residual})
      dispatch->suspend_execution_authority();
  } else {
    for (std::size_t index = preparation.pre_attention_stage_count;
         index < preparation.sequence.size(); ++index)
      preparation.sequence[index].dispatch.suspend_execution_authority();
  }

  auto impl = std::make_unique<PreparedSingleGpuTransformerUnit::Impl>();
  impl->identity = identity;
  impl->sequence_structure = std::move(preparation.sequence_structure);
  impl->runtime = preparation.runtime;
  impl->initial_h2d = std::move(preparation.initial_h2d);
  impl->root_manifest = std::move(preparation.root_manifest);
  impl->root_requirements = std::move(preparation.root_requirements);
  impl->resident_roots = std::move(preparation.resident_roots);
  if (preparation.sequence.empty()) {
    impl->dispatches.reserve(13);
    for (auto *dispatch :
         {&preparation.input_rmsnorm, &preparation.query_projection,
          &preparation.key_projection, &preparation.value_projection,
          &preparation.rope, &preparation.attention_output_projection,
          &preparation.first_residual, &preparation.post_attention_rmsnorm,
          &preparation.gate_projection, &preparation.up_projection,
          &preparation.silu_multiply, &preparation.down_projection,
          &preparation.final_residual})
      impl->dispatches.emplace_back(std::move(*dispatch));
    impl->pre_attention_dispatches = 5;
  } else {
    impl->dispatches.reserve(preparation.sequence.size());
    for (auto &stage : preparation.sequence)
      impl->dispatches.emplace_back(std::move(stage.dispatch));
    impl->pre_attention_dispatches = preparation.pre_attention_stage_count;
  }
  impl->attention_input_d2h = std::move(preparation.attention_input_d2h);
  impl->dispatch_scratch.reserve(impl->dispatches.size());
  impl->transfer_scratch.reserve(impl->attention_input_d2h.size());
  impl->attention_provider = std::move(preparation.attention_provider);
  impl->compiled_prefill_parameters =
      std::move(preparation.compiled_prefill_parameters);
  impl->compiled_prefill_command =
      std::move(preparation.compiled_prefill_command);
  // The attention provider owns its composed command count. Encoded KV can
  // require more handles than the ordinary copy-plus-attention pair, including
  // when a local Transformer unit is one segment of a multi-GPU execution.
  const auto attention_commands =
      impl->attention_provider
          ? impl->attention_provider
                .gpu_transformer_composition_command_count()
          : std::size_t{0};
  const auto command_capacity = checked::try_add(
      impl->dispatches.size(), std::max(std::size_t{2}, attention_commands));
  if (!command_capacity)
    throw std::overflow_error("Transformer command scratch extent overflows");
  impl->command_scratch.reserve(command_capacity.value());
  impl->attention_output_h2d = std::move(preparation.attention_output_h2d);
  impl->final_output_d2h = std::move(preparation.final_output_d2h);
  impl->completion_route = std::move(preparation.completion_route);
  impl->output_root = SingleGpuResidentRootAuthority(std::move(output_impl));
  rejection_guard.active = false;
  return PreparedSingleGpuTransformerUnit(std::move(impl));
}

PreparedSingleGpuTransformerUnit::PreparedSingleGpuTransformerUnit() noexcept =
    default;
PreparedSingleGpuTransformerUnit::PreparedSingleGpuTransformerUnit(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
PreparedSingleGpuTransformerUnit::PreparedSingleGpuTransformerUnit(
    PreparedSingleGpuTransformerUnit &&) noexcept = default;
PreparedSingleGpuTransformerUnit &PreparedSingleGpuTransformerUnit::operator=(
    PreparedSingleGpuTransformerUnit &&other) noexcept {
  if (impl_)
    unit_invariant_fault();
  impl_ = std::move(other.impl_);
  return *this;
}
PreparedSingleGpuTransformerUnit::~PreparedSingleGpuTransformerUnit() {
  if (impl_)
    unit_invariant_fault();
}
PreparedSingleGpuTransformerUnit::operator bool() const noexcept {
  return impl_ != nullptr;
}

std::shared_ptr<const SingleGpuTransformerSequenceStructure>
PreparedSingleGpuTransformerUnit::sequence_structure() const noexcept {
  return impl_ ? impl_->sequence_structure : nullptr;
}

// Lower an already validated unit into the retained CPU boundary inventory.
// No root, attention policy or dispatch sequence is reconstructed here.
PreparedSingleGpuTransformerUnit::RetainedCpuBridge
PreparedSingleGpuTransformerUnit::release_retained_cpu_bridge() {
  if (!impl_ || !impl_->initial_h2d.empty() || impl_->final_output_d2h ||
      impl_->attention_input_d2h.empty() || !impl_->attention_output_h2d ||
      !impl_->attention_provider ||
      impl_->attention_provider.observation().kind !=
          TransformerAttentionProviderKind::CpuResidentM9M17 ||
      !impl_->pre_attention_dispatches ||
      impl_->pre_attention_dispatches >= impl_->dispatches.size())
    throw std::invalid_argument("unit has no retained CPU bridge composition");
  RetainedCpuBridge bridge(std::move(impl_));
  auto &unit = *bridge.unit_;
  bridge.inputs.reserve(unit.attention_input_d2h.size());
  bridge.outputs.reserve(1);
  for (auto &transfer : unit.attention_input_d2h)
    bridge.inputs.push_back(
        RetainedVulkanTransferProgram::from_prepared(std::move(transfer)));
  bridge.outputs.push_back(RetainedVulkanTransferProgram::from_prepared(
      std::move(unit.attention_output_h2d)));
  unit.attention_input_d2h.clear();
  bridge.provider = std::move(unit.attention_provider);
  for (auto &dispatch :
       std::span(unit.dispatches).subspan(unit.pre_attention_dispatches))
    dispatch.resume_execution_authority_for_secondary_recording();
  return bridge;
}

PreparedSingleGpuTransformerUnit::RetainedCpuBridge::RetainedCpuBridge(
    std::unique_ptr<Impl> unit) noexcept
    : unit_(std::move(unit)) {}
PreparedSingleGpuTransformerUnit::RetainedCpuBridge::RetainedCpuBridge(
    RetainedCpuBridge &&) noexcept = default;
PreparedSingleGpuTransformerUnit::RetainedCpuBridge::~RetainedCpuBridge() =
    default;

std::span<PreparedSingleGpuTransformerGemm>
PreparedSingleGpuTransformerUnit::RetainedCpuBridge::pre_attention_phase() {
  if (!unit_)
    throw std::logic_error("retained CPU unit has no sequence");
  return std::span(unit_->dispatches).first(unit_->pre_attention_dispatches);
}
std::span<PreparedSingleGpuTransformerGemm>
PreparedSingleGpuTransformerUnit::RetainedCpuBridge::post_attention_phase() {
  if (!unit_)
    throw std::logic_error("retained CPU unit has no sequence");
  return std::span(unit_->dispatches).subspan(unit_->pre_attention_dispatches);
}

SingleGpuResidentRootAuthority
PreparedSingleGpuTransformerUnit::planned_output_root_for_evaluation()
    const noexcept {
  if (!impl_ || !impl_->output_root)
    unit_invariant_fault();
  return impl_->output_root;
}

void SingleGpuTransformerUnitAuthority::prepare(
    PreparedSingleGpuTransformerUnit prepared) noexcept {
  std::lock_guard lock(mutex_);
  if (!prepared || prepared_ || snapshot_.executing)
    unit_invariant_fault();
  prepared_ = std::move(prepared);
  attention_cancel_intent_ =
      prepared_.impl_->attention_provider.gpu_cancel_intent();
  snapshot_.prepared = true;
}

void SingleGpuTransformerUnitAuthority::form_prepared_physical_layer(
    std::span<SingleGpuTransformerUnitAuthority *> authorities,
    std::vector<PreparedSingleGpuTransformerGemm *> &dispatch_scratch,
    SingleGpuPostAttentionQuantizedBatchScratch &quantized_scratch) noexcept {
  if (authorities.size() < 2 ||
      dispatch_scratch.capacity() < authorities.size())
    unit_invariant_fault();
  const auto stage_begin =
      authorities.front()->prepared_.impl_->pre_attention_dispatches;
  const auto stage_end =
      authorities.front()->prepared_.impl_->dispatches.size();
  for (auto *authority : authorities)
    if (!authority || !authority->prepared_ ||
        authority->prepared_.impl_->pre_attention_dispatches != stage_begin ||
        authority->prepared_.impl_->dispatches.size() != stage_end)
      unit_invariant_fault();
  for (std::size_t stage = 0; stage < stage_end; ++stage) {
    dispatch_scratch.clear();
    for (auto *authority : authorities)
      dispatch_scratch.push_back(
          &authority->prepared_.impl_->dispatches[stage]);
    if (stage >= stage_begin &&
        PreparedSingleGpuTransformerGemm::has_quantized_batch_candidates(
            dispatch_scratch)) {
      PreparedSingleGpuTransformerGemm::form_quantized_batch(
          dispatch_scratch, quantized_scratch);
      ++quantized_scratch.formed_batches;
      quantized_scratch.formed_logical_operations += dispatch_scratch.size();
    } else {
      (void)PreparedSingleGpuTransformerGemm::try_form_direct_batch(
          dispatch_scratch, stage >= stage_begin);
    }
  }
}

bool SingleGpuTransformerUnitAuthority::form_prepared_evaluation_attention(
    std::span<SingleGpuTransformerUnitAuthority *> authorities) noexcept {
  if (authorities.empty())
    return false;
  for (auto *authority : authorities) {
    if (!authority || !authority->prepared_)
      return false;
    auto &impl = *authority->prepared_.impl_;
    if (!impl.compiled_prefill_parameters.is_valid())
      continue;
    std::array<PreparedTransformerAttentionProvider *, 1> provider{
        &impl.attention_provider};
    if (!PreparedTransformerAttentionProvider::try_form_gpu_decode_cohort(
            provider, &impl.compiled_prefill_attention,
            &impl.compiled_prefill_parameters))
      return false;
  }
  return true;
}

bool SingleGpuTransformerUnitAuthority::submit_prepared_evaluation(
    std::span<SingleGpuTransformerUnitAuthority *> authorities,
    const std::shared_ptr<SingleGpuTransformerEvaluationCommandScratch>
        &evaluation_command,
    bool observe_first_layer, bool compiled_attention_preformed,
    std::size_t cohort_width,
    PreparedSingleGpuFloat32Dispatch ingress) noexcept {
  const auto diagnostic_started = execution_diagnostic_timing_enabled()
                                      ? execution_diagnostic_now_nanoseconds()
                                      : 0;
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::VulkanPreAttention);
  if (authorities.empty())
    return false;
  if (cohort_width && (cohort_width < 2 ||
                       authorities.size() % cohort_width != 0))
    return false;
  if (!evaluation_command || !evaluation_command->impl_ ||
      evaluation_command->impl_->submitted ||
      evaluation_command->impl_->ingress)
    unit_invariant_fault();

  std::vector<PreparedSingleGpuTransformerGemm::TransformerLayerComposition>
      layers;
  layers.reserve(authorities.size());
  std::shared_ptr<VulkanRuntime> runtime;
  for (std::size_t index = 0; index < authorities.size(); ++index) {
    auto *authority = authorities[index];
    if (!authority ||
        std::find(authorities.begin(), authorities.begin() + index,
                  authority) != authorities.begin() + index)
      unit_invariant_fault();
    std::lock_guard lock(authority->mutex_);
    if (!authority->prepared_ || authority->snapshot_.executing ||
        authority->snapshot_.attention_pending ||
        authority->snapshot_.attention_settled)
      unit_invariant_fault();
    auto &impl = *authority->prepared_.impl_;
    if (!impl.initial_h2d.empty() || !impl.attention_input_d2h.empty() ||
        impl.attention_output_h2d || impl.final_output_d2h ||
        impl.dispatches.empty() || !impl.runtime ||
        impl.attention_provider.observation().kind !=
            TransformerAttentionProviderKind::GpuResidentPaged)
      return false;
    if (!runtime)
      runtime = impl.runtime;
    else if (runtime != impl.runtime)
      return false;
    layers.push_back({impl.dispatches, impl.pre_attention_dispatches,
                      &impl.attention_provider,
                      impl.compiled_prefill_parameters.is_valid(),
                      index >= (cohort_width ? cohort_width : 1) ||
                          observe_first_layer});
  }

  // All compiled readers in a pipelined evaluation are formed before its
  // first GPU submit. A later layer cannot then fail this eligibility check
  // after earlier commands have already consumed one-shot KV grants.
  if (!compiled_attention_preformed &&
      !form_prepared_evaluation_attention(authorities))
    return false;

  // Keep the exact unsubmitted producer with the primary that will execute
  // it, rather than with a temporary backend preparation frame.
  evaluation_command->impl_->ingress = std::move(ingress);
  for (auto *authority : authorities) {
    std::lock_guard lock(authority->mutex_);
    authority->snapshot_.prepared = false;
    authority->snapshot_.executing = true;
  }
  VulkanQueueSubmissionIdentity submission;
  const auto diagnostic_ready =
      diagnostic_started ? execution_diagnostic_now_nanoseconds() : 0;
  if (!PreparedSingleGpuTransformerGemm::try_submit_transformer_evaluation(
          layers, runtime, evaluation_command->impl_->command_scratch,
          submission, evaluation_command.get(), cohort_width, false,
          evaluation_command->impl_->ingress
              ? &evaluation_command->impl_->ingress
              : nullptr)) {
    evaluation_command->impl_->ingress = {};
    for (auto *authority : authorities) {
      std::lock_guard lock(authority->mutex_);
      authority->snapshot_.prepared = true;
      authority->snapshot_.executing = false;
    }
    return false;
  }
  if (diagnostic_started) {
    const auto submitted = execution_diagnostic_now_nanoseconds();
    if (submitted - diagnostic_started >= 10'000'000)
      execution_diagnostic_trace(stderr,
                   "diagnostic_evaluation_owner route=prefill runtime=%llu "
                   "sequence=%llu members=%zu begin_ns=%llu ready_ns=%llu "
                   "submitted_ns=%llu\n",
                   static_cast<unsigned long long>(runtime->runtime_identity()),
                   static_cast<unsigned long long>(
                       submission.diagnostic_sequence()),
                   authorities.size(),
                   static_cast<unsigned long long>(diagnostic_started),
                   static_cast<unsigned long long>(diagnostic_ready),
                   static_cast<unsigned long long>(submitted));
  }

  for (std::size_t index = 0; index < authorities.size(); ++index) {
    auto *authority = authorities[index];
    auto &impl = *authority->prepared_.impl_;
    impl.gpu_composed_layer_submission = submission;
    impl.gpu_composed_layer_submitted = true;
    impl.gpu_composed_layer_replayed = true;
    if (index == 0)
      impl.gpu_composed_evaluation_command = evaluation_command;
    std::lock_guard lock(authority->mutex_);
    if (!authority->snapshot_.executing ||
        authority->snapshot_.attention_pending)
      unit_invariant_fault();
    authority->snapshot_.prepared = true;
    authority->snapshot_.executing = false;
    authority->snapshot_.attention_admitting = false;
    authority->snapshot_.attention_pending = true;
    authority->snapshot_.gpu_composed_layer_pending = true;
  }
  return true;
}

void SingleGpuTransformerUnitAuthority::
    recycle_prepared_evaluation_command() noexcept {
  std::shared_ptr<SingleGpuTransformerEvaluationCommandScratch> command;
  std::shared_ptr<VulkanRuntime> runtime;
  VulkanQueueSubmissionIdentity submission;
  {
    std::lock_guard lock(mutex_);
    if (!prepared_ || !prepared_.impl_->gpu_composed_layer_submitted ||
        !prepared_.impl_->gpu_composed_evaluation_command)
      unit_invariant_fault();
    auto &impl = *prepared_.impl_;
    command = impl.gpu_composed_evaluation_command;
    runtime = impl.runtime;
    submission = impl.gpu_composed_layer_submission;
  }
  // Later commands are already queued when the oldest bounded generation
  // retires. Their queue prefix covers this command, while the layer's semantic
  // publication remains with the normal ordered completion path.
  VulkanQueueCompletionAuthority completed;
  try {
    completed = runtime->wait_for_queue_submission(
        submission, ExecutionDiagnosticFenceRole::TransformerUnit, 1, 1);
    if (!completed.covers(submission))
      unit_invariant_fault();
  } catch (...) {
    unit_invariant_fault();
  }
  std::lock_guard lock(mutex_);
  if (!prepared_ ||
      prepared_.impl_->gpu_composed_evaluation_command != command ||
      !command->impl_->submitted ||
      command->impl_->submission.diagnostic_sequence() !=
          submission.diagnostic_sequence())
    unit_invariant_fault();
  command->impl_->settle(completed);
  prepared_.impl_->gpu_composed_evaluation_command.reset();
}

bool SingleGpuTransformerUnitAuthority::
    submit_prepared_decode_cohort_evaluation(
        std::span<SingleGpuTransformerUnitAuthority *> authorities,
        std::size_t request_count,
        const SingleGpuPostAttentionQuantizedBatchScratch
            *post_attention_scratch,
        PreparedSingleGpuFloat32Dispatch *embedding,
        PreparedSingleGpuFloat32Dispatch *final_norm,
        PreparedSingleGpuTransformerGemm *final_projection,
        PreparedSingleGpuFloat32Dispatch *softcap,
        PreparedSingleGpuFloat32Dispatch *argmax,
        const std::shared_ptr<SingleGpuTransformerRetainedDecodeCommands>
            &retained_commands,
        const TensorHandle &decode_parameters,
        std::span<PreparedSingleGpuTransformerGemm> decode_prefix,
        const VulkanBufferSlice *compiled_root_packet,
        std::span<const std::byte>
            compiled_root_addresses,
        std::span<const VulkanBufferSlice> attention_parameter_roots,
        std::span<PreparedSingleGpuFloat32Dispatch> sampling) noexcept {
  const auto diagnostic_started = execution_diagnostic_timing_enabled()
                                      ? execution_diagnostic_now_nanoseconds()
                                      : 0;
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::VulkanPreAttention);
  if (request_count == 0 || request_count > 32 || authorities.empty() ||
      authorities.size() % request_count != 0) {
    std::fprintf(stderr,
                 "decode cohort submission rejected: invalid cardinality\n");
    return false;
  }

  if (!retained_commands || !retained_commands->impl_ ||
      retained_commands->impl_->layers != authorities.size() / request_count)
    unit_invariant_fault();
  if (static_cast<bool>(compiled_root_packet) !=
      !compiled_root_addresses.empty())
    unit_invariant_fault();

  if (!attention_parameter_roots.empty() &&
      (!compiled_root_packet || attention_parameter_roots.size() !=
                                    authorities.size() / request_count))
    unit_invariant_fault();

  std::vector<PreparedSingleGpuTransformerGemm::TransformerLayerComposition>
      layers;
  layers.reserve(authorities.size());
  std::shared_ptr<VulkanRuntime> runtime;
  {
    ExecutionDiagnosticTimingScope assembly(
        ExecutionDiagnosticStage::VulkanDecodeMemberAssembly);
    for (std::size_t index = 0; index < authorities.size(); ++index) {
      auto *authority = authorities[index];
      if (!authority ||
          std::find(authorities.begin(), authorities.begin() + index,
                    authority) != authorities.begin() + index)
        unit_invariant_fault();
      std::lock_guard lock(authority->mutex_);
      if (!authority->prepared_ || authority->snapshot_.executing ||
          authority->snapshot_.attention_pending ||
          authority->snapshot_.attention_settled)
        unit_invariant_fault();
      auto &impl = *authority->prepared_.impl_;
      if (!impl.initial_h2d.empty() || !impl.attention_input_d2h.empty() ||
          impl.attention_output_h2d || impl.final_output_d2h ||
          impl.dispatches.empty() || !impl.runtime ||
          impl.attention_provider.observation().kind !=
              TransformerAttentionProviderKind::GpuResidentPaged) {
        std::fprintf(stderr,
                     "decode cohort submission rejected: incompatible unit\n");
        return false;
      }
      if (!runtime)
        runtime = impl.runtime;
      else if (runtime != impl.runtime) {
        std::fprintf(stderr,
                     "decode cohort submission rejected: runtime mismatch\n");
        return false;
      }
      layers.push_back({impl.dispatches, impl.pre_attention_dispatches,
                        &impl.attention_provider});
    }
  }

  std::vector<PreparedTransformerAttentionProvider *> providers;
  providers.reserve(request_count);
  std::vector<PreparedSingleGpuTransformerGemm *> stage_members;
  stage_members.reserve(request_count);
  for (std::size_t begin = 0; begin < layers.size(); begin += request_count) {
    const auto pre_attention_dispatches =
        layers[begin].pre_attention_dispatches;
    const auto stage_count = layers[begin].dispatches.size();
    for (std::size_t member = 1; member < request_count; ++member)
      if (layers[begin + member].pre_attention_dispatches !=
              pre_attention_dispatches ||
          layers[begin + member].dispatches.size() != stage_count)
        unit_invariant_fault();
    // The finished decode shape owns one direct command for every compatible
    // same-stage request cohort. Quantized projections retain their canonical
    // owner until a cohort-exclusive converted-input bank is supplied.
    {
      ExecutionDiagnosticTimingScope assembly(
          ExecutionDiagnosticStage::VulkanDecodeGemmAssembly);
      for (std::size_t stage = 0; stage < stage_count; ++stage) {
        stage_members.clear();
        for (std::size_t member = 0; member < request_count; ++member)
          stage_members.push_back(&layers[begin + member].dispatches[stage]);
        const bool pre_attention = stage < pre_attention_dispatches;
        if (pre_attention &&
            PreparedSingleGpuTransformerGemm::try_form_direct_batch(stage_members,
                                                                    false))
          continue;
        const auto preformed_direct = stage_members.front()->impl_->direct_batch;
        if (preformed_direct &&
            std::all_of(stage_members.begin(), stage_members.end(),
                        [&](const auto *member) {
                          return member->impl_->direct_batch ==
                                     preformed_direct &&
                                 member->impl_->direct_batch_member_active;
                        })) {
          // Direct complete-M post stages keep their generation-pinned physical
          // command active while logical units are assembled. Resume updates
          // only the logical composition state when that physical authority is
          // already active.
          if (!pre_attention)
            stage_members.front()->resume_execution_authority();
          continue;
        }
        const auto preformed_quantized =
            stage_members.front()->impl_->quantized_batch;
        if (pre_attention && preformed_quantized &&
            std::all_of(stage_members.begin(), stage_members.end(),
                        [&](const auto *member) {
                          return member->impl_->quantized_batch ==
                                     preformed_quantized &&
                                 member->impl_->quantized_batch_member_active;
                        }))
          continue;

        // Pre-attention quantized stages are active when the graph is assembled;
        // post-attention stages are already suspended at their semantic
        // boundary. Move only the former into deferred state before selecting
        // one complete-M physical dispatch, then resume that shared dispatch for
        // recording into the evaluation command.
        if (pre_attention)
          for (auto *stage_member : stage_members)
            stage_member->suspend_execution_authority();
        const bool formed_quantized =
            post_attention_scratch &&
            PreparedSingleGpuTransformerGemm::has_quantized_batch_candidates(
                stage_members);
        if (formed_quantized) {
          PreparedSingleGpuTransformerGemm::form_quantized_batch(
              stage_members, *post_attention_scratch);
          if (pre_attention)
            stage_members.front()
                ->resume_execution_authority_for_secondary_recording();
        } else if (pre_attention) {
          for (auto *stage_member : stage_members)
            stage_member->resume_execution_authority_for_secondary_recording();
        } else {
          (void)PreparedSingleGpuTransformerGemm::try_form_direct_batch(
              stage_members, true);
        }
      }
    }
    {
      ExecutionDiagnosticTimingScope assembly(
          ExecutionDiagnosticStage::VulkanDecodeAttentionAssembly);
      providers.clear();
      for (std::size_t member = 0; member < request_count; ++member)
        providers.push_back(layers[begin + member].attention_provider);
      bool compiled_built = false;
      bool compiled_reused = false;
      bool compiled_candidate_write = false;
      const auto physical_layer = begin / request_count;
      const auto previous_attention_binding =
          retained_commands->impl_->compiled_attention[physical_layer].primary_binding();
      const auto formed_decode_cohort =
          PreparedTransformerAttentionProvider::try_form_gpu_decode_cohort(
              providers,
              &retained_commands->impl_->compiled_attention[physical_layer],
              &decode_parameters, &compiled_built, &compiled_reused,
              &compiled_candidate_write, 0, nullptr,
              attention_parameter_roots.empty()
                  ? nullptr : &attention_parameter_roots[physical_layer]);
      if (!formed_decode_cohort) {
        std::fprintf(
            stderr, "decode cohort submission rejected: attention composition\n");
        return false;
      }
      // A shared secondary can stay identical while this invocation's root
      // publication changes. Rebuild only that enclosing primary in either case.
      if (previous_attention_binding !=
          retained_commands->impl_->compiled_attention[physical_layer].primary_binding())
        retained_commands->impl_->whole_evaluation_recorded = false;
      if (compiled_built || compiled_reused) {
        retained_commands->impl_
            ->compiled_attention_writes_candidate[physical_layer] =
            compiled_candidate_write;
        runtime->instrumentation()
            .transformer_compiled_decode_attention_build_count.fetch_add(
                compiled_built ? 1 : 0, std::memory_order_relaxed);
        runtime->instrumentation()
            .transformer_compiled_decode_attention_reuse_count.fetch_add(
                compiled_reused ? 1 : 0, std::memory_order_relaxed);
        runtime->instrumentation()
            .transformer_compiled_decode_kv_write_build_count.fetch_add(
                compiled_built && compiled_candidate_write ? 1 : 0,
                std::memory_order_relaxed);
        runtime->instrumentation()
            .transformer_compiled_decode_kv_write_reuse_count.fetch_add(
                compiled_reused && compiled_candidate_write ? 1 : 0,
                std::memory_order_relaxed);
      }
    }
  }

  for (auto *authority : authorities) {
    std::lock_guard lock(authority->mutex_);
    authority->snapshot_.prepared = false;
    authority->snapshot_.executing = true;
  }
  VulkanQueueSubmissionIdentity submission;
  const auto diagnostic_ready =
      diagnostic_started ? execution_diagnostic_now_nanoseconds() : 0;
  if (!PreparedSingleGpuTransformerGemm::try_submit_transformer_evaluation(
          layers, runtime, retained_commands->impl_->command_scratch,
          submission, nullptr, request_count, true, embedding, final_norm,
          final_projection, softcap, argmax, retained_commands.get(),
          decode_prefix, compiled_root_addresses, sampling)) {
    for (auto *authority : authorities) {
      std::lock_guard lock(authority->mutex_);
      authority->snapshot_.prepared = true;
      authority->snapshot_.executing = false;
    }
    std::fprintf(stderr,
                 "decode cohort submission rejected: composed evaluation\n");
    return false;
  }
  if (diagnostic_started) {
    const auto submitted = execution_diagnostic_now_nanoseconds();
    if (submitted - diagnostic_started >= 10'000'000)
      execution_diagnostic_trace(stderr,
                   "diagnostic_evaluation_owner route=decode runtime=%llu "
                   "sequence=%llu members=%zu begin_ns=%llu ready_ns=%llu "
                   "submitted_ns=%llu\n",
                   static_cast<unsigned long long>(runtime->runtime_identity()),
                   static_cast<unsigned long long>(
                       submission.diagnostic_sequence()),
                   authorities.size(),
                   static_cast<unsigned long long>(diagnostic_started),
                   static_cast<unsigned long long>(diagnostic_ready),
                   static_cast<unsigned long long>(submitted));
  }

  for (std::size_t index = 0; index < authorities.size(); ++index) {
    auto *authority = authorities[index];
    auto &impl = *authority->prepared_.impl_;
    impl.gpu_composed_layer_submission = submission;
    impl.gpu_composed_layer_submitted = true;
    impl.gpu_composed_layer_replayed = true;
    if (index == 0)
      impl.gpu_composed_retained_decode_commands = retained_commands;
    std::lock_guard lock(authority->mutex_);
    if (!authority->snapshot_.executing ||
        authority->snapshot_.attention_pending)
      unit_invariant_fault();
    authority->snapshot_.prepared = true;
    authority->snapshot_.executing = false;
    authority->snapshot_.attention_admitting = false;
    authority->snapshot_.attention_pending = true;
    authority->snapshot_.gpu_composed_layer_pending = true;
  }
  return true;
}

void SingleGpuTransformerUnitAuthority::
    settle_prepared_decode_cohort_evaluation(
        std::span<SingleGpuTransformerUnitAuthority *> authorities,
        std::span<const VulkanQueueCompletionAuthority> completions) noexcept {
  if (authorities.empty() || authorities.size() != completions.size())
    unit_invariant_fault();
  for (std::size_t index = 0; index < authorities.size(); ++index) {
    if (!authorities[index])
      unit_invariant_fault();
    authorities[index]->settle_prepared_evaluation_attention_covered(
        completions[index]);
  }

  settle_prepared_evaluation_post(authorities);
}

void SingleGpuTransformerUnitAuthority::
    admit_prepared_evaluation_attention() noexcept {
  PreparedTransformerAttentionProvider *provider = nullptr;
  {
    std::lock_guard lock(mutex_);
    if (!prepared_ || !snapshot_.prepared || snapshot_.executing ||
        !snapshot_.attention_pending || snapshot_.attention_settled ||
        !snapshot_.gpu_composed_layer_pending)
      unit_invariant_fault();
    provider = &prepared_.impl_->attention_provider;
  }
  provider->admit_submitted_gpu_transformer_composition();
}

void SingleGpuTransformerUnitAuthority::
    settle_prepared_evaluation_attention_covered(
        const VulkanQueueCompletionAuthority &covering_completion) noexcept {
  settle_attention_covered_impl(covering_completion);
}

VulkanQueueCompletionAuthority
SingleGpuTransformerUnitAuthority::gpu_composed_layer_completion()
    const noexcept {
  std::lock_guard lock(mutex_);
  if (!prepared_ || !snapshot_.attention_settled ||
      !snapshot_.gpu_composed_layer_pending)
    unit_invariant_fault();
  return prepared_.impl_->attention_provider
      .gpu_transformer_composition_completion();
}

void SingleGpuTransformerUnitAuthority::
    cancel_and_drain_prepared_evaluation_attention() noexcept {
  // Evaluation commands are already submitted. Cancellation retires their
  // completion and providers; it must not enter the fresh post executor.
  std::array<SingleGpuTransformerUnitAuthority *, 1> authorities{this};
  request_cancel_at_attention_boundary();
  bool covering_completion_only = false;
  {
    std::lock_guard lock(mutex_);
    if (!prepared_)
      unit_invariant_fault();
    covering_completion_only = prepared_.impl_->attention_provider.observation()
                                   .covering_completion_only;
  }
  if (covering_completion_only) {
    settle_attention_direct_impl();
    settle_prepared_evaluation_post(authorities);
    const auto after = snapshot();
    if (after.prepared || after.attention_pending || after.attention_settled ||
        after.gpu_composed_layer_pending)
      unit_invariant_fault();
    return;
  }
  admit_prepared_evaluation_attention();
  settle_attention();
  if (!snapshot().attention_settled)
    unit_invariant_fault();
  settle_prepared_evaluation_post(authorities);
  const auto after = snapshot();
  if (after.prepared || after.attention_pending || after.attention_settled ||
      after.gpu_composed_layer_pending)
    unit_invariant_fault();
}

void SingleGpuTransformerUnitAuthority::
    cancel_and_drain_prepared_evaluation_attention_covered(
        const VulkanQueueCompletionAuthority &covering_completion) noexcept {
  // Evaluation commands are already submitted. Cancellation retires their
  // completion and providers; it must not enter the fresh post executor.
  std::array<SingleGpuTransformerUnitAuthority *, 1> authorities{this};
  request_cancel_at_attention_boundary();
  settle_prepared_evaluation_attention_covered(covering_completion);
  if (!snapshot().attention_settled)
    unit_invariant_fault();
  settle_prepared_evaluation_post(authorities);
  const auto after = snapshot();
  if (after.prepared || after.attention_pending || after.attention_settled ||
      after.gpu_composed_layer_pending)
    unit_invariant_fault();
}

void SingleGpuTransformerUnitAuthority::settle_attention() noexcept {
  settle_attention_impl(nullptr);
}

void SingleGpuTransformerUnitAuthority::settle_attention(
    CpuCompletionRecord completion) noexcept {
  settle_attention_impl(&completion);
}

void SingleGpuTransformerUnitAuthority::settle_attention_impl(
    const CpuCompletionRecord *completion) noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CpuAttentionContinuation);
  PreparedSingleGpuTransformerUnit local;
  {
    std::lock_guard lock(mutex_);
    if (!prepared_ || snapshot_.executing || snapshot_.attention_admitting ||
        !snapshot_.attention_pending || snapshot_.attention_settled)
      unit_invariant_fault();
    local = std::move(prepared_);
    snapshot_.attention_pending = false;
    snapshot_.attention_waiting = true;
  }
  if (completion)
    local.impl_->attention_provider.settle(*completion);
  else
    local.impl_->attention_provider.settle();
  // Every admitted evaluation already owns its post commands. Keep the
  // submitted owner through completion; retained result retirement applies
  // cancellation without discarding any still-referenced command resources.
  {
    std::lock_guard lock(mutex_);
    snapshot_.attention_waiting = false;
    if (prepared_)
      unit_invariant_fault();
    prepared_ = std::move(local);
    snapshot_.attention_settled = true;
  }
}

void SingleGpuTransformerUnitAuthority::settle_attention_covered_impl(
    const VulkanQueueCompletionAuthority &covering_completion) noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CpuAttentionContinuation);
  PreparedSingleGpuTransformerUnit local;
  {
    std::lock_guard lock(mutex_);
    if (!covering_completion || !prepared_ || snapshot_.executing ||
        snapshot_.attention_admitting || !snapshot_.attention_pending ||
        snapshot_.attention_settled || !snapshot_.gpu_composed_layer_pending)
      unit_invariant_fault();
    local = std::move(prepared_);
    snapshot_.attention_pending = false;
    snapshot_.attention_waiting = true;
  }
  local.impl_->attention_provider.settle_gpu_transformer_composition_covered(
      covering_completion);
  {
    std::lock_guard lock(mutex_);
    if (prepared_)
      unit_invariant_fault();
    prepared_ = std::move(local);
    snapshot_.attention_waiting = false;
    snapshot_.attention_settled = true;
  }
}

// A cancellation can arrive before the aggregate observer publishes the
// shared completion. Covering-only providers wait that already-submitted
// fence here instead of requiring a permanently prepared CPU Runnable.
void SingleGpuTransformerUnitAuthority::
    settle_attention_direct_impl() noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CpuAttentionContinuation);
  PreparedSingleGpuTransformerUnit local;
  {
    std::lock_guard lock(mutex_);
    if (!prepared_ || snapshot_.executing || snapshot_.attention_admitting ||
        !snapshot_.attention_pending || snapshot_.attention_settled ||
        !snapshot_.gpu_composed_layer_pending ||
        !prepared_.impl_->attention_provider.observation()
             .covering_completion_only)
      unit_invariant_fault();
    local = std::move(prepared_);
    snapshot_.attention_pending = false;
    snapshot_.attention_waiting = true;
  }
  local.impl_->attention_provider.settle_gpu_transformer_composition_direct();
  {
    std::lock_guard lock(mutex_);
    if (prepared_)
      unit_invariant_fault();
    prepared_ = std::move(local);
    snapshot_.attention_waiting = false;
    snapshot_.attention_settled = true;
  }
}

bool SingleGpuTransformerUnitAuthority::settle_gpu_composed_layer() noexcept {
  auto &impl = *prepared_.impl_;
  if (!impl.gpu_composed_layer_submitted)
    return false;
  // Separate already-observed completion retirement from provider teardown
  // and prepared-command destruction. Queue-idle attribution must not call
  // all host work after the GPU timestamp a fence wait.
  const bool trace = execution_diagnostic_timing_enabled();
  const auto started = trace ? execution_diagnostic_now_nanoseconds() : 0;
  const auto trace_request = impl.identity.request.value;
  const auto trace_layer = impl.identity.layer;
  const auto completion =
      impl.attention_provider.gpu_transformer_composition_completion();
  PreparedSingleGpuTransformerGemm::complete_transformer_layer(
      impl.dispatches, completion, impl.gpu_composed_layer_submission,
      impl.gpu_composed_layer_replayed);
  if (impl.gpu_composed_evaluation_command) {
    auto &scratch = *impl.gpu_composed_evaluation_command->impl_;
    scratch.settle(completion);
  }
  if (impl.gpu_composed_retained_decode_commands) {
    auto &retained = *impl.gpu_composed_retained_decode_commands->impl_;
    if (!retained.submitted || !completion.covers(retained.submission))
      unit_invariant_fault();
    retained.resources->mark_body_settled();
    if (retained.separate_prefix)
      retained.resources->mark_prefix_settled();
    retained.submission = {};
    retained.submitted = false;
  }

  bool cancel = false;
  {
    std::lock_guard lock(mutex_);
    cancel = snapshot_.cancellation_requested;
  }
  if (cancel) {
    impl.attention_provider.cancel();
    prepared_.impl_.reset();
    std::lock_guard lock(mutex_);
    snapshot_.prepared = false;
    snapshot_.executing = false;
    snapshot_.gpu_composed_layer_pending = false;
    snapshot_.post_gpu_execution_authority_active = false;
    snapshot_.cancellation_requested = false;
    ++snapshot_.cancelled_at_attention_boundary;
    return true;
  }

  const auto retired = trace ? execution_diagnostic_now_nanoseconds() : 0;
  impl.attention_provider.publish_and_acknowledge();
  const auto acknowledged = trace ? execution_diagnostic_now_nanoseconds() : 0;
  auto route = impl.completion_route;
  const SingleGpuTransformerUnitCompletion unit_completion{
      impl.identity.request,         impl.identity.transaction,
      impl.identity.layer,           impl.identity.unit,
      impl.identity.operation_begin, impl.identity.request_epoch};
  if (!impl.output_root)
    unit_invariant_fault();
  auto output_root = std::move(impl.output_root);
  prepared_.impl_.reset();
  const auto destroyed = trace ? execution_diagnostic_now_nanoseconds() : 0;
  {
    std::lock_guard lock(mutex_);
    if (!snapshot_.executing)
      unit_invariant_fault();
    snapshot_.prepared = false;
    snapshot_.executing = false;
    snapshot_.gpu_composed_layer_pending = false;
    snapshot_.post_gpu_execution_authority_active = false;
    completed_output_root_ = std::move(output_root);
    ++snapshot_.completed;
  }
  route->deliver(unit_completion);
  if (trace)
    execution_diagnostic_trace(stderr,
                 "diagnostic_composed_settlement request=%llu layer=%d "
                 "begin_ns=%llu retired_ns=%llu acknowledged_ns=%llu "
                 "destroyed_ns=%llu end_ns=%llu\n",
                 static_cast<unsigned long long>(trace_request), trace_layer,
                 static_cast<unsigned long long>(started),
                 static_cast<unsigned long long>(retired),
                 static_cast<unsigned long long>(acknowledged),
                 static_cast<unsigned long long>(destroyed),
                 static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
  return true;
}

// Claim every settled member before releasing any output. Cancellation keeps
// the existing authority mutex and publication semantics in both callers.
void SingleGpuTransformerUnitAuthority::claim_post_attention_batch(
    std::span<SingleGpuTransformerUnitAuthority *> authorities) noexcept {
  if (authorities.empty())
    unit_invariant_fault();

  for (std::size_t index = 0; index < authorities.size(); ++index) {
    auto *authority = authorities[index];
    if (!authority ||
        std::find(authorities.begin(), authorities.begin() + index,
                  authority) != authorities.begin() + index)
      unit_invariant_fault();
    std::lock_guard lock(authority->mutex_);
    if (!authority->prepared_ || authority->snapshot_.executing ||
        authority->snapshot_.attention_admitting ||
        authority->snapshot_.attention_pending ||
        !authority->snapshot_.attention_settled)
      unit_invariant_fault();
  }

  for (auto *authority : authorities) {
    std::lock_guard lock(authority->mutex_);
    authority->snapshot_.attention_settled = false;
    if (!authority->snapshot_.cancellation_requested)
      authority->snapshot_.executing = true;
  }
}

void SingleGpuTransformerUnitAuthority::settle_prepared_evaluation_post(
    std::span<SingleGpuTransformerUnitAuthority *> authorities) noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::VulkanPostAttention);
  claim_post_attention_batch(authorities);
  for (auto *authority : authorities)
    if (!authority->settle_gpu_composed_layer())
      unit_invariant_fault();
}

SingleGpuResidentRootAuthority
SingleGpuTransformerUnitAuthority::take_output_resident_root(
    VulkanBufferSlice destination, std::uint64_t storage_generation,
    std::string semantic_role, std::uint32_t representation_revision) {
  std::lock_guard lock(mutex_);
  if (!completed_output_root_)
    throw std::invalid_argument("completed M19.3 output authority is absent");
  const auto actual = completed_output_root_.destination();
  if (actual.buffer.storage_identity() !=
          destination.buffer.storage_identity() ||
      actual.offset_bytes != destination.offset_bytes ||
      actual.size_bytes != destination.size_bytes ||
      completed_output_root_.impl_->generation != storage_generation ||
      completed_output_root_.semantic_role() != semantic_role ||
      completed_output_root_.representation_revision() !=
          representation_revision)
    throw std::invalid_argument(
        "invalid completed M19.3 output authority: same_storage=" +
        std::to_string(actual.buffer.storage_identity() ==
                       destination.buffer.storage_identity()) +
        " expected_offset=" + std::to_string(destination.offset_bytes) +
        " actual_offset=" + std::to_string(actual.offset_bytes) +
        " expected_bytes=" + std::to_string(destination.size_bytes) +
        " actual_bytes=" + std::to_string(actual.size_bytes) +
        " expected_generation=" + std::to_string(storage_generation) +
        " actual_generation=" +
        std::to_string(completed_output_root_.impl_->generation) +
        " expected_role=" + semantic_role + " actual_role=" +
        completed_output_root_.semantic_role() +
        " expected_revision=" +
        std::to_string(representation_revision) + " actual_revision=" +
        std::to_string(completed_output_root_.representation_revision()));
  return std::move(completed_output_root_);
}

// Intent publication does not consume the prepared unit or its covering fence.
// A caller holding a broader execution lease must not wait for post retirement
// before making this boundary cancellation visible to that same post.
bool SingleGpuTransformerUnitAuthority::
    try_request_cancel_at_attention_boundary() noexcept {
  std::lock_guard lock(mutex_);
  if (snapshot_.executing ||
      (!snapshot_.attention_admitting && !snapshot_.attention_pending &&
       !snapshot_.attention_waiting && !snapshot_.attention_settled) ||
      ((!snapshot_.attention_waiting && !snapshot_.attention_admitting) &&
       !prepared_) ||
      snapshot_.cancellation_requested)
    return false;
  snapshot_.cancellation_requested = true;
  if (attention_cancel_intent_)
    attention_cancel_intent_->store(true, std::memory_order_release);
  return true;
}

void SingleGpuTransformerUnitAuthority::
    request_cancel_at_attention_boundary() noexcept {
  if (!try_request_cancel_at_attention_boundary())
    unit_invariant_fault();
}

void SingleGpuTransformerUnitAuthority::cancel_before_execution() noexcept {
  PreparedSingleGpuTransformerUnit local;
  {
    std::lock_guard lock(mutex_);
    if (!prepared_ || snapshot_.executing)
      unit_invariant_fault();
    local = std::move(prepared_);
    snapshot_.prepared = false;
  }
  auto &impl = *local.impl_;
  for (auto &transfer : impl.initial_h2d)
    cancel_transfer(transfer);
  for (auto &dispatch : impl.dispatches)
    cancel_dispatch(dispatch);
  for (auto &transfer : impl.attention_input_d2h)
    cancel_transfer(transfer);
  impl.attention_provider.cancel();
  if (impl.attention_output_h2d)
    cancel_transfer(impl.attention_output_h2d);
  if (impl.final_output_d2h)
    cancel_transfer(impl.final_output_d2h);
  local.impl_.reset();
  std::lock_guard lock(mutex_);
  ++snapshot_.cancelled_before_execution;
}

SingleGpuTransformerUnitSnapshot
SingleGpuTransformerUnitAuthority::snapshot() const noexcept {
  std::lock_guard lock(mutex_);
  return snapshot_;
}

} // namespace vulformer

#endif
