#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "tensor_handle.hpp"
#include "vulkan_runtime.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include "core/source_location.hpp"
#include <span>
#include <vector>

namespace vulformer {

enum class PreparedVulkanTransferState {
  Unsubmitted,
  Submitted,
  CancellationRequested,
  Publishing,
  Completed,
  Cancelled,
  CompletionTaken,
  Acknowledged,
};

enum class PreparedVulkanTransferOutcome { Success, Cancelled };

// Independent copies own their command/fence. Batch and covering-command
// members retain staging/publication authority but borrow physical execution.
enum class PreparedVulkanPhysicalBinding {
  Independent,
  // A prepared copy command in a batch whose last member owns the only fence.
  // The complete batch is submitted and settled as one ordered queue prefix.
  BatchedCommandMember,
  ContiguousBatchMember,
  CoveringCommandMember,
};

enum class VulkanTransferTestFault {
  None,
  AdmittedSubmission,
  WrongRuntimeCompletion,
  Completion,
  Publication,
  ImpossibleState,
};

struct VulkanTransferTestControl {
  void (*before_submit_transition)(void *) noexcept = nullptr;
  void (*after_submit)(void *) noexcept = nullptr;
  void (*before_publication_transition)(void *) noexcept = nullptr;
  void (*after_publication_transition)(void *) noexcept = nullptr;
  void (*while_mapping)(void *,
                        std::unique_lock<std::mutex> &) noexcept = nullptr;
  void *context = nullptr;
  VulkanTransferTestFault fault = VulkanTransferTestFault::None;
};

// Observes actual physical staging maps without changing logical-member test
// controls or adding a production counter to the transfer hot path.
struct PreparedVulkanContiguousBatchTestControl {
  void (*after_staging_map)(void *) noexcept = nullptr;
  void (*after_staging_unmap)(void *) noexcept = nullptr;
  void *context = nullptr;
};

struct PreparedVulkanTransferRequest {
  PhysicalBridgeTransfer bridge;
  std::shared_ptr<TensorStorage> source_storage;
  std::shared_ptr<TensorStorage> destination_storage;
  std::uint64_t semantic_identity = 0;
  std::uint64_t operation_identity = 0;
  VulkanTransferTestControl *test_control = nullptr;
  // An optional preallocated coherent slice lets a higher physical owner
  // share one staging allocation without changing this transfer lifecycle.
  std::shared_ptr<TensorStorage> staging_storage;
  std::size_t staging_offset_bytes = 0;
  PreparedVulkanPhysicalBinding physical_binding =
      PreparedVulkanPhysicalBinding::Independent;
  // Nonzero only for deferred members that may share one command after their
  // common dependency boundary has settled.
  std::uint64_t physical_dependency_epoch = 0;
  // This explicit semantic marker is false for ordinary activations and true
  // only when a transfer would carry a committed CPU KV page.
  bool committed_kv_page = false;
};

struct PreparedVulkanContiguousBatchResources;

// Owns one reusable physical command/fence candidate for an immutable exact
// transfer cohort; logical transfer members never own independent candidates.
class PreparedVulkanTransferBatchCandidate final {
public:
  PreparedVulkanTransferBatchCandidate() = default;
  PreparedVulkanTransferBatchCandidate(
      const PreparedVulkanTransferBatchCandidate &) = delete;
  PreparedVulkanTransferBatchCandidate &
  operator=(const PreparedVulkanTransferBatchCandidate &) = delete;
  PreparedVulkanTransferBatchCandidate(
      PreparedVulkanTransferBatchCandidate &&) noexcept = default;
  PreparedVulkanTransferBatchCandidate &
  operator=(PreparedVulkanTransferBatchCandidate &&) noexcept = default;

  static PreparedVulkanTransferBatchCandidate
  prepare(std::shared_ptr<VulkanRuntime> runtime, std::size_t maximum_regions);
  // Preallocates only host-write/flush metadata for a mapped destination;
  // direct batches own no copy command buffer or fence.
  static PreparedVulkanTransferBatchCandidate
  prepare_mapped(std::shared_ptr<VulkanRuntime> runtime,
                 std::size_t maximum_regions);

  // Returns whether a physical batch used this slot, then restores its exact
  // preallocated resources for a later cohort after all logical owners retire.
  bool recycle() noexcept;

private:
  explicit PreparedVulkanTransferBatchCandidate(
      std::shared_ptr<PreparedVulkanContiguousBatchResources>
          resources) noexcept;
  std::shared_ptr<PreparedVulkanContiguousBatchResources> resources_;

  friend class PreparedVulkanTransfer;
};

struct VulkanTransferLiveOwnership {
  std::size_t prepared_resources = 0;
  std::size_t completion_authorities = 0;
};

// Reports the one physical copy retained for several logical host deliveries.
struct PreparedVulkanContiguousBatchObservation {
  std::uint64_t batch_identity = 0;
  std::uint64_t device_buffer_identity = 0;
  std::uint64_t staging_buffer_identity = 0;
  std::size_t device_offset_bytes = 0;
  std::size_t staging_offset_bytes = 0;
  std::size_t transfer_bytes = 0;
  std::size_t payload_bytes = 0;
  std::size_t padding_bytes = 0;
  std::size_t logical_segments = 0;
  std::size_t copy_regions = 0;
  std::size_t fences = 0;
  std::size_t flush_ranges = 0;
  std::uint64_t direct_write_nanoseconds = 0;
  std::uint64_t flush_nanoseconds = 0;
  bool mapped_device_local = false;

  bool
  operator==(const PreparedVulkanContiguousBatchObservation &) const = default;
};

PhysicalStorageRange
make_exact_physical_storage_range(const TensorHandle &handle,
                                  std::size_t relative_offset_bytes,
                                  std::size_t size_bytes);

class PreparedVulkanTransfer;

class VulkanTransferCompletion {
public:
  struct Resources;

  VulkanTransferCompletion() = default;
  VulkanTransferCompletion(const VulkanTransferCompletion &) = delete;
  VulkanTransferCompletion &
  operator=(const VulkanTransferCompletion &) = delete;
  VulkanTransferCompletion(VulkanTransferCompletion &&other) noexcept;
  VulkanTransferCompletion &
  operator=(VulkanTransferCompletion &&other) noexcept;
  ~VulkanTransferCompletion();

  explicit operator bool() const noexcept;
  std::uint64_t semantic_identity() const noexcept;
  std::uint64_t operation_identity() const noexcept;
  std::size_t size_bytes() const noexcept;
  void acknowledge() noexcept;

private:
  friend class PreparedVulkanTransfer;
  explicit VulkanTransferCompletion(
      std::shared_ptr<Resources> resources) noexcept;
  std::shared_ptr<Resources> resources_;
};

class PreparedVulkanTransferCancellation {
public:
  PreparedVulkanTransferCancellation() = default;
  explicit operator bool() const noexcept;
  void request_cancel() noexcept;

private:
  explicit PreparedVulkanTransferCancellation(
      std::shared_ptr<VulkanTransferCompletion::Resources> resources) noexcept;
  std::shared_ptr<VulkanTransferCompletion::Resources> resources_;
  friend class PreparedVulkanTransfer;
};

// Returns both logical transfer disposition and the queue prefix proven by
// the fence that settled the submitted physical copy batch.
struct PreparedVulkanTransferBatchCompletion {
  PreparedVulkanTransferOutcome outcome =
      PreparedVulkanTransferOutcome::Success;
  VulkanQueueCompletionAuthority queue_completion;
};

class PreparedVulkanTransfer {
public:
  PreparedVulkanTransfer() = default;
  PreparedVulkanTransfer(const PreparedVulkanTransfer &) = delete;
  PreparedVulkanTransfer &operator=(const PreparedVulkanTransfer &) = delete;
  PreparedVulkanTransfer(PreparedVulkanTransfer &&other) noexcept;
  PreparedVulkanTransfer &operator=(PreparedVulkanTransfer &&other) noexcept;
  ~PreparedVulkanTransfer();

  static PreparedVulkanTransfer
  prepare(PreparedVulkanTransferRequest request,
          vulformer::SourceLocation origin = vulformer::SourceLocation::current());

  // Device-local endpoints stage even when the selected memory type happens
  // to be host visible. Explicit mapped endpoints may copy directly instead.
  static bool requires_private_staging(TensorMemoryKind device_kind,
                                       bool supplied_staging) noexcept;

  // Probes the exact standalone coherent staging buffer prepared for an
  // unprovided transfer staging owner.
  static VulkanBufferAllocationRequirement
  staging_allocation_requirement(const VulkanRuntime &runtime,
                                 std::size_t bytes, bool host_to_device);

  // Replaces adjacent logical copy commands with one exact pre-admission copy
  // while preserving each transfer's publication and cancellation authority.
  static PreparedVulkanContiguousBatchObservation bind_contiguous_batch(
      std::span<PreparedVulkanTransfer *> transfers,
      const TensorHandle &device_block, const TensorHandle &staging_block,
      std::uint64_t batch_identity,
      PreparedVulkanContiguousBatchTestControl *test_control = nullptr);

  // Binds only the immutable selected members into one physical multi-region
  // copy; omitted peers retain their independent logical transfer authority.
  static PreparedVulkanContiguousBatchObservation bind_exact_batch(
      std::span<PreparedVulkanTransfer *> transfers,
      PreparedVulkanTransferBatchCandidate &candidate,
      std::uint64_t batch_identity,
      PreparedVulkanContiguousBatchTestControl *test_control = nullptr);

  explicit operator bool() const noexcept;
  PreparedVulkanTransferState state() const noexcept;
  bool uses_staging() const noexcept;
  const PhysicalBridgeTransfer &bridge() const noexcept;
  std::uint64_t semantic_identity() const noexcept;
  std::uint64_t operation_identity() const noexcept;
  std::uint64_t runtime_identity() const noexcept;
  std::uint64_t device_buffer_identity() const noexcept;
  std::uint64_t staging_buffer_identity() const noexcept;
  std::size_t staging_offset_bytes() const noexcept;
  std::size_t staging_size_bytes() const noexcept;
  std::optional<PreparedVulkanContiguousBatchObservation>
  contiguous_batch_observation() const noexcept;
  Place device() const noexcept;
  std::shared_ptr<const TensorStorage> source_storage() const noexcept;
  std::shared_ptr<const TensorStorage> destination_storage() const noexcept;
  PreparedVulkanTransferCancellation cancellation_authority() const noexcept;
  void request_cancel() noexcept;
  // Called during preparation, before the batch can submit. All other members
  // retain their commands but need no private fence.
  void reserve_batch_completion_fence();
  PreparedVulkanTransferOutcome execute() noexcept;
  static PreparedVulkanTransferOutcome
  submit_batch(std::span<PreparedVulkanTransfer *> transfers,
               std::vector<vk::CommandBuffer> &command_scratch) noexcept;
  static PreparedVulkanTransferOutcome
  replay_composed_batch_commands(std::span<PreparedVulkanTransfer *> transfers,
                                 std::uint64_t expected_runtime_identity,
                                 vk::CommandBuffer covering_command) noexcept;
  // Encodes current staged copies into the covering command. Covering-only
  // copies get their first encoding; independently prepared copies replay their
  // existing timestamp reservation and retain the same completion authority.
  static PreparedVulkanTransferOutcome
  encode_composed_batch_commands(std::span<PreparedVulkanTransfer *> transfers,
                                 std::uint64_t expected_runtime_identity,
                                 vk::CommandBuffer covering_command) noexcept;
  static void mark_composed_batch_submitted(
      std::span<PreparedVulkanTransfer *> transfers,
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  static PreparedVulkanTransferOutcome complete_submitted_batch(
      std::span<PreparedVulkanTransfer *> transfers) noexcept;
  static PreparedVulkanTransferBatchCompletion
  complete_submitted_batch_with_completion(
      std::span<PreparedVulkanTransfer *> transfers) noexcept;
  // Settles an earlier submitted batch only when a typed later completion
  // proves that the runtime's same ordered queue already passed every copy.
  // The diagnostic-only covering role keeps Transformer phase counters
  // separate from lower GEMM composition; it does not grant completion rights.
  static PreparedVulkanTransferOutcome complete_submitted_batch_covered(
      std::span<PreparedVulkanTransfer *> transfers,
      const VulkanQueueCompletionAuthority &covering_completion,
      ExecutionDiagnosticFenceRole covering_role =
          ExecutionDiagnosticFenceRole::TransformerUnit) noexcept;
  static PreparedVulkanTransferOutcome
  execute_batch(std::span<PreparedVulkanTransfer *> transfers,
                std::vector<vk::CommandBuffer> &command_scratch) noexcept;
  VulkanTransferCompletion take_completion() noexcept;

private:
  using Resources = VulkanTransferCompletion::Resources;
  static void stage_batch_upload(PreparedVulkanContiguousBatchResources &batch,
                                 std::span<PreparedVulkanTransfer *> transfers);
  // Shares copy/staging lifecycle across first encoding and prepared replay.
  static PreparedVulkanTransferOutcome
  record_composed_batch_commands(std::span<PreparedVulkanTransfer *> transfers,
                                 std::uint64_t expected_runtime_identity,
                                 vk::CommandBuffer covering_command,
                                 bool replay) noexcept;
  static PreparedVulkanContiguousBatchObservation
  bind_physical_batch(std::span<PreparedVulkanTransfer *> transfers,
                      const TensorHandle *device_block,
                      const TensorHandle *staging_block,
                      PreparedVulkanTransferBatchCandidate *candidate,
                      std::uint64_t batch_identity,
                      PreparedVulkanContiguousBatchTestControl *test_control);
  static PreparedVulkanTransferBatchCompletion complete_submitted_batch_impl(
      std::span<PreparedVulkanTransfer *> transfers,
      const VulkanQueueCompletionAuthority *covering_completion,
      ExecutionDiagnosticFenceRole covering_role =
          ExecutionDiagnosticFenceRole::TransformerUnit) noexcept;
  explicit PreparedVulkanTransfer(
      std::shared_ptr<Resources> resources) noexcept;
  std::shared_ptr<Resources> resources_;
  friend class RetainedVulkanTransferProgram;
};

// Stable physical bindings for a staged copy or mapped H2D dependency
// recorded in a retained parent command. Logical invocations retain the
// ordinary transfer cancellation, covered completion and acknowledgement; all
// borrowers drain before reuse.
class RetainedVulkanTransferProgram {
public:
  static RetainedVulkanTransferProgram
  prepare(PreparedVulkanTransferRequest request,
          vulformer::SourceLocation origin = vulformer::SourceLocation::current());
  // Adopt the validated unsubmitted copy without rebuilding its staging or
  // reconstructing a second transfer request in the model compiler.
  static RetainedVulkanTransferProgram
  from_prepared(PreparedVulkanTransfer prepared);
  RetainedVulkanTransferProgram(RetainedVulkanTransferProgram &&) noexcept =
      default;
  RetainedVulkanTransferProgram &
  operator=(RetainedVulkanTransferProgram &&) noexcept = default;
  RetainedVulkanTransferProgram(const RetainedVulkanTransferProgram &) = delete;
  RetainedVulkanTransferProgram &
  operator=(const RetainedVulkanTransferProgram &) = delete;
  void encode(vk::CommandBuffer covering_command);
  PreparedVulkanTransfer bind_invocation();
  PreparedVulkanTransferOutcome
  stage_invocation(PreparedVulkanTransfer &invocation) noexcept;

private:
  explicit RetainedVulkanTransferProgram(
      std::shared_ptr<VulkanTransferCompletion::Resources> resources) noexcept;
  std::shared_ptr<VulkanTransferCompletion::Resources> resources_;
  bool recorded_ = false;
};

VulkanTransferLiveOwnership vulkan_transfer_live_ownership() noexcept;

} // namespace vulformer

#endif
