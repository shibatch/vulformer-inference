#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "execution/vulkan_provider/prepared_vulkan_transfer.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace vulformer {

enum class SchedulerVulkanTransferDirection { HostToDevice, DeviceToHost };
enum class SchedulerVulkanPublishStatus {
  Published,
  Backpressured,
  CapacityExceeded,
  Stopped
};

struct SchedulerVulkanTransferLimits {
  std::size_t operations = 0;
  std::size_t prepared_transfers = 0;
  std::size_t ready_transfers = 0;
  std::size_t claimed_transfers = 0;
  std::size_t retained_completions = 0;
  std::size_t dependency_records = 0;
  std::size_t completion_mailbox_entries = 0;
  std::size_t retained_transfer_bytes = 0;
};

struct SchedulerVulkanTransferBinding {
  std::uint64_t transfer_identity = 0;
  std::uint64_t dependency_identity = 0;
  std::shared_ptr<TensorStorage> source_storage;
  std::shared_ptr<TensorStorage> destination_storage;
  VulkanTransferTestControl *test_control = nullptr;
};

struct SchedulerVulkanComputeBinding {
  std::shared_ptr<VulkanRuntime> runtime;
  std::shared_ptr<TensorStorage> input_storage;
  std::shared_ptr<TensorStorage> weight_storage;
  std::optional<std::shared_ptr<TensorStorage>> bias_storage;
  std::shared_ptr<TensorStorage> output_storage;
};

struct SchedulerVulkanTransferChainPreparation {
  PhysicalGemmOperation operation;
  std::optional<SchedulerVulkanTransferBinding> input;
  std::optional<SchedulerVulkanTransferBinding> output;
  std::optional<SchedulerVulkanComputeBinding> compute;
};

struct SchedulerVulkanTransferIdentity {
  RequestId request;
  ServingJobId job;
  ModelExecutionUnitIdentity unit;
  ServingOperationId operation;
  std::uint64_t request_epoch = 0;
  std::uint64_t transfer_identity = 0;
  std::uint64_t dependency_identity = 0;
  SchedulerVulkanTransferDirection direction =
      SchedulerVulkanTransferDirection::HostToDevice;
  Place device = Place::local_gpu(0);

  bool operator==(const SchedulerVulkanTransferIdentity &) const = default;
};

struct SchedulerVulkanTransferSnapshot {
  bool accepting = true;
  std::size_t operations = 0;
  std::size_t prepared_transfers = 0;
  std::size_t ready_transfers = 0;
  std::size_t claimed_transfers = 0;
  std::size_t retained_completions = 0;
  std::size_t dependency_records = 0;
  std::size_t completion_mailbox_entries = 0;
  std::size_t retained_transfer_bytes = 0;
  std::size_t compute_ready = 0;
  std::size_t compute_claimed = 0;
  std::size_t delivered = 0;
};

class SchedulerVisibleVulkanTransferAuthority;
struct SchedulerVisibleVulkanTransferTestPeer;

class PreparedSchedulerVulkanTransferChain {
public:
  PreparedSchedulerVulkanTransferChain() noexcept;
  PreparedSchedulerVulkanTransferChain(
      const PreparedSchedulerVulkanTransferChain &) = delete;
  PreparedSchedulerVulkanTransferChain &
  operator=(const PreparedSchedulerVulkanTransferChain &) = delete;
  PreparedSchedulerVulkanTransferChain(
      PreparedSchedulerVulkanTransferChain &&) noexcept;
  PreparedSchedulerVulkanTransferChain &
  operator=(PreparedSchedulerVulkanTransferChain &&) noexcept;
  ~PreparedSchedulerVulkanTransferChain();

  explicit operator bool() const noexcept;

private:
  struct State;
  explicit PreparedSchedulerVulkanTransferChain(
      std::unique_ptr<State> state) noexcept;
  std::unique_ptr<State> state_;
  friend class SchedulerVisibleVulkanTransferAuthority;
};

class SchedulerVulkanTransferExecutionCompletion;

class SchedulerVulkanTransferClaim {
public:
  SchedulerVulkanTransferClaim() = default;
  SchedulerVulkanTransferClaim(const SchedulerVulkanTransferClaim &) = delete;
  SchedulerVulkanTransferClaim &
  operator=(const SchedulerVulkanTransferClaim &) = delete;
  SchedulerVulkanTransferClaim(SchedulerVulkanTransferClaim &&) noexcept;
  SchedulerVulkanTransferClaim &
  operator=(SchedulerVulkanTransferClaim &&) noexcept;
  ~SchedulerVulkanTransferClaim();

  explicit operator bool() const noexcept;
  const SchedulerVulkanTransferIdentity &identity() const noexcept;
  SchedulerVulkanTransferExecutionCompletion execute() noexcept;

private:
  SchedulerVulkanTransferClaim(SchedulerVulkanTransferIdentity identity,
                               std::size_t slot, std::uint64_t generation,
                               PreparedVulkanTransfer transfer) noexcept;
  SchedulerVulkanTransferIdentity identity_;
  std::size_t slot_ = 0;
  std::uint64_t generation_ = 0;
  PreparedVulkanTransfer transfer_;
  bool consumed_ = true;
  friend class SchedulerVisibleVulkanTransferAuthority;
  friend struct SchedulerVisibleVulkanTransferTestPeer;
};

class SchedulerVulkanTransferExecutionCompletion {
public:
  SchedulerVulkanTransferExecutionCompletion() = default;
  SchedulerVulkanTransferExecutionCompletion(
      const SchedulerVulkanTransferExecutionCompletion &) = delete;
  SchedulerVulkanTransferExecutionCompletion &
  operator=(const SchedulerVulkanTransferExecutionCompletion &) = delete;
  SchedulerVulkanTransferExecutionCompletion(
      SchedulerVulkanTransferExecutionCompletion &&) noexcept;
  SchedulerVulkanTransferExecutionCompletion &
  operator=(SchedulerVulkanTransferExecutionCompletion &&) noexcept;
  ~SchedulerVulkanTransferExecutionCompletion();

  explicit operator bool() const noexcept;
  const SchedulerVulkanTransferIdentity &identity() const noexcept;

private:
  SchedulerVulkanTransferExecutionCompletion(
      SchedulerVulkanTransferIdentity identity, std::size_t slot,
      std::uint64_t generation, PreparedVulkanTransferOutcome outcome,
      VulkanTransferCompletion completion) noexcept;
  SchedulerVulkanTransferIdentity identity_;
  std::size_t slot_ = 0;
  std::uint64_t generation_ = 0;
  PreparedVulkanTransferOutcome outcome_ =
      PreparedVulkanTransferOutcome::Cancelled;
  VulkanTransferCompletion completion_;
  bool consumed_ = true;
  friend class SchedulerVulkanTransferClaim;
  friend class SchedulerVisibleVulkanTransferAuthority;
  friend struct SchedulerVisibleVulkanTransferTestPeer;
};

class SchedulerVulkanComputeCompletion;
class SchedulerVisibleVulkanTransferAuthority;

class SchedulerVulkanComputeClaim {
public:
  SchedulerVulkanComputeClaim() = default;
  SchedulerVulkanComputeClaim(const SchedulerVulkanComputeClaim &) = delete;
  SchedulerVulkanComputeClaim &
  operator=(const SchedulerVulkanComputeClaim &) = delete;
  SchedulerVulkanComputeClaim(SchedulerVulkanComputeClaim &&) noexcept;
  SchedulerVulkanComputeClaim &
  operator=(SchedulerVulkanComputeClaim &&) noexcept;
  ~SchedulerVulkanComputeClaim();

  explicit operator bool() const noexcept;
  PhysicalGemmCompletion identity() const noexcept;
  const PhysicalGemmOperation &operation() const noexcept;
  const SchedulerVulkanComputeBinding &binding() const noexcept;
  std::uint64_t runtime_identity() const noexcept;
  bool issued_by(
      const SchedulerVisibleVulkanTransferAuthority &authority) const noexcept;
  SchedulerVulkanComputeCompletion complete() noexcept;

private:
  SchedulerVulkanComputeClaim(
      PhysicalGemmCompletion identity, std::size_t slot,
      std::uint64_t generation, const PhysicalGemmOperation *operation,
      const SchedulerVulkanComputeBinding *binding,
      const SchedulerVisibleVulkanTransferAuthority *authority) noexcept;
  PhysicalGemmCompletion identity_;
  std::size_t slot_ = 0;
  std::uint64_t generation_ = 0;
  const PhysicalGemmOperation *operation_ = nullptr;
  const SchedulerVulkanComputeBinding *binding_ = nullptr;
  const SchedulerVisibleVulkanTransferAuthority *authority_ = nullptr;
  bool consumed_ = true;
  friend class SchedulerVisibleVulkanTransferAuthority;
};

class SchedulerVulkanComputeCompletion {
public:
  SchedulerVulkanComputeCompletion() = default;
  SchedulerVulkanComputeCompletion(const SchedulerVulkanComputeCompletion &) =
      delete;
  SchedulerVulkanComputeCompletion &
  operator=(const SchedulerVulkanComputeCompletion &) = delete;
  SchedulerVulkanComputeCompletion(
      SchedulerVulkanComputeCompletion &&) noexcept;
  SchedulerVulkanComputeCompletion &
  operator=(SchedulerVulkanComputeCompletion &&) noexcept;
  ~SchedulerVulkanComputeCompletion();

  explicit operator bool() const noexcept;
  PhysicalGemmCompletion identity() const noexcept;

private:
  SchedulerVulkanComputeCompletion(
      PhysicalGemmCompletion identity, std::size_t slot,
      std::uint64_t generation,
      const SchedulerVisibleVulkanTransferAuthority *authority) noexcept;
  PhysicalGemmCompletion identity_;
  std::size_t slot_ = 0;
  std::uint64_t generation_ = 0;
  const SchedulerVisibleVulkanTransferAuthority *authority_ = nullptr;
  bool consumed_ = true;
  friend class SchedulerVulkanComputeClaim;
  friend class SchedulerVisibleVulkanTransferAuthority;
  friend struct SchedulerVisibleVulkanTransferTestPeer;
};

class SchedulerVisibleVulkanTransferAuthority {
public:
  explicit SchedulerVisibleVulkanTransferAuthority(
      SchedulerVulkanTransferLimits limits);
  SchedulerVisibleVulkanTransferAuthority(
      const SchedulerVisibleVulkanTransferAuthority &) = delete;
  SchedulerVisibleVulkanTransferAuthority &
  operator=(const SchedulerVisibleVulkanTransferAuthority &) = delete;
  ~SchedulerVisibleVulkanTransferAuthority();

  PreparedSchedulerVulkanTransferChain
  prepare(SchedulerVulkanTransferChainPreparation preparation) const;
  SchedulerVulkanPublishStatus
  try_publish(PreparedSchedulerVulkanTransferChain &prepared);
  SchedulerVulkanPublishStatus
  publish_wait(PreparedSchedulerVulkanTransferChain &prepared);
  // Grow metadata for admitted execution slots without replacing live chains.
  void reserve_operation_capacity(std::size_t operations);

  std::optional<SchedulerVulkanTransferClaim> claim_next_transfer() noexcept;
  SchedulerVulkanTransferClaim
  claim_transfer_exact(std::uint64_t transfer_identity) noexcept;
  void observe(SchedulerVulkanTransferExecutionCompletion completion) noexcept;
  void settle_next_completion() noexcept;
  void settle_transfer_exact(std::uint64_t transfer_identity) noexcept;

  std::optional<SchedulerVulkanComputeClaim> claim_next_compute() noexcept;
  SchedulerVulkanComputeClaim
  claim_compute_exact(ServingOperationId operation) noexcept;
  void accept_compute(SchedulerVulkanComputeCompletion completion) noexcept;

  bool cancel(RequestId request, std::uint64_t request_epoch) noexcept;
  void shutdown() noexcept;
  SchedulerVulkanTransferSnapshot snapshot() const noexcept;

private:
  struct Slot;
  struct ReadyEntry;
  struct MailboxEntry;
  struct Delivery;

  bool fits_empty_locked(
      const PreparedSchedulerVulkanTransferChain::State &state) const noexcept;
  bool can_publish_locked(
      const PreparedSchedulerVulkanTransferChain::State &state) const noexcept;
  void validate_unique_locked(
      const PreparedSchedulerVulkanTransferChain::State &state) const;
  SchedulerVulkanPublishStatus
  publish_locked(PreparedSchedulerVulkanTransferChain &prepared) noexcept;
  std::optional<SchedulerVulkanTransferClaim>
  claim_ready_locked(std::optional<std::uint64_t> exact) noexcept;
  std::optional<Delivery>
  settle_mailbox_locked(std::optional<std::uint64_t> exact) noexcept;
  void enqueue_ready_locked(std::size_t slot, bool output) noexcept;
  void compact_ready_locked() noexcept;
  void release_slot_locked(std::size_t slot) noexcept;
  void cancel_slot_locked(std::size_t slot) noexcept;

  SchedulerVulkanTransferLimits limits_;
  mutable std::mutex mutex_;
  std::condition_variable capacity_changed_;
  std::vector<Slot> slots_;
  std::vector<ReadyEntry> ready_;
  std::vector<ReadyEntry> ready_scratch_;
  std::size_t ready_head_ = 0;
  std::size_t ready_count_ = 0;
  std::vector<MailboxEntry> mailbox_;
  std::size_t mailbox_head_ = 0;
  std::size_t mailbox_count_ = 0;
  std::uint64_t next_generation_ = 1;
  std::uint64_t next_compute_ready_sequence_ = 1;
  bool accepting_ = true;
  SchedulerVulkanTransferSnapshot counts_;

  friend struct SchedulerVisibleVulkanTransferTestPeer;
};

} // namespace vulformer

#endif
