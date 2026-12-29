#pragma once

#include <cstddef>
#include "core/process_fatal.hpp"
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stop_token>
#include <vector>

namespace vulformer {

struct CpuExecutionGroupIdentity {
  std::uint64_t value = 0;
  friend bool operator==(CpuExecutionGroupIdentity,
                         CpuExecutionGroupIdentity) = default;
};

namespace detail {
class CpuExecutionGroupState;
}

using CpuRunnableBody = std::function<void()>;

struct CpuFixedCountJoinPreparation {
  std::size_t child_count = 0;
  std::optional<std::size_t> continuation_runnable;
};

struct CpuRunnablePreparation {
  std::size_t target_join = 0;
  std::size_t target_child = 0;
  bool initially_ready = false;
  CpuRunnableBody body;
};

struct CpuExecutionGroupPreparation {
  CpuExecutionGroupIdentity identity;
  std::vector<CpuFixedCountJoinPreparation> joins;
  std::vector<CpuRunnablePreparation> runnables;
  std::size_t ready_capacity = 0;
};

class CpuExecutionGroupInstance {
public:
  CpuExecutionGroupInstance() = default;
  explicit operator bool() const noexcept;

private:
  explicit CpuExecutionGroupInstance(
      std::shared_ptr<detail::CpuExecutionGroupState> state) noexcept;

  friend class CpuExecutionGroup;
  friend class CpuAsyncExecutionRuntime;
  std::shared_ptr<detail::CpuExecutionGroupState> state_;
};

class FixedCountJoin {
public:
  FixedCountJoin() = default;

  std::size_t child_count() const noexcept;
  std::size_t resolved_count() const noexcept;

private:
  FixedCountJoin(std::shared_ptr<detail::CpuExecutionGroupState> state,
                 std::size_t join_index) noexcept;

  friend class CpuExecutionGroup;
  std::shared_ptr<detail::CpuExecutionGroupState> state_;
  std::size_t join_index_ = 0;
};

class Runnable {
public:
  Runnable() = default;
  Runnable(const Runnable &) = delete;
  Runnable &operator=(const Runnable &) = delete;
  Runnable(Runnable &&other) noexcept;
  Runnable &operator=(Runnable &&other) noexcept;
  ~Runnable();

  explicit operator bool() const noexcept;
  std::size_t index() const noexcept;
  void run() noexcept;
  // Bind one registered service callback to the same worker-side Runnable
  // dispatch used by numerical groups; no execution-group child is created.
  static Runnable source_callback(void *context,
                                  bool (*callback)(void *) noexcept) noexcept;

private:
  Runnable(std::shared_ptr<detail::CpuExecutionGroupState> state,
           std::size_t runnable_index) noexcept;
  Runnable(void *context, bool (*callback)(void *) noexcept) noexcept;

  friend class CpuInlineExecutor;
  friend class CpuAsyncExecutionRuntime;
  std::shared_ptr<detail::CpuExecutionGroupState> state_;
  std::size_t runnable_index_ = 0;
  void *source_context_ = nullptr;
  bool (*source_callback_)(void *) noexcept = nullptr;
};

class CpuInlineExecutor {
public:
  CpuInlineExecutor() = default;

  std::optional<Runnable> take_next() noexcept;
  bool drive_one() noexcept;
  std::size_t drive() noexcept;
  std::size_t ready_count() const noexcept;

private:
  explicit CpuInlineExecutor(
      std::shared_ptr<detail::CpuExecutionGroupState> state) noexcept;

  friend class CpuExecutionGroup;
  std::shared_ptr<detail::CpuExecutionGroupState> state_;
};

class CpuExecutionGroup {
public:
  static CpuExecutionGroup prepare(CpuExecutionGroupPreparation preparation);

  CpuExecutionGroup() = default;
  CpuExecutionGroup(const CpuExecutionGroup &) = delete;
  CpuExecutionGroup &operator=(const CpuExecutionGroup &) = delete;
  CpuExecutionGroup(CpuExecutionGroup &&other) noexcept;
  CpuExecutionGroup &operator=(CpuExecutionGroup &&other) noexcept;
  ~CpuExecutionGroup();

  CpuExecutionGroupIdentity identity() const noexcept;
  std::size_t join_count() const noexcept;
  FixedCountJoin join(std::size_t join_index) const;
  CpuInlineExecutor executor() const noexcept;
  bool complete() const noexcept;
  std::size_t initially_ready_count() const noexcept;
  std::size_t continuation_count() const noexcept;
  CpuExecutionGroupInstance instance() const noexcept;
  bool test_only_is_pristine_for_async() const noexcept {
    return is_pristine_for_async();
  }

private:
  explicit CpuExecutionGroup(
      std::shared_ptr<detail::CpuExecutionGroupState> state) noexcept;

  friend class CpuAsyncExecutionRuntime;
  bool is_pristine_for_async() const noexcept;
  bool seal_for_async() noexcept;
  void release() noexcept;
  std::shared_ptr<detail::CpuExecutionGroupState> state_;
};

struct CpuAsyncExecutionRuntimeConfig {
  std::size_t worker_count = 0;
  std::size_t max_admitted_groups = 0;
  std::size_t external_queue_capacity = 0;
  std::size_t internal_queue_capacity = 0;
  std::size_t completion_mailbox_capacity = 0;
  std::size_t internal_burst_limit = 0;
  std::size_t max_producers = 8;
  // Bounds separately owned claim queues that share this worker pool.
  // Generic small-service default. Multi-device service owners derive the
  // inventory from their actual startup sources rather than relying on it.
  std::size_t max_runnable_sources = 6;
};

enum class CpuAsyncRuntimeLifecycle { Running, Stopping, Stopped };
enum class CpuAdmissionStatus {
  Admitted,
  Backpressured,
  CapacityExceeded,
  DuplicateIdentity,
  Stopped,
  InvalidGroup
};
inline bool cpu_planned_admission_failed(CpuAdmissionStatus status) noexcept {
  if (status == CpuAdmissionStatus::CapacityExceeded)
    ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
  return status != CpuAdmissionStatus::Admitted;
}
enum class CpuCompletionTakeStatus { Taken, Empty, Stopped };
enum class CpuCompletionAckStatus {
  Acknowledged,
  DuplicateOrUnknown,
  SettlementClaimed,
  WrongProducer
};
enum class CpuCompletionClaimStatus {
  Claimed,
  DuplicateOrUnknown,
  AlreadyClaimed,
  WrongProducer
};
enum class CpuShutdownStatus {
  Complete,
  CompletionAcknowledgementRequired,
  ProducerReleaseRequired,
  WorkerThreadCallRejected
};

class CpuCompletionRecord {
public:
  CpuCompletionRecord() = default;
  CpuExecutionGroupIdentity group_identity() const noexcept;
  std::uint64_t sequence() const noexcept;
  // Returns the diagnostic host-clock point at which the complete CPU group
  // first became available; zero means no timing capture was active.
  std::uint64_t diagnostic_ready_host_nanoseconds() const noexcept;

private:
  friend class CpuAsyncExecutionRuntime;
  std::uint64_t runtime_identity() const noexcept;
  std::uint64_t producer_identity() const noexcept;
  CpuCompletionRecord(CpuExecutionGroupIdentity identity,
                      std::uint64_t sequence, std::uint64_t runtime_identity,
                      std::uint64_t producer_identity,
                      std::uint64_t ready_host_nanoseconds) noexcept;
  CpuExecutionGroupIdentity identity_;
  std::uint64_t sequence_ = 0;
  std::uint64_t runtime_identity_ = 0;
  std::uint64_t producer_identity_ = 0;
  std::uint64_t ready_host_nanoseconds_ = 0;
};

class CpuAsyncExecutionRuntime;
class CpuExecutionProducer;

// Registers one fixed-capacity non-CPU Runnable source with the common worker
// runtime. The source retains its own queue and semantic ownership; this
// binding owns only wake-up, bounded blocking-worker reserve, and source
// lifetime across worker callbacks.
class ExecutionRunnableSourceBinding {
public:
  ExecutionRunnableSourceBinding() = default;
  ExecutionRunnableSourceBinding(const ExecutionRunnableSourceBinding &) =
      delete;
  ExecutionRunnableSourceBinding &
  operator=(const ExecutionRunnableSourceBinding &) = delete;
  ExecutionRunnableSourceBinding(
      ExecutionRunnableSourceBinding &&other) noexcept;
  ExecutionRunnableSourceBinding &
  operator=(ExecutionRunnableSourceBinding &&other) noexcept;
  ~ExecutionRunnableSourceBinding();

  explicit operator bool() const noexcept;
  void notify_ready() noexcept;
  void release() noexcept;

private:
  ExecutionRunnableSourceBinding(CpuAsyncExecutionRuntime *runtime,
                                 std::size_t source_slot,
                                 std::uint64_t source_generation) noexcept;

  friend class CpuAsyncExecutionRuntime;
  CpuAsyncExecutionRuntime *runtime_ = nullptr;
  std::size_t source_slot_ = 0;
  std::uint64_t source_generation_ = 0;
};

struct ExecutionRunnableSourceCallbacks {
  void *context = nullptr;
  // Attempts one already-owned claim and returns false without waiting when
  // the source is empty; the claim body itself may wait within its registered
  // blocking capacity.
  bool (*try_run_one)(void *) noexcept = nullptr;
};

class CpuCompletionSettlementClaim {
public:
  CpuCompletionSettlementClaim() = default;
  CpuCompletionSettlementClaim(const CpuCompletionSettlementClaim &) = delete;
  CpuCompletionSettlementClaim &
  operator=(const CpuCompletionSettlementClaim &) = delete;
  CpuCompletionSettlementClaim(CpuCompletionSettlementClaim &&other) noexcept;
  CpuCompletionSettlementClaim &
  operator=(CpuCompletionSettlementClaim &&other) noexcept;
  ~CpuCompletionSettlementClaim();

  explicit operator bool() const noexcept;
  CpuCompletionAckStatus commit() noexcept;
  void release() noexcept;

private:
  CpuCompletionSettlementClaim(CpuAsyncExecutionRuntime *runtime,
                               std::size_t completion_slot,
                               std::size_t group_slot,
                               std::uint64_t group_generation,
                               std::uint64_t completion_sequence) noexcept;

  friend class CpuAsyncExecutionRuntime;
  CpuAsyncExecutionRuntime *runtime_ = nullptr;
  std::size_t completion_slot_ = 0;
  std::size_t group_slot_ = 0;
  std::uint64_t group_generation_ = 0;
  std::uint64_t completion_sequence_ = 0;
};

struct CpuCompletionSettlementResult {
  CpuCompletionClaimStatus status =
      CpuCompletionClaimStatus::DuplicateOrUnknown;
  CpuCompletionSettlementClaim claim;
};

struct CpuAsyncExecutionRuntimeSnapshot {
  std::uint64_t runtime_identity = 0;
  CpuAsyncRuntimeLifecycle lifecycle = CpuAsyncRuntimeLifecycle::Running;
  std::size_t worker_count = 0;
  std::size_t live_workers = 0;
  std::size_t active_workers = 0;
  std::size_t active_workers_high_water = 0;
  std::size_t executor_threads = 0;
  std::size_t runnable_sources = 0;
  std::size_t runnable_source_capacity = 0;
  std::size_t blocking_runnable_capacity = 0;
  std::size_t max_admitted_groups = 0;
  std::size_t admitted_groups = 0;
  std::size_t external_current = 0;
  std::size_t external_capacity = 0;
  std::size_t external_high_water = 0;
  std::size_t internal_reserved = 0;
  std::size_t internal_current = 0;
  std::size_t internal_capacity = 0;
  std::size_t internal_high_water = 0;
  std::size_t completion_reserved = 0;
  std::size_t completion_current = 0;
  std::size_t completion_capacity = 0;
  std::size_t completion_high_water = 0;
  std::size_t completion_taken = 0;
  std::size_t completion_settlement_claimed = 0;
  std::size_t running_runnables = 0;
  std::size_t terminal_unacknowledged_groups = 0;
  std::size_t blocked_producers = 0;
  std::size_t producer_capacity = 0;
  std::size_t producer_current = 0;
  std::size_t producer_high_water = 0;
  std::size_t current_internal_burst = 0;
  std::size_t internal_burst_limit = 0;
  std::uint64_t external_selections = 0;
  std::uint64_t internal_selections = 0;
  std::uint64_t forced_external_selections = 0;
  std::uint64_t admitted = 0;
  std::uint64_t rejected = 0;
  std::uint64_t backpressured = 0;
  std::uint64_t capacity_rejected = 0;
  std::uint64_t admission_waits = 0;
  std::uint64_t completed = 0;
  std::uint64_t acknowledged = 0;
  std::uint64_t wrong_producer_attempts = 0;
};

class CpuExecutionProducer {
public:
  CpuExecutionProducer() = default;
  CpuExecutionProducer(const CpuExecutionProducer &) = delete;
  CpuExecutionProducer &operator=(const CpuExecutionProducer &) = delete;
  CpuExecutionProducer(CpuExecutionProducer &&other) noexcept;
  CpuExecutionProducer &operator=(CpuExecutionProducer &&other) noexcept;
  ~CpuExecutionProducer();

  explicit operator bool() const noexcept;
  std::uint64_t identity() const noexcept;
  CpuAdmissionStatus try_admit(CpuExecutionGroup &group) noexcept;
  CpuAdmissionStatus admit(CpuExecutionGroup &group) noexcept;
  CpuCompletionTakeStatus
  try_take_completion(CpuCompletionRecord &record) noexcept;
  CpuCompletionTakeStatus
  wait_take_completion(CpuCompletionRecord &record) noexcept;
  CpuCompletionAckStatus
  acknowledge(const CpuCompletionRecord &record) noexcept;
  CpuCompletionSettlementResult
  claim_completion(const CpuCompletionRecord &record,
                   const CpuExecutionGroupInstance &group_instance) noexcept;
  CpuAsyncExecutionRuntimeSnapshot snapshot() const noexcept;
  void release() noexcept;

private:
  CpuExecutionProducer(CpuAsyncExecutionRuntime *runtime,
                       std::size_t producer_slot,
                       std::uint64_t producer_generation,
                       std::uint64_t producer_identity) noexcept;
  friend class CpuAsyncExecutionRuntime;
  CpuAsyncExecutionRuntime *runtime_ = nullptr;
  std::size_t producer_slot_ = 0;
  std::uint64_t producer_generation_ = 0;
  std::uint64_t producer_identity_ = 0;
};

class CpuAsyncExecutionRuntime {
public:
  explicit CpuAsyncExecutionRuntime(CpuAsyncExecutionRuntimeConfig config);
  CpuAsyncExecutionRuntime(const CpuAsyncExecutionRuntime &) = delete;
  CpuAsyncExecutionRuntime &
  operator=(const CpuAsyncExecutionRuntime &) = delete;
  ~CpuAsyncExecutionRuntime();

  // Grow host records for overlapping groups and their unacknowledged results.
  void reserve_group_capacity(std::size_t capacity);
  // Persistent producers can share the runtime with transient group owners.
  void reserve_group_capacity(std::size_t capacity, std::size_t producers);
  // Extend an existing shared callback source without replacing its identity.
  void reserve_shared_source_capacity(const ExecutionRunnableSourceBinding &binding,
                                      std::size_t capacity);
  CpuAdmissionStatus try_admit(CpuExecutionGroup &group) noexcept;
  CpuAdmissionStatus admit(CpuExecutionGroup &group) noexcept;
  CpuCompletionTakeStatus
  try_take_completion(CpuCompletionRecord &record) noexcept;
  CpuCompletionTakeStatus
  wait_take_completion(CpuCompletionRecord &record) noexcept;
  CpuCompletionAckStatus
  acknowledge(const CpuCompletionRecord &record) noexcept;
  CpuCompletionSettlementResult
  claim_completion(const CpuCompletionRecord &record,
                   const CpuExecutionGroupInstance &group_instance) noexcept;
  CpuExecutionProducer create_producer();
  std::optional<CpuExecutionProducer>
  create_producer(std::stop_token stop_token);
  // Adds one fixed claim source and reserves enough common workers for every
  // callback that the source may block simultaneously.
  ExecutionRunnableSourceBinding
  register_runnable_source(std::size_t blocking_capacity,
                           ExecutionRunnableSourceCallbacks callbacks);
  // Selects registered callbacks on the numerical Runnable pool. Additional
  // interchangeable spare workers preserve numerical progress while a bounded
  // callback waits on an already-admitted dependency.
  ExecutionRunnableSourceBinding register_shared_runnable_source(
      std::size_t blocking_capacity,
      ExecutionRunnableSourceCallbacks callbacks);
  // Declare a synchronous lower-owner wait reached from one shared callback.
  // A ready dependency skips registration; the outermost wait alone is counted
  // and unwinds on exceptions. Other callers execute without pool accounting.
  template <class Ready, class Wait>
  static void blocking_wait_current(Ready &&ready, Wait &&wait) {
    if (ready())
      return;
    const bool registered = begin_current_blocking_wait();
    try {
      wait();
    } catch (...) {
      if (registered)
        end_current_blocking_wait();
      throw;
    }
    if (registered)
      end_current_blocking_wait();
  }
  CpuShutdownStatus shutdown() noexcept;
  CpuAsyncExecutionRuntimeSnapshot snapshot() const noexcept;
  // Optional Status sample; an occupied runtime lock leaves it unavailable.
  std::optional<CpuAsyncExecutionRuntimeSnapshot> try_snapshot() const noexcept;
  // Arm one snapshot to pause while retaining the runtime state mutex.
  void test_only_hold_next_snapshot(bool hold) noexcept;
  // Wait until the armed snapshot owns the runtime state mutex.
  bool test_only_wait_inside_snapshot() noexcept;
  // Pause one runnable of the exact admitted group before its numerical body.
  // Other workers and groups remain runnable; tests must release the hold.
  void test_only_hold_group_runnable(CpuExecutionGroupIdentity group) noexcept;
  bool test_only_wait_group_runnable_blocked() noexcept;
  void test_only_release_group_runnable() noexcept;

private:
  CpuAsyncExecutionRuntimeSnapshot snapshot_locked() const noexcept;
  friend class CpuExecutionProducer;
  friend class CpuCompletionSettlementClaim;
  friend class ExecutionRunnableSourceBinding;
  CpuCompletionAckStatus
  commit_settlement(CpuCompletionSettlementClaim &claim) noexcept;
  void release_settlement(CpuCompletionSettlementClaim &claim) noexcept;
  CpuAdmissionStatus try_admit_producer(CpuExecutionProducer &producer,
                                        CpuExecutionGroup &group) noexcept;
  CpuAdmissionStatus admit_producer(CpuExecutionProducer &producer,
                                    CpuExecutionGroup &group) noexcept;
  CpuCompletionTakeStatus
  try_take_completion_for_producer(const CpuExecutionProducer &producer,
                                   CpuCompletionRecord &record) noexcept;
  CpuCompletionTakeStatus
  wait_take_completion_for_producer(const CpuExecutionProducer &producer,
                                    CpuCompletionRecord &record) noexcept;
  CpuCompletionAckStatus
  acknowledge_for_producer(const CpuExecutionProducer &producer,
                           const CpuCompletionRecord &record) noexcept;
  CpuCompletionSettlementResult claim_completion_for_producer(
      const CpuExecutionProducer &producer, const CpuCompletionRecord &record,
      const CpuExecutionGroupInstance &group_instance) noexcept;
  void release_producer(CpuExecutionProducer &producer) noexcept;
  void notify_runnable_source(ExecutionRunnableSourceBinding &source) noexcept;
  void release_runnable_source(ExecutionRunnableSourceBinding &source) noexcept;
  ExecutionRunnableSourceBinding register_runnable_source_impl(
      std::size_t blocking_capacity,
      ExecutionRunnableSourceCallbacks callbacks, bool shared_pool);
  static bool begin_current_blocking_wait() noexcept;
  static void end_current_blocking_wait() noexcept;
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer
