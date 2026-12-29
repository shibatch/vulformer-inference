#pragma once

#include "execution/cpu_provider/cpu_prepared_gemm_runnables.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"

#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace vulformer {

struct CpuPhysicalBatcherConfig {
  std::size_t max_members = 0;
  std::size_t max_packed_rows = 0;
  std::size_t max_k = 0;
  std::size_t max_n = 0;
  std::size_t max_n_jobs = 0;
  bool block32_int16_input = false;
  std::size_t converted_input_bytes() const;
  // These are the actual simultaneously retained F32 input/output banks.
  std::size_t retained_input_elements() const;
  std::size_t retained_output_elements() const;
  std::size_t workspace_float_elements() const;
};

enum class CpuPhysicalBatcherAdmissionStatus {
  Admitted,
  Backpressured,
  Stopped,
};

struct CpuPhysicalBatcherSnapshot {
  bool has_prepared_round = false;
  bool has_admitted_round = false;
  std::size_t retained_input_elements = 0;
  std::size_t retained_output_elements = 0;
  std::size_t retained_converted_input_bytes = 0;
  std::uint64_t logical_gemms_prepared = 0;
  std::uint64_t admitted_groups = 0;
  std::uint64_t successful_rounds = 0;
  std::size_t last_n = 0;
  std::size_t last_n_job_count = 0;
  std::size_t last_n_first_begin = 0;
  std::size_t last_n_last_end = 0;
  std::size_t last_n_total_width = 0;
  bool last_n_ranges_contiguous_and_nonoverlapping = false;
};

// Publishes immutable copies of worker-owned batcher state without moving the
// batcher itself into a service coordinator or outbound mailbox.
struct CpuPhysicalBatcherSnapshotObserver {
  void *context = nullptr;
  void (*publish)(void *,
                  const CpuPhysicalBatcherSnapshot &) noexcept = nullptr;

  explicit operator bool() const noexcept { return context && publish; }
};

// Converts successive worker-local batcher lifetimes into one monotonic
// service-lifetime observation while retaining the exact current live flags.
class CpuPhysicalBatcherSnapshotAccumulator {
public:
  void update(const CpuPhysicalBatcherSnapshot &snapshot) noexcept;
  CpuPhysicalBatcherSnapshot snapshot() const noexcept { return accumulated_; }

private:
  CpuPhysicalBatcherSnapshot previous_;
  CpuPhysicalBatcherSnapshot accumulated_;
};

struct BorrowCpuPhysicalBatcherProducer {};

struct CpuPhysicalBatcherTestPeer;

class CpuPhysicalBatcherRoundPreparation {
public:
  CpuPhysicalBatcherRoundPreparation();
  CpuPhysicalBatcherRoundPreparation(
      const CpuPhysicalBatcherRoundPreparation &) = delete;
  CpuPhysicalBatcherRoundPreparation &
  operator=(const CpuPhysicalBatcherRoundPreparation &) = delete;
  CpuPhysicalBatcherRoundPreparation(
      CpuPhysicalBatcherRoundPreparation &&) noexcept;
  CpuPhysicalBatcherRoundPreparation &
  operator=(CpuPhysicalBatcherRoundPreparation &&) noexcept;
  ~CpuPhysicalBatcherRoundPreparation();
  explicit operator bool() const noexcept;

private:
  class Impl;
  friend class CpuPhysicalBatcher;
  explicit CpuPhysicalBatcherRoundPreparation(std::unique_ptr<Impl>) noexcept;
  std::unique_ptr<Impl> impl_;
};

// Owns packed scratch and, when supplied by value, the round's producer.
// Borrowed producers retain their external lifetime and release responsibility.
class CpuPhysicalBatcher {
public:
  explicit CpuPhysicalBatcher(CpuPhysicalBatcherConfig config);
  CpuPhysicalBatcher(CpuPhysicalBatcherConfig config,
                     CpuExecutionProducer producer,
                     CpuPhysicalBatcherSnapshotObserver observer = {});
  CpuPhysicalBatcher(CpuPhysicalBatcherConfig config,
                     CpuExecutionProducer &producer,
                     BorrowCpuPhysicalBatcherProducer,
                     CpuPhysicalBatcherSnapshotObserver observer = {});
  CpuPhysicalBatcher(const CpuPhysicalBatcher &) = delete;
  CpuPhysicalBatcher &operator=(const CpuPhysicalBatcher &) = delete;
  ~CpuPhysicalBatcher();

  // Attach the one borrowed producer after construction-time storage is ready.
  void bind_borrowed_producer(CpuExecutionProducer &producer) noexcept;

  // Borrow the current binding for submission/settlement while this owner
  // lives. Null before a deferred bind; the binding does not promise readiness
  // or transfer release responsibility from its current owner.
  CpuExecutionProducer *execution_producer() noexcept;

  CpuPhysicalBatcherRoundPreparation prepare_round(
      const PhysicalGemmCompatibilityKey &compatibility,
      const std::shared_ptr<const PhysicalGemmBackendBinding> &backend_binding);
  void prepare(PhysicalGemmClaim claim) noexcept;
  void
  prepare_prepared(PhysicalGemmClaim claim,
                   CpuPhysicalBatcherRoundPreparation preparation) noexcept;
  CpuPhysicalBatcherAdmissionStatus try_admit() noexcept;
  CpuPhysicalBatcherAdmissionStatus wait_admit() noexcept;
  void wait_settle() noexcept;
  CpuPhysicalBatcherSnapshot snapshot() const noexcept;
  void release_producer() noexcept;

private:
  struct Pending;
  friend struct CpuPhysicalBatcherTestPeer;
  friend class CpuPhysicalBatcherRoundPreparation;
  void initialize();
  void publish_snapshot(CpuPhysicalBatcherSnapshot snapshot) const noexcept;
  CpuPhysicalBatcherAdmissionStatus
  resolve_admission(CpuAdmissionStatus status) noexcept;
  CpuPhysicalBatcherConfig config_;
  CpuExecutionProducer owned_producer_;
  CpuExecutionProducer *producer_ = nullptr;
  std::shared_ptr<float> packed_input_owner_;
  std::shared_ptr<float> packed_output_owner_;
  std::shared_ptr<CpuBlock32Int16Workspace> converted_input_workspace_;
  std::unique_ptr<Pending> pending_;
  mutable std::mutex snapshot_mutex_;
  CpuPhysicalBatcherSnapshot snapshot_;
  CpuPhysicalBatcherSnapshotObserver observer_;
};

} // namespace vulformer
