#pragma once

#include "execution/architectures/common/generation_status.hpp"
#include "execution/architectures/common/request_sampler.hpp"
#include "execution/architectures/common/typed_multi_request_service.hpp"
#include "execution/architectures/deepseek/deepseek_mla_storage_budget.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "execution/protocol/execution_slot_capacity.hpp"
#include "execution/service_runtime/bounded_service_coordinator.hpp"
#include "execution/service_runtime/bounded_service_state.hpp"
#include "execution/service_runtime/retained_continuation.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"
#include "scheduler/serving_scheduler_core.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include "core/source_location.hpp"
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>

namespace vulformer {

class ModelExecutionRequestRuntimeController;

class DeepSeekServiceDiagnostic final {
public:
  constexpr DeepSeekServiceDiagnostic(std::string_view prefix,
                                      std::string_view suffix) noexcept
      : prefix_(prefix), suffix_(suffix) {}

  operator std::string() const;

  friend std::string operator+(std::string prefix,
                               DeepSeekServiceDiagnostic diagnostic);

private:
  std::string_view prefix_;
  std::string_view suffix_;
};

namespace deepseek_service_detail {

std::size_t checked_add(std::size_t left, std::size_t right,
                        DeepSeekServiceDiagnostic owner);
std::size_t checked_multiply(std::size_t left, std::size_t right,
                             DeepSeekServiceDiagnostic owner);

} // namespace deepseek_service_detail

// An explicitly installed test observer borrows the complete sampling tensor
// until return; ordinary services retain neither capture storage nor a copy.
struct DeepSeekTestLogitObserver {
  void *context = nullptr;
  void (*capture)(void *, ModelExecutionRequestId,
                  std::span<const float>) noexcept = nullptr;

  void observe(ModelExecutionRequestId request,
               std::span<const float> logits) const noexcept {
    if (capture)
      capture(context, request, logits);
  }
};

// A test-only post-E02 observer may hold the unlocked delivery interval;
// callers install it before Start and retain its context through Shutdown.
struct DeepSeekTestDeliveryObserver {
  void *context = nullptr;
  void (*observe)(void *, std::size_t) noexcept = nullptr;
};

template <typename Policy>
class DeepSeekServiceComposition final
    : public TypedMultiRequestService<
          typename Policy::Submission, typename Policy::Handle,
          typename Policy::Result, typename Policy::Snapshot> {
public:
  using ModelPackage = typename Policy::ModelPackage;
  using Limits = typename Policy::Limits;
  using Submission = typename Policy::Submission;
  using Handle = typename Policy::Handle;
  using Generation = typename Policy::Generation;
  using Result = typename Policy::Result;
  using Snapshot = typename Policy::Snapshot;
  using Counters = typename Policy::Counters;
  using Phase = typename Policy::Phase;
  using MlaState = typename Policy::MlaState;
  using StepPlan = typename Policy::StepPlan;
  using ExecutionLimits = typename Policy::ExecutionLimits;
  using M17Requirements = typename Policy::M17Requirements;
  using PhysicalMember = typename Policy::PhysicalMember;
  using PhysicalExecutionContext = typename Policy::PhysicalExecutionContext;
  using UnitResult = typename Policy::UnitResult;
  using UnitRoundMetrics = typename Policy::UnitRoundMetrics;

  DeepSeekServiceComposition(
      std::shared_ptr<const ModelPackage> model, Limits limits,
      std::size_t prefill_chunk_tokens,
      std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime = {},
      DeepSeekTestLogitObserver test_logit_observer = {});
  ~DeepSeekServiceComposition() override;
  DeepSeekServiceComposition(const DeepSeekServiceComposition &) = delete;
  DeepSeekServiceComposition &
  operator=(const DeepSeekServiceComposition &) = delete;

  ExecutionSlotCapacity reserve_execution_slots(std::size_t capacity);
  Handle submit(Submission submission);
  std::vector<Handle>
  submit_batch(std::vector<Submission> submissions) override;
  void start() override;
  bool cancel(Handle handle) override;
  void resume_progress(Handle handle) noexcept override;
  std::optional<Result> wait_result(Handle handle) override;
  std::shared_ptr<const ServiceExecutionActivity>
  execution_activity() const noexcept override;
  void set_completion_callback(
      std::function<void(std::uint64_t)> completion_callback) override;
  void set_progress_callback(std::function<bool(std::uint64_t, std::int64_t)>
                                 progress_callback) override;
  Snapshot snapshot() const override;
  bool release_continuation(RetainedContinuationStore::Handle handle);
  RetainedContinuationStore::Snapshot retained_continuations() const;
  void shutdown() override;

  void test_only_set_next_admitted_work_hook(std::function<void()> hook);
  void test_only_hold_next_before_admission(bool hold);
  bool test_only_wait_before_admission();
  void test_only_set_planning_hook(void *context,
                                   void (*hook)(void *) noexcept) noexcept;
  void test_only_set_delivery_observer(
      DeepSeekTestDeliveryObserver observer) noexcept;
  void test_only_hold_cancel_after_publication(bool hold);
  void test_only_wait_cancel_after_publication();
  void test_only_wait_cancel_terminal_detach();
  bool test_only_terminal_detach_completed();
  void test_only_hold_next_after_pending_reservation(bool hold);
  void test_only_wait_after_pending_reservation();
  void test_only_wait_close_cutoff_armed();
  ServingTokenReservationAuthority &
  test_only_token_reservation_authority() noexcept;

private:
  class CompactReservationAuthority;
  struct RetainedMla;
  struct Request;
  struct PrimaryWork;
  struct ObservationWork;
  struct PhysicalRoundStorage;
  struct MailboxState;
  struct AdmissionPreparation;
  struct PendingVulkanRound;
  struct ClosePublication {
    bool already_stopped = false;
    std::optional<BoundedServiceCoordinator::ClosePublication> handoff;
  };

  // Fallible semantic-plan construction runs on the primary executor and
  // returns only an exact prepared result to the coordinator.
  struct PlanningClaim {
    Handle handle;
    ServingUnitStart unit;
    std::span<const std::int64_t> prompt_tokens;
    std::int64_t decode_token = 0;
    bool prefill = false;
    std::shared_ptr<const ModelPackage> model;
    std::shared_ptr<MlaState> state;
    ExecutionLimits execution_limits;
    BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
  };
  struct PlanningOutcome {
    Handle handle;
    ServingUnitStart unit;
    bool prefill = false;
    std::shared_ptr<StepPlan> plan;
    std::unique_ptr<ModelExecutionRequestRuntimeController> runtime;
    BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
  };
  // One construction-time descriptor owns all variable-capacity payload used
  // by a fresh physical round and remains checked out through settlement.
  struct PhysicalRoundStorage {
    ServingCpuRound cpu_scheduler_round;
    std::vector<PhysicalMember> members;
    std::vector<BoundedServiceCoordinator::SettlementReservation *>
        reservations;
    std::vector<UnitResult> results;
    BoundedServiceValidatedDeliveryBatch delivery;
    UnitRoundMetrics metrics;
    bool checked_out = false;

    void clear() noexcept;
  };
  struct FreshPhysicalRoundClaim {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    std::function<void()> admitted_work_hook;
  };
  struct CompletedPhysicalRound {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
  };
  using FreshPhysicalRoundOutcome = CompletedPhysicalRound;
  struct TerminalUnitAuthority {
    Request *request = nullptr;
    TensorHandle logits;
    std::size_t token_count = 0;
  };
  struct CommittedMlaUnit {
    Request *request = nullptr;
    TensorHandle logits;
  };
  struct SamplingAuthority {
    Request *request = nullptr;
    TensorHandle logits;
  };
  struct SampledContinuation {
    Request *request = nullptr;
    std::int64_t token = 0;
    bool terminal = false;
    GreedyGenerationStopReason stop_reason =
        GreedyGenerationStopReason::MaximumNewTokens;
  };
  void worker_main() noexcept;
  void validate_submission_batch(const std::vector<Submission> &submissions);
  void record_capacity_rejection();
  void reserve_pending_admission_rights(AdmissionPreparation &, std::size_t);
  void prepare_submission_request(AdmissionPreparation &, Submission &,
                                  const CpuAsyncExecutionRuntimeSnapshot &);
  void finalize_submission_preparation(AdmissionPreparation &);
  void release_unpublished_authority(AdmissionPreparation &) noexcept;
  void validate_prepared_admission(AdmissionPreparation &);
  void publish_prepared_admission(AdmissionPreparation &);
  void ensure_mailbox_workers_started_locked();
  static void apply_close_on_coordinator(void *opaque);
  ClosePublication arm_close_cutoff_locked();
  void publish_armed_close(ClosePublication &) noexcept;
  void await_close_settlement(bool already_stopped);
  void join_mailbox_workers();
  void shutdown_owned_cpu_runtime();
  void coordinator_apply_request_control(std::size_t index) noexcept;
  void coordinator_apply_readiness(std::size_t index,
                                   std::uint64_t generation) noexcept;
  void coordinator_apply_primary(void *work) noexcept;
  void coordinator_after_event() noexcept;
  bool coordinator_process_ready_request(std::size_t index) noexcept;
  bool coordinator_drained_after_close() noexcept;
  bool coordinator_observe_cancellation(Request &) noexcept;
  void coordinator_publish_terminal_ingress(Request &) noexcept;
  void coordinator_arm_stage(Request &) noexcept;
  void coordinator_rearm_stage(Request &) noexcept;
  void coordinator_begin_execution(Request &) noexcept;
  void coordinator_publish_pending(Request &) noexcept;
  void coordinator_retire_active(Request &) noexcept;
  Request &require_coordinator_request(
      std::uint64_t identity, const char *phase,
      vulformer::SourceLocation location = vulformer::SourceLocation::current()) noexcept;
  const Request &require_coordinator_request(
      std::uint64_t identity, const char *phase,
      vulformer::SourceLocation location =
          vulformer::SourceLocation::current()) const noexcept;
  Request *find_locked(Handle handle) noexcept;
  std::optional<PlanningClaim> claim_planning_coordinator();
  PlanningOutcome execute_planning(PlanningClaim);
  void settle_planning(PlanningOutcome);
  void settle_planning_coordinator(PlanningOutcome) noexcept;
  std::optional<FreshPhysicalRoundClaim>
  claim_fresh_physical_round_coordinator(bool saturated_only = false);
  FreshPhysicalRoundOutcome
  execute_fresh_physical_round(FreshPhysicalRoundClaim claim,
                               CpuExecutionProducer *producer,
                               CpuPhysicalBatcher *physical_batcher);
  void settle_completed_round(CompletedPhysicalRound completed);
  void validate_completed_round_for_delivery_coordinator(
      CompletedPhysicalRound completed);
  void settle_completed_round_coordinator(CompletedPhysicalRound completed);
  void settle_unit_results(std::vector<PhysicalMember> &members,
                           BoundedServiceValidatedDeliveryBatch &delivery,
                           UnitRoundMetrics metrics);
  void validate_unit_results(const std::vector<PhysicalMember> &members,
                             const std::vector<UnitResult> &results) const;
  void bind_unit_delivery(const std::vector<PhysicalMember> &members,
                          const std::vector<UnitResult> &results,
                          BoundedServiceValidatedDeliveryBatch &delivery);
  void record_unit_metrics(std::size_t member_count, UnitRoundMetrics metrics);
  std::optional<TerminalUnitAuthority>
  resume_unit_runtime(const PhysicalMember &member,
                      ModelExecutionUnitDelivery &outcome);
  std::optional<CommittedMlaUnit>
  settle_unit_mla(TerminalUnitAuthority terminal);
  std::optional<SamplingAuthority>
  settle_chunk_continuation(CommittedMlaUnit committed);
  void publish_sampled_unit(SampledContinuation sampled);
  void finish_cancelled(Request &request) noexcept;
  void release_execution_authority(Request &request) noexcept;
  void prepare_terminal(Request &request) noexcept;
  void publish_terminal(Request &request) noexcept;
  std::shared_ptr<const ModelPackage> model_;
  Limits limits_;
  std::atomic_size_t compact_state_capacity_;
  RetainedContinuationStore retained_continuations_;
  std::shared_ptr<DeepSeekMlaStorageBudget> compact_storage_budget_;
  std::optional<CpuPhysicalBatcherConfig> cpu_physical_batcher_config_;
  std::size_t prefill_chunk_tokens_ = 0;
  std::shared_ptr<CpuAsyncExecutionRuntime> runtime_;
  bool owns_runtime_ = false;
  std::unique_ptr<CompactReservationAuthority> reservation_;
  std::unique_ptr<ServingSchedulerCore> scheduler_;
  std::unique_ptr<MailboxState> mailbox_;
  PhysicalGemmReadyBuckets physical_ready_;
  // Reserve disjoint legacy identity ranges before independent physical work.
  std::mutex group_identity_mutex_;
  std::uint64_t next_group_identity_ = 1;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests_;
  Counters counters_;
  std::size_t reserved_state_floats_ = 0;
  std::size_t blocked_progress_ = 0;
  DeepSeekTestLogitObserver test_logit_observer_;
  DeepSeekTestDeliveryObserver test_delivery_observer_;
  std::function<void()> test_admitted_work_hook_;
  mutable std::mutex test_mutex_;
  std::atomic<void *> test_planning_hook_context_{nullptr};
  std::atomic<void (*)(void *) noexcept> test_planning_hook_{nullptr};
  std::condition_variable test_condition_;
  bool test_hold_before_admission_ = false;
  bool test_before_admission_entered_ = false;
  bool test_before_admission_released_ = true;
  bool test_hold_cancel_after_publication_ = false;
  bool test_cancel_after_publication_entered_ = false;
  bool test_cancel_after_publication_released_ = true;
  bool test_terminal_detach_entered_ = false;
  bool test_terminal_detach_completed_ = false;
  bool test_hold_after_pending_reservation_ = false;
  bool test_after_pending_reservation_entered_ = false;
  bool test_after_pending_reservation_released_ = true;
  bool test_close_cutoff_armed_ = false;
};

} // namespace vulformer
