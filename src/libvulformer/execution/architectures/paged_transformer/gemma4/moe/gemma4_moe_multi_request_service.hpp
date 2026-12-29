#pragma once

#include "execution/architectures/paged_transformer/common/compiled_decode_batch.hpp"
#include "execution/architectures/paged_transformer/common/paged_transformer_multi_request_service.hpp"

#include "execution/architectures/common/generation_status.hpp"
#include "execution/architectures/common/request_sampler.hpp"
#include "execution/architectures/common/typed_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/common/paged_service_phase_authority.hpp"
#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_m17_execution.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/service_runtime/bounded_service_coordinator.hpp"
#include "execution/service_runtime/bounded_service_state.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"
#include "kv/cpu_layered_kv_page_manager.hpp"
#include "scheduler/serving_token_reservation.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/physical_operation/provider_readiness.hpp"
#include "vulkan_runtime.hpp"
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include "core/source_location.hpp"
#include <span>
#include <stdexcept>
#include <thread>

namespace vulformer {

#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
class CompiledDecodeProgramProvider;
enum class TransformerVulkanLayerResume;
#endif

using Gemma4MoeMultiRequestLimits = PagedRoutedServiceLimits;

// Resolve the maximum physical and workspace requirement across every step
// of one request before the service admits or reserves KV state for it.
Gemma4MoePhysicalRequirements plan_gemma4_moe_service_request(
    const Gemma4MoeModelPackage &model,
    const RequestPagedKvState &empty_request_state, std::size_t prompt_tokens,
    std::size_t maximum_new_tokens, std::size_t prefill_chunk_tokens,
    std::size_t gemm_split_capacity, std::size_t physical_page_tokens = 0);

struct Gemma4MoeMultiRequestGeneration {
  std::size_t max_new_tokens = 0;
  std::set<std::int64_t> eos_token_ids;
  GenerationLogitObserver logit_observer;
  GenerationTeacherForcing teacher_forcing;
  BasicSamplingPolicy basic_sampling;
};

struct Gemma4MoeMultiRequestSubmission {
  ModelExecutionRequestId request_id;
  std::vector<std::int64_t> prompt;
  Gemma4MoeMultiRequestGeneration generation;
};

struct Gemma4MoeMultiRequestHandle {
  ModelExecutionRequestId request_id;
  std::uint64_t request_epoch = 0;
};

enum class Gemma4MoeMultiRequestLifecycle {
  Created,
  Running,
  Stopping,
  Stopped
};

enum class Gemma4MoeMultiRequestPhase {
  Pending,
  Prefill,
  Decode,
  Executing,
  ResultWaiting,
  Cancelled
};

struct Gemma4MoeMultiRequestResult {
  Gemma4MoeMultiRequestHandle handle;
  std::size_t prompt_token_count = 0;
  std::vector<std::int64_t> generated_token_ids;
  GreedyGenerationStopReason stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  bool cancelled = false;
};

struct Gemma4MoeMultiRequestCounters {
  bool operator==(const Gemma4MoeMultiRequestCounters &) const = default;

  std::uint64_t submission_attempts = 0;
  std::uint64_t admissions = 0;
  std::uint64_t capacity_rejections = 0;
  std::uint64_t completed = 0;
  std::uint64_t cancelled = 0;
  std::uint64_t prefill_steps = 0;
  std::uint64_t decode_steps = 0;
  std::uint64_t generated_tokens = 0;
  std::uint64_t kv_reservation_events = 0;
  std::uint64_t kv_commit_events = 0;
  std::uint64_t kv_release_events = 0;
  std::uint64_t kv_peak_reserved_pages = 0;
  std::uint64_t m17_admitted_groups = 0;
  std::uint64_t m17_completed_groups = 0;
  std::uint64_t m17_acknowledged_groups = 0;
  std::uint64_t m17_gemm_n_jobs = 0;
  std::uint64_t m17_attention_tiles = 0;
  std::uint64_t m17_attention_reductions = 0;
  std::uint64_t model_coroutine_units = 0;
  std::uint64_t synchronous_legacy_fallbacks = 0;
  std::uint64_t scheduler_operations = 0;
  std::uint64_t common_physical_publications = 0;
  std::uint64_t common_physical_claims = 0;
  std::uint64_t common_physical_multi_member_claims = 0;
  std::uint64_t common_physical_deliveries = 0;
  std::uint64_t common_physical_gemm_rows = 0;
  std::uint64_t expert_routed_rows = 0;
  std::vector<std::uint64_t> expert_memberships;
  std::uint64_t expert_multi_request_claims = 0;
  std::uint64_t expert_different_m_claims = 0;
  std::uint64_t vulkan_selector_rounds = 0;
  std::uint64_t vulkan_selector_multi_member_rounds = 0;
  std::uint64_t committed_page_h2d_operations = 0;
  std::uint64_t committed_page_h2d_bytes = 0;
  std::uint64_t cancellation_forwarding_publications = 0;
  std::uint64_t vulkan_direct_compiled_decode_rounds = 0;
  std::uint64_t vulkan_direct_compiled_decode_steps = 0;
  std::uint64_t collected_results = 0;
};

struct Gemma4MoeMultiRequestSnapshot {
  Gemma4MoeMultiRequestLifecycle lifecycle =
      Gemma4MoeMultiRequestLifecycle::Created;
  Gemma4MoeMultiRequestLimits limits;
  std::size_t pending = 0;
  std::size_t executing = 0;
  std::size_t retained_results = 0;
  int kv_total_pages = 0;
  int kv_used_pages = 0;
  int kv_total_slots = 0;
  int kv_used_slots = 0;
  bool owns_cpu_runtime = true;
  Gemma4MoeMultiRequestCounters counters;
  CpuAsyncExecutionRuntimeSnapshot m17_runtime;
  std::size_t physical_ready = 0;
  std::size_t physical_outstanding_claims = 0;
  CpuPhysicalBatcherSnapshot physical_batcher;
};

struct Gemma4MoeTestExpertClaimEvidence {
  std::size_t expert_id = 0;
  Gemma4MoeExpertProjection projection = Gemma4MoeExpertProjection::Gate;
  PhysicalGemmSemantic semantic = PhysicalGemmSemantic::FfnProjection;
  std::vector<Gemma4MoeExpertClaimMemberEvidence> members;
};

// Direct service tests may observe the exact coordinator/capacity ordering
// without changing production scheduling. The hook is null in ordinary use;
// it must be installed before Start and retained until Shutdown.
enum class Gemma4MoeCoordinatorTestEvent : std::uint8_t {
  PhysicalE02MemberDelivered,
  DeferredE02MemberDelivered,
  PrimarySettlementAcknowledged,
  ObservationSettlementAcknowledged,
  CoordinatorReadyInserted,
  CoordinatorTargetConsumed,
  PrimaryClaimRetired,
  PrimaryCapacityAvailable,
  ObservationClaimRetired,
  ObservationCapacityAvailable,
  SchedulerPoll,
  ProgressCallbackSettledContinued,
  ProgressCallbackSettledBlocked,
  CancellationControlApplied,
  DeferredOriginPrepared,
  DeferredOriginRetained,
};

struct Gemma4MoeCoordinatorTestObservation {
  Gemma4MoeCoordinatorTestEvent event =
      Gemma4MoeCoordinatorTestEvent::PrimarySettlementAcknowledged;
  std::size_t request_index = std::numeric_limits<std::size_t>::max();
  std::uint64_t stage_generation = 0;
};

using Gemma4MoeCoordinatorTestHook =
    void (*)(void *, Gemma4MoeCoordinatorTestObservation) noexcept;

class Gemma4MoeMultiRequestService final
    : public TypedMultiRequestService<
          Gemma4MoeMultiRequestSubmission, Gemma4MoeMultiRequestHandle,
          Gemma4MoeMultiRequestResult, Gemma4MoeMultiRequestSnapshot> {
public:
  Gemma4MoeMultiRequestService(
      std::shared_ptr<const Gemma4MoeModelPackage> model,
      std::shared_ptr<CpuLayeredKvPageManager> page_manager,
      Gemma4MoeMultiRequestLimits limits, std::size_t prefill_chunk_tokens,
      std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime = {}
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<TransformerVulkanBackend> vulkan_backend = {},
      std::shared_ptr<VulkanRuntime> gpu_kv_runtime = {},
      int gpu_kv_tokens_per_page = 0
#endif
  );
  ~Gemma4MoeMultiRequestService() override;
  Gemma4MoeMultiRequestService(const Gemma4MoeMultiRequestService &) = delete;
  Gemma4MoeMultiRequestService &
  operator=(const Gemma4MoeMultiRequestService &) = delete;

  Gemma4MoeMultiRequestHandle
  submit(Gemma4MoeMultiRequestSubmission submission);
  std::vector<Gemma4MoeMultiRequestHandle> submit_batch(
      std::vector<Gemma4MoeMultiRequestSubmission> submissions) override;
  void start() override;
  bool cancel(Gemma4MoeMultiRequestHandle handle) override;
  void resume_progress(Gemma4MoeMultiRequestHandle handle) noexcept override;
  std::optional<Gemma4MoeMultiRequestResult>
  wait_result(Gemma4MoeMultiRequestHandle handle) override;
  std::shared_ptr<const ServiceExecutionActivity>
  execution_activity() const noexcept override;
  void set_completion_callback(
      std::function<void(std::uint64_t)> completion_callback) override;
  void set_progress_callback(std::function<bool(std::uint64_t, std::int64_t)>
                                 progress_callback) override;
  Gemma4MoeMultiRequestSnapshot snapshot() const override;
  void shutdown() override;

  void test_only_set_next_admitted_work_hook(std::function<void()> hook);
  void test_only_set_planning_hook(void *context,
                                   void (*hook)(void *) noexcept) noexcept;
  void test_only_cancel_at_unit_index(int unit_index);
  void test_only_hold_next_admitted_work(bool hold);
  bool test_only_wait_inside_admitted_work();
  void test_only_hold_next_before_admission(bool hold);
  bool test_only_wait_before_admission();
  // Enable the off-coordinator full-logit observer before service start.
  void test_only_enable_last_logits_observation();
  void test_only_hold_next_diagnostic_observation(bool hold);
  bool test_only_wait_inside_diagnostic_observation();
  void test_only_hold_vulkan_ready_notifications(bool hold);
  bool test_only_wait_vulkan_ready_notifications(std::uint64_t count);
  // Install an allocation-free observer for deterministic mailbox ordering
  // tests.
  void test_only_set_coordinator_event_hook(
      void *context, Gemma4MoeCoordinatorTestHook hook) noexcept;
  std::vector<float> test_only_last_logits() const;
  void test_only_enable_conformance_capture();
  Gemma4MoeTestExpertClaimEvidence test_only_expert_claim_evidence() const;
  std::vector<float>
  test_only_logits_for_request(ModelExecutionRequestId request_id) const;

private:
  friend struct Aext6Gemma4MoePhaseAccess;
  friend struct ServiceCloseHandoffTestAccess;
  struct Request;
  struct PrimaryWork;
  struct ObservationWork;
  struct CancellationWork;
  struct MailboxState;
  struct AdmissionPreparation;
  // A resumed unit remains coordinator-confined and owns terminal logits,
  // when present, until matching KV and scheduler settlement authorizes
  // sampling.
  struct ResumedUnitAuthority {
    Request *request = nullptr;
    TensorHandle logits;
    std::size_t token_count = 0;
    bool terminal = false;
    PagedServicePhaseAuthority authority;
    ResumedUnitAuthority(Request &, TensorHandle, std::size_t, bool) noexcept;
    ResumedUnitAuthority(const ResumedUnitAuthority &) = delete;
    ResumedUnitAuthority &operator=(const ResumedUnitAuthority &) = delete;
    ResumedUnitAuthority(ResumedUnitAuthority &&) noexcept = default;
    ResumedUnitAuthority &operator=(ResumedUnitAuthority &&) = delete;
  };
  // This one-shot value exists only after terminal runtime output and its KV
  // transaction have been committed. It remains coordinator-confined until
  // the request's retained settlement reservation transfers logits to the
  // sampling executor.
  struct SamplingAuthority {
    Request *request = nullptr;
    TensorHandle logits;
    PagedServicePhaseAuthority authority;
    SamplingAuthority(Request &, TensorHandle) noexcept;
    SamplingAuthority(const SamplingAuthority &) = delete;
    SamplingAuthority &operator=(const SamplingAuthority &) = delete;
    SamplingAuthority(SamplingAuthority &&) noexcept = default;
    SamplingAuthority &operator=(SamplingAuthority &&) = delete;
  };
  // A sampled continuation carries one coordinator-validated token and stop
  // decision into exactly one request-state publication.
  struct SampledContinuation {
    Request *request = nullptr;
    std::int64_t token = 0;
    bool terminal = false;
    GreedyGenerationStopReason stop_reason =
        GreedyGenerationStopReason::MaximumNewTokens;
    PagedServicePhaseAuthority authority;
    SampledContinuation(Request &request, std::int64_t token, bool terminal,
                        GreedyGenerationStopReason stop_reason) noexcept
        : request(&request), token(token), terminal(terminal),
          stop_reason(stop_reason) {}
    SampledContinuation(const SampledContinuation &) = delete;
    SampledContinuation &operator=(const SampledContinuation &) = delete;
    SampledContinuation(SampledContinuation &&) noexcept = default;
    SampledContinuation &operator=(SampledContinuation &&) = delete;
  };
  struct PlanningClaim {
    Gemma4MoeMultiRequestHandle handle;
    ServingUnitStart unit;
    std::span<const std::int64_t> prompt_tokens;
    std::int64_t decode_token = 0;
    bool prefill = false;
    std::size_t tensor_arena_float_capacity = 0;
    std::shared_ptr<const Gemma4MoeModelPackage> model;
    std::shared_ptr<const DenseTransformerExecutionModel> cpu_model;
    std::shared_ptr<RequestPagedKvState> paged;
#ifdef VULFORMER_ENABLE_VULKAN
    std::shared_ptr<VulkanKvRequestReservation> gpu_reservation;
#endif
    BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
    PagedServicePhaseAuthority authority;
  };
  struct PlanningOutcome {
    Gemma4MoeMultiRequestHandle handle;
    ServingUnitStart unit;
    bool prefill = false;
    std::shared_ptr<Gemma4MoeStepPlan> plan;
    std::unique_ptr<ModelExecutionRequestRuntimeController> runtime;
    std::vector<PendingModelOperation> pending_operations;
    ServingPreparedCpuRequestPlan scheduler_plan_storage;
    BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
    PagedServicePhaseAuthority authority;
  };
  // One construction-time compact descriptor owns all dynamic storage needed
  // by one physical round. Its slot remains checked out across worker
  // execution and optional provider suspension, then returns with capacity
  // intact only after exact coordinator settlement.
  struct PhysicalRoundStorage {
    ServingCpuRound scheduler_round;
    std::vector<Gemma4MoePhysicalMember> members;
    std::vector<BoundedServiceCoordinator::SettlementReservation *>
        reservations;
    std::vector<Gemma4MoeUnitResult> results;
    BoundedServiceValidatedDeliveryBatch delivery;
    Gemma4MoeUnitRoundMetrics metrics;
#ifdef VULFORMER_ENABLE_VULKAN
    std::vector<ProviderSubmissionIdentity> provider_submissions;
    CompiledDecodeBatch direct_decode;
#endif
    bool checked_out = false;

    void clear() noexcept;
  };
  struct PhysicalRoundClaim {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    bool needs_producer = false;
    std::function<void()> admitted_work_hook;
    std::shared_ptr<const Gemma4MoeModelPackage> model;
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime;
#ifdef VULFORMER_ENABLE_VULKAN
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
#endif
    PagedServicePhaseAuthority authority;
  };
  // Workers freeze all lower-owner observations around the exact physical
  // interval. The coordinator applies only this fixed POD and never calls an
  // E05, E06, or backend snapshot while mutating service state.
  struct PhysicalRoundObservation {
    Gemma4MoeUnitRoundMetrics *metrics = nullptr;
    bool cancelled_before_execution = false;
#ifdef VULFORMER_ENABLE_VULKAN
    std::uint64_t vulkan_selector_rounds = 0;
    std::uint64_t vulkan_selector_multi_member_rounds = 0;
    std::uint64_t committed_page_h2d_operations = 0;
    std::uint64_t committed_page_h2d_bytes = 0;
#endif
  };
  struct PhysicalRoundOutcome {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    PhysicalRoundObservation observation;
    std::shared_ptr<const Gemma4MoeModelPackage> model;
#ifdef VULFORMER_ENABLE_VULKAN
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
#endif
    PagedServicePhaseAuthority authority;
  };
#ifdef VULFORMER_ENABLE_VULKAN
  struct DirectCompiledDecodeClaim {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    std::shared_ptr<CompiledDecodeProgramProvider> backend;
    PagedServicePhaseAuthority authority;
  };
  // The worker returns a completed neutral result; the existing phase
  // authority remains the single permission for coordinator publication.
  struct DirectCompiledDecodeOutcome {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    CompiledDecodeResult result;
    PagedServicePhaseAuthority authority;
  };
  struct DeferredVulkanRound {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    PhysicalRoundObservation observation;
    std::shared_ptr<TransformerVulkanBackend> backend;
    std::size_t member_count = 0;
  };
  // E07 retains each original physical bank until its final member settles.
  using DeferredVulkanOriginOwner =
      BoundedServiceRetainedMemberOwner<DeferredVulkanRound>;
  using DeferredVulkanOriginLease = DeferredVulkanOriginOwner::MemberLease;
  struct DeferredVulkanCandidate {
    std::uint64_t round = 0;
    std::size_t member = 0;
    std::size_t unit = 0;
    std::size_t rows = 0;
    bool ready = false;
    bool selected = false;
  };
  struct DeferredVulkanResumeSlot {
    std::vector<DeferredVulkanCandidate> candidates;
    std::vector<Gemma4MoePhysicalMember> members;
    std::vector<BoundedServiceCoordinator::SettlementReservation *>
        reservations;
    std::vector<Gemma4MoeUnitResult> results;
    BoundedServiceValidatedDeliveryBatch delivery;
    std::vector<ProviderSubmissionIdentity> submissions;
    std::vector<DeferredVulkanOriginLease> origin_leases;
    std::vector<ProviderReadyRoute> resume_routes;
    std::vector<TransformerVulkanLayerResume> resume_dispositions;
    std::vector<ServingOperation> completed_operations;
    std::vector<unsigned char> completed_members;

    void clear() noexcept;
  };
  struct DeferredVulkanRoundClaim {
    std::size_t slot = 0;
    std::shared_ptr<TransformerVulkanBackend> backend;
    DeferredVulkanResumeSlot resume;
    PagedServicePhaseAuthority authority;
  };
  struct DeferredVulkanRoundOutcome {
    std::size_t slot = 0;
    std::shared_ptr<TransformerVulkanBackend> backend;
    DeferredVulkanResumeSlot resume;
    PagedServicePhaseAuthority authority;
  };
#endif
  void publish_prepared_semantic_unit(Request &request) noexcept;
  bool worker_main(bool one_claim) noexcept;
  void observation_worker_main() noexcept;
  void cancellation_worker_main() noexcept;
  // Validate batch input and current coordinator capacity before preparation.
  void validate_submission_batch(
      const std::vector<Gemma4MoeMultiRequestSubmission> &submissions);
  // Resolve page geometry and logical capacity from the selected KV owner.
  std::size_t kv_tokens_per_page() const noexcept;
  std::size_t kv_total_page_capacity() const noexcept;
  // Observe coordinator-owned logical charges through its snapshot POD.
  std::size_t kv_used_page_count() const noexcept;
  std::size_t kv_used_slot_count() const noexcept;
  // Record one recoverable capacity rejection on the coordinator-owned ledger.
  void record_capacity_rejection();
  // Reserve every pending-ingress right before allocating request payloads.
  void reserve_pending_admission_rights(AdmissionPreparation &preparation,
                                        std::size_t count);
  // Prepare one request and all of its fallible pre-admission ownership.
  void prepare_submission_request(
      AdmissionPreparation &preparation,
      Gemma4MoeMultiRequestSubmission &submission,
      const CpuAsyncExecutionRuntimeSnapshot &runtime_capacity);
  // Freeze handles and scheduler specifications after request preparation.
  void finalize_submission_preparation(AdmissionPreparation &preparation);
  // Admit every prepared request to the selected backend before publication.
  void admit_prepared_backend_requests(AdmissionPreparation &preparation);
  // Release every authority still owned by an unpublished admission batch.
  void
  release_unpublished_authority(AdmissionPreparation &preparation) noexcept;
  // Revalidate mutable coordinator capacity after fallible preparation.
  void validate_prepared_admission(AdmissionPreparation &preparation);
  // Publish one fully prepared batch through the no-fail coordinator boundary.
  void publish_prepared_admission(AdmissionPreparation &preparation);
  // Create the fixed outbound executors while the lifecycle gate is held.
  void ensure_mailbox_workers_started_locked();
  // Apply the irreversible Close transition on the coordinator thread.
  static void apply_close_on_coordinator(void *opaque);
  // Bind a cutoff under admission/lifecycle gates; publish its handoff outside.
  std::optional<BoundedServiceCoordinator::ClosePublication>
  arm_close_cutoff_locked();
  // Wait for coordinator settlement after the caller has released mailbox
  // gates.
  void await_close_settlement(bool already_stopped);
  // Close and join every outbound executor after coordinator producers stop.
  void join_mailbox_workers();
  // Stop the privately owned CPU runtime after all service executors are
  // joined.
  void shutdown_owned_cpu_runtime();
  void coordinator_schedule_cancellation(Request &request) noexcept;
  void coordinator_apply_request_control(std::size_t index) noexcept;
  void coordinator_apply_primary(void *work) noexcept;
  void coordinator_apply_observation(void *work) noexcept;
  // Apply one sampled token after any requested diagnostic copy has retired.
  void coordinator_apply_sampled_token(Request &request) noexcept;
  void coordinator_apply_readiness(std::size_t index,
                                   std::uint64_t generation) noexcept;
  bool coordinator_process_ready_request(std::size_t index) noexcept;
  void coordinator_after_event() noexcept;
  bool coordinator_observe_cancellation(Request &request) noexcept;
  void coordinator_publish_terminal_ingress(Request &request) noexcept;
  void publish_snapshot_pod() noexcept;
  bool coordinator_drained_after_close() noexcept;
  void coordinator_begin_execution(Request &request) noexcept;
  void coordinator_publish_pending(Request &request) noexcept;
  void coordinator_retire_active(Request &request) noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  std::optional<DirectCompiledDecodeClaim>
  claim_direct_compiled_decode_coordinator();
  DirectCompiledDecodeOutcome
  execute_direct_compiled_decode(DirectCompiledDecodeClaim claim);
  std::optional<DirectCompiledDecodeClaim>
  settle_direct_compiled_decode(DirectCompiledDecodeOutcome outcome);
  void settle_direct_compiled_decode_coordinator(
      DirectCompiledDecodeOutcome outcome);
  std::vector<ServingUnitStart> staged_unit_starts_;
  bool direct_compiled_decode_probe_waiting_ = false;
  bool direct_compiled_decode_probe_priority_ = false;
#endif
  std::optional<PlanningClaim> claim_planning_coordinator();
  PlanningOutcome execute_planning(PlanningClaim claim);
  void settle_planning(PlanningOutcome outcome);
  void settle_planning_coordinator(PlanningOutcome outcome) noexcept;
  void execute_one(std::uint64_t identity);
  std::optional<PhysicalRoundClaim> claim_physical_round();
  enum class PhysicalRoundCompleteness { Any, SaturatedOnly };
  std::optional<PhysicalRoundClaim> claim_physical_round_coordinator(
      PhysicalRoundCompleteness completeness = PhysicalRoundCompleteness::Any);
  PhysicalRoundOutcome execute_physical_round(PhysicalRoundClaim claim);
  PhysicalRoundOutcome
  cancel_physical_round_before_execution(PhysicalRoundClaim claim) noexcept;
  PhysicalRoundOutcome
  execute_physical_round_with_resources(PhysicalRoundClaim claim,
                                        CpuExecutionProducer *producer,
                                        CpuPhysicalBatcher *physical_batcher);
  void settle_physical_round(PhysicalRoundOutcome outcome);
  void validate_physical_round_for_delivery_coordinator(
      PhysicalRoundOutcome &outcome);
  void settle_physical_round_coordinator(PhysicalRoundOutcome outcome);
#ifdef VULFORMER_ENABLE_VULKAN
  void prepare_gpu_sampling_draw(Request &request, int logical_begin);
  void record_ordinary_gpu_decode_visit(const ServingOperation &operation);
  std::optional<DeferredVulkanRoundClaim> claim_deferred_vulkan_round();
  std::optional<DeferredVulkanRoundClaim>
  claim_deferred_vulkan_round_coordinator();
  static std::optional<std::size_t> select_deferred_vulkan_unit(
      std::span<const DeferredVulkanCandidate> candidates,
      std::size_t max_members, std::size_t max_rows) noexcept;
  void populate_deferred_vulkan_candidates_locked(
      std::vector<DeferredVulkanCandidate> &candidates) const noexcept;
  DeferredVulkanRoundOutcome
  execute_deferred_vulkan_round(DeferredVulkanRoundClaim claim);
  void settle_deferred_vulkan_round(DeferredVulkanRoundOutcome outcome);
  void validate_deferred_round_for_delivery_coordinator(
      DeferredVulkanRoundOutcome &outcome);
  void
  settle_deferred_vulkan_round_coordinator(DeferredVulkanRoundOutcome outcome);
  void retain_deferred_vulkan_round(PhysicalRoundOutcome outcome);
  void retain_deferred_vulkan_round_coordinator(PhysicalRoundOutcome outcome);
#endif
  void finish_cancelled(Request &request) noexcept;
  void prepare_terminal(Request &request) noexcept;
  void publish_terminal(Request &request) noexcept;
  void release_kv(Request &request) noexcept;
  void settle_unit_results(
      std::vector<Gemma4MoePhysicalMember> &members,
      BoundedServiceValidatedDeliveryBatch &delivery,
      PhysicalRoundObservation observation, bool record_observation = true,
      std::span<const Gemma4MoeUnitResult> physical_results = {});
  void validate_unit_results_locked(
      const std::vector<Gemma4MoePhysicalMember> &members,
      const std::vector<Gemma4MoeUnitResult> &results) const;
  void
  bind_unit_delivery_locked(const std::vector<Gemma4MoePhysicalMember> &members,
                            const std::vector<Gemma4MoeUnitResult> &results,
                            BoundedServiceValidatedDeliveryBatch &delivery);
  void apply_unit_observation_locked(std::size_t member_count,
                                     PhysicalRoundObservation observation);
  static void publish_physical_batcher_snapshot(
      void *context, const CpuPhysicalBatcherSnapshot &snapshot) noexcept;
  std::optional<ResumedUnitAuthority>
  resume_unit_runtime_locked(const Gemma4MoePhysicalMember &member,
                             ModelExecutionUnitDelivery &outcome);
  std::optional<SamplingAuthority>
  settle_unit_kv_locked(ResumedUnitAuthority resumed);
  void apply_sampled_continuation(SampledContinuation sampled);
  bool has_ready_vulkan_round_locked() const noexcept;
  void collect_vulkan_ready_routes_locked() noexcept;
  Request *find_locked(Gemma4MoeMultiRequestHandle handle);
  // Resolve coordinator-confined request authority or report its exact phase.
  Request &require_coordinator_request(
      std::uint64_t identity, const char *phase,
      vulformer::SourceLocation location = vulformer::SourceLocation::current()) noexcept;
  const Request &require_coordinator_request(
      std::uint64_t identity, const char *phase,
      vulformer::SourceLocation location =
          vulformer::SourceLocation::current()) const noexcept;
  // Publish a new coordinator-owned request-stage generation into the ready
  // set.
  void coordinator_arm_stage(Request &request) noexcept;
  // Re-arm an existing request-stage generation after bounded backpressure.
  void coordinator_rearm_stage(Request &request) noexcept;
  // Forward an opt-in ordering event without affecting ordinary scheduling.
  void test_only_trace_coordinator_event(
      Gemma4MoeCoordinatorTestEvent event,
      std::size_t request_index = std::numeric_limits<std::size_t>::max(),
      std::uint64_t stage_generation = 0) const noexcept;
  // Pause fallible request preparation without retaining the admission gate.
  void test_only_wait_submission_preparation();
  // Observe whether the dedicated Close cutoff has been published.
  bool test_only_close_requested() const noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  // Replace the live operation kind for route-association death evidence.
  void test_only_substitute_running_operation_kind(
      Gemma4MoeMultiRequestHandle handle, ServingYieldedOperationKind kind);
#endif

  std::shared_ptr<const Gemma4MoeModelPackage> model_;
  std::shared_ptr<CpuLayeredKvPageManager> page_manager_;
  std::unique_ptr<ServingRequestSlotTokenReservations>
      scheduler_slot_reservations_;
  Gemma4MoeMultiRequestLimits limits_;
  const std::optional<CpuPhysicalBatcherConfig> physical_batcher_config_;
  std::size_t prefill_chunk_tokens_ = 0;
  std::shared_ptr<CpuAsyncExecutionRuntime> runtime_;
  std::unique_ptr<ServingSchedulerCore> scheduler_;
  std::unique_ptr<MailboxState> mailbox_;
  PhysicalGemmReadyBuckets physical_ready_;
  std::uint64_t execution_model_identity_ = 0;
  std::atomic<std::uint64_t> next_group_identity_{1};
  bool owns_runtime_ = false;
  std::size_t active_service_phases_ = 0;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests_;
  std::size_t planned_kv_pages_ = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  std::size_t gpu_kv_total_pages_ = 0;
#endif
  Gemma4MoeMultiRequestCounters counters_;
  std::function<void()> test_admitted_work_hook_;
  std::atomic<void *> test_planning_hook_context_{nullptr};
  std::atomic<void (*)(void *) noexcept> test_planning_hook_{nullptr};
  std::atomic<void *> test_coordinator_hook_context_{nullptr};
  std::atomic<Gemma4MoeCoordinatorTestHook> test_coordinator_hook_{nullptr};
  std::size_t blocked_progress_ = 0;
  Gemma4MoeTestExpertClaimCapture test_expert_claim_capture_;
  std::vector<Gemma4MoeExpertClaimMemberEvidence>
      test_expert_claim_member_storage_;
  struct TestLogitsCapture {
    ModelExecutionRequestId request_id;
    std::vector<float> storage;
    std::size_t size = 0;
  };
  std::shared_ptr<const DenseTransformerExecutionModel> cpu_model_;
  bool test_conformance_capture_enabled_ = false;
  std::vector<TestLogitsCapture> test_logits_capture_;
  mutable std::mutex test_mutex_;
  std::condition_variable test_condition_;
  bool test_hold_work_ = false;
  bool test_work_entered_ = false;
  bool test_work_released_ = true;
  bool test_hold_before_admission_ = false;
  bool test_before_admission_entered_ = false;
  bool test_before_admission_released_ = true;
  bool test_hold_submission_preparation_ = false;
  bool test_submission_preparation_entered_ = false;
  bool test_submission_preparation_released_ = true;
  bool test_hold_diagnostic_observation_ = false;
  bool test_diagnostic_observation_entered_ = false;
  bool test_diagnostic_observation_released_ = true;
  std::atomic<bool> test_logits_observation_enabled_{false};
  std::vector<float> test_last_logits_;
  int test_cancel_unit_index_ = -1;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend_;
  std::shared_ptr<VulkanRuntime> gpu_kv_runtime_;
  std::optional<VulkanRequestHeapCapacityBaseline>
      gpu_request_capacity_baseline_;
  int gpu_kv_tokens_per_page_ = 0;
  std::optional<ProviderRouteTargets<Request>> vulkan_route_targets_;
  std::unique_ptr<DeferredVulkanOriginOwner> deferred_vulkan_origins_;
  std::vector<std::optional<DeferredVulkanResumeSlot>>
      deferred_vulkan_resume_slots_;
  mutable std::vector<DeferredVulkanCandidate>
      deferred_vulkan_predicate_candidates_;
  std::uint64_t next_deferred_vulkan_round_identity_ = 1;
  std::atomic<std::uint64_t> vulkan_ready_notifications_{0};
  ProviderReadinessGeneration observed_vulkan_readiness_;
  bool vulkan_readiness_claim_deferred_ = false;
  std::atomic<bool> test_hold_vulkan_ready_notifications_{false};
  std::size_t cohort_worker_count_ = 1;
#endif
};

template <typename FamilyPackage> class Gemma4MoeMultiRequestBinding final {
public:
  using family_package_type = FamilyPackage;
  using service_type = Gemma4MoeMultiRequestService;

  Gemma4MoeMultiRequestBinding(
      std::shared_ptr<const FamilyPackage> package,
      std::shared_ptr<CpuLayeredKvPageManager> page_manager,
      Gemma4MoeMultiRequestLimits limits, std::size_t prefill_chunk_tokens,
      std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime = {}
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<TransformerVulkanBackend> vulkan_backend = {}
#endif
      )
      : package_(require_package(std::move(package))),
        service_(std::make_unique<Gemma4MoeMultiRequestService>(
            package_->execution_model(), std::move(page_manager), limits,
            prefill_chunk_tokens, std::move(shared_cpu_runtime)
#ifdef VULFORMER_ENABLE_VULKAN
                                      ,
            std::move(vulkan_backend)
#endif
                )) {
  }

  Gemma4MoeMultiRequestBinding(Gemma4MoeMultiRequestBinding &&) noexcept =
      default;
  Gemma4MoeMultiRequestBinding &
  operator=(Gemma4MoeMultiRequestBinding &&) noexcept = delete;
  Gemma4MoeMultiRequestBinding(const Gemma4MoeMultiRequestBinding &) = delete;
  Gemma4MoeMultiRequestBinding &
  operator=(const Gemma4MoeMultiRequestBinding &) = delete;

  service_type &service() noexcept { return *service_; }
  const service_type &service() const noexcept { return *service_; }
  const std::shared_ptr<const FamilyPackage> &family_package() const noexcept {
    return package_;
  }

private:
  static std::shared_ptr<const FamilyPackage>
  require_package(std::shared_ptr<const FamilyPackage> package) {
    if (!package)
      throw std::invalid_argument(
          "Gemma4Moe service binding requires a family package");
    return package;
  }

  std::shared_ptr<const FamilyPackage> package_;
  std::unique_ptr<service_type> service_;
};

} // namespace vulformer
