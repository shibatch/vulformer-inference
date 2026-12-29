#pragma once

#include "execution/architectures/common/typed_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/common/paged_service_phase_authority.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_physical_execution.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_m17_operation_runnables.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_generation_policy.hpp"
#include "execution/service_runtime/bounded_service_coordinator.hpp"
#include "execution/service_runtime/bounded_service_state.hpp"
#include "scheduler/serving_token_reservation.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/compiled_decode_batch.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/physical_operation/provider_readiness.hpp"
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <set>
#include <source_location>
#include <span>
#include <thread>

namespace vulformer {

class OperationDriverExecutionReceipt;

struct Gemma4MultiRequestLimits {
  std::size_t max_active_requests = 8;
  std::size_t max_pending_submissions = 8;
  std::size_t max_ready_work = 8;
  std::size_t max_batch_members = 8;
  std::size_t max_packed_rows = 2048;
  std::size_t max_shared_workspace_bytes = 2048 * 160 * sizeof(float);
  std::size_t max_completed_results = 8;
  std::size_t worker_count = 1;
  std::size_t max_m17_admitted_groups = 8;
  std::size_t max_m17_external_ready = 64;
  std::size_t max_m17_internal_ready = 16;
  std::size_t max_m17_completions = 8;
  std::size_t max_m17_producers = 9;
  std::size_t max_m17_provisional_bytes = 2048 * 1024 * sizeof(float);
  std::size_t max_request_conversion_scratch_bytes =
      std::numeric_limits<std::size_t>::max();
  void validate(bool cpu_math = true) const;
};

struct Gemma4MultiRequestSubmission {
  ModelExecutionRequestId request_id;
  std::vector<std::int64_t> prompt;
  GreedyGenerationConfig generation;
  Gemma4StepTensorFactory tensor_factory;
};

enum class Gemma4MultiRequestLifecycle { Created, Running, Stopping, Stopped };
enum class Gemma4MultiRequestPhase {
  Pending,
  Prefill,
  Decode,
  OperationReady,
  OperationRunning,
  Prepared,
  Executing,
  Executed,
  DeliveryInProgress,
  Delivered,
  ResultWaiting,
  Cancelled
};

struct Gemma4MultiRequestHandle {
  ModelExecutionRequestId request_id;
  std::uint64_t request_epoch = 0;
};

struct Gemma4MultiRequestResult {
  Gemma4MultiRequestHandle handle;
  std::optional<Gemma4GenerationResult> generation;
  bool cancelled = false;
  std::vector<std::int64_t> cancelled_generated_token_ids;
};

struct Gemma4MultiRequestCounters {
  std::uint64_t submission_attempts = 0;
  std::uint64_t admissions = 0;
  std::uint64_t capacity_rejections = 0;
  std::uint64_t completed = 0;
  std::uint64_t cancelled = 0;
  std::uint64_t prefill_jobs = 0;
  std::uint64_t decode_jobs = 0;
  std::uint64_t generated_tokens = 0;
  std::uint64_t kv_reservation_events = 0;
  std::uint64_t kv_commit_events = 0;
  std::uint64_t kv_release_events = 0;
  std::uint64_t kv_committed_tokens = 0;
  std::uint64_t kv_peak_reserved_pages = 0;
  std::uint64_t batches = 0;
  std::uint64_t batch_members = 0;
  std::uint64_t multi_member_batches = 0;
  std::uint64_t packed_embedding_batches = 0;
  std::uint64_t packed_embedding_members = 0;
  std::uint64_t packed_embedding_rows = 0;
  std::uint64_t truthful_single_member_batches = 0;
  std::uint64_t physical_packed_invocations = 0;
  std::uint64_t m17_submissions = 0;
  std::uint64_t m17_completions = 0;
  std::uint64_t m17_attention_operations = 0;
  std::uint64_t m17_ffn_operations = 0;
  std::uint64_t m17_ple_operations = 0;
  std::uint64_t m17_ple_conditioning_operations = 0;
  std::uint64_t m17_finalization_operations = 0;
  std::uint64_t m17_gemm_n_jobs = 0;
  std::uint64_t m17_attention_tiles = 0;
  std::uint64_t m17_attention_reductions = 0;
  std::uint64_t m17_packed_gemm_batches = 0;
  std::uint64_t m17_packed_gemm_members = 0;
  std::uint64_t m17_packed_gemm_rows = 0;
  std::uint64_t m17_packed_attention_query = 0;
  std::uint64_t m17_packed_attention_key = 0;
  std::uint64_t m17_packed_attention_value = 0;
  std::uint64_t m17_packed_attention_output = 0;
  std::uint64_t m17_packed_ffn_gate = 0;
  std::uint64_t m17_packed_ffn_up = 0;
  std::uint64_t m17_packed_ffn_down = 0;
  std::uint64_t m17_packed_ple_gate = 0;
  std::uint64_t m17_packed_ple_projection = 0;
  std::uint64_t m17_packed_conditioning_projection = 0;
  std::uint64_t m17_packed_lm_head = 0;
  std::uint64_t common_physical_publications = 0;
  std::uint64_t common_physical_claims = 0;
  std::uint64_t common_physical_multi_member_claims = 0;
  std::uint64_t common_physical_deliveries = 0;
  std::uint64_t common_physical_backpressure_retries = 0;
  std::uint64_t synchronous_operation_fallbacks = 0;
  std::uint64_t vulkan_selector_rounds = 0;
  std::uint64_t vulkan_selector_multi_member_rounds = 0;
  std::uint64_t committed_page_h2d_operations = 0;
  std::uint64_t committed_page_h2d_bytes = 0;
  std::uint64_t vulkan_direct_compiled_decode_rounds = 0;
  std::uint64_t vulkan_direct_compiled_decode_steps = 0;
  std::uint64_t claimed_operations = 0;
  std::uint64_t completed_operations = 0;
  std::uint64_t rejected_submissions = 0;
  std::uint64_t collected_results = 0;
  std::uint64_t queue_high_water = 0;
  std::uint64_t active_high_water = 0;
  std::chrono::nanoseconds total_request_latency{};
  std::chrono::nanoseconds total_queue_latency{};
  std::chrono::nanoseconds total_unit_latency{};
  std::chrono::nanoseconds total_operation_latency{};
  std::chrono::nanoseconds total_batch_latency{};

  void record_provider_operation_completion() noexcept {
    ++completed_operations;
  }
  void record_synchronous_operation_completion(
      OperationDriverExecutionReceipt receipt) noexcept;
};

struct Gemma4MultiRequestSnapshotEntry {
  Gemma4MultiRequestHandle handle;
  Gemma4MultiRequestPhase phase = Gemma4MultiRequestPhase::Pending;
  std::size_t prompt_tokens = 0;
  std::size_t generated_tokens = 0;
  int committed_kv_tokens = 0;
  std::optional<ServingJobId> job;
  std::optional<ServingOperationId> operation;
  bool cancellation_requested = false;
};

struct Gemma4PackedBatchMemberSnapshot {
  Gemma4MultiRequestHandle handle;
  ServingJobId job;
  ModelExecutionUnitIdentity unit;
  ServingOperationId operation;
  ServingYieldedOperationKind kind =
      ServingYieldedOperationKind::Gemma4Embedding;
  int logical_row_begin = 0;
  int logical_row_count = 0;
  int packed_row_begin = 0;
  int packed_row_count = 0;
};

struct Gemma4MultiRequestSnapshot {
  Gemma4MultiRequestLifecycle lifecycle = Gemma4MultiRequestLifecycle::Created;
  Gemma4MultiRequestLimits limits;
  std::size_t pending = 0;
  std::size_t accepted = 0;
  std::size_t active = 0;
  std::size_t running = 0;
  std::size_t terminal = 0;
  std::size_t result_waiting = 0;
  std::size_t retained_results = 0;
  std::size_t ready = 0;
  std::size_t prepared = 0;
  std::size_t executing = 0;
  std::size_t executed = 0;
  std::size_t delivery_in_progress = 0;
  std::size_t delivered = 0;
  std::size_t claimed_batch_members = 0;
  std::size_t shared_workspace_capacity_bytes = 0;
  std::size_t shared_workspace_current_bytes = 0;
  std::size_t shared_workspace_high_water_bytes = 0;
  bool scheduler_idle = true;
  int kv_total_pages = 0;
  int kv_used_pages = 0;
  int kv_total_slots = 0;
  int kv_used_slots = 0;
  std::string blocked_reason;
  std::vector<Gemma4MultiRequestSnapshotEntry> requests;
  std::vector<Gemma4PackedBatchMemberSnapshot> current_packed_batch;
  Gemma4MultiRequestCounters counters;
  CpuAsyncExecutionRuntimeSnapshot m17_runtime;
  std::size_t physical_ready = 0;
  std::size_t physical_outstanding_claims = 0;
  CpuPhysicalBatcherSnapshot physical_batcher;
};

struct Gemma4MultiRequestSamplingObservation {
  Gemma4MultiRequestHandle handle;
  ServingJobKind job_kind = ServingJobKind::PrefillChunk;
  int logical_token_begin = 0;
  int committed_kv_tokens = 0;
  std::vector<float> authoritative_last_row_logits;
  std::int64_t selected_token = 0;
};

struct Gemma4MultiRequestEmbeddingObservation {
  Gemma4MultiRequestHandle handle;
  ServingJobKind job_kind = ServingJobKind::PrefillChunk;
  int logical_token_begin = 0;
  int packed_row_begin = 0;
  int packed_row_count = 0;
  std::vector<float> output_rows;
};

// Identify coordinator-only boundaries without exposing production state.
enum class Gemma4CoordinatorTestEvent : std::uint8_t {
  CoordinatorActive,
  ProgressCallbackSettledContinued,
  ProgressCallbackSettledBlocked,
  TerminalSuccessLinearized,
  EarlyVulkanReadinessRetained,
};

using Gemma4CoordinatorTestHook = void (*)(void *,
                                           Gemma4CoordinatorTestEvent) noexcept;

class Gemma4MultiRequestService final
    : public TypedMultiRequestService<
          Gemma4MultiRequestSubmission, Gemma4MultiRequestHandle,
          Gemma4MultiRequestResult, Gemma4MultiRequestSnapshot> {
public:
  using Clock = std::function<std::chrono::steady_clock::time_point()>;
  Gemma4MultiRequestService(
      std::shared_ptr<const Gemma4DenseModelPackage> model,
      std::shared_ptr<CpuLayeredKvPageManager> page_manager,
      Gemma4MultiRequestLimits limits, int prefill_chunk_tokens,
      Clock clock = std::chrono::steady_clock::now,
      std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime = {}
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<TransformerVulkanBackend> vulkan_backend = {},
      std::shared_ptr<VulkanRuntime> gpu_kv_runtime = {},
      int gpu_kv_tokens_per_page = 0
#endif
  );
  ~Gemma4MultiRequestService() override;
  Gemma4MultiRequestService(const Gemma4MultiRequestService &) = delete;
  Gemma4MultiRequestService &
  operator=(const Gemma4MultiRequestService &) = delete;

  Gemma4MultiRequestHandle submit(Gemma4MultiRequestSubmission submission);
  std::vector<Gemma4MultiRequestHandle>
  submit_batch(std::vector<Gemma4MultiRequestSubmission> submissions) override;
  void start() override;
  bool cancel(Gemma4MultiRequestHandle handle) override;
  void resume_progress(Gemma4MultiRequestHandle handle) noexcept override;
  std::optional<Gemma4MultiRequestResult>
  take_result(Gemma4MultiRequestHandle handle);
  std::optional<Gemma4MultiRequestResult>
  wait_result(Gemma4MultiRequestHandle handle) override;
  std::shared_ptr<const ServiceExecutionActivity>
  execution_activity() const noexcept override;
  void set_completion_callback(
      std::function<void(std::uint64_t)> completion_callback) override;
  void set_progress_callback(std::function<bool(std::uint64_t, std::int64_t)>
                                 progress_callback) override;
  Gemma4MultiRequestSnapshot snapshot() const override;
  // Failure-only tester observation; never waits for a coordinator refresh.
  void test_only_report_stall() const noexcept;
  void shutdown() override;
  void test_only_enable_sampling_capture(bool enabled,
                                         std::size_t max_observations = 64);
  std::vector<Gemma4MultiRequestSamplingObservation>
  test_only_take_sampling_observations();
  std::vector<Gemma4MultiRequestEmbeddingObservation>
  test_only_take_embedding_observations();
  void test_only_hold_before_cpu_claim(bool hold);
  void test_only_hold_before_packed_execution(bool hold);
  void test_only_hold_inside_packed_execution(bool hold);
  void test_only_hold_before_claim_settlement(bool hold);
  // Hold a settled round before its physical descriptor is returned.
  void test_only_hold_after_claim_settlement(bool hold);
  bool test_only_wait_after_claim_settlement(std::size_t count);
  // Probe bounded descriptor occupancy while test-held rounds own all slots.
  bool test_only_physical_descriptor_exhausted();
  // Hold a Vulkan deferred outcome before coordinator settlement.
  void test_only_hold_before_deferred_settlement(bool hold);
  // Wait until a Vulkan deferred outcome reaches the test-only hold.
  bool test_only_wait_before_deferred_settlement();
#ifdef VULFORMER_ENABLE_VULKAN
  // Withhold one real provider route while other origin members can advance.
  void test_only_hold_next_vulkan_ready_route(bool hold);
  // Wait until the coordinator has retained the selected real route.
  bool test_only_wait_for_held_vulkan_ready_route();
  // Hold a settled deferred slot before its coordinator-owned return.
  void test_only_hold_before_deferred_slot_return(bool hold);
  bool test_only_wait_before_deferred_slot_return(std::size_t count);
#endif
  // Replace the exact running operation kind for fatal-association tests.
  void test_only_substitute_running_operation_kind(Gemma4MultiRequestHandle,
                                                   ServingYieldedOperationKind);
  void test_only_hold_after_packed_execution(bool hold);
  void test_only_hold_between_member_delivery(bool hold);
  void test_only_hold_before_operation_clock(bool hold);
  bool test_only_wait_before_operation_clock();
  void test_only_hold_after_clock_serialization(bool hold);
  bool test_only_wait_for_clock_serialization_state(std::size_t attempts,
                                                    std::size_t holders);
  bool test_only_wait_for_claim_settlement();
  void test_only_hold_inside_m17_gemm(bool hold);
  bool test_only_wait_inside_m17_gemm();
  void test_only_hold_before_physical_admission(bool hold);
  bool test_only_wait_before_physical_admission();
  void test_only_hold_after_decode_commit(bool hold);
  bool test_only_wait_after_decode_commit();
  bool test_only_wait_for_packed_batch(std::size_t members);
  bool test_only_wait_for_common_physical_backpressure(std::uint64_t count);
  bool test_only_wait_for_phase(Gemma4MultiRequestHandle handle,
                                Gemma4MultiRequestPhase phase);
  // Install an allocation-free coordinator observer for direct continuation
  // ownership tests.
  void test_only_set_coordinator_thread_hook(
      void *context, Gemma4CoordinatorTestHook hook) noexcept;
  // Forward the canonical stale-terminal lookup interlock to direct tests.
  void test_only_set_terminal_wait_lookup_hook(
      void *context, void (*hook)(void *) noexcept) noexcept;

private:
  friend struct Aext7Gemma4PhaseAccess;
  friend struct ServiceCloseHandoffTestAccess;
  struct Request;
  struct PrimaryWork;
  struct ObservationWork;
  struct MailboxState;
  struct AdmissionPreparation;
  // Carry one exact externally executable tensor/semantic planning authority.
  struct PlanningClaim {
    Gemma4MultiRequestHandle handle;
    ServingUnitStart unit;
    std::span<const std::int64_t> prompt_tokens;
    std::int64_t decode_token = 0;
    bool prefill = false;
    int committed_tokens = 0;
    Gemma4StepTensorFactory tensor_factory;
    std::shared_ptr<const Gemma4DenseModelPackage> model;
    std::shared_ptr<RequestPagedKvState> paged;
#ifdef VULFORMER_ENABLE_VULKAN
    std::shared_ptr<VulkanKvRequestReservation> gpu_reservation;
#endif
    std::chrono::steady_clock::time_point started_at;
    BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
    PagedServicePhaseAuthority authority;
  };
  // Return one completed plan to its request-scoped settlement reservation.
  struct PlanningOutcome {
    Gemma4MultiRequestHandle handle;
    ServingUnitStart unit;
    std::shared_ptr<Gemma4CachedModelExecutionPlan> plan;
    std::unique_ptr<ModelExecutionRequestRuntimeController> runtime;
    std::vector<PendingModelOperation> pending_operations;
    ServingPreparedCpuRequestPlan scheduler_plan_storage;
    std::chrono::steady_clock::time_point started_at;
    BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
    PagedServicePhaseAuthority authority;
  };
  // Publishes one architecture-prepared unit through the scheduler's retained
  // whole-token plan without reconstructing a future operation identity.
  void publish_prepared_semantic_unit(Request &request) noexcept;
  // Freeze each member's scheduler, operation-kind, and prepared-state
  // identity.
  struct PhysicalMemberExpectation {
    ServingOperation operation;
    OperationKind kind = OperationKind::Gemma4Embedding;
    const void *prepared = nullptr;
  };
  // One descriptor retains every bounded immediate/deferred physical payload
  // from coordinator claim through worker retirement.
  struct PhysicalRoundStorage {
    ServingCpuRound scheduler_round;
    std::vector<Gemma4DensePhysicalMember> members;
    std::vector<PhysicalMemberExpectation> expectations;
    std::vector<ModelExecutionRequestRuntimeController *> runtimes;
    std::vector<std::uint8_t> completion_applied;
    std::vector<BoundedServiceCoordinator::SettlementReservation *>
        reservations;
    Gemma4DensePhysicalRoundResult physical;
    // The checked-out descriptor, rather than a service-wide lane, owns the
    // exact observation expected from its independent Vulkan physical claim.
    std::optional<Gemma4DensePhysicalObservationAssociation>
        physical_association;
#ifdef VULFORMER_ENABLE_VULKAN
    std::vector<ProviderSubmissionIdentity> provider_submissions;
    CompiledDecodeBatch direct_decode;
#endif
    bool checked_out = false;

    void clear() noexcept;
  };
  // Retain one checked-out descriptor and immutable external execution owners.
  struct PhysicalRoundClaim {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    std::chrono::steady_clock::time_point claimed_at;
    std::shared_ptr<const Gemma4DenseModelPackage> model;
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime;
    std::shared_ptr<Gemma4DensePhysicalExecutor> physical_executor;
    Gemma4DensePhysicalObservationAssociation observation_association;
    bool capture_embedding_output = false;
#ifdef VULFORMER_ENABLE_VULKAN
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
#endif
    PagedServicePhaseAuthority authority;
  };
  // Return one immediate/deferred physical descriptor for ordered settlement.
  struct PhysicalRoundOutcome {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    std::chrono::steady_clock::time_point claimed_at;
    std::shared_ptr<const Gemma4DenseModelPackage> model;
    std::shared_ptr<Gemma4DensePhysicalExecutor> physical_executor;
    Gemma4DensePhysicalObservationAssociation observation_association;
    bool capture_embedding_output = false;
#ifdef VULFORMER_ENABLE_VULKAN
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
#endif
    PagedServicePhaseAuthority authority;
    // Validation mints a distinct one-shot right for final service settlement.
    PagedServicePhaseAuthority settlement_authority;
  };
#ifdef VULFORMER_ENABLE_VULKAN
  // The service retains request lifecycle while the common backend owns the
  // immutable whole-token program and canonical cohort ordering.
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
  // Retain one original Vulkan round until every exact member settles.
  struct PendingVulkanRound {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    std::chrono::steady_clock::time_point claimed_at;
    std::shared_ptr<TransformerVulkanBackend> backend;
    std::shared_ptr<Gemma4DensePhysicalExecutor> physical_executor;
    std::size_t member_count = 0;
  };
  // E07 retains each original physical bank until its final member settles.
  using DeferredVulkanOriginOwner =
      BoundedServiceRetainedMemberOwner<PendingVulkanRound>;
  using DeferredVulkanOriginLease = DeferredVulkanOriginOwner::MemberLease;
  // Describe one exact provider-origin member for bounded compatible selection.
  struct DeferredVulkanCandidate {
    std::uint64_t round = 0;
    std::size_t member = 0;
    std::size_t unit = 0;
    std::size_t rows = 0;
    bool ready = false;
    bool selected = false;
  };
  // One preallocated resume slot owns a selected subset across unlocked work.
  struct DeferredVulkanResumeStorage {
    std::vector<Gemma4DensePhysicalMember> members;
    std::vector<PhysicalMemberExpectation> expectations;
    std::vector<ModelExecutionRequestRuntimeController *> runtimes;
    std::vector<ProviderSubmissionIdentity> submissions;
    std::vector<ProviderReadyRoute> ready_routes;
    std::vector<DeferredVulkanOriginLease> origin_leases;
    std::vector<BoundedServiceCoordinator::SettlementReservation *>
        reservations;
    std::vector<std::uint8_t> completion_applied;
    Gemma4DenseDeferredPhysicalResult physical;
    std::optional<Gemma4DensePhysicalObservationAssociation> association;
    std::shared_ptr<TransformerVulkanBackend> backend;
    std::shared_ptr<Gemma4DensePhysicalExecutor> physical_executor;
    bool checked_out = false;

    void clear() noexcept;
  };
  // Bind selected routes to one exact preallocated deferred observation.
  struct DeferredVulkanRoundClaim {
    std::size_t slot_index = 0;
    DeferredVulkanResumeStorage *slot = nullptr;
    Gemma4DensePhysicalObservationAssociation observation_association;
    PagedServicePhaseAuthority authority;
  };
  // Return resumed provider results under two-phase delivery authority.
  struct DeferredVulkanRoundOutcome {
    std::size_t slot_index = 0;
    DeferredVulkanResumeStorage *slot = nullptr;
    Gemma4DensePhysicalObservationAssociation observation_association;
    PagedServicePhaseAuthority authority;
    // Validation mints a distinct one-shot right for final service settlement.
    PagedServicePhaseAuthority settlement_authority;
  };
#endif
  bool worker_main(bool one_claim) noexcept;
  // Retire request-scoped backend/KV owners before terminal publication.
  void observation_worker_main() noexcept;
  // Reject malformed or unavailable batches before acquiring owned resources.
  void validate_submission_batch(
      const std::vector<Gemma4MultiRequestSubmission> &submissions);
  // Record one failed public submission on the live or final snapshot owner.
  void record_submission_rejection(bool capacity);
  // Prepare every fallible request-owned resource before admission publication.
  void prepare_submission_request(AdmissionPreparation &,
                                  Gemma4MultiRequestSubmission &,
                                  const CpuAsyncExecutionRuntimeSnapshot &);
  // Move staged request nodes into no-allocation publication containers.
  void finalize_submission_preparation(AdmissionPreparation &);
  // Acquire exact backend slots before the coordinator can observe admission.
  void admit_prepared_backend_requests(AdmissionPreparation &);
  // Return every externally reserved unpublished cell, right, and backend slot.
  void release_unpublished_authority(AdmissionPreparation &) noexcept;
  // Revalidate capacity and identity after external admission preparation.
  void validate_prepared_admission(AdmissionPreparation &);
  // Publish one prepared batch through its exact pending ingress rights.
  void publish_prepared_admission(AdmissionPreparation &);
  // Launch the fixed worker set once under the lifecycle-only mutex.
  void ensure_mailbox_workers_started_locked();
  // Claim one scheduler unit for external plan construction.
  std::optional<PlanningClaim>
  claim_planning_coordinator(std::chrono::steady_clock::time_point claimed_at,
                             bool &unit_polled);
  // Invoke the tensor factory and construct the semantic plan externally.
  PlanningOutcome execute_planning(PlanningClaim claim);
  // Route one completed plan through its retained settlement reservation.
  void settle_planning(PlanningOutcome outcome);
  // Attach one exact completed plan and publish its first operation.
  void settle_planning_coordinator(PlanningOutcome outcome) noexcept;
  std::optional<PhysicalRoundClaim> claim_physical_round();
  // Bind one scheduler round into a checked-out fixed physical descriptor.
  std::optional<PhysicalRoundClaim> claim_physical_round_coordinator(
      std::chrono::steady_clock::time_point claimed_at,
      bool saturated_only = false, bool from_drive = true);
  PhysicalRoundOutcome execute_physical_round(PhysicalRoundClaim claim);
  void settle_physical_round(PhysicalRoundOutcome outcome);
  // Validate the complete AEXT7 association before external E02 delivery.
  void validate_physical_round_for_delivery_coordinator(
      PhysicalRoundOutcome &outcome) noexcept;
  // Publish scheduler, KV, counters, and continuations after external delivery.
  void settle_physical_round_coordinator(
      PhysicalRoundOutcome outcome,
      std::chrono::steady_clock::time_point completed_at);
#ifdef VULFORMER_ENABLE_VULKAN
  std::optional<DirectCompiledDecodeClaim>
  claim_direct_compiled_decode_coordinator();
  DirectCompiledDecodeOutcome
  execute_direct_compiled_decode(DirectCompiledDecodeClaim claim);
  void settle_direct_compiled_decode(DirectCompiledDecodeOutcome outcome);
  void settle_direct_compiled_decode_coordinator(
      DirectCompiledDecodeOutcome outcome);
  std::optional<DeferredVulkanRoundClaim> claim_deferred_vulkan_round();
  // Consume one complete exact-route set into a deferred resume claim.
  std::optional<DeferredVulkanRoundClaim>
  claim_deferred_vulkan_round_coordinator();
  DeferredVulkanRoundOutcome
  execute_deferred_vulkan_round(DeferredVulkanRoundClaim claim);
  void settle_deferred_vulkan_round(DeferredVulkanRoundOutcome outcome);
  // Validate the exact provider outcome before external E02 delivery.
  void validate_deferred_round_for_delivery_coordinator(
      DeferredVulkanRoundOutcome &outcome) noexcept;
  // Publish one validated resumed round after external coroutine delivery.
  void settle_deferred_vulkan_round_coordinator(
      DeferredVulkanRoundOutcome outcome,
      std::chrono::steady_clock::time_point completed_at);
  void retain_deferred_vulkan_round(PhysicalRoundOutcome outcome);
  // Retain one initial Vulkan submission without publishing completion.
  void retain_deferred_vulkan_round_coordinator(PhysicalRoundOutcome outcome);
#endif
  void validate_physical_outcome_locked(
      std::span<const Gemma4DensePhysicalMember> members,
      std::span<const PhysicalMemberExpectation> expectations,
      std::span<ModelExecutionRequestRuntimeController *const> runtimes,
      std::span<const ModelOperationResultPayload> results,
#ifdef VULFORMER_ENABLE_VULKAN
      const std::shared_ptr<TransformerVulkanBackend> &backend,
      std::span<const ProviderSubmissionIdentity> submissions,
#endif
      bool deferred) const noexcept;
  void validate_live_observation_locked(
      const std::optional<Gemma4DensePhysicalObservationAssociation> &expected,
      Gemma4DensePhysicalObservationAssociation actual,
      const std::shared_ptr<Gemma4DensePhysicalExecutor> &executor,
      const Gemma4DensePhysicalObservation &observation) const noexcept;
  void consume_live_observation_locked(
      std::optional<Gemma4DensePhysicalObservationAssociation> &expected,
      Gemma4DensePhysicalObservationAssociation actual) noexcept;
  void apply_physical_observation_locked(
      const Gemma4DensePhysicalObservation &observation) noexcept;
  // Report whether E06 or retained-route state can form one deferred claim.
  bool has_ready_vulkan_round_locked() const noexcept;
  // Consume newly published E06 routes into their exact retained requests.
  void collect_vulkan_ready_routes_locked() noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  // Associate one exact provider route with its live service request.
  void associate_vulkan_ready_route_locked(ProviderReadyRoute route) noexcept;
#endif
  std::size_t active_request_count_locked() const noexcept;
  std::size_t result_count_locked() const noexcept;
  void admit_pending_locked(std::chrono::steady_clock::time_point admitted_at);
  void publish_pending_locked(Request &request);
  void settle_unit_locked(Request &request,
                          std::chrono::steady_clock::time_point settled_at,
                          std::optional<std::int64_t> selected_token = {});
  // Publish one already arbitrated token and commit its exact pending draw.
  // CPU and GPU results use this same coordinator-owned transition.
  void coordinator_apply_sampled_token(Request &request, bool prescribed);
#ifdef VULFORMER_ENABLE_VULKAN
  void prepare_gpu_sampling_draw(Request &request, int logical_begin);
  // Settle an already committed GPU selection at its original all-layer
  // boundary; direct replay retains its existing deferred scheduler owner.
  void settle_selected_token_locked(Request &request, std::int64_t token,
      std::chrono::steady_clock::time_point settled_at,
      bool direct_scheduler_completion = false);
  // Settle a completed whole-token decode without publishing intermediate
  // semantic units; only full-logit consumers select on the CPU.
  void settle_aggregate_decode_locked(
      Request &request, std::optional<std::int64_t> selected_token,
      std::chrono::steady_clock::time_point settled_at);
#endif
  void finish_locked(Request &request, Gemma4MultiRequestResult result,
                     std::chrono::steady_clock::time_point finished_at);
  // Apply cancel/resume generations for one exact public request-control cell.
  void coordinator_apply_request_control(std::size_t) noexcept;
  // Settle sampling or callback work returned by the primary worker.
  void coordinator_apply_primary(void *) noexcept;
  // Publish one externally cleaned terminal request into its retained cell.
  void coordinator_apply_observation(void *) noexcept;
  // Consume one local/provider readiness generation on the coordinator.
  void coordinator_apply_readiness(std::size_t, std::uint64_t) noexcept;
  // Drain bounded ready work and publish at most one executable continuation.
  void coordinator_after_event() noexcept;
  // Decide shutdown only after every admitted and outbound authority drains.
  bool coordinator_drained_after_close() noexcept;
  // Arm one exact request-indexed coordinator continuation generation.
  void coordinator_arm_request(Request &) noexcept;
  // Requeue an unconsumed request continuation without a second ready queue.
  void coordinator_rearm_request(Request &) noexcept;
  // Transfer one terminal request into external cleanup ownership.
  void prepare_terminal(Request &) noexcept;
  // Publish terminal cleanup work for one request-ready continuation.
  void publish_terminal(Request &) noexcept;
  // Apply a sampled token and choose pause, terminal, or decode continuation.
  void apply_sampled_continuation(Request &) noexcept;
  // Observe cancellation directly from the public request-control authority.
  bool coordinator_observe_cancellation(Request &) noexcept;
  // Make terminal success the sole winner against concurrent cancellation.
  bool coordinator_claim_terminal_success(Request &) noexcept;
  // Validate or complete the winning terminal ingress transition.
  void coordinator_publish_terminal_ingress(Request &) noexcept;
  // Freeze bounded coordinator state for allocation-bearing public snapshots.
  void publish_snapshot_freeze_locked() noexcept;
  // Retire the public request authority only after its result is collected.
  void retire_accepted_authority() noexcept;
  // Apply the single Close cutoff and request cancellation on the coordinator.
  static void apply_close_on_coordinator(void *opaque);
  // Bind a cutoff under admission/lifecycle gates; publish its handoff outside.
  std::optional<BoundedServiceCoordinator::ClosePublication>
  arm_close_cutoff_locked();
  bool test_only_close_requested() const noexcept;
  // Wait for coordinator drain without holding lifecycle or state authority.
  void await_close_settlement(bool already_stopped);
  // Close, join, and retire all fixed outbound workers and the producer.
  void join_mailbox_workers();
  // Shut down only a CPU runtime exclusively owned by this service.
  void shutdown_owned_cpu_runtime();
  // Resolve one exact live request under coordinator ownership.
  Request *find_locked(Gemma4MultiRequestHandle handle) noexcept;
  // Notify direct tests of coordinator execution without allocating.
  void test_only_trace_coordinator_thread(
      Gemma4CoordinatorTestEvent event =
          Gemma4CoordinatorTestEvent::CoordinatorActive) const noexcept;
  // Mint the drive authority that direct phase tests would otherwise receive
  // from the mailbox worker, without exposing the private mailbox state type.
  void test_only_arm_direct_drive();
  std::chrono::steady_clock::time_point sample_clock();
  // Resolve the page token geometry from the unique selected KV owner.
  std::size_t kv_tokens_per_page() const noexcept;

  std::shared_ptr<const Gemma4DenseModelPackage> model_;
  std::shared_ptr<CpuLayeredKvPageManager> page_manager_;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<VulkanRuntime> gpu_kv_runtime_;
  std::optional<VulkanRequestHeapCapacityBaseline>
      gpu_request_capacity_baseline_;
  int gpu_kv_tokens_per_page_ = 0;
  int gpu_kv_total_pages_ = 0;
#endif
  std::unique_ptr<ServingRequestSlotTokenReservations>
      scheduler_slot_reservations_;
  std::size_t planned_kv_pages_ = 0;
  std::size_t planned_kv_slots_ = 0;
  Gemma4MultiRequestLimits limits_;
  int prefill_chunk_tokens_ = 0;
  Clock clock_;
  std::recursive_mutex clock_mutex_;
  std::mutex test_only_clock_serialization_mutex_;
  std::condition_variable test_only_clock_serialization_cv_;
  bool test_only_hold_after_clock_serialization_ = false;
  std::size_t test_only_clock_serialization_attempts_ = 0;
  std::size_t test_only_clock_serialization_holders_ = 0;
  std::unique_ptr<ServingSchedulerCore> scheduler_;
  std::shared_ptr<CpuAsyncExecutionRuntime> cpu_runtime_;
  std::shared_ptr<Gemma4DensePhysicalExecutor> physical_executor_;
  std::unique_ptr<MailboxState> mailbox_;
  std::optional<Gemma4DensePhysicalObservationAssociation>
      claimed_physical_observation_association_;
  bool owns_cpu_runtime_ = false;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend_;
  std::vector<ServingUnitStart> staged_unit_starts_;
  bool direct_compiled_decode_probe_waiting_ = false;
  bool direct_compiled_decode_probe_priority_ = false;
  bool direct_compiled_decode_active_ = false;
  std::optional<ProviderRouteTargets<Request>> vulkan_route_targets_;
  std::unique_ptr<DeferredVulkanOriginOwner> deferred_vulkan_origins_;
  std::vector<DeferredVulkanCandidate> deferred_vulkan_candidates_;
  std::vector<DeferredVulkanResumeStorage> deferred_vulkan_resume_slots_;
  std::uint64_t next_deferred_vulkan_round_identity_ = 1;
  ProviderReadinessGeneration observed_vulkan_readiness_;
  std::atomic<bool> test_only_hold_next_vulkan_ready_route_{false};
  std::optional<ProviderReadyRoute> test_only_held_vulkan_ready_route_;
  std::mutex test_only_vulkan_ready_route_mutex_;
  std::condition_variable test_only_vulkan_ready_route_cv_;
  bool test_only_vulkan_ready_route_observed_ = false;
#endif
  std::size_t blocked_progress_ = 0;
  std::list<std::uint64_t> pending_;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests_;
  std::set<std::uint64_t> used_request_ids_;
  std::vector<Gemma4PackedBatchMemberSnapshot> current_packed_batch_;
  bool test_only_sampling_capture_enabled_ = false;
  std::vector<Gemma4MultiRequestSamplingObservation>
      test_only_sampling_observations_;
  std::vector<Gemma4MultiRequestEmbeddingObservation>
      test_only_embedding_observations_;
  std::size_t test_only_sampling_observation_count_ = 0;
  std::size_t test_only_embedding_observation_count_ = 0;
  std::atomic<std::size_t> test_only_capture_capacity_{0};
  std::atomic<bool> test_only_hold_before_cpu_claim_{false};
  std::atomic<bool> test_only_hold_before_claim_settlement_{false};
  std::atomic<bool> test_only_claim_settlement_waiting_{false};
  std::atomic<bool> test_only_hold_after_claim_settlement_{false};
  std::atomic<std::size_t> test_only_after_claim_settlement_waiting_{0};
  std::atomic<bool> test_only_hold_before_deferred_settlement_{false};
  std::atomic<bool> test_only_deferred_settlement_waiting_{false};
  std::atomic<bool> test_only_hold_before_deferred_slot_return_{false};
  std::atomic<std::size_t> test_only_deferred_slot_return_waiting_{0};
  std::atomic<bool> test_only_hold_after_decode_commit_{false};
  std::atomic<bool> test_only_decode_commit_waiting_{false};
  std::atomic<bool> test_only_hold_before_operation_clock_{false};
  std::atomic<bool> test_only_operation_clock_waiting_{false};
  std::size_t claimed_members_ = 0;
  // Removes only this completed descriptor's members from the live snapshot.
  void retire_claimed_members_locked(
      std::span<const Gemma4DensePhysicalMember> members) noexcept;
  bool drive_outstanding_ = false;
  std::size_t planning_requests_ = 0;
  std::size_t retired_workspace_capacity_bytes_ = 0;
  std::size_t retired_workspace_high_water_bytes_ = 0;
  std::atomic<std::size_t> accepted_authorities_{0};
  std::atomic<std::size_t> terminal_result_authorities_{0};
  std::chrono::steady_clock::time_point close_sampled_at_{};
  Gemma4MultiRequestCounters counters_;
  std::size_t active_external_phases_ = 0;
  std::atomic<void *> test_coordinator_hook_context_{nullptr};
  std::atomic<Gemma4CoordinatorTestHook> test_coordinator_hook_{nullptr};
};

} // namespace vulformer
