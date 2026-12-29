#pragma once

#include "execution/architectures/common/generation_status.hpp"
#include "execution/architectures/common/typed_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/common/paged_service_phase_authority.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_complete_model_execution.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/service_runtime/bounded_service_coordinator.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"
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
#include <stop_token>
#include <thread>
#include <variant>

namespace vulformer {
#ifdef VULFORMER_ENABLE_VULKAN
enum class CompiledDecodeCohortSelection;
struct CompiledDecodeResult;
#endif

#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
class VulkanRuntime;
class VulkanKvRequestReservation;
#endif

struct GptOssMultiRequestLimits {
  std::size_t max_active_requests = 8;
  std::size_t max_pending_submissions = 8;
  std::size_t max_ready_work = 8;
  std::size_t max_batch_members = 8;
  std::size_t max_packed_rows = 128;
  std::size_t max_completed_results = 8;
  std::size_t max_prompt_tokens = 128;
  std::size_t max_generation_tokens = 128;
  std::size_t max_provisional_float_elements = 4 * 1024 * 1024;
  std::size_t max_attention_roots = 8192;
  std::size_t max_routed_rows = 512;
  std::size_t max_physical_workspace_float_elements = 512 * 1152;
  std::size_t max_m17_internal_ready = 8192;
  std::size_t max_m17_completions = 1;
  std::size_t max_m17_admitted_groups = 1;
  std::size_t max_m17_producers = 1;
  std::size_t worker_count = 4;
  void validate() const;
};

struct GptOssMultiRequestGeneration {
  std::size_t max_new_tokens = 0;
  std::set<std::int64_t> eos_token_ids;
  GenerationLogitObserver logit_observer;
  GenerationTeacherForcing teacher_forcing;
};

struct GptOssMultiRequestSubmission {
  ModelExecutionRequestId request_id;
  std::vector<std::int64_t> prompt;
  GptOssMultiRequestGeneration generation;
};

struct GptOssMultiRequestHandle {
  ModelExecutionRequestId request_id;
  std::uint64_t request_epoch = 0;
};

enum class GptOssMultiRequestLifecycle { Created, Running, Stopping, Stopped };
enum class GptOssMultiRequestPhase {
  Pending,
  Prefill,
  Decode,
  Executing,
  ResultWaiting,
  Cancelled
};

struct GptOssMultiRequestResult {
  GptOssMultiRequestHandle handle;
  std::size_t prompt_token_count = 0;
  std::vector<std::int64_t> generated_token_ids;
  GreedyGenerationStopReason stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  bool cancelled = false;
};

struct GptOssMultiRequestCounters {
  bool operator==(const GptOssMultiRequestCounters &) const = default;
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
  std::uint64_t m17_attention_groups = 0;
  std::uint64_t model_coroutine_units = 0;
  std::uint64_t scheduler_operations = 0;
  std::uint64_t common_physical_claims = 0;
  std::uint64_t common_physical_deliveries = 0;
  std::uint64_t common_physical_members = 0;
  std::uint64_t common_physical_multi_member_claims = 0;
  std::uint64_t common_physical_maximum_claim_members = 0;
  std::uint64_t common_physical_maximum_packed_rows = 0;
  std::uint64_t vulkan_direct_compiled_decode_rounds = 0;
  std::uint64_t vulkan_direct_compiled_decode_steps = 0;
  std::uint64_t vulkan_execution_batches = 0;
  std::uint64_t vulkan_multi_request_execution_batches = 0;
  std::uint64_t vulkan_maximum_execution_batch_members = 0;
  std::uint64_t vulkan_incomplete_ready_cohort_deferrals = 0;
  std::uint64_t m17_attention_tiles = 0;
  std::uint64_t m17_attention_reductions = 0;
  std::uint64_t routed_rows = 0;
  std::uint64_t collected_results = 0;
  std::uint64_t synchronous_legacy_fallbacks = 0;
};

struct GptOssMultiRequestSnapshot {
  GptOssMultiRequestLifecycle lifecycle = GptOssMultiRequestLifecycle::Created;
  GptOssMultiRequestLimits limits;
  std::size_t pending = 0;
  std::size_t executing = 0;
  std::size_t retained_results = 0;
  int kv_total_pages = 0;
  int kv_used_pages = 0;
  int kv_total_slots = 0;
  int kv_used_slots = 0;
  bool owns_cpu_runtime = true;
  bool has_producer = false;
  GptOssMultiRequestCounters counters;
  CpuAsyncExecutionRuntimeSnapshot m17_runtime;
  CpuPhysicalBatcherSnapshot physical_batcher;
#ifdef VULFORMER_ENABLE_VULKAN
  bool vulkan_backend_ready = false;
  std::uint64_t vulkan_compiled_decode_program_builds = 0;
  std::uint64_t vulkan_packed_expert_gemm_operations = 0;
  std::uint64_t vulkan_packed_expert_input_d2h_operations = 0;
  std::uint64_t vulkan_packed_expert_output_h2d_operations = 0;
  std::uint64_t vulkan_cpu_expert_projection_fallbacks = 0;
  std::uint64_t vulkan_committed_page_h2d_operations = 0;
  std::size_t vulkan_occupied_request_slots = 0;
#endif
};

class GptOssMultiRequestService final
    : public TypedMultiRequestService<
          GptOssMultiRequestSubmission, GptOssMultiRequestHandle,
          GptOssMultiRequestResult, GptOssMultiRequestSnapshot> {
public:
  struct TestExecutionCheckpoint {
    std::vector<std::int32_t> selected_experts;
    std::vector<float> selected_weights;
    std::vector<float> gate_up;
    std::vector<float> activated_gate;
    std::vector<float> gated_product;
    std::vector<float> expert_output;
    std::vector<float> weighted_output;
    std::vector<float> routed_output;
    std::vector<float> layer_output;
  };

  // Expose deterministic planning/cohort identity without production tracing.
  struct TestPreparationSnapshot {
    std::uint64_t planning_settlements = 0;
    std::uint64_t previous_transaction_generation = 0;
    std::uint64_t current_transaction_generation = 0;
    std::size_t previous_rows = 0;
    std::size_t current_rows = 0;
    std::size_t published_cohort_members = 0;
    std::size_t published_prepared_members = 0;
    std::size_t published_maximum_packed_rows = 0;
  };

  GptOssMultiRequestService(
      std::shared_ptr<const GptOssModelPackage> model,
      std::shared_ptr<CpuLayeredKvPageManager> page_manager,
      GptOssMultiRequestLimits limits, std::size_t prefill_chunk_tokens,
      std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime = {}
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<TransformerVulkanBackend> vulkan_backend = {},
      std::shared_ptr<VulkanRuntime> gpu_kv_runtime = {},
      int gpu_kv_tokens_per_page = 0
#endif
  );
  ~GptOssMultiRequestService() override;
  GptOssMultiRequestService(const GptOssMultiRequestService &) = delete;
  GptOssMultiRequestService &
  operator=(const GptOssMultiRequestService &) = delete;

  GptOssMultiRequestHandle submit(GptOssMultiRequestSubmission submission);
  std::vector<GptOssMultiRequestHandle>
  submit_batch(std::vector<GptOssMultiRequestSubmission> submissions) override;
  void start() override;
  bool cancel(GptOssMultiRequestHandle handle) override;
  void resume_progress(GptOssMultiRequestHandle handle) noexcept override;
  std::optional<GptOssMultiRequestResult>
  wait_result(GptOssMultiRequestHandle handle) override;
  std::shared_ptr<const ServiceExecutionActivity>
  execution_activity() const noexcept override;
  void set_completion_callback(
      std::function<void(std::uint64_t)> completion_callback) override;
  void set_progress_callback(std::function<bool(std::uint64_t, std::int64_t)>
                                 progress_callback) override;
  GptOssMultiRequestSnapshot snapshot() const override;
  void shutdown() override;

  void test_only_set_next_admitted_work_hook(std::function<void()> hook);
  void test_only_hold_next_before_admission(bool hold);
  bool test_only_wait_before_admission();
  void test_only_hold_next_planning(bool hold);
  bool test_only_wait_planning_in_flight();
  void test_only_set_planning_hook(void *context,
                                   void (*hook)(void *) noexcept) noexcept;
  TestPreparationSnapshot test_only_preparation_snapshot() const;
  void test_only_set_physical_prelaunch_hooks(std::function<void()> begin,
                                              std::function<void()> end);
  void test_only_set_physical_settlement_hook(std::function<void()> hook);
  void test_only_set_final_prefill_kv_hook(
      std::function<void(const RequestPagedKvState &)> hook);
  void test_only_set_primary_transition_hooks(
      std::function<void()> after_planning_retirement,
      std::function<void(bool)> before_physical_producer);
  void test_only_hold_physical_claim(bool hold);
  bool test_only_close_requested() const noexcept;
  void test_only_cancel_at_unit_index(int unit_index);
  void test_only_enable_checkpoint();
  std::vector<float> test_only_last_logits() const;
  TestExecutionCheckpoint test_only_last_checkpoint() const;
#ifdef VULFORMER_ENABLE_VULKAN
  void test_only_wait_vulkan_attention_pending(std::size_t count);
  void test_only_wait_incomplete_ready_cohort_deferral();
  std::size_t test_only_vulkan_ready_members() const;
  std::size_t test_only_early_provider_routes() const;
  void test_only_hold_vulkan_ready_dispatch(bool hold);
  void test_only_wait_cancellation_requested(GptOssMultiRequestHandle handle);
  void test_only_set_provider_ready_claim_hook(std::function<void()> hook);
  void test_only_set_backend_admission_hook(std::function<void()> hook);
  void test_only_corrupt_deferred_candidate_operation();
  void test_only_corrupt_deferred_candidate_generation();
  void
  test_only_set_provider_cancellation_forward_hook(std::function<void()> hook);
  void
  test_only_set_provider_cancellation_settled_hook(std::function<void()> hook);
#endif

private:
  struct Request;
  struct PrimaryWork;
  struct ObservationWork;
  struct CancellationWork;
  struct PhysicalRoundStorage;
  struct MailboxState;
  struct AdmissionPreparation;
  struct WorkerResources;
  struct PrimaryWorkerSlot;
#ifdef VULFORMER_ENABLE_VULKAN
  // One fixed candidate binds a suspended participant to its exact provider
  // unit until E06 readiness makes a bounded regrouping eligible.
  struct DeferredVulkanCandidate {
    GptOssMultiRequestHandle handle;
    std::size_t request_index = 0;
    std::uint64_t round = 0;
    std::size_t member = 0;
    std::size_t unit = 0;
    std::size_t rows = 0;
    std::uint64_t transaction_generation = 0;
    std::uint64_t suspension_generation = 0;
    ServingOperation serving;
    bool ready = false;
    bool armed = false;
  };
#endif
  class BatchParticipant;
  // One member transfers the borrowed transaction and its persistent
  // settlement reservation through a fresh physical cohort generation.
  struct PhysicalMember {
    Request *request = nullptr;
    GptOssMultiRequestHandle handle;
    std::shared_ptr<GptOssRequestTransaction> transaction;
    BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
    std::uint64_t transaction_generation = 0;
    std::uint64_t suspension_generation = 0;
    std::uint64_t resume_generation = 0;
    std::uint64_t cohort_generation = 0;
    std::size_t participant = 0;
    std::size_t request_index = 0;
    std::size_t committed_tokens = 0;
    // Intermediate prompt chunks commit KV but never emit a generated token.
    bool is_prefill = false;
    bool emits_token = false;
    int cancel_unit = -1;
    std::function<void()> admitted_hook;
#ifdef VULFORMER_ENABLE_VULKAN
    std::optional<ProviderPendingOperation> provider_pending;
    std::optional<ProviderReadyRoute> provider_ready;
    std::optional<ProviderCompletionDisposition> provider_resume_disposition;
    std::function<void()> provider_ready_claim_hook;
#endif
    PagedServicePhaseAuthority authority;
  };

  // Provider suspension keeps the same request reservation and transaction;
  // the next cohort will increment only the resume generation.
  struct SuspendedMember {
    PhysicalMember member;
#ifdef VULFORMER_ENABLE_VULKAN
    ProviderPendingOperation pending;
#endif
    PagedServicePhaseAuthority authority;
  };

  // A terminal transaction outcome is still only physical evidence until the
  // coordinator validates every member association in the cohort.
  struct CompletedMember {
    PhysicalMember member;
    GptOssCompleteModelExecutionResult result;
    std::optional<std::int64_t> selected_token;
    bool teacher_forced = false;
    PagedServicePhaseAuthority authority;
  };

  struct CancelledMember {
    PhysicalMember member;
    GptOssCompleteModelExecutionResult result;
    PagedServicePhaseAuthority authority;
  };
  using BorrowedExecutionOutcome =
      std::variant<SuspendedMember, CompletedMember, CancelledMember>;

  bool worker_main(bool one_claim, WorkerResources &resources) noexcept;
  bool run_shared_primary_claim() noexcept;
  void cancellation_worker_main() noexcept;
  // Create fixed outbound executors before the Start transition is published.
  void ensure_mailbox_workers_started_locked();
  // Validate immutable inputs without retaining the admission/Close cutoff.
  void validate_submission_batch(
      const std::vector<GptOssMultiRequestSubmission> &submissions);
  // Preserve a typed rejection when Close wins the coordinator cutoff.
  void record_capacity_rejection();
  // Reserve bounded ingress authority before allocating request payloads.
  void reserve_pending_admission_rights(AdmissionPreparation &preparation,
                                        std::size_t count);
  // Prepare all fallible request-local authority before publication.
  void prepare_submission_request(
      AdmissionPreparation &preparation,
      GptOssMultiRequestSubmission &submission,
      const CpuAsyncExecutionRuntimeSnapshot &runtime_capacity);
  // Freeze the public handle inventory after request preparation.
  void finalize_submission_preparation(AdmissionPreparation &preparation);
  // Perform the selected backend's bounded admission inside the cutoff.
  void admit_prepared_backend_requests(AdmissionPreparation &preparation);
  // Release authority which has never been published to the coordinator.
  void
  release_unpublished_authority(AdmissionPreparation &preparation) noexcept;
  // Revalidate mutable service and aggregate capacities at the cutoff.
  void validate_prepared_admission(AdmissionPreparation &preparation);
  // Transfer the prepared batch through one no-fail coordinator publication.
  void publish_prepared_admission(AdmissionPreparation &preparation);
  // Reserve one outbound slot, form a compatible cohort, and publish it.
  bool claim_and_publish_physical_round_coordinator();
#ifdef VULFORMER_ENABLE_VULKAN
  CompiledDecodeCohortSelection claim_compiled_decode_coordinator();
  void execute_compiled_decode(std::size_t, PhysicalRoundStorage *);
  void settle_compiled_decode_coordinator(PhysicalRoundStorage *,
                                          const CompiledDecodeResult &);
#endif
  // Build one exact current-step transaction outside coordinator authority.
  void execute_planning(PrimaryWork &work, WorkerResources &resources);
  // Bind a producer to the exact callback slot before it uses its batcher.
  bool ensure_worker_physical_resources(WorkerResources &resources,
                                        bool admitted_physical_work);
  // Run one physical cohort without accessing coordinator-owned service state.
  void execute_physical_round(std::size_t storage_index,
                              PhysicalRoundStorage *storage,
                              WorkerResources &resources);
  // Advance one exact transaction through its one-shot rendezvous membership.
  BorrowedExecutionOutcome
  execute_physical_member(PhysicalMember member,
                          GptOssPhysicalBatchParticipation participation,
                          WorkerResources &resources);
  // Publish one cohort outcome through all persistent member reservations.
  void settle_physical_round(std::size_t storage_index,
                             PhysicalRoundStorage *storage);
  // Validate and apply one acknowledged cohort on the coordinator thread.
  void
  settle_physical_round_coordinator(std::size_t storage_index,
                                    PhysicalRoundStorage *storage) noexcept;
  // Apply sampling or callback work returned by the primary executor.
  void coordinator_apply_primary(void *work) noexcept;
  // Apply one public cancellation/resume/cancellation-forwarding wake.
  void coordinator_apply_request_control(std::size_t index) noexcept;
  // Drain the sole E06 provider route authority after a coalesced wake.
  void coordinator_apply_readiness(std::size_t index,
                                   std::uint64_t generation) noexcept;
  // Advance coordinator-ready requests after each acknowledged input event.
  void coordinator_after_event() noexcept;
  // Resolve one exact ready-stage generation to its coordinator-owned request.
  Request &coordinator_resolve_ready(std::size_t index,
                                     std::uint64_t generation) noexcept;
  // Consume one exact request-stage generation without scanning the registry.
  bool coordinator_process_ready_request(std::size_t index) noexcept;
  // Linearize public cancellation intent through the request control cell.
  bool coordinator_observe_cancellation(Request &request) noexcept;
  // Forward pending-provider cancellation through the dedicated executor.
  void coordinator_schedule_cancellation(Request &request) noexcept;
  // Publish the terminal ingress transition before result visibility.
  void coordinator_publish_terminal_ingress(Request &request) noexcept;
  // Allocate a fresh coordinator-local stage generation for one request.
  void coordinator_arm_stage(Request &request) noexcept;
  // Requeue an existing stage generation after bounded backpressure.
  void coordinator_rearm_stage(Request &request) noexcept;
  // Transfer one request from public pending to executing accounting.
  void coordinator_begin_execution(Request &request) noexcept;
  // Return a nonterminal request to public pending accounting.
  void coordinator_publish_pending(Request &request) noexcept;
  // Remove one terminal or cancelled request from active accounting.
  void coordinator_retire_active(Request &request) noexcept;
  // Apply one already-sampled token to the coordinator-owned request.
  void apply_sampled_token(Request &request, std::int64_t selected) noexcept;
  // Freeze one terminal result and schedule callback/publication stages.
  void prepare_terminal(Request &request) noexcept;
  // Transfer one terminal result into its preallocated public cell.
  void publish_terminal(Request &request) noexcept;
  // Freeze the active snapshot POD before Close rejects new snapshots.
  void publish_snapshot_pod() noexcept;
  // Decide whether Close has drained every coordinator and outbound authority.
  bool coordinator_drained_after_close() noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  void collect_vulkan_ready_routes_coordinator() noexcept;
  void
  coordinator_commit_provider_route(Request &request,
                                    const ProviderReadyRoute &route) noexcept;
  void coordinator_add_deferred_vulkan_candidate(Request &request,
                                                 std::uint64_t round,
                                                 std::size_t member) noexcept;
  DeferredVulkanCandidate
  coordinator_take_deferred_vulkan_candidate(Request &request) noexcept;
  void coordinator_mark_deferred_vulkan_ready(Request &request) noexcept;
  void coordinator_arm_deferred_vulkan_unit() noexcept;
  // Bind a route claimed during physical execution to its exact suspended
  // operation once that operation becomes coordinator-visible.
  void coordinator_apply_early_provider_route(Request &request,
                                              std::uint64_t cohort) noexcept;
#endif
  static void apply_close_on_coordinator(void *opaque);
  // Arm Close and freeze its persistent command under the admission cutoff.
  std::optional<BoundedServiceCoordinator::ClosePublication>
  arm_close_cutoff_locked();
  // Wait for the already-published Close without retaining lifecycle locks.
  void await_close_settlement(bool already_stopped);
  // Close and join every outbound executor after coordinator production stops.
  void join_mailbox_workers();
  // Stop the private CPU runtime only after every service executor retires.
  void shutdown_owned_cpu_runtime();
  // Publish an ordinary typed cancelled result from coordinator state.
  void finish_cancelled(Request &request) noexcept;
  // Release the sole request paged-KV and backend admission authority.
  void release_kv(Request &request) noexcept;
  Request *find_locked(GptOssMultiRequestHandle handle);
  Request &require_coordinator_request(
      std::uint64_t identity, const char *phase,
      vulformer::SourceLocation location = vulformer::SourceLocation::current()) noexcept;
  const Request &require_coordinator_request(
      std::uint64_t identity, const char *phase,
      vulformer::SourceLocation location =
          vulformer::SourceLocation::current()) const noexcept;
  void test_only_wait_submission_preparation();

  std::shared_ptr<const GptOssModelPackage> model_;
  std::shared_ptr<CpuLayeredKvPageManager> page_manager_;
  GptOssMultiRequestLimits limits_;
  const CpuPhysicalBatcherConfig physical_batcher_config_;
  std::size_t prefill_chunk_tokens_ = 0;
  std::shared_ptr<CpuAsyncExecutionRuntime> runtime_;
  bool owns_runtime_ = false;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend_;
  std::shared_ptr<VulkanRuntime> gpu_kv_runtime_;
  std::optional<VulkanRequestHeapCapacityBaseline>
      gpu_request_capacity_baseline_;
  int gpu_kv_tokens_per_page_ = 0;
  int gpu_kv_total_pages_ = 0;
  std::optional<ProviderRouteTargets<Request>> vulkan_route_targets_;
  std::vector<DeferredVulkanCandidate> deferred_vulkan_candidates_;
#endif
  std::unique_ptr<ServingSchedulerCore> scheduler_;
  std::unique_ptr<ServingRequestSlotTokenReservations>
      scheduler_slot_reservations_;
  std::unique_ptr<MailboxState> mailbox_;
  PhysicalGemmReadyBuckets physical_ready_;
  std::mutex scheduler_mutex_;
  std::mutex producer_mutex_;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests_;
  std::size_t planned_kv_pages_ = 0;
  GptOssMultiRequestCounters counters_;
  std::function<void()> test_admitted_work_hook_;
  std::uint64_t next_transaction_generation_ = 1;
  std::uint64_t next_cohort_generation_ = 1;
  std::size_t planning_requests_ = 0;
  std::size_t blocked_progress_ = 0;
  int test_cancel_unit_index_ = -1;
  mutable std::mutex test_mutex_;
  std::condition_variable test_condition_;
  bool test_hold_before_admission_ = false;
  bool test_before_admission_entered_ = false;
  bool test_before_admission_released_ = true;
  bool test_hold_planning_ = false;
  bool test_planning_entered_ = false;
  std::atomic<void *> test_planning_hook_context_{nullptr};
  std::atomic<void (*)(void *) noexcept> test_planning_hook_{nullptr};
  bool test_hold_submission_preparation_ = false;
  bool test_submission_preparation_entered_ = false;
  bool test_submission_preparation_released_ = true;
#ifdef VULFORMER_ENABLE_VULKAN
  bool test_hold_vulkan_ready_dispatch_ = false;
  bool test_deferred_vulkan_ready_dispatch_ = false;
  ProviderReadinessGeneration observed_vulkan_readiness_;
  std::function<void()> test_provider_ready_claim_hook_;
  std::function<void()> test_backend_admission_hook_;
  std::function<void()> test_provider_cancellation_forward_hook_;
  std::function<void()> test_provider_cancellation_settled_hook_;
#endif
  std::vector<float> test_last_logits_;
  TestExecutionCheckpoint test_last_checkpoint_;
  bool test_checkpoint_enabled_ = false;
  TestPreparationSnapshot test_preparation_snapshot_;
  std::function<void()> test_physical_prelaunch_begin_;
  std::function<void()> test_physical_prelaunch_end_;
  std::function<void()> test_physical_settlement_hook_;
  std::function<void(const RequestPagedKvState &)> test_final_prefill_kv_hook_;
  std::function<void()> test_after_planning_retirement_hook_;
  std::function<void(bool)> test_before_physical_producer_hook_;
  bool test_hold_physical_claim_ = false;
};

} // namespace vulformer
