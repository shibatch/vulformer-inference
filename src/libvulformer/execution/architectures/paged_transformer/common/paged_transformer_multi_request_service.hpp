#pragma once

#include "execution/protocol/kv_buffer_byte_usage.hpp"
#include "core/process_fatal.hpp"

#include "execution/protocol/attention_workspace_usage.hpp"
#include "execution/protocol/execution_slot_capacity.hpp"
#include "paged_service_activation_handoff.hpp"
#include "paged_service_cohort_inventory.hpp"
#include "paged_service_ready_window.hpp"
#include "paged_transformer_service_limits.hpp"

#include "execution/architectures/common/request_sampler.hpp"

#include "kv/kv_layer_placement_plan.hpp"

#include "execution/architectures/paged_transformer/common/compiled_decode_batch.hpp"

#include "execution/architectures/common/generation_status.hpp"
#include "execution/architectures/common/typed_multi_request_service.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_capacity.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_physical_lowering.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_semantic_plan.hpp"
#include "execution/architectures/paged_transformer/common/paged_service_phase_authority.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/observability/paged_transformer_observation.hpp"
#include "execution/observability/service_token_throughput.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "execution/service_runtime/bounded_service_coordinator.hpp"
#include "execution/service_runtime/bounded_service_state.hpp"
#include "execution/service_runtime/retained_continuation.hpp"
#include "kv/cpu_layered_kv_page_manager.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "scheduler/serving_token_reservation.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/local_prepared_vulkan_weight_group.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_deferred_activation_lease.hpp"
#include "execution/service_runtime/quiescent_service_gate.hpp"
#include "execution/service_runtime/bounded_service_runnable_executor.hpp"
#include "execution/vulkan_provider/vulkan_kv_compactor.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "execution/physical_operation/provider_readiness.hpp"
#include "vulkan_runtime.hpp"
#endif

#include <future>
#include <atomic>
#include <chrono>
#include <iosfwd>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include "core/source_location.hpp"
#include <span>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <utility>
#include <vector>

namespace vulformer {

class Qwen4MtpRequest;
class Qwen4MtpVulkanResources;
struct Qwen4MtpFeedback;

class VulkanKvFixedBufferRegistry;
class VulkanKvCompactor;
struct CachedTokenCapacityRequirement;

#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
class CompiledDecodeProgramProvider;
class VulkanRuntime;
class VulkanKvRequestReservation;
class VulkanKvMovementStaging;
class VulkanKvCpuDestinationBudget;
class VulkanKvPlacementActiveSet;
class VulkanInitializedBufferPool;
class TransformerVulkanRecurrentInventory;
struct TransformerVulkanServiceAllocation;
class VulkanKvMovementStagingPool;
enum class TransformerVulkanLayerResume;
#endif

struct PagedTransformerMultiRequestGeneration {
  std::size_t max_new_tokens = 0;
  std::set<std::int64_t> eos_token_ids;
  GenerationLogitObserver logit_observer;
  GenerationTeacherForcing teacher_forcing;
  std::set<std::int64_t> suppressed_token_ids;
  BasicSamplingPolicy basic_sampling;
  GenerationTokenConstraint *output_constraint = nullptr;
  bool bounded_token_publication = false;
};

struct PagedTransformerMultiRequestSubmission {
  ModelExecutionRequestId request_id;
  std::vector<std::int64_t> prompt;
  PagedTransformerMultiRequestGeneration generation;
  std::optional<ContinuationIdentity> retain_history;
  RetainedContinuationStore::Handle parent_continuation;
  std::uint32_t prefill_trace = 0;
  std::int64_t prefill_trace_received_ns = 0;
  // Prompt-relative ranges with owned, immutable projected rows.
  std::vector<DenseTransformerImageEmbedding> image_embeddings = {};
};

struct PagedTransformerMultiRequestResult {
  PagedTransformerMultiRequestHandle handle;
  std::size_t prompt_token_count = 0;
  std::vector<std::int64_t> generated_token_ids;
  GreedyGenerationStopReason stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  bool cancelled = false;
  RetainedContinuationStore::Handle continuation;
  std::size_t reused_prompt_tokens = 0;
  // Present only for the forward profile; generation retains its token result.
  TensorHandle normalized_hidden_states;
};

struct PagedTransformerMultiRequestCounters {
  std::uint64_t submission_attempts = 0;
  std::uint64_t admissions = 0;
  std::uint64_t capacity_rejections = 0;
  std::uint64_t completed = 0;
  std::uint64_t cancelled = 0;
  std::uint64_t prefill_steps = 0;
  // Committed new input tokens; reused prefixes and decode inputs are excluded.
  std::uint64_t prefill_tokens = 0;
  std::uint64_t ahead_prefill_inputs_prepared = 0;
  std::uint64_t ahead_prefill_inputs_consumed = 0;
  std::uint64_t ahead_prefill_fixed_kv_horizons = 0;
  std::uint64_t ahead_prefill_host_bindings_prepared = 0;
  std::uint64_t ahead_prefill_host_bindings_consumed = 0;
  std::uint64_t ahead_prefill_token_uploads_prepared = 0;
  std::uint64_t compiled_prefill_layer_rows = 0;
  std::uint64_t decode_steps = 0;
  std::uint64_t mtp_verification_rounds = 0;
  std::uint64_t mtp_verification_progress_cohorts = 0;
  std::uint64_t mtp_verification_progress_backpressure = 0;
  std::uint64_t mtp_candidate_tokens = 0;
  std::uint64_t mtp_accepted_candidate_tokens = 0;
  std::uint64_t generated_tokens = 0;
  std::uint64_t kv_reservation_events = 0;
  // Logical cached-history commits; no physical KV pages are implied.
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
  std::uint64_t maximum_common_physical_members = 0;
  std::uint64_t common_physical_deliveries = 0;
  std::uint64_t common_physical_gemm_rows = 0;
  std::uint64_t suppressed_finalization_members = 0;
  std::uint64_t mixed_output_finalization_rounds = 0;
  std::uint64_t request_owned_prefill_layer_rows = 0;
  std::uint64_t cpu_routed_rows = 0;
  std::uint64_t vulkan_selector_rounds = 0;
  std::uint64_t vulkan_selector_multi_member_rounds = 0;
  std::uint64_t vulkan_singleton_layer_continuations = 0;
  std::uint64_t unified_retained_decode_rounds = 0;
  std::uint64_t unified_retained_decode_steps = 0;
  std::uint64_t unified_span_program_builds = 0;
  std::uint64_t unified_span_program_hits = 0;
  std::uint64_t ordinary_gpu_decode_layer_visits = 0;
  std::uint64_t dense_decode_program_builds = 0;
  std::uint64_t dense_decode_program_hits = 0;
  std::uint64_t dense_decode_program_invalidations = 0;
  // Semantic layer-member work, independent of command/span batching.
  std::uint64_t gpu_compute_cpu_attention_layers = 0;
  std::uint64_t gpu_compute_gpu_attention_layers = 0;
  std::uint64_t gpu_compute_attention_layers = 0;
  std::uint64_t cyclic_phase_invalidations = 0;
  std::uint64_t kv_layer_promotions = 0;
  std::uint64_t cyclic_float32_phase_reuses = 0;
  std::uint64_t cyclic_packed_phase_reuses = 0;
  std::uint64_t committed_page_h2d_operations = 0;
  std::uint64_t committed_page_h2d_bytes = 0;
  std::uint64_t cancellation_forwarding_publications = 0;
  std::uint64_t collected_results = 0;
  // Actual device-returned selections before publication/cancellation arbitration.
  // Includes the existing greedy and integer-sampling tails, not host row queries.
  std::uint64_t device_token_selections = 0;
  bool operator==(const PagedTransformerMultiRequestCounters &) const = default;
};

struct PagedTransformerMultiRequestSnapshot {
  PagedTransformerMultiRequestLifecycle lifecycle =
      PagedTransformerMultiRequestLifecycle::Created;
  PagedTransformerMultiRequestLimits limits;
  std::size_t pending = 0;
  std::size_t executing = 0;
  std::size_t retained_results = 0;
  int kv_total_pages = 0;
  int kv_used_pages = 0;
  int kv_total_slots = 0;
  int kv_used_slots = 0;
  bool gpu_fixed_pool_available = false;
  std::size_t gpu_fixed_pool_physical_bytes = 0;
  std::size_t gpu_fixed_pool_free_pages = 0;
  std::size_t gpu_fixed_pool_reserved_pages = 0;
  std::size_t gpu_fixed_pool_occupied_pages = 0;
  std::size_t gpu_fixed_pool_retiring_pages = 0;
  KvBufferByteUsage gpu_fixed_pool_usage;
  struct GpuFixedPool {
    std::string device_name;
    std::size_t physical_bytes = 0;
    std::size_t free_pages = 0;
    std::size_t reserved_pages = 0;
    std::size_t occupied_pages = 0;
    std::size_t retiring_pages = 0;
    KvBufferByteUsage usage;
    bool command_cache_available = false;
    std::uint64_t command_cache_lookups = 0, command_cache_hits = 0;
    std::uint64_t command_cache_misses = 0, command_cache_insertions = 0;
    std::uint64_t command_cache_evictions = 0;
  };
  std::vector<GpuFixedPool> gpu_fixed_pools;
  std::size_t gpu_only_default_total_tokens = 0;
  std::size_t resident_gpu_kv_pages = 0;
  std::size_t resident_cpu_kv_pages = 0;
  std::size_t resident_adaptive_cpu_kv_bytes = 0;
  std::size_t resident_gpu_kv_layers = 0;
  std::size_t resident_cpu_kv_layers = 0;
  std::size_t resident_cpu_kv_model_layers = 0;
  std::size_t active_cpu_kv_model_layers = 0;
  std::uint64_t kv_compactions = 0;
  std::uint64_t kv_compaction_copied_bytes = 0;
  bool owns_cpu_runtime = true;
  PagedTransformerMultiRequestCounters counters;
  CpuAsyncExecutionRuntimeSnapshot m17_runtime;
  std::size_t physical_ready = 0;
  std::size_t physical_outstanding_claims = 0;
  CpuPhysicalBatcherSnapshot physical_batcher;
};

// Direct service tests may observe the exact coordinator/capacity ordering
// without changing production scheduling. The hook is null in ordinary use;
// it must be installed before Start and retained until Shutdown.
enum class PagedTransformerCoordinatorTestEvent : std::uint8_t {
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
  IndependentPrefillEntranceSelected,
  ProgressCallbackSettledContinued,
  ProgressCallbackSettledBlocked,
  CompiledDecodeCohortWaiting,
  WarmedDecodeStartDeferred,
  PendingEmbeddingSealRequested,
  RetainedPrefillChunkClaimed,
  DirectCompiledDecodeClaimed,
  CancellationResultPrepared,
  QuiescentCancellationForwarded,
  PhysicalLayerStarted,
  PhysicalMemberClaimed,
  SemanticUnitPublished,
  GpuTraversalMemberEntered,
  GpuTraversalRetired,
  DecodeEntranceWaitingForCohort,
  GpuEntranceInputsPending,
  PrefillSuccessorSlotBusy,
  PhysicalPostSettled,
  LocalActivationExportCompletionStarted,
  DeferredGpuPostCompletionStarted,
  // Unsubmitted route restored to its original ready generation.
  DeferredGpuPostAwaitingAdmission,
  LayerAdmissionDeferred,
  LayerAdmissionGranted,
  AttentionWorkspaceDeferred,
  // stage_generation is the retained workspace occupancy before preflight.
  AttentionWorkspacePreflightFailed,
  // Required joint forecast refused a target; generation is required workspace
  // bytes.
  RequiredLayoutTargetRefined,
  // Current all-GPU capacity-only inventory has no policy or repair demand.
  ResidentPlacementReviewSkipped,
  PhysicalRoundSettled,
  SingleRequestDecodeClaimed,
  SingleRequestDecodeRetired,
  HistoryChunkCommitted,
  FixedWeightPlannerWaiting,
  FixedWeightModelUnavailable,
  WeightPlacementPublished,
  CompiledSpanCompletionStarted,
  // Exact selected entrance; stage_generation is required KV tokens.
  LayerZeroEntranceSelected,
  // A frozen layer-zero entrance with both GPU decode and prefill.
  MixedDecodePrefillEntranceClaimed,
  // Stopped snapshot; stage_generation is its active-set revision.
  StoppedPlacementReview,
  StoppedDemotionHandedBack,
  // Target identity and epoch; layer is the physical storage layer.
  TargetKvMovementClaimed,
  TargetKvMovementSelectedEntrance,
  TargetKvMovementReadyToPublish,
  TargetKvMovementRetired,
  // layer is the selected physical owner index, before its copies.
  TargetKvDeviceStarted,
  // request_index is the prepared service capacity; runs on its worker.
  SlotGrowthPrepared,
  // Exact free-range miss; request_index=capacity, generation=runtime,
  // layer=requirement.
  SlotGrowthRangeDeferred,
  // generation is the actual runtime identity; both run on device workers.
  StoppedKvMovementPrepared,
  StoppedKvDeviceCompleted,
  // Private source/resource plans exist; joint K/V and attention claims follow.
  AdmissionResourcesPlanned,
  PrefillWorkspaceAwaitingPrivateGrant,
  // The captured packed KV forecast has been validated. generation reports fit.
  AdmissionPackedLayoutForecast,
  // Producer/role-demand ordering observations; null in ordinary execution.
  AdmissionWorkspaceEntered,
  AdmissionPublicationReady,
  AdmissionPublicationQueued,
  BeforePrefillMinimumDemandCapture,
  AdmissionAllocationQueued,
  AdmissionAllocationWaiting,
  AdmissionAllocationGranted,
  AdmissionAllocationRefused,
  // A shorter current CPU owner must publish before this optional promotion.
  TargetKvPromotionOrderingDeferred,
  // A new maintenance notification may arrive after this turn saw no demand.
  MaintenanceWithoutDemandObserved,
  BeforeRequiredLayoutFunding,
  MaintenanceLayoutPauseRequested,
  PrefillEntranceWithdrawn,
  PrefillWorkspaceCompactionPreflight,
  // A detached packed layout forecast. stage_generation reports fit.
  PrefillAttentionHorizonLayoutForecast,
  // Post-cutoff packing result and whether authorized work is still live.
  PrefillWorkspaceClosedLayout,
  PrefillWorkspaceReviewFinished,
  PrefillWorkspacePublished,
  PrefillWorkspaceCapacityFunded,
  PrefillWorkspaceBeforeMovement,
  // Exact pre-dispatch grant attempt returned to coordinator repair/refusal.
  TargetKvMovementGrantDeferred,
  // Emitted by the idle preparer after coordinator funding, before
  // backing/copy. generation reports reserved CPU destination bytes; layer is
  // owner count.
  IdleKvDestinationsFunded,
  IdleKvPlacementSettled,
  PrefillWorkspaceAwaitingPlacement,
  // Exact unstarted KV-growth miss; generation is the required token end.
  ScopedKvGrowthRequested,
  // Physical owner index in layer, committed copy size in stage_generation.
  ScopedKvGrowthDevicePublished,
  KnownPrefillJointLayoutRequired,
  KnownPrefillGpuLayoutRetired,
  // A live range grant ends an incoming-layout wait without draining peers.
  IncomingLayoutFundedLive,
  PrefillWorkspaceIdleSourcesRetained,
  // stage_generation: 0 funded, 1 KV range miss, 2 attention range miss.
  AdmissionAllocationAttempt,
  RetainedPromotionLayoutReduced,
  SlotGrowthEnrolled,
  // A pending first unit enlarged the shared root at unchanged width.
  IncomingAttentionRootGrowth,
};

struct PagedTransformerCoordinatorTestObservation {
  PagedTransformerCoordinatorTestEvent event =
      PagedTransformerCoordinatorTestEvent::PrimarySettlementAcknowledged;
  std::size_t request_index = std::numeric_limits<std::size_t>::max();
  // Event-specific stage value. GpuEntranceInputsPending uses the ready-input
  // count at the completed admission turn, rather than a request generation.
  // AttentionWorkspaceDeferred reports required bytes.
  std::uint64_t stage_generation = 0;
  std::size_t layer = std::numeric_limits<std::size_t>::max();
  std::uint64_t cohort_identity = 0;
  std::size_t cohort_members = 0;
  // Borrowed only during this callback; observers copy scalar fields needed.
  const ServingOperation *operation = nullptr;
};

using PagedTransformerCoordinatorTestHook =
    void (*)(void *, PagedTransformerCoordinatorTestObservation) noexcept;
using PagedTransformerPlanningTestHook = void (*)(void *) noexcept;
using PagedTransformerPlanningFaultTestHook = void (*)(void *);

// Owns the shared paged request lifecycle for dense, routed and compact-MLA
// model descriptions. The coordinator alone commits KV and request progress;
// CPU/Vulkan physical owners retain their existing execution and completion
// authority. This service still composes those concrete providers directly.
class PagedTransformerMultiRequestService final
    : public TypedMultiRequestService<PagedTransformerMultiRequestSubmission,
                                      PagedTransformerMultiRequestHandle,
                                      PagedTransformerMultiRequestResult,
                                      PagedTransformerMultiRequestSnapshot> {
  struct AdmissionPreparation;

public:
  // Actual private resource ownership, not a logically accepted request. The
  // service outlives the batch. Commit revalidates logical capacity; abandoning
  // returns all private grants without changing a retained parent or copying.
  // No thread-bound lock is carried across preparation, commit or destruction.
  class PreparedAdmission final {
  public:
    PreparedAdmission() noexcept;
    PreparedAdmission(PreparedAdmission &&) noexcept;
    PreparedAdmission &operator=(PreparedAdmission &&) noexcept;
    PreparedAdmission(const PreparedAdmission &) = delete;
    PreparedAdmission &operator=(const PreparedAdmission &) = delete;
    ~PreparedAdmission();
    explicit operator bool() const noexcept;

  private:
    friend class PagedTransformerMultiRequestService;
    explicit PreparedAdmission(std::shared_ptr<AdmissionPreparation>) noexcept;
    void reset() noexcept;
    std::shared_ptr<AdmissionPreparation> preparation_;
  };
  PagedTransformerMultiRequestService(
      std::shared_ptr<const DenseTransformerExecutionModel> model,
      std::shared_ptr<CpuLayeredKvPageManager> page_manager,
      PagedTransformerMultiRequestLimits limits,
      std::size_t prefill_chunk_tokens,
      std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime = {}
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<TransformerVulkanBackend> vulkan_backend = {},
      std::shared_ptr<VulkanRuntime> gpu_kv_runtime = {},
      int gpu_kv_tokens_per_page = 0
#endif
      ,
      std::size_t decodable_vocabulary_size = 0,
      CpuTransformerGemmPolicy cpu_gemm_policy = {},
      std::vector<KvPageResidencyTier> fixed_physical_layer_residency = {},
      std::shared_ptr<const KvLayerPlacementStrategy> kv_placement_strategy =
          {},
      std::shared_ptr<VulkanKvFixedBufferRegistry> gpu_kv_fixed_buffers = {},
      std::size_t kv_decode_headroom_tokens = kDefaultKvDecodeHeadroomTokens
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<const LocalExecutableVulkanBackendGroup> local_backends =
          {},
      bool local_gpu_kv = false,
      std::size_t local_gpu_kv_pool_pages = 0
#endif
      ,
      std::optional<KvBlockFormat> kv_block_format = {}
  );
#ifdef VULFORMER_ENABLE_VULKAN
  enum class WeightPlacementResult { Applied, Busy, NoCapacity, Unsupported };
  // Submit a requested layer move to the sole placement coordinator.
  WeightPlacementResult set_layer_weight_place(std::size_t layer,
                                               FixedWeightPlace place);
  WeightPlacementResult set_layer_weight_places(
      std::span<const std::size_t> layers, FixedWeightPlace place);
#endif
  ~PagedTransformerMultiRequestService() override;
  PagedTransformerMultiRequestService(
      const PagedTransformerMultiRequestService &) = delete;
  PagedTransformerMultiRequestService &
  operator=(const PagedTransformerMultiRequestService &) = delete;

  PagedTransformerMultiRequestHandle
  submit(PagedTransformerMultiRequestSubmission submission);
  std::vector<PagedTransformerMultiRequestHandle> submit_batch(
      std::vector<PagedTransformerMultiRequestSubmission> submissions) override;
  PreparedAdmission prepare_submission_batch(
      std::vector<PagedTransformerMultiRequestSubmission> submissions,
      std::stop_token cancelled = {});
  // The caller retains retirement inventory on both success and refusal, so
  // its disposal need not run under the caller's publication lock. Successful
  // commitment consumes the grant; precommit refusal leaves it abandonable.
  std::vector<PagedTransformerMultiRequestHandle>
  commit_prepared_submission(PreparedAdmission &&prepared);
  // Wait outside service/coordinator locks for one exact growth transaction.
  // The caller keeps using the previous limit if the transaction is refused.
  ExecutionSlotCapacity reserve_execution_slots(std::size_t capacity);
  ExecutionSlotRetirement reclaim_idle_execution_slots(std::size_t current,
                                                        std::size_t minimum);
  void start() override;
  bool cancel(PagedTransformerMultiRequestHandle handle) override;
  void
  resume_progress(PagedTransformerMultiRequestHandle handle) noexcept override;
  std::optional<PagedTransformerMultiRequestResult>
  wait_result(PagedTransformerMultiRequestHandle handle) override;
  std::shared_ptr<const ServiceExecutionActivity>
  execution_activity() const noexcept override;
  void set_completion_callback(
      std::function<void(std::uint64_t)> completion_callback) override;
  void set_progress_callback(std::function<bool(std::uint64_t, std::int64_t)>
                                 progress_callback) override;
#ifdef VULFORMER_ENABLE_VULKAN
  void set_admission_capacity_callback(std::function<void()> callback);
#endif
  PagedTransformerMultiRequestSnapshot snapshot() const override;
  // Return the latest detached value and coalesce a refresh. Null means no
  // publication yet. Readers never wait for the coordinator's next turn.
  std::shared_ptr<const PagedTransformerSchedulingObservation>
  request_scheduling_observation(bool include_kv_slots = false) const;
  std::shared_ptr<const ServiceTokenThroughput> token_throughput() const {
    return token_throughput_;
  }
  bool kv_maintenance_paused() const noexcept;
  // Pool order matches snapshot().gpu_fixed_pools. Startup-fixed registry
  // owners synchronize the counters without a coordinator callback or wait.
  std::vector<AttentionWorkspaceUsage> attention_workspace_usage(bool consume) const;
  // Reads only the coordinator's published POD; unlike Snapshot this cannot
  // wait on a GPU backend held by a lifecycle test.
  PagedTransformerMultiRequestLifecycle
  test_only_published_lifecycle() const;
  // Close ingress can precede coordinator processing while a device joins.
  bool test_only_close_requested() const noexcept;
  void shutdown() override;
  // Successful history survives result consumption until explicit release or
  // service Close. These operations do not occupy scheduler execution slots.
  bool release_continuation(const RetainedContinuationStore::Handle &handle);
  RetainedContinuationStore::Snapshot continuation_snapshot() const;

  // Hold an unlocked plan to test independent GPU supply during planning.
  void
  test_only_set_planning_hook(void *context,
                              PagedTransformerPlanningFaultTestHook hook) noexcept;
  // Pause a successor after KV authorization but before semantic plan
  // publication, while its predecessor may finish on another worker.
  void test_only_set_after_successor_kv_prepare_hook(
      void *context, PagedTransformerPlanningTestHook hook) noexcept;

  void test_only_set_next_admitted_work_hook(std::function<void()> hook);
#ifdef VULFORMER_ENABLE_VULKAN
  using PreparedRequestTestHook = void (*)(
      void *, PagedTransformerMultiRequestHandle,
      const RequestPagedKvConfig &) noexcept;
  // Observe actual tiers before this child's first numerical entrance.
  // Funded restoration calls this from its final worker settlement; the hook
  // and context must remain alive until the child's result is delivered.
  void test_only_set_prepared_request_hook(
      void *context, PreparedRequestTestHook hook) noexcept;
  // Observe one exact physical departure before it executes. Installed before
  // Start and kept alive until Shutdown by device-progress tests.
  using PhysicalBeginTestHook = void (*)(void *, const TransformerVulkanBackend *,
                                        std::size_t, int) noexcept;
  void test_only_set_physical_begin_hook(void *context,
                                         PhysicalBeginTestHook hook) noexcept;
  void test_only_set_physical_after_import_hook(
      void *context, PhysicalBeginTestHook hook) noexcept;
  // Exact post-physical, pre-export handoff interlock for Close races.
  void test_only_set_before_activation_export_hook(
      void *context, PhysicalBeginTestHook hook) noexcept;
#endif
  // Run once after an exact CPU physical group settles, before the round ends.
  void test_only_set_next_physical_completion_hook(std::function<void()> hook);
  void test_only_hold_next_admitted_work(bool hold);
  bool test_only_wait_inside_admitted_work();
  // Freeze new planning claims without retaining gate Work, allowing a
  // deterministic quiescent admission-maintenance witness.
  // Before submitting anything, backend fixtures can feed the raw physical
  // batcher directly. This exercises multi-member kernels independently of
  // the service's singleton prompt and decode-only entrance policy.
  void test_only_use_raw_backend_batches() noexcept {
    test_raw_backend_batches_ = true;
    scheduler_->set_separate_gpu_prefill_entrances(false);
  }
  void test_only_hold_planning_claims(bool hold);
  bool test_only_drain_prefill_workspace_authorizations(bool hold);
  // Select a real queued start without entering layer zero, then request a
  // workspace transition before or during its authorization drain. Optionally
  // stage the selection only after funding, as an in-flight planner can do
  // when it returns an entrance. Optionally retain a growth obligation across
  // queue return, including one already covered by the transition's capacity.
  // The planning test barrier must be held.
  bool test_only_stage_workspace_transition(std::size_t target_rows,
                                            bool already_draining,
                                            bool stage_after_funding = false,
                                            bool with_ready_peer = false,
                                            std::size_t attention_horizon = 0,
                                            bool with_scoped_growth = false);
  void test_only_stage_workspace_on_admission_wait(std::size_t target_rows) noexcept;
  // Publish an admitted planner's exact KV obligation while a test holds its
  // planning claim. Uses the ordinary reservation/compactor demand owner.
  bool test_only_publish_kv_capacity_demand(
      PagedTransformerMultiRequestHandle handle, int token_end);
  // Hold unclaimed ordinary physical frontiers while planners publish their
  // exact ranges; already-claimed successor work retains its own authority.
  void test_only_hold_new_physical_claims(bool hold);
  // Arrange an unclaimed layer frontier without blocking submitted work.
  void test_only_defer_physical_units_from(std::size_t unit);
  bool test_only_transition_at_deferred_unit(std::size_t rows);
  // Hold only common asynchronous attention resumptions; no legacy lane exists.
  void test_only_defer_provider_resumes(bool defer);
  std::size_t test_only_ready_cpu_attention_members(std::size_t layer) const;
  bool test_only_prefill_input_ready(PagedTransformerMultiRequestHandle handle,
                                     int first_position) const;
  // Apply queued resume controls in one coordinator turn, then release the
  // existing planning barrier. The service must already be running.
  void test_only_release_planning_after_resumes(bool release_physical_claims = false);
  void test_only_hold_next_before_admission(bool hold);
  bool test_only_wait_before_admission();
  // Enable the off-coordinator full-logit observer before service start.
  void test_only_enable_last_logits_observation();
  // Capture every sampled full-logit row without installing a generation
  // observer, which would change constrained decode route selection.
  void test_only_enable_sampled_logits_capture();
  std::vector<std::vector<float>>
  test_only_sampled_logits(ModelExecutionRequestId request) const;
  void test_only_hold_next_diagnostic_observation(bool hold);
  bool test_only_wait_inside_diagnostic_observation();
  void test_only_hold_vulkan_ready_notifications(bool hold);
  bool test_only_wait_vulkan_ready_notifications(std::uint64_t count);
  // Install an allocation-free observer for deterministic mailbox ordering
  // tests.
  void test_only_set_coordinator_event_hook(
      void *context, PagedTransformerCoordinatorTestHook hook) noexcept;
  std::vector<float> test_only_last_logits() const;
#ifdef VULFORMER_ENABLE_VULKAN
  std::vector<std::size_t> test_only_local_gpu_kv_occupied_reference_slots() const;
  std::vector<std::size_t> test_only_local_gpu_movement_pool_bytes() const;
  std::vector<std::uint64_t>
  test_only_local_gpu_memory_limits_for_kv_pages(std::size_t pages_per_layer) const;
  std::vector<std::size_t> test_only_local_gpu_kv_capacity_pages() const;
  std::shared_ptr<VulkanKvFixedBufferRegistry>
  test_only_local_gpu_kv_registry(std::size_t owner) const;
  std::shared_ptr<VulkanKvCpuDestinationBudget>
  test_only_local_gpu_cpu_destination_budget() const;
#endif
  // Exact lifecycle/claim observation on the coordinator, for failure logs.
  std::string request_diagnostics(PagedTransformerMultiRequestHandle handle);
  std::string test_only_request_diagnostics(
      PagedTransformerMultiRequestHandle handle) { return request_diagnostics(handle); }

private:
  friend struct Aext5DenseTransformerPhaseAccess;
  struct Request;
  class PrefillAdmission;
#ifdef VULFORMER_ENABLE_VULKAN
  class PendingLocalActivationBoundary final {
  public:
    struct Trace {
      std::int64_t source_ready_ns = 0;
      std::int64_t export_submitted_ns = 0;
      std::int64_t export_wait_begin_ns = 0;
      std::int64_t export_ready_ns = 0;
      std::int64_t retained_ns = 0;
      std::int64_t consumer_claimed_ns = 0;
      std::int64_t import_begin_ns = 0;
      std::int64_t import_submitted_ns = 0;
      std::size_t source_device = 0;
      std::size_t destination_device = 0;
    };
    PendingLocalActivationBoundary(
        ServingOperation origin, ServingOperation source,
        TensorHandle activation,
        std::shared_ptr<TransformerVulkanBackend> consumer,
        TransformerVulkanBackend::PendingLocalActivationExport export_ticket,
        bool finalization, Trace trace) noexcept
        : handoff_(std::move(origin), std::move(source), std::move(activation)),
          consumer_(std::move(consumer)),
          export_ticket_(std::move(export_ticket)),
          finalization_(finalization), trace_(trace) {}
    PendingLocalActivationBoundary(PendingLocalActivationBoundary &&) noexcept =
        default;
    PendingLocalActivationBoundary &
    operator=(PendingLocalActivationBoundary &&) noexcept = default;
    PendingLocalActivationBoundary(const PendingLocalActivationBoundary &) =
        delete;
    PendingLocalActivationBoundary &
    operator=(const PendingLocalActivationBoundary &) = delete;
    const ServingOperation &source() const noexcept {
      return handoff_.source();
    }
    const ServingOperation &origin() const noexcept {
      return handoff_.origin();
    }
    bool accepts_consumer(const ServingOperation &operation) const noexcept {
      return handoff_.accepts_consumer(operation);
    }
    bool has_pending_export() const noexcept { return bool(export_ticket_); }
    bool has_pending_import() const noexcept { return bool(import_ticket_); }
    void complete_export() noexcept;
    void mark_retained() noexcept;
    void mark_consumer_claimed(
        std::shared_ptr<const DenseTransformerPleHandoff> ple) noexcept;
    void complete_and_import();
    void drain() noexcept;
    void finish_trace(const char *phase) noexcept;

  private:
    PagedServiceActivationHandoff handoff_;
    std::shared_ptr<const DenseTransformerPleHandoff> ple_;
    std::shared_ptr<TransformerVulkanBackend> consumer_;
    TransformerVulkanBackend::PendingLocalActivationExport export_ticket_;
    TransformerVulkanBackend::PendingLocalActivationImport import_ticket_;
    bool finalization_ = false;
    Trace trace_;
  };
  using GpuCompletionExecutor =
      BoundedServiceRunnableExecutor<CpuRunnableBody>;
  std::unique_ptr<GpuCompletionExecutor> gpu_completion_;
  struct TargetKvMovement;
  enum class TargetKvMovementSelection { AllSelected, DemotionsOnly };
  bool coordinator_placement_in_flight() const noexcept;
  bool coordinator_incumbent_layout_pending() const noexcept;
  bool coordinator_dispatch_target_movement(
      bool placement_requested,
      TargetKvMovementSelection selection = TargetKvMovementSelection::AllSelected,
      Request *lookahead_owner = nullptr,
      std::span<const KvPhysicalPlacementDecision> lookahead_target = {},
      bool *demotion_submitted = nullptr);
  bool target_movement_boundary_ready(const Request &request) const noexcept;
  bool try_retire_target_kv_readers(Request &request);
  void coordinator_release_target_entrance(Request &request);
  bool coordinator_dispatch_scoped_kv_growth();
  void coordinator_publish_scoped_kv_growth(
      Request &request, const ServingUnitStart &unit, int token_end);
  bool coordinator_dispatch_prefill_range_repair();
  const char *coordinator_queue_target_movement(
      Request &request, const std::shared_ptr<TargetKvMovement> &movement,
      bool selected_entrance);
  // Publish one exact cached target; return whether its identity/tier set is unchanged.
  bool coordinator_update_placement_target(
      std::uint64_t revision, std::vector<KvPhysicalPlacementDecision> target);
  void execute_target_movement(
      std::shared_ptr<TargetKvMovement> movement,
      std::shared_ptr<GpuCompletionExecutor::PreparedBatch> dispatch);
  void
  run_target_movement_owner(const std::shared_ptr<TargetKvMovement> &movement,
                            std::size_t owner_index) noexcept;
  void execute_target_movement_owner(
      const std::shared_ptr<TargetKvMovement> &movement,
      std::size_t owner_index);
  bool publish_target_attention_workspace(
      TargetKvMovement &movement,
      VulkanKvRequestReservation::PreparedInitializedAttentionWorkspaces &attention);
  void retire_target_movement(std::shared_ptr<TargetKvMovement> movement,
                              bool cpu_refused, bool layout_required);
  void coordinator_retire_target_movement(const TargetKvMovement &movement,
                                         bool cpu_refused, bool layout_required);
  void queue_gpu_completion(CpuRunnableBody task);
  void queue_local_export_completion(
      std::span<PendingLocalActivationBoundary> boundaries,
      CpuRunnableBody settle);
#endif
  struct PrimaryWork;
  struct ObservationWork;
  struct CancellationWork;
  struct MailboxState;
  // A resumed unit remains coordinator-confined and owns terminal logits,
  // when present, until matching KV and scheduler settlement authorizes
  // sampling.
  struct ResumedUnitAuthority {
    Request *request = nullptr;
    std::size_t chunk_index = 0;
    TensorHandle logits;
    TensorHandle qwen4_pre_head_output;
    std::size_t token_count = 0;
    bool terminal = false;
    PagedServicePhaseAuthority authority;

    ResumedUnitAuthority(Request &request, std::size_t chunk_index,
                         TensorHandle logits, std::size_t token_count,
                         bool terminal) noexcept;
    ResumedUnitAuthority(const ResumedUnitAuthority &) = delete;
    ResumedUnitAuthority &operator=(const ResumedUnitAuthority &) = delete;
    ResumedUnitAuthority(ResumedUnitAuthority &&) noexcept = default;
    ResumedUnitAuthority &operator=(ResumedUnitAuthority &&) = delete;
  };
  // This one-shot value exists only after terminal runtime output and its KV
  // transaction have been committed. It remains coordinator-confined until
  // the request's retained settlement reservation transfers logits to the
  // sampling executor.
  struct FinalOutputAuthority {
    Request *request = nullptr;
    std::size_t chunk_index = 0;
    TensorHandle logits;
    TensorHandle qwen4_pre_head_output;
    PagedServicePhaseAuthority authority;

    FinalOutputAuthority(Request &request, std::size_t chunk_index,
                      TensorHandle logits) noexcept;
    FinalOutputAuthority(const FinalOutputAuthority &) = delete;
    FinalOutputAuthority &operator=(const FinalOutputAuthority &) = delete;
    FinalOutputAuthority(FinalOutputAuthority &&) noexcept = default;
    FinalOutputAuthority &operator=(FinalOutputAuthority &&) = delete;
  };
  // A completed step carries either one selected token or a forward tensor
  // into the existing scheduler/KV retirement and result publication.
  struct CompletedStep {
    Request *request = nullptr;
    std::int64_t token = 0;
    bool terminal = false;
    GreedyGenerationStopReason stop_reason =
        GreedyGenerationStopReason::MaximumNewTokens;
    TensorHandle normalized_hidden_states;
    PagedServicePhaseAuthority authority;
    CompletedStep(Request &request, std::int64_t token, bool terminal,
                        GreedyGenerationStopReason stop_reason,
                        TensorHandle hidden = {}) noexcept
        : request(&request), token(token), terminal(terminal),
          stop_reason(stop_reason), normalized_hidden_states(std::move(hidden)) {}
    CompletedStep(const CompletedStep &) = delete;
    CompletedStep &operator=(const CompletedStep &) = delete;
    CompletedStep(CompletedStep &&) noexcept = default;
    CompletedStep &operator=(CompletedStep &&) = delete;
  };
#ifdef VULFORMER_ENABLE_VULKAN
  enum class AttentionClaim { Granted, NeedsPlacement };
#endif
  struct PlanningClaim {
    PagedTransformerMultiRequestHandle handle;
    ServingUnitStart unit;
    std::span<const std::int64_t> prompt_tokens;
    std::int64_t decode_token = 0;
    bool prefill = false;
    std::size_t prompt_total_tokens = 0;
    int maximum_cached_tokens = 0;
    std::shared_ptr<const DenseTransformerExecutionModel> model;
    std::shared_ptr<RequestPagedKvState> paged;
    std::shared_ptr<TransformerRecurrentState> recurrent;
#ifdef VULFORMER_ENABLE_VULKAN
    AttentionClaim attention;
    std::shared_ptr<VulkanKvRequestReservation> gpu_reservation;
    std::shared_ptr<DenseTransformerStepPlan::ReusableGpuDecodeStorage>
        reusable_gpu_decode_storage;
    bool reusable_gpu_decode_storage_enabled = false;
    int decode_capacity = 0;
    std::size_t request_control_index = 0;
#endif
    BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
    PagedServicePhaseAuthority authority;
    std::span<const std::int64_t> full_prompt;
    const DenseTransformerImageEmbedding *image_embedding = nullptr;
    bool image_prompt = false;
    std::shared_ptr<DenseTransformerAheadInput> ahead_input;
    std::size_t chunk_index = 0;
    bool successor_chunk = false;
#ifdef VULFORMER_ENABLE_VULKAN
    std::atomic<bool> *placement_reconciliation_pending = nullptr;
    int attempted_scoped_kv_growth = 0;
    // The request stays alive until planning settles. Ingress cancellation is
    // activated here only at a complete layer-pass boundary.
    const std::atomic<bool> *effective_cancellation = nullptr;
    bool cancellation_effective() const noexcept {
      if (!effective_cancellation)
        ::vulformer::process_fatal_invariant("paged transformer multi request service invariant");
      return effective_cancellation->load(std::memory_order_acquire);
    }
#endif
    TensorHandle draft_seed;
    TensorHandle draft_token_seed;
    TensorHandle draft_device_input;
    std::vector<std::int64_t> draft_tokens;
    bool trace_draft = false;
    std::shared_ptr<Qwen4MtpRequest> qwen4_draft;
    std::shared_ptr<const Qwen4MtpFeedback> qwen4_feedback;
  };
#ifdef VULFORMER_ENABLE_VULKAN
  bool
  restore_fixed_weight_for_planning(VulkanKvBufferRoleChange &change,
                                    const std::function<bool()> &cancelled,
                                    BoundedServiceCoordinator::SettlementReservation
                                        &reservation);
  std::mutex fixed_weight_planning_mutex_;
#endif
  struct PlanningOutcome {
    PagedTransformerMultiRequestHandle handle;
    ServingUnitStart unit;
    bool prefill = false;
    std::shared_ptr<DenseTransformerStepPlan> plan;
    std::unique_ptr<ModelExecutionRequestRuntimeController> runtime;
    std::vector<PendingModelOperation> pending_operations;
    ServingPreparedCpuRequestPlan scheduler_plan_storage;
    BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
    bool parked_for_maintenance = false;
    std::uint64_t placement_wait_generation = 0;
    PagedServicePhaseAuthority authority;
    std::shared_ptr<DenseTransformerAheadInput> ahead_input;
    bool consumed_ahead_input = false;
    bool consumed_ahead_host_bindings = false;
    bool prepared_ahead_host_bindings_here = false;
    bool ahead_fixed_kv_horizon_prepared = false;
    bool ahead_token_upload_prepared = false;
    std::size_t chunk_index = 0;
    bool successor_chunk = false;
#ifdef VULFORMER_ENABLE_VULKAN
    int scoped_kv_growth_tokens = 0;
#endif
    std::vector<std::int64_t> draft_tokens;
    TensorHandle draft_device_input;
    std::shared_ptr<const Qwen4MtpFeedback> consumed_qwen4_feedback;
  };
  // One construction-time compact descriptor owns all dynamic storage needed
  // by one physical round. Its slot remains checked out across worker
  // execution and optional provider suspension, then returns with capacity
  // intact only after exact coordinator settlement.
  struct PhysicalRoundStorage {
    struct Timing {
      std::uint64_t selected = 0, worker = 0, queued = 0, callback = 0,
                    completed = 0, executed = 0, runtime = 0;
      std::uint64_t input_start = 0, input_wait = 0, bank_start = 0, bank_wait = 0;
    } timing;
    ServingCpuRound scheduler_round;
    std::vector<DenseTransformerPhysicalMember> members;
    std::vector<BoundedServiceCoordinator::SettlementReservation *>
        reservations;
    std::vector<DenseTransformerUnitResult> results;
    std::vector<std::optional<std::int64_t>> selected_tokens;
    std::vector<std::uint8_t> aggregate_decode_completed;
    std::vector<std::optional<std::size_t>> covered_span_end_units;
    BoundedServiceValidatedDeliveryBatch delivery;
#ifdef VULFORMER_ENABLE_VULKAN
    std::vector<ProviderSubmissionIdentity> provider_submissions;
    CompiledDecodeBatch direct_decode;
#endif
    bool checked_out = false;

    void clear() noexcept;
  };
  struct PhysicalRoundClaim {
    struct PrefillTraceMember {
      std::uint64_t request = 0;
      std::size_t full_prompt_tokens = 0;
      std::size_t reused_kv_tokens = 0;
      std::size_t token_begin = 0;
      std::size_t token_count = 0;
      const char *route = "cpu";
      const char *kv_placement = "cpu";
      bool first_prefill = false;
      bool first_decode = false;
      std::atomic<std::int64_t> *prefill_begin_ns = nullptr;
      bool chunk_detail = false;
      std::atomic<std::int64_t> *chunk_begin_ns = nullptr;
    };
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    bool needs_producer = false;
    std::function<void()> admitted_work_hook;
    std::shared_ptr<const DenseTransformerExecutionModel> model;
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime;
#ifdef VULFORMER_ENABLE_VULKAN
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
    std::vector<TransformerVulkanBackend::LayerResourceAdmission>
        cyclic_layer_admissions;
    bool cyclic_preclaim_refused = false;
    // A begun ordinary continuation keeps this claim's original membership,
    // imports and phase accounting while its coordinator awaits a core bank.
    bool ordinary_layer_resume = false;
    std::vector<ServingOperation> ordinary_resume_operations;
    // Last actual probe result, for failure-only ownership diagnostics.
    TransformerVulkanBackend::CyclicLayerAdmissionRefusal ordinary_admission_refusal =
        TransformerVulkanBackend::CyclicLayerAdmissionRefusal::Unavailable;
    // Exact retained prefix of that still-unsubmitted subset. The remainder
    // stays with this same physical owner until another coordinator grant.
    std::size_t retained_resume_members = 0;
    // The original claim remains GPU-active while its input is submitted.
    // Exact completion resumes selection, or the already selected bank wait.
    TransformerVulkanLayerBatchCompletionAuthority layer_input_completion;
    std::vector<PendingLocalActivationBoundary> incoming_activations;
#endif
    PagedServicePhaseAuthority authority;
    std::vector<PrefillTraceMember> prefill_trace_members;
#ifdef VULFORMER_ENABLE_VULKAN
    // The original physical claim pins every plan/reservation while its hot
    // span or head is submitted but its activation/result remain unpublished.
    TransformerVulkanLayerBatchCompletionAuthority gpu_completion;
    // Frozen independently of reusable physical storage before any deferral.
    std::uint64_t wait_cohort_serial = 0;
    void verify_wait_cohort() const;
#endif
  };
  // Workers freeze all lower-owner observations around the exact physical
  // interval. The coordinator applies only this fixed POD and never calls an
  // E05, E06, or backend snapshot while mutating service state.
  struct PhysicalRoundObservation {
    DenseTransformerPhysicalObservation physical;
    std::uint64_t m17_admitted_groups = 0;
    std::uint64_t m17_completed_groups = 0;
    std::uint64_t m17_acknowledged_groups = 0;
#ifdef VULFORMER_ENABLE_VULKAN
    std::uint64_t vulkan_selector_rounds = 0;
    std::uint64_t vulkan_selector_multi_member_rounds = 0;
    std::uint64_t compiled_prefill_layer_rows = 0;
    std::uint64_t committed_page_h2d_operations = 0;
    std::uint64_t committed_page_h2d_bytes = 0;
#endif
  };
  struct PhysicalRoundOutcome {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    PhysicalRoundObservation observation;
#ifdef VULFORMER_ENABLE_VULKAN
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
#endif
    PagedServicePhaseAuthority authority;
#ifdef VULFORMER_ENABLE_VULKAN
    std::vector<PendingLocalActivationBoundary> outgoing_activations;
    std::optional<PhysicalRoundClaim> pending_layer_claim;
    std::optional<PhysicalRoundClaim> pending_gpu_claim;
#endif
  };
#ifdef VULFORMER_ENABLE_VULKAN
  struct DirectCompiledDecodeClaim {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    std::shared_ptr<CompiledDecodeProgramProvider> backend;
    std::shared_ptr<VulkanKvWeightReadLease> weight_readers;
    PagedServicePhaseAuthority authority;
    std::vector<std::uint64_t> first_decode_trace_requests;
  };
  // Submission retains its original claim and exact physical invocation until
  // shared-worker completion produces the neutral result. The existing phase
  // authority alone permits coordinator publication and request/KV retirement.
  struct DirectCompiledDecodeOutcome {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    CompiledDecodeResult result;
    PagedServicePhaseAuthority authority;
    std::optional<DirectCompiledDecodeClaim> pending_claim;
    std::unique_ptr<CompiledDecodePendingInvocation> pending;
  };
  struct DeferredVulkanRound {
    std::size_t storage_index = 0;
    PhysicalRoundStorage *storage = nullptr;
    PhysicalRoundObservation observation;
    std::shared_ptr<TransformerVulkanBackend> backend;
    std::size_t member_count = 0;
  };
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
  struct UnsubmittedVulkanPost {
    DenseTransformerPhysicalMember member;
    ProviderSubmissionIdentity submission;
    DeferredVulkanOriginLease origin;
    ProviderReadyRoute route;
  };
  struct DeferredVulkanResumeSlot {
    std::vector<DenseTransformerPhysicalMember> members;
    std::vector<BoundedServiceCoordinator::SettlementReservation *>
        reservations;
    std::vector<DenseTransformerUnitResult> results;
    std::vector<std::optional<std::int64_t>> selected_tokens;
    std::vector<std::uint8_t> aggregate_decode_completed;
    std::vector<std::optional<std::size_t>> covered_span_end_units;
    BoundedServiceValidatedDeliveryBatch delivery;
    std::vector<ProviderSubmissionIdentity> submissions;
    std::vector<DeferredVulkanOriginLease> origin_leases;
    std::vector<ProviderReadyRoute> resume_routes;
    std::vector<TransformerVulkanLayerResume> resume_dispositions;
    std::vector<UnsubmittedVulkanPost> unsubmitted;

    // Keep routes and settlement reservations intact. The activation lease
    // still borrows the complete original route array until coordinator commit.
    void separate_unsubmitted() noexcept;

    void clear() noexcept;
  };
  using DeferredActivationLease =
      TransformerVulkanDeferredActivationLease;
  struct DeferredVulkanRoundClaim {
    std::size_t slot = 0;
    std::shared_ptr<TransformerVulkanBackend> backend;
    DeferredVulkanResumeSlot resume;
    PagedServicePhaseAuthority authority;
    std::optional<DeferredActivationLease> activation_lease;
    TransformerVulkanLayerBatchCompletionAuthority post_completion;
  };
  struct DeferredVulkanRoundOutcome {
    std::size_t slot = 0;
    std::shared_ptr<TransformerVulkanBackend> backend;
    DeferredVulkanResumeSlot resume;
    PhysicalRoundObservation observation;
    PagedServicePhaseAuthority authority;
    std::vector<PendingLocalActivationBoundary> outgoing_activations;
    std::optional<DeferredActivationLease> activation_lease;
  };
#endif
  bool worker_main(bool one_claim) noexcept;
  void observation_worker_main() noexcept;
  void cancellation_worker_main() noexcept;
  // Validate batch input and current coordinator capacity before preparation.
  void validate_submission_batch(
      const std::shared_ptr<AdmissionPreparation> &batch,
      const std::vector<PagedTransformerMultiRequestSubmission> &submissions,
      std::size_t batch_kv_pages);
  // Record one recoverable capacity rejection on the coordinator-owned ledger.
  void record_capacity_rejection();
  bool evict_idle_history_backing(bool relieve_host_kv = false);
  // These logical page counts are service-admission accounting; the selected
  // GPU reservation owns its independently charged physical allocations.
  // Logical history inputs are shared; only selected paged attention adds
  // pages.
  CachedTokenCapacityRequirement
  plan_request_history_capacity(std::size_t prompt_tokens,
                                std::size_t generated_tokens) const;
  int queued_peer_pages(const Request &peer) const;
  int incoming_gpu_admission_pages(std::size_t prompt, std::size_t extra) const;
  int fixed_gpu_admission_lifetime_pages(std::size_t prompt, int lifetime_pages) const;
  std::size_t kv_tokens_per_page() const noexcept;
  std::size_t kv_total_page_capacity() const noexcept;
  std::size_t kv_used_page_count() const noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  std::vector<std::shared_ptr<VulkanKvRequestReservation>>
  local_gpu_reservations(const RequestPagedKvState &paged) const;
  void
  observe_gpu_compactors(const Request &request, int next_token_end,
                         int committed_tokens, int ordering_token_end = -1,
                         std::span<const std::unique_lock<std::shared_mutex>>
                             placement_locks = {});
  std::shared_ptr<VulkanKvCompactor>
  placement_coordinator_compactor() const noexcept;
  QuiescentServiceGate *vulkan_maintenance_gate() const noexcept;
  void notify_kv_allocation_progress() noexcept;
  static void resource_pool_released(void *context) noexcept;
  void bind_resource_pool_notifications();
  void clear_resource_pool_notifications() noexcept;
  void initialize_service_allocation_plans();
  const TransformerVulkanServiceAllocation &service_allocation_for(
      const std::shared_ptr<VulkanRuntime> &runtime) const;
  void initialize_recurrent_storage();
  std::optional<AttentionClaim> claim_attention_workspace(
      Request &request, const ServingUnitStart &unit, bool successor = false);
  using FixedGpuLifetimeRequirements = VulkanKvFixedBufferRegistry::WorkspaceLifetime;
  FixedGpuLifetimeRequirements fixed_gpu_lifetime_requirements(
      const VulkanKvFixedBufferRegistry &registry, const VulkanKvCompactor &compactor,
      std::size_t prefill_rows,
      const std::map<std::uint64_t, std::unique_ptr<Request>> *prepared = nullptr) const;
  bool fixed_gpu_active_layout_fits(
      VulkanKvFixedBufferRegistry &registry, const VulkanKvCompactor &compactor,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> extra,
      const std::map<std::uint64_t, std::unique_ptr<Request>> *prepared = nullptr,
      std::size_t replacement_rows = 0,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> next_attention = {},
      const VulkanKvCompactor::PreparedStoppedLayout *compacted = nullptr) const;
#endif
  std::optional<std::size_t> fixed_gpu_lifetime_page_capacity() const noexcept;
  enum class FixedGpuLifetimeCheck { BeforeCapacityWait, BeforePublication };
  void validate_fixed_gpu_lifetime_layout(
      const std::map<std::uint64_t, std::unique_ptr<Request>> &prepared,
      FixedGpuLifetimeCheck phase);
  std::size_t fixed_gpu_available_lifetime_pages(
      std::size_t physical_pages,
      std::size_t reclaimed_idle_pages) const noexcept;
  // Reserve every pending-ingress right before allocating request payloads.
  void reserve_pending_admission_rights(AdmissionPreparation &preparation,
                                        std::size_t count);
  // Prepare one request and all of its fallible pre-admission ownership.
  void prepare_submission_request(
      AdmissionPreparation &preparation,
      PagedTransformerMultiRequestSubmission &submission,
      const CpuAsyncExecutionRuntimeSnapshot &runtime_capacity,
      bool allow_initial_cpu_placement,
      const std::vector<bool> &allow_initial_cpu_layers);
  std::shared_ptr<TransformerRecurrentState>
  create_recurrent_state(ModelExecutionRequestId request);
#ifdef VULFORMER_ENABLE_VULKAN
  bool qwen4_recurrent_capacity_available() const;
#endif
#ifdef VULFORMER_ENABLE_VULKAN
  void declare_admission_kv_metadata(Request &request);
  void publish_admission_kv_progress(
      Request &request, int admission_tokens, int first_token_end,
      const RequestPagedKvState::PlacementBoundary *boundary = nullptr,
      std::span<const std::unique_lock<std::shared_mutex>> placement_locks =
          {});
  void prepare_admission_restorations(AdmissionPreparation &preparation);
  void prepare_admission_allocations(
      const std::shared_ptr<AdmissionPreparation> &preparation,
      std::unique_lock<std::mutex> &policy_lock,
      std::unique_lock<std::mutex> &admission_lock, std::stop_token cancelled);
  std::vector<VulkanKvCompactor::AuthorizedKvEnd> authorized_kv_ends() const;
  bool live_grant_completes_workspace(const AdmissionPreparation *incoming) const noexcept;
  bool coordinator_claim_admission_allocations(AdmissionPreparation &preparation);
  bool coordinator_admission_layout_pending(
      const VulkanKvCompactor &compactor) const noexcept;
  std::vector<VulkanKvCompactionDemand> pending_admission_kv_regions(
      const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry) const;
  std::vector<VulkanKvPlacementActiveSet::PreparingPlacementInput>
  preparing_placement_inputs(
      std::vector<VulkanKvCompactionDemand> *required_gpu = nullptr) const;
  static std::vector<VulkanKvCompactionDemand> admission_kv_regions(
      const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry,
      std::span<const std::shared_ptr<AdmissionPreparation>> admissions);
  bool coordinator_progress_admission_allocations(bool cancellations_only = false);
  static std::vector<VulkanKvRequestReservation::AttentionWorkspaceResize *>
  uncovered_admission_attention(
      const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry,
      std::span<const std::shared_ptr<AdmissionPreparation>> admissions,
      std::size_t covered_bytes);
  void append_pending_admission_attention(
      const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry,
      std::vector<VulkanKvRequestReservation::AttentionWorkspaceResize> &plans) const;
  void coordinator_refuse_admission_allocation(
      const char *reason = "required_joint_layout");
#endif
  // Freeze handles and scheduler specifications after request preparation.
  void finalize_submission_preparation(AdmissionPreparation &preparation);
  // Admit every prepared request to the selected backend before publication.
  void admit_prepared_backend_requests(AdmissionPreparation &preparation);
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend>
  vulkan_backend_for_unit(std::size_t unit_index) const;
  // Preserve the unfiltered greedy feedback path; other ordinary policies
  // use the common initialized integer-sampling tail on the LM-head device.
  bool uses_gpu_sampling_pipeline(const Request &request,
                                  std::size_t step) const noexcept;
  void prepare_gpu_sampling_draw(Request &request, int logical_begin);
  // Record the exact predecessor while the coordinator owns an outbound slot.
  // The caller publishes the seal through that same slot after claim returns.
  bool owns_vulkan_backend(
      const std::shared_ptr<TransformerVulkanBackend> &backend) const noexcept;
  ProviderSubmissionIdentity
  vulkan_submission_for_unit(const Request &request, std::size_t unit_index,
                             std::size_t chunk_index = 0) const;
  std::vector<PendingLocalActivationBoundary>
  publish_local_activation_boundaries(
      std::span<const DenseTransformerPhysicalMember> members,
      std::span<const DenseTransformerUnitResult> results,
      std::span<const TransformerVulkanLayerResume> dispositions = {}) const;
  void retain_local_activation_boundaries(
      std::vector<PendingLocalActivationBoundary> boundaries);
#endif
  // Release every authority still owned by an unpublished admission batch.
  void
  release_unpublished_authority(AdmissionPreparation &preparation) noexcept;
  void release_unpublished_parent_claim(Request &request) noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  void schedule_idle_kv_eviction(
      std::vector<std::shared_ptr<VulkanKvRequestReservation>> reservations,
      RetainedContinuationStore::Handle continuation,
      PagedTransformerMultiRequestHandle last_execution);
#endif
  // Revalidate mutable coordinator capacity after fallible preparation.
  void validate_prepared_admission(AdmissionPreparation &preparation);
  // Publish one fully prepared batch through the no-fail coordinator boundary.
#ifdef VULFORMER_ENABLE_VULKAN
  void check_queued_gpu_kv_admission(Request &request) const noexcept;
#endif
  void publish_prepared_admission(AdmissionPreparation &preparation);
  // Create the fixed outbound executors while the lifecycle gate is held.
  void ensure_mailbox_workers_started_locked();
  // Apply the irreversible Close transition on the coordinator thread.
  static void apply_close_on_coordinator(void *opaque);
  // Publish the persistent Close command while admission and lifecycle are
  // gated.
  bool publish_close_cutoff_locked();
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
  bool coordinator_claim_terminal(Request &request) noexcept;
  void coordinator_apply_sampled_token(Request &request) noexcept;
  void coordinator_apply_readiness(std::size_t index,
                                   std::uint64_t generation) noexcept;
  bool coordinator_process_ready_request(std::size_t index) noexcept;
  void coordinator_after_event() noexcept;
  void coordinator_maintenance_progress() noexcept;
  void coordinator_maintenance_progress_impl() noexcept;
  // Unavailable observations defer policy work, never establish pressure.
  enum class PlacementReview { Unchanged, TransitionRequested, WaitingForEvent };
  PlacementReview coordinator_review_placement_policy(
      bool reserved_publication = false, bool force_review = false);
#ifdef VULFORMER_ENABLE_VULKAN
  void end_coordinator_maintenance_pause(
      bool published = false, SourceLocation site = SourceLocation::current()) noexcept;
  void coordinator_begin_prefill_workspace_drain();
  void coordinator_end_prefill_workspace_drain(
      bool published = false, SourceLocation site = SourceLocation::current()) noexcept;
  void trace_maintenance_pause_request(const char *trigger,
                                       const char *request_phase,
                                       std::size_t devices,
                                       std::uint64_t authorization_cutoff = 0) noexcept;
  void trace_maintenance_publication(const char *phase) noexcept;
  struct SlotGrowthRequest;
  struct PrefillWorkspaceRepair {
    PagedTransformerMultiRequestHandle handle;
    int token_begin, rows;
    bool operator==(const PrefillWorkspaceRepair &other) const noexcept {
      return handle.request_id == other.handle.request_id &&
             handle.request_epoch == other.handle.request_epoch &&
             token_begin == other.token_begin && rows == other.rows;
    }
  };
  struct PrefillWorkspaceTransition {
    std::size_t rows;
    std::uint64_t runtime = 0, data_bytes = 0, threshold = 0;
    std::string_view reason;
    std::optional<PrefillWorkspaceRepair> repair = {};
    std::size_t pressure_prefill_rows = 0;
    std::size_t attention_horizon = 0;
    std::size_t decode_attention_horizon = 0;
    bool operator==(const PrefillWorkspaceTransition &) const = default;
  };
  std::optional<QuiescentServiceGate::Work> begin_prefill_workspace_admission(
      QuiescentServiceGate &gate,
      std::span<const PagedTransformerMultiRequestSubmission> submissions,
      AdmissionPreparation &ingress);
  bool uses_progressive_prefill_workspace() const noexcept;
  bool uses_execution_attention_workspace() const noexcept;
  struct ExecutionAttentionHorizon {
    std::size_t prefill = 1;
    std::size_t decode = 1;
  };
  ExecutionAttentionHorizon execution_attention_horizon(
      std::size_t submitted_tokens = 0) const;
  ExecutionAttentionHorizon replacement_attention_horizon(
      const PrefillWorkspaceTransition &transition) const;
  std::size_t execution_attention_workspace_bytes(
      RequestPagedKvConfig geometry, std::size_t physical_rows,
      ExecutionAttentionHorizon horizon) const;
  bool execution_attention_workspaces_cover(
      std::size_t physical_rows, ExecutionAttentionHorizon horizon) const;
  void validate_unfunded_fixed_gpu_admission(
      std::span<const PagedTransformerMultiRequestSubmission> submissions,
      std::size_t physical_pages, std::size_t minimum_prefill_rows);
  bool incoming_prefill_workspace_fits(
      std::size_t target_rows,
      std::span<const PagedTransformerMultiRequestSubmission> submissions,
      const ExecutionAttentionHorizon &horizon,
      bool include_adaptive_gpu_kv = true);
  std::size_t prefill_workspace_row_floor(std::size_t incoming = 0) const noexcept;
  const char *coordinator_minimum_prefill_workspace_reason() const;
  std::size_t minimum_prefill_workspace_rows(std::size_t incoming = 0) const noexcept;
  PrefillWorkspaceTransition minimum_prefill_workspace_transition(
      std::size_t unreserved_incoming) const noexcept;
  bool prefill_workspace_meets_minimum(
      const PrefillWorkspaceTransition &transition) const noexcept;
  bool minimum_prefill_workspace_ready(std::size_t unreserved_incoming = 0) const noexcept;
  bool coordinator_require_minimum_prefill_workspace(std::size_t unreserved_incoming = 0);
  void coordinator_check_active_cpu_kv_prefill_width() const noexcept;
  std::size_t prefill_workspace_chunk_capacity(std::size_t batch_rows) const;
  bool coordinator_entrance_waits_for_placement(const Request &request) const noexcept;
  bool coordinator_allow_prefill_entrance(const Request &request,
                                          int token_begin, int rows,
                                          int *successor_kv_end = nullptr);
  struct PrefillWorkspaceEntrance {
    const Request *request;
    int token_begin, rows;
    int kv_token_end = 0;
    int forecast_pages = 0;
  };
  std::vector<PrefillWorkspaceEntrance> prefill_workspace_entrances(
      const Request &request, int token_begin, int rows) const;
  struct PrefillAttentionWindow {
    PagedTransformerMultiRequestHandle handle;
    std::shared_ptr<VulkanKvRequestReservation> reservation;
    int token_begin;
    VulkanKvRequestReservation::AttentionWorkspaceResize resize;
  };
  struct PrefillRecoveryDevice {
    std::vector<PrefillAttentionWindow> windows;
    std::uint64_t remaining_heap_bytes = 0;
  };
  using PrefillAttentionWindows = std::vector<PrefillRecoveryDevice>;
  // Planning may reject a device after another device reserved its callback.
  // Return such credits on abandonment, and transfer them only on dispatch.
  class KvMaintenancePublication {
  public:
    using Reservation = GpuCompletionExecutor::PublicationReservation;

    KvMaintenancePublication() = default;
    explicit KvMaintenancePublication(std::optional<Reservation> reservation)
        : reservation_(std::move(reservation)) {}
    KvMaintenancePublication(KvMaintenancePublication &&other) noexcept
        : reservation_(std::exchange(other.reservation_, std::nullopt)) {}
    KvMaintenancePublication &operator=(KvMaintenancePublication &&other) noexcept {
      if (this != &other) {
        release();
        reservation_ = std::exchange(other.reservation_, std::nullopt);
      }
      return *this;
    }
    ~KvMaintenancePublication() { release(); }

    explicit operator bool() const noexcept { return reservation_.has_value(); }
    Reservation take() noexcept {
      auto reservation = std::move(*reservation_);
      reservation_.reset();
      return reservation;
    }

  private:
    void release() noexcept {
      if (reservation_)
        reservation_->release_unpublished();
    }
    std::optional<Reservation> reservation_;
  };
  struct PrefillWorkspaceDevicePlan {
    // The nominal head can revisit the first device. An output-free
    // terminal commits KV without borrowing that device again.
    std::optional<std::size_t> last_unit;
    bool owns_output = false;
    bool passed_last_unit = false;
    bool waiting_for_readers = false;
    std::optional<VulkanKvFixedBufferRegistry::CutoffLayout> cutoff;
    enum class Funding { Untried, Direct, Compact };
    Funding funding = Funding::Untried;
    std::unique_ptr<TransformerVulkanBackend::SharedWorkspaceRebindPlan> backing;
    std::shared_ptr<VulkanKvCompactor> compactor;
    std::uint64_t runtime = 0;
    std::size_t source_rows = 0;
    VulkanKvCompactor::PreparedStoppedDestinations cpu_destinations;
    std::shared_ptr<VulkanKvMovementStaging> staging;
    std::unique_ptr<VulkanKvCompactor::PreparedStoppedLayout> compaction;
    std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement> requirements;
    std::vector<PrefillAttentionWindow> attention;
    std::vector<VulkanKvFixedBufferRegistry::WorkspaceLease> local_attention;
    // The owning admission snapshot outlives these references and KV demands.
    std::vector<VulkanKvRequestReservation::AttentionWorkspaceResize *> admission_attention;
    std::vector<VulkanKvCompactionDemand> admission_regions;
    std::size_t attention_workspace_bytes = 0;
    ExecutionAttentionHorizon attention_horizon;
    KvMaintenancePublication callback;
  };
  struct PrefillWorkspacePlan {
    PrefillWorkspaceTransition target{};
    std::size_t published_devices = 0;
    bool local = false;
    std::size_t source_rows = 0;
    std::size_t source_quota = 0;
    // A single successor on the switched prefix cannot extend the old
    // frontier. It needs a direct KV grant and must fit both row limits.
    ServingJobId successor{};
    std::size_t successor_rows = 0;
    std::size_t slot_capacity = 0;
    // Destroy device plans before releasing their shared semantic sources.
    std::unique_ptr<VulkanKvCompactor::PlacementGroup> placements;
    // Existing coordinator-selected CPU targets can free the ranges funding
    // the mandatory return backing. Retain the exact target through publish.
    std::vector<KvPhysicalPlacementDecision> joint_demotions;
    std::vector<std::shared_ptr<AdmissionPreparation>> admissions;
    std::vector<PrefillWorkspaceDevicePlan> devices;
    void release_placement_readers() noexcept;
  };
  void coordinator_review_prefill_workspace(std::optional<PrefillWorkspacePlan> &description);
  bool prefill_workspace_admissions_current(const PrefillWorkspacePlan &plan) const noexcept;
  struct KvMaintenanceDevicePlan {
    std::vector<VulkanKvRequestReservation::AttentionWorkspaceResize> attention;
    std::size_t live_attention_plans = 0;
    std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspace;
    std::vector<VulkanKvCompactionDemand> future_regions;
    bool headroom = false;
    VulkanKvCompactor::PreparedStoppedDestinations cpu_destinations;
    std::shared_ptr<VulkanKvMovementStaging> staging;
    std::unique_ptr<VulkanKvCompactor::PreparedStoppedLayout> layout;
    KvMaintenancePublication callback;
  };
  using KvMaintenanceDevicePlans =
      std::map<const VulkanKvCompactor *, KvMaintenanceDevicePlan>;
  bool prefill_workspace_entrances_fit(
      std::span<const PrefillWorkspaceEntrance> entrances,
      std::optional<std::size_t> wider_rows,
      PrefillWorkspaceTransition *pressure = nullptr,
      PrefillAttentionWindows *next_attention = nullptr,
      bool final_plan = false);
  bool prefill_workspace_recovery_fits(
      std::size_t rows, PrefillAttentionWindows *next_attention = nullptr,
      const SlotGrowthRequest *growth = nullptr, bool final_plan = false);
  const char *prefill_workspace_recovery_blocker(
      const SlotGrowthRequest *growth = nullptr) const;
  void trace_prefill_workspace_recovery_blocker(
      std::size_t target_rows, const char *reason, std::uint64_t runtime = 0,
      std::uint64_t required_bytes = 0, std::uint64_t available_bytes = 0,
      std::uint64_t request = 0, bool final_plan = false) noexcept;
  std::optional<PrefillWorkspacePlan> coordinator_describe_prefill_workspace(
      const PrefillWorkspaceTransition &transition,
      const SlotGrowthRequest *growth, bool include_admissions);
  bool coordinator_fund_prefill_workspace(
      const QuiescentServiceGate::Work &work,
      const PrefillWorkspaceTransition &transition, PrefillWorkspacePlan &plan,
      bool &drain_compaction_sources);
  VulkanKvCompactor::Outcome coordinator_plan_kv_maintenance(
      const QuiescentServiceGate::Work &work,
      std::span<const KvPhysicalPlacementDecision> target,
      const PrefillWorkspaceRepair *repair,
      KvMaintenanceDevicePlans &plans,
      std::optional<KvPlacementResourceIdentity> *failed_resource = nullptr);
  bool coordinator_fund_kv_maintenance(
      const QuiescentServiceGate::Work &work, std::uint64_t revision,
      std::vector<KvPhysicalPlacementDecision> &target,
      KvMaintenanceDevicePlans &plans);
  bool coordinator_publish_prefill_workspace(
      const QuiescentServiceGate::Exclusive &exclusive,
      const PrefillWorkspaceTransition &transition,
      PrefillWorkspacePlan *plan = nullptr);

  void publish_workspace_limits(const PrefillWorkspaceTransition &transition,
                                ExecutionAttentionHorizon horizon, std::size_t rows,
                                std::size_t devices, std::size_t admissions, std::size_t slots);
  std::optional<VulkanKvRequestReservation::PreparedInitializedAttentionWorkspaces>
  prepare_workspace_attention_bindings(
      std::size_t owner_index, std::span<const PrefillAttentionWindow> windows,
      std::span<VulkanKvFixedBufferRegistry::WorkspaceLease> attention_grants);
  bool workspace_device_ready(const PrefillWorkspacePlan &plan, std::size_t unit) const;
  bool progress_local_workspace(QuiescentServiceGate &gate, PrefillWorkspacePlan &plan,
                                std::optional<std::uint64_t> first);
  void withdraw_unsubmitted_prefill_entrances();
  bool stage_withdrawn_head_prefill(Request &request);
  void try_park_maintenance_host_attention();
  bool can_close_maintenance_physical_submissions() const noexcept;
  const char *try_park_maintenance_physical_boundary(QuiescentServiceGate &gate);
  void trace_maintenance_drain(const QuiescentServiceGate &gate) noexcept;
  // Resolve one physical owner's current/covering attention demand. Placement
  // can price a counterfactual GPU layer at its prospective token horizon.
  std::size_t attention_workspace_bytes(
      const RequestPagedKvConfig &geometry, std::size_t token_begin,
      std::size_t rows, std::size_t prompt_token_end,
      std::size_t retained_prompt_tokens,
      std::optional<std::size_t> forecast_token_end = std::nullopt,
      std::optional<std::size_t> gpu_destination_layer = std::nullopt,
      bool include_kv_lookahead = false,
      std::optional<std::size_t> prefill_cover_rows = std::nullopt) const;
  // Required shared workspace for a fixed-KV lifetime under the supplied
  // prefill width. Optional runway and live reader occupancy are separate.
  std::size_t fixed_gpu_lifetime_attention_bytes(
      const RequestPagedKvConfig &geometry, std::size_t retained_prompt_tokens,
      std::size_t prompt_tokens, std::size_t cached_tokens,
      std::size_t prefill_rows) const;
  void calculate_fixed_gpu_default_total_tokens();
  // Resolve the initialized per-request budget without acquiring GPU storage.
  std::optional<std::size_t>
  attention_workspace_capacity(std::uint64_t runtime_identity, bool prefill) const;
  std::optional<VulkanKvRequestReservation::AttentionWorkspaceResize>
  attention_workspace_resize_plan(
      VulkanKvRequestReservation &reservation,
      const RequestPagedKvConfig &geometry, std::size_t token_begin,
      std::size_t rows, std::size_t prompt_token_end,
      std::size_t retained_prompt_tokens,
      VulkanKvRequestReservation::PreparedExecutionResources *prepared =
          nullptr, bool at_lookahead = false) const;
  std::pair<std::size_t, std::size_t>
  movement_attention_window(const Request &request) const;
  // Derive ungranted workspace demands from frozen staged starts and a
  // counterfactual tier target. Exclusive additionally covers unstaged
  // promotion windows. Busy metadata leaves the query unavailable.
  std::optional<std::vector<VulkanKvRequestReservation::AttentionWorkspaceResize>>
  pending_attention_workspaces(
      const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry,
      std::span<const KvPhysicalPlacementDecision> target,
      const QuiescentServiceGate::Exclusive *stopped = nullptr,
      PagedTransformerMultiRequestHandle *blocked_request = nullptr,
      std::span<const int> offloaded_weight_storage_layers = {},
      std::span<const RequestPagedKvState *const> protected_histories = {},
      const PrefillWorkspaceRepair *prefill_repair = nullptr,
      bool reuse_held_capacity = false);
  bool has_retained_attention_capacity(
      const Request &request,
      const VulkanKvRequestReservation::AttentionWorkspaceResize &plan,
      bool service_stopped) const;
  std::optional<std::vector<KvPhysicalPlacementDecision>>
  coordinator_refine_capacity_target(
      const QuiescentServiceGate::Work &work, const KvLayerPlacementPlan &plan,
      const VulkanKvPlacementActiveSet::PlacementSnapshot &snapshot,
      std::span<const KvPhysicalPlacementDecision> proposed);
  // Attach initialized attention-workspace fit to the same immutable KV plan.
  KvLayerPlacementPlan attention_capacity_placement_plan(
      std::vector<KvPhysicalPlacementUnitSpec> units,
      const Request *unpublished = nullptr) const;
  // Borrowed immutable admission inputs; the synchronous coordinator command
  // owns the choice, including peer ordering and prior refused-layer intent.
  struct InitialKvPlacementInput {
    const AdmissionPreparation &admission;
    bool require_cpu = false;
    const std::vector<bool> *cpu_layers = nullptr;
    std::optional<std::size_t> prepared_attention_rows;
    bool *require_gpu_layout = nullptr;
  };
  std::vector<KvPhysicalPlacementDecision> resolve_initial_kv_placement(
      std::vector<KvPhysicalPlacementUnitSpec> units,
      const Request &unpublished,
      const InitialKvPlacementInput &input);
  std::vector<KvPhysicalPlacementDecision> resolve_initial_gpu_layout(
      const KvLayerPlacementPlan *plan,
      std::vector<KvPhysicalPlacementDecision> selected,
      const Request &unpublished,
      const InitialKvPlacementInput &input, bool queue_for_gpu);
  struct InitialGpuKvFunding {
    std::optional<std::size_t> pages;
    // Coordinator-selected CPU retry candidate for this pressured owner,
    // rather than an observation of which interval acquisition failed.
    std::optional<int> pressured_layer;
    bool cpu_retry_selected = false;
  };
  bool coordinator_expand_fixed_weight_pool();
  InitialGpuKvFunding reserve_initial_gpu_horizon(
      VulkanKvRequestReservation &reservation, std::size_t preferred_pages,
      std::size_t required_pages, bool preserve_predecessor_growth,
      bool shrink_optional, bool expand_fixed_weights = false,
      RequestPagedKvConfig *cpu_retry_geometry = nullptr);
#endif
  const Request *coordinator_regrouping_peer(const Request &request) const;
  bool coordinator_observe_cancellation(Request &request) noexcept;
  bool coordinator_cancellation_intent_pending(const Request &request) const
      noexcept;
  void coordinator_publish_terminal_ingress(Request &request) noexcept;
  void publish_snapshot_pod() noexcept;
  void capture_physical_claims(PagedTransformerSchedulingObservation &observation) const;
  void capture_resources(PagedTransformerSchedulingObservation &observation,
                         bool include_kv_slots) const;
  void publish_scheduling_observation(bool refresh_existing_map = false) noexcept;
  bool coordinator_drained_after_close() noexcept;
  void coordinator_begin_execution(Request &request) noexcept;
  void coordinator_publish_pending(Request &request) noexcept;
  void coordinator_retire_active(Request &request) noexcept;
  void retire_prefill_phase(Request &request);
  std::optional<PlanningClaim> claim_planning_coordinator(
      bool draft_only = false, std::optional<ServingGpuEntrance> draft_entrance = {});
  void prepare_mtp_drafts(std::span<PlanningClaim> claims,
                          Gemma4MtpProjectionExecutor *projections);
  PlanningOutcome execute_planning(PlanningClaim claim);
  PlanningOutcome prepare_claim(PlanningClaim &claim);
  void settle_planning(PlanningOutcome outcome);
  void settle_planning_coordinator(PlanningOutcome outcome) noexcept;
  // Admit exactly the next reserved semantic operation into the ordinary CPU
  // ready queue; later evaluation units remain reserved but unpublished.
  void publish_prepared_semantic_unit(Request &request,
                                      std::size_t chunk_index = 0) noexcept;
  std::optional<PhysicalRoundClaim> claim_physical_round();
  enum class PhysicalRoundCompleteness { Any, SaturatedOnly, DisjointPrefill };
  // A saturated claim is immutable even while an unrelated plan is pending.
  std::optional<PhysicalRoundClaim> claim_physical_round_coordinator(
      PhysicalRoundCompleteness completeness = PhysicalRoundCompleteness::Any,
      const ServingOperation *exact_successor = nullptr,
      bool exact_successor_claimed = false,
      bool prefer_verification = false,
      std::vector<RequestId> *turn_unavailable_members = nullptr);
  std::optional<PhysicalRoundClaim> claim_physical_candidate_coordinator(
      PhysicalRoundCompleteness completeness,
      const ServingOperation *exact_successor, bool exact_successor_claimed,
      std::vector<RequestId> &unavailable_members, bool prefer_verification);
  std::optional<PhysicalRoundClaim>
  claim_ready_prefill_successor_coordinator();
#ifdef VULFORMER_ENABLE_VULKAN
  bool has_active_cpu_kv_coordinator(bool include_deferred_starts = true) const;
  void coordinator_release_deferred_gpu_kv_starts();
  TensorHandle try_lend_parallel_prefill_conversion_coordinator(
      const ServingCpuRound &round, std::uint64_t serial);
  void retain_ordinary_bank_wait(PhysicalRoundOutcome outcome);
  std::optional<PhysicalRoundClaim> claim_ready_ordinary_round_coordinator();
  void request_pending_embedding_seal_coordinator(const ServingOperation &operation);
#endif
  void begin_physical_round(PhysicalRoundClaim &claim);
  PhysicalRoundOutcome execute_physical_round(PhysicalRoundClaim claim);
  PhysicalRoundOutcome
  execute_physical_round_with_resources(PhysicalRoundClaim claim,
                                        CpuExecutionProducer *producer,
                                        CpuPhysicalBatcher *physical_batcher);
  void finish_physical_round(PhysicalRoundClaim &claim,
                             PhysicalRoundOutcome &outcome);
  std::optional<PhysicalRoundClaim>
  settle_physical_round(PhysicalRoundOutcome outcome,
                         bool claim_singleton_continuation = false);
  void validate_physical_round_for_delivery_coordinator(
      PhysicalRoundOutcome &outcome);
  void settle_physical_round_coordinator(PhysicalRoundOutcome outcome);
#ifdef VULFORMER_ENABLE_VULKAN
  bool independent_gpu_cohorts_eligible() const noexcept;
  std::uint64_t gpu_cohort_identity(const Request &request) const noexcept;
  std::uint64_t gpu_cohort_identity(const Request &request,
                                    ServingJobId job) const noexcept;
  std::size_t gpu_cohort_member_count(const Request &request,
                                    ServingJobId job) const noexcept;
  bool gpu_cohort_contains(const Request &request) const noexcept;
  std::optional<std::size_t>
  gpu_cohort_frontier_unit(
      const PagedServiceCohortInventory::Cohort &cohort,
      std::span<const RequestId> unavailable_members = {}) const noexcept;
  bool direct_whole_token_in_flight() const noexcept;
  void begin_gpu_cohort(const PhysicalRoundStorage &storage);
  void finish_gpu_cohort_if_complete();
#endif
#ifdef VULFORMER_ENABLE_VULKAN
  // A GPU-selected layer can settle inline or after asynchronous attention.
  // Count completed normal layer/span work at its validated member completion.
  void record_physical_layer_decode_visit(
      const ServingOperation &operation,
      const std::shared_ptr<TransformerVulkanBackend> &completed_backend,
      std::size_t last_covered_unit = 0);
  // These diagnostics consume only coordinator-owned completed-work counts.
  void record_whole_token_decode_visit(Request &request, int token);
  void log_decode_route_counts(const Request &request) const;
  // CPU-attention origins retain private banks while awaiting their provider;
  // only actual preparation/GPU attention/post work blocks unrelated starts.
  bool has_blocking_vulkan_round_coordinator() const noexcept;
  bool direct_compiled_decode_eligible() const noexcept;
  bool two_live_dense_programs_eligible() const noexcept;
  void refresh_single_request_decode_owner_coordinator();
  std::optional<DirectCompiledDecodeClaim>
  claim_direct_compiled_decode_coordinator();
  DirectCompiledDecodeOutcome
  submit_direct_compiled_decode(DirectCompiledDecodeClaim claim);
  std::optional<DirectCompiledDecodeClaim>
  settle_direct_compiled_decode(DirectCompiledDecodeOutcome outcome);
  void settle_direct_compiled_decode_coordinator(
      DirectCompiledDecodeOutcome outcome);
  std::optional<DeferredVulkanRoundClaim>
  claim_deferred_vulkan_round_coordinator();
  void populate_deferred_vulkan_candidates_locked(
      std::vector<DeferredVulkanCandidate> &candidates) const noexcept;
  void submit_deferred_vulkan_round(DeferredVulkanRoundClaim claim);
  DeferredVulkanRoundOutcome
  complete_deferred_vulkan_round(DeferredVulkanRoundClaim claim);
  std::optional<PhysicalRoundClaim>
  settle_deferred_vulkan_round(DeferredVulkanRoundOutcome outcome,
                               bool claim_singleton_continuation = false);
  // A one-slot service has no competing request whose fairness could be
  // changed by retaining its worker across the next already-planned layer.
  std::optional<PhysicalRoundClaim>
  claim_singleton_layer_continuation(ModelExecutionRequestId request);
  void validate_deferred_round_for_delivery_coordinator(
      DeferredVulkanRoundOutcome &outcome);
  void
  settle_deferred_vulkan_round_coordinator(DeferredVulkanRoundOutcome outcome);
  void retain_deferred_vulkan_round(PhysicalRoundOutcome outcome);
  void retain_deferred_vulkan_round_coordinator(PhysicalRoundOutcome outcome);
#endif
  enum class CancellationRetirementTrigger {
    SettledPhase,
    IdleProbe,
  };
  bool try_retire_cancelled(
      Request &request, CancellationRetirementTrigger trigger) noexcept;
  void prepare_terminal(Request &request) noexcept;
  void publish_terminal(Request &request) noexcept;
  void release_request_history(Request &request, bool retain = false) noexcept;
  void settle_unit_results(
      std::vector<DenseTransformerPhysicalMember> &members,
      BoundedServiceValidatedDeliveryBatch &delivery,
      std::span<const std::optional<std::size_t>> covered_span_end_units,
      std::span<const std::optional<std::int64_t>> selected_tokens,
      std::span<const std::uint8_t> aggregate_decode_completed,
      PhysicalRoundObservation observation, bool record_observation = true);
  void
  settle_aggregate_decode_result(DenseTransformerPhysicalMember &member,
                                 ModelExecutionUnitDelivery &first_delivery,
                                 std::optional<std::int64_t> selected_token);
  void bind_unit_delivery_locked(
      const std::vector<DenseTransformerPhysicalMember> &members,
      const std::vector<DenseTransformerUnitResult> &results,
      BoundedServiceValidatedDeliveryBatch &delivery);
  void validate_unit_results_locked(
      const std::vector<DenseTransformerPhysicalMember> &members,
      const std::vector<DenseTransformerUnitResult> &results) const;
  void apply_unit_observation_locked(std::size_t member_count,
                                     PhysicalRoundObservation observation);
  static void publish_physical_batcher_snapshot(
      void *context, const CpuPhysicalBatcherSnapshot &snapshot) noexcept;
  std::optional<ResumedUnitAuthority>
  resume_unit_runtime_locked(const DenseTransformerPhysicalMember &member,
                             ModelExecutionUnitDelivery &);
  std::optional<FinalOutputAuthority>
  settle_unit_history_locked(ResumedUnitAuthority resumed);
  void settle_final_output(FinalOutputAuthority sampling,
                           std::optional<std::int64_t> selected,
                           TensorHandle device_verification_tokens = {});
  void apply_step_completion(CompletedStep sampled);
  void coordinator_accept_sampled_token(Request &request) noexcept;
  bool advance_verified_row(Request &request);
  void continue_sampled_step(Request &request);
  struct DeviceVerificationToken {
    std::int64_t id;
    bool matches_draft;
  };
  DeviceVerificationToken read_device_verification_token(
      const Request &request, std::size_t row) const noexcept;
  void coordinator_select_device_verification_token(Request &request);
  bool publish_device_verification_cohort(Request &leader);
  void run_device_verification_progress(PrimaryWork &work);
  void settle_device_verification_progress(PrimaryWork &work) noexcept;
  bool uses_adaptive_mtp_depth() const noexcept;
  std::size_t preferred_verification_rows(const Request &request) const noexcept;
  std::size_t cap_verification_request_rows(std::size_t rows,
                                            bool for_admission = false) const noexcept;
  int draft_verification_rows(Request &request);
  bool has_ready_vulkan_round_locked() const noexcept;
  void collect_vulkan_ready_routes_locked() noexcept;
  Request *find_locked(PagedTransformerMultiRequestHandle handle);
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
  bool test_only_coordinator_events_enabled() const noexcept;
  void test_only_trace_coordinator_event(
      PagedTransformerCoordinatorTestEvent event,
      std::size_t request_index = std::numeric_limits<std::size_t>::max(),
      std::uint64_t stage_generation = 0,
      std::size_t layer = std::numeric_limits<std::size_t>::max(),
      std::uint64_t cohort_identity = 0, std::size_t cohort_members = 0,
      const ServingOperation *operation = nullptr) const noexcept;

#ifdef VULFORMER_ENABLE_VULKAN
  void initialize_vulkan_service_execution();
#endif

  std::shared_ptr<const DenseTransformerExecutionModel> model_;
#ifdef VULFORMER_ENABLE_VULKAN
  // Copied once from the selected backend before service publication. Empty
  // preserves the established CPU-only or whole-GPU service choice.
  std::vector<FixedWeightPlace> dense_layer_places_;
  // One generation of effective GPU roots accompanies dense_layer_places_.
  // Changes occur only under the service's exclusive maintenance gate.
  std::vector<std::uint32_t> gpu_weight_roots_;
  struct WeightAdmissionDemand;
  struct WeightPlacementRequest;
  std::unique_ptr<WeightPlacementRequest> pending_weight_placement_;
  // The service dispatches retained demotions through one compactor for the
  // request's joint GPU registry set. Only the coordinator grants it; the
  // preparer clears it after releasing its placement and temporary owners.
  std::atomic<std::uint64_t> idle_kv_placement_request_{0};
  const VulkanKvFixedBufferRegistry *planning_weight_reload_ = nullptr;
  std::vector<std::vector<std::size_t>> automatically_offloaded_weight_groups_;
  std::atomic<bool> weight_capacity_released_{false};
  bool weight_offload_all_pinned_ = false;
  WeightPlacementResult observe_weight_placement_result(
      const char *reason, WeightPlacementResult result = WeightPlacementResult::Busy) noexcept;
  WeightPlacementResult apply_weight_placement(
      const QuiescentServiceGate::Exclusive &exclusive,
      const WeightPlacementRequest &selected);
  WeightPlacementResult request_weight_placement(
      std::unique_ptr<WeightPlacementRequest> selected);
  WeightPlacementResult reclaim_weight_capacity(
      const QuiescentServiceGate::Exclusive &exclusive,
      const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry,
      const std::shared_ptr<VulkanKvCompactor> &compactor,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> additional = {},
      const WeightAdmissionDemand *admission = nullptr);
#endif
  std::shared_ptr<CpuLayeredKvPageManager> page_manager_;
  std::shared_ptr<const DenseTransformerExecutionModel> qwen4_draft_model_;
  std::shared_ptr<CpuLayeredKvPageManager> qwen4_draft_pages_;
#ifdef VULFORMER_ENABLE_VULKAN
  std::unique_ptr<Qwen4MtpVulkanResources> qwen4_vulkan_draft_;
  std::size_t active_qwen4_draft_plans_ = 0;
#endif
  RequestPagedKvConfig kv_geometry_;
  std::vector<KvPageResidencyTier> fixed_physical_layer_residency_;
  std::shared_ptr<const KvLayerPlacementStrategy> kv_placement_strategy_;
  std::shared_ptr<VulkanKvFixedBufferRegistry> gpu_kv_fixed_buffers_;
#ifdef VULFORMER_ENABLE_VULKAN
  // One gate covers all local physical GPU owners; the single-GPU route keeps
  // its registry gate so services sharing that registry still synchronize.
  std::shared_ptr<QuiescentServiceGate> service_vulkan_maintenance_gate_;
  // Serializes policy observations with mutable local placement publication.
  std::mutex local_gpu_policy_mutex_;
  // Logical request capacity grows with admission. Individual lifetimes use
  // the selected service plan, and physical pools keep their actual extents.
  std::atomic<std::size_t> gpu_kv_logical_pages_{0};
#endif
  std::size_t kv_decode_headroom_tokens_ = kDefaultKvDecodeHeadroomTokens;
  std::shared_ptr<VulkanKvCompactor> gpu_kv_compactor_;
  bool fixed_weight_residency_ = false;
  std::unique_ptr<ServingRequestSlotTokenReservations>
      scheduler_slot_reservations_;
  void reserve_request_inventory(std::size_t requests, std::size_t results);
  std::size_t execution_producer_capacity(
      const PagedTransformerMultiRequestLimits &limits) const;
  struct ExecutionCapacityPublication {
    PagedTransformerMultiRequestLimits limits;
    std::size_t logical_pages;
  };
  ExecutionCapacityPublication prepare_execution_capacity(std::size_t requests);
  void publish_execution_capacity(ExecutionCapacityPublication prepared) noexcept;
  void publish_execution_capacity(std::size_t requests);

  PagedTransformerMultiRequestLimits limits_;
  RetainedContinuationStore retained_continuations_;
  const CpuTransformerGemmPolicy cpu_gemm_policy_;
  // Only a CPU physical consumer has these packed banks. The same resolved
  // config bounds scheduler rows, admission and eventual bank acquisition.
  const std::optional<CpuPhysicalBatcherConfig> physical_batcher_config_;
  std::size_t gpu_summary_recording_granularity_pages() const noexcept;
  std::size_t physical_packed_row_capacity() const noexcept;
  std::size_t mtp_attention_row_budget() const noexcept;
  std::size_t mtp_workspace_recovery_rows() const noexcept;
  std::size_t active_execution_request_count() const noexcept;
  std::size_t authorized_execution_row_demand() const noexcept;
  std::size_t effective_physical_rows() const noexcept;
  ServingDeviceRoundLimits physical_round_limits() const noexcept;
  void refresh_gpu_cohort_row_plan();
  void coordinator_resume_request_entrance(Request &request);
#ifdef VULFORMER_ENABLE_VULKAN
  ServingExternalRowReservation ready_cpu_return_row_reservation(
      std::optional<std::uint64_t> proposed_successor = std::nullopt) const
      noexcept;
  void begin_ready_plan_if_multicohort();
  void finish_ready_plan_if_consumed() noexcept;
#endif
  std::size_t prefill_chunk_tokens_ = 0;
  const std::size_t maximum_prefill_chunk_tokens_;
  std::atomic_size_t active_prefill_chunk_tokens_{0};
  std::size_t effective_prefill_chunk_tokens() const noexcept {
    const auto active = active_prefill_chunk_tokens_.load(std::memory_order_acquire);
    return active ? active : prefill_chunk_tokens_;
  }

#ifdef VULFORMER_ENABLE_VULKAN
#endif
  // Sampling may exclude a model-vocabulary padding suffix that has no
  // tokenizer decoding; observers still see the complete model logits.
  std::size_t decodable_vocabulary_size_ = 0;
  std::shared_ptr<CpuAsyncExecutionRuntime> runtime_;
  std::unique_ptr<ServingSchedulerCore> scheduler_;
  std::unique_ptr<PrefillAdmission> prefill_admission_;
  std::unique_ptr<MailboxState> mailbox_;
  PhysicalGemmReadyBuckets physical_ready_;
  std::uint64_t execution_model_identity_ = 0;
  std::atomic<std::uint64_t> next_group_identity_{1};
  bool owns_runtime_ = false;
  std::size_t active_service_phases_ = 0;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests_;
#ifdef VULFORMER_ENABLE_VULKAN
  PagedServiceCohortInventory gpu_cohorts_;
  void append_single_gpu_cohort_diagnostics(std::ostream &out) const;
  void trace_single_gpu_cohort_coordinator() noexcept;
  void trace_mixed_entrance_coordinator(
      const char *phase, ServingGpuEntrance entrance,
      std::span<const ServingPlannedCohortMember> members) const noexcept;
  std::int64_t last_mixed_entrance_wait_ns_ = 0;
  std::chrono::steady_clock::time_point last_single_cohort_diagnostic_{};
  std::vector<PagedServiceCohortInventory::Member> gpu_cohort_members_scratch_;
  // Observation of the last exact single entrance when no lookahead is active.
  // Its members are copied at selection and never consult live request state.
  std::vector<ServingPlannedCohortMember> single_entrance_observation_;
  PagedTransformerSchedulingObservation::CohortRows &
  begin_submitted_cohort_observation(std::size_t members, bool maintenance_drain) noexcept;
  std::vector<PagedTransformerSchedulingObservation::CohortRows> submitted_cohorts_;
  std::size_t next_submitted_cohort_ = 0;
  std::size_t submitted_cohort_count_ = 0;
  std::vector<RequestId> gpu_cohort_poll_members_;
  std::vector<RequestId> gpu_cohort_cpu_kv_requests_;
  std::vector<RequestId> gpu_cohort_placement_waits_;
  bool gpu_cohort_active_ = false;
  // Exact GPU-KV starts of a layer-zero ready window that needs multiple
  // physical cohorts. Only published CPU returns reserve their per-layer
  // maximum; an unfinished CPU provider holds no independent GPU rows.
  PagedServiceReadyWindow ready_window_;
  mutable ServingCpuReturnRowBudget cpu_return_row_budget_;
  mutable std::vector<std::size_t> cpu_return_ready_layers_;
#endif
  // Unit starts polled while probing a direct cohort retain their scheduler
  // authority here when the exact warmed program cannot accept the group.
  std::vector<ServingUnitStart> staged_unit_starts_;
#ifdef VULFORMER_ENABLE_VULKAN
  struct MtpSlotWorkspace {
    std::shared_ptr<Gemma4MtpProjectionExecutor> projections;
    std::shared_ptr<VulkanKvFixedBufferRegistry> registry;
    std::size_t rows;
  };
  std::optional<MtpSlotWorkspace> mtp_slot_workspace_;
#endif
  // Coordinator-owned. A width change drains existing semantic jobs before
  // closing the physical maintenance gate.
  bool draining_prefill_workspace_authorizations_ = false;
  std::size_t planned_kv_pages_ = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  struct SingleRequestDecodeOwner {
    PagedTransformerMultiRequestHandle handle;
    Request *request = nullptr;
    const RequestPagedKvState *paged = nullptr;
    TransformerVulkanBackend *primary_backend = nullptr;
    const LocalExecutableVulkanBackendGroup *selected_backends = nullptr;
    std::vector<std::pair<TransformerVulkanBackend *,
                          std::shared_ptr<VulkanKvWeightReadLease>>>
        weight_readers;
  };
  std::optional<SingleRequestDecodeOwner> single_request_decode_owner_;
  // Retained physical KV outlives the active request's declared lifetime.
  // The payload holds this ledger alive if a continuation outlives service.
  std::shared_ptr<std::atomic<std::size_t>> fixed_gpu_idle_pages_;
#endif
  std::atomic<std::size_t> observed_gpu_kv_pages_{0};
  PagedTransformerMultiRequestCounters counters_;
  std::shared_ptr<ServiceTokenThroughput> token_throughput_ =
      std::make_shared<ServiceTokenThroughput>();
  std::function<void()> test_admitted_work_hook_;
#ifdef VULFORMER_ENABLE_VULKAN
  BoundedServiceTestObserver<const TransformerVulkanBackend *, std::size_t, int>
      test_physical_begin_observer_;
  std::atomic<void *> test_physical_after_import_context_{nullptr};
  std::atomic<PhysicalBeginTestHook> test_physical_after_import_hook_{nullptr};
  std::atomic<void *> test_before_activation_export_context_{nullptr};
  std::atomic<PhysicalBeginTestHook> test_before_activation_export_hook_{nullptr};
  std::atomic<void *> test_prepared_request_context_{nullptr};
  std::atomic<PreparedRequestTestHook> test_prepared_request_hook_{nullptr};
#endif
  std::function<void()> test_physical_completion_hook_;
  std::atomic<bool> test_physical_completion_hook_armed_{false};
  BoundedServiceTestObserver<PagedTransformerCoordinatorTestObservation>
      test_coordinator_observer_;
  std::atomic<void *> test_planning_hook_context_{nullptr};
  std::atomic<PagedTransformerPlanningFaultTestHook> test_planning_hook_{nullptr};
  std::atomic<void *> test_after_successor_kv_prepare_context_{nullptr};
  std::atomic<PagedTransformerPlanningTestHook>
      test_after_successor_kv_prepare_hook_{nullptr};
  std::size_t blocked_progress_ = 0;
  mutable std::mutex test_mutex_;
  std::condition_variable test_condition_;
  bool test_hold_work_ = false;
  std::atomic<bool> test_defer_provider_resumes_{false};
  std::atomic<bool> test_hold_new_physical_claims_{false};
  std::atomic<std::size_t> test_deferred_physical_unit_{
      std::numeric_limits<std::size_t>::max()};
  bool test_raw_backend_batches_ = false;
  std::atomic<bool> test_hold_planning_claims_{false};
  std::optional<ServingUnitStart> test_start_to_stage_after_workspace_funding_;
  std::atomic<std::size_t> test_admission_wait_target_rows_{0};
  bool test_work_entered_ = false;
  bool test_work_released_ = true;
  bool test_hold_before_admission_ = false;
  bool test_before_admission_entered_ = false;
  bool test_before_admission_released_ = true;
  bool test_hold_diagnostic_observation_ = false;
  bool test_diagnostic_observation_entered_ = false;
  bool test_diagnostic_observation_released_ = true;
  std::atomic<bool> test_logits_observation_enabled_{false};
  std::vector<float> test_last_logits_;
  std::atomic<bool> test_sampled_logits_capture_enabled_{false};
  std::map<std::uint64_t, std::vector<std::vector<float>>>
      test_sampled_logits_;
#ifdef VULFORMER_ENABLE_VULKAN
  bool vulkan_execution_initialized_ = false;
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend_;
  std::shared_ptr<const LocalExecutableVulkanBackendGroup> local_backends_;
  std::size_t prefill_pipeline_gpu_count_ = 0;
  bool local_gpu_kv_ = false;
  // One public adaptive pool target applies independently to every selected
  // physical GPU owner; zero delegates sizing to that owner's heap planner.
  std::size_t local_gpu_kv_pool_pages_ = 0;
  struct LocalGpuKvOwner {
    std::shared_ptr<TransformerVulkanBackend> backend;
    std::shared_ptr<VulkanRuntime> runtime;
    std::shared_ptr<VulkanKvFixedBufferRegistry> registry;
    std::shared_ptr<VulkanInitializedBufferPool> attention_pool;
    std::shared_ptr<VulkanInitializedBufferPool> encoded_status_pool;
    std::shared_ptr<VulkanKvMovementStagingPool> movement_pool;
    std::shared_ptr<VulkanKvMovementStagingPool> maintenance_pool;
    std::shared_ptr<VulkanKvMovementStaging> idle_staging;
    std::shared_ptr<VulkanKvMovementStaging> maintenance_staging;
    std::shared_ptr<VulkanKvCompactor> compactor;
    RequestPagedKvConfig geometry;
    std::optional<VulkanRequestHeapCapacityBaseline> capacity_baseline;
    std::size_t pages_per_layer = 0;
    std::size_t prefill_attention_capacity_bytes = 0;
    std::size_t decode_attention_capacity_bytes = 0;
    std::vector<std::shared_ptr<VulkanInitializedBufferPool>>
        added_encoded_status_pools;
    std::vector<std::uint32_t> weight_roots;
  };
  std::vector<LocalGpuKvOwner> local_gpu_kv_owners_;
  std::vector<std::size_t> local_gpu_kv_physical_owners_;
  std::shared_ptr<VulkanKvCpuDestinationBudget>
      local_gpu_cpu_destination_budget_;
  std::shared_ptr<VulkanRuntime> gpu_kv_runtime_;
  std::shared_ptr<VulkanInitializedBufferPool> gpu_attention_workspace_pool_;
  std::size_t gpu_prefill_attention_capacity_bytes_ = 0;
  std::size_t gpu_decode_attention_capacity_bytes_ = 0;
  // Keep notification sources alive until synchronized unbinding at Close.
  std::vector<std::shared_ptr<VulkanInitializedBufferPool>> notified_resource_pools_;
  std::vector<std::shared_ptr<const TransformerVulkanServiceAllocation>>
      service_allocation_plans_;
  std::vector<std::unique_ptr<TransformerVulkanRecurrentInventory>> recurrent_gpu_storage_;
  std::vector<std::size_t> recurrent_cpu_layers_;
  std::shared_ptr<VulkanInitializedBufferPool> gpu_encoded_status_pool_;
  std::vector<std::shared_ptr<VulkanInitializedBufferPool>>
      added_gpu_encoded_status_pools_;
  std::shared_ptr<VulkanKvMovementStagingPool> gpu_movement_staging_pool_;
  std::shared_ptr<VulkanKvMovementStagingPool> gpu_maintenance_movement_pool_;
  std::shared_ptr<VulkanKvMovementStaging> gpu_idle_movement_staging_;
  std::shared_ptr<VulkanKvMovementStaging> gpu_maintenance_movement_staging_;
  std::shared_ptr<VulkanKvCpuDestinationBudget> gpu_idle_cpu_budget_;
  void trace_initialized_vmem_pools(const char *phase) const noexcept;
  std::shared_ptr<VulkanKvPlacementActiveSet> kv_active_set_;
  std::atomic<std::uint64_t> kv_layer_promotions_{0};
  std::optional<VulkanRequestHeapCapacityBaseline>
      gpu_request_capacity_baseline_;
  int gpu_kv_tokens_per_page_ = 0;
  std::size_t gpu_kv_total_pages_ = 0;
  std::size_t fixed_gpu_default_total_tokens_ = 0;
  std::optional<ProviderRouteTargets<Request>> vulkan_route_targets_;
  std::unique_ptr<DeferredVulkanOriginOwner> deferred_vulkan_origins_;
  std::vector<std::optional<DeferredVulkanResumeSlot>>
      deferred_vulkan_resume_slots_;
  // Coordinator-only scratch shared by readiness preview and selection. A
  // selected worker keeps only its exact members/routes, never these probes.
  mutable std::vector<DeferredVulkanCandidate> deferred_vulkan_candidates_;
  std::uint64_t next_deferred_vulkan_round_identity_ = 1;
  // Each physical cohort retains its charged activation generation through
  // all deferred provider phases. A peer needs a distinct generation and
  // cannot overwrite the first cohort's live bindings.
  std::size_t active_vulkan_physical_rounds_ = 0;
  // Only the typed two-live dense prototype may hold one of each at once.
  // These are claim lifetimes, not scheduler-ready counts.
  std::size_t active_two_live_direct_decode_rounds_ = 0;
  // A retained prefill chunk spans many physical layer rounds. Keep its turn
  // across those rounds so direct whole-token decode cannot reclaim the GPU
  // indefinitely while this chunk is still making progress. The number of
  // decode claims is bounded by the configured prefill chunk width, giving
  // already producing requests more than one opportunity per long chunk.
  struct RetainedPrefillChunkTurn {
    std::uint64_t request_id = 0;
    std::uint64_t request_epoch = 0;
    int logical_token_begin = 0;
    std::size_t direct_decode_claims = 0;
  };
  std::optional<RetainedPrefillChunkTurn> retained_prefill_chunk_turn_;
  // CPU attention may publish subsets of that physical cohort independently.
  // Only one deferred resume may cross the backend's shared post-attention
  // workspace at a time; the following ready subset remains coordinator-owned.
  std::size_t active_vulkan_deferred_rounds_ = 0;
  std::atomic<std::uint64_t> vulkan_ready_notifications_{0};
  ProviderReadinessGeneration observed_vulkan_readiness_;
  std::vector<ProviderReadinessGeneration> observed_local_backend_readiness_;
  bool vulkan_readiness_claim_deferred_ = false;
  // A warmed cohort probe may observe one request before a peer settlement in
  // the same generation. Retain it rather than forcing an ordinary plan.
  bool direct_compiled_decode_probe_waiting_ = false;
  // Direct replay or blocked physical admission may request the same exact
  // producer seal. Its dependent probe waits; unrelated work stays plannable.
  bool pending_embedding_seal_waiting_ = false;
  // Sampling publishes a warmed decode unit and its direct priority in the
  // same coordinator transition. This closes only that exact request boundary
  // and never stalls an ordinary partial physical round.
  bool direct_compiled_decode_probe_priority_ = false;
  std::atomic<bool> test_hold_vulkan_ready_notifications_{false};
  void reserve_vulkan_round_storage(std::size_t capacity);
  std::size_t vulkan_callback_capacity_ = 0;
  // Each retained entry still owns its original checked-out physical storage.
  // Index/capacity follow that inventory, with no separate admission queue.
  std::vector<std::optional<PhysicalRoundClaim>> pending_ordinary_rounds_;
  std::size_t pending_ordinary_round_count_ = 0;
  std::atomic<bool> maintenance_wake_pending_{false};
  std::atomic<bool> prefill_workspace_capacity_changed_{false};
  std::atomic<std::shared_ptr<const std::function<void()>>> admission_capacity_callback_;
  QuiescentServiceGate::Notification maintenance_notification_;
  // A single-registry automatic placement transaction is driven by this
  // coordinator through drain, movement and settlement.
  std::optional<QuiescentServiceGate::Pause> coordinator_maintenance_pause_;
  struct PrefillWorkspaceObservation {
    std::uint64_t kv_commits;
    std::size_t requests, slot_growth, pending_admissions;
    bool operator==(const PrefillWorkspaceObservation &) const = default;
  };
  // Demand sources share the same failed backing and ownership inputs.
  struct WorkspaceFloorInputs {
    std::size_t rows, backing, active, requests, slot_growth, pending_admissions;
    std::uint64_t placement_revision;
    bool operator==(const WorkspaceFloorInputs &) const = default;
  };
  struct ClosedFloorRefusal {
    WorkspaceFloorInputs inputs;
    std::uint64_t kv_commits;
    bool backing_unavailable = false;
  };
  WorkspaceFloorInputs workspace_floor_inputs(std::size_t rows) const noexcept;
  enum class FloorDemand { RequestCount, JointPlacement, Admission };
  bool workspace_floor_deferred(std::size_t rows, FloorDemand demand) const noexcept;
  std::optional<ClosedFloorRefusal> closed_floor_refusal_;
  std::optional<PrefillWorkspaceObservation> observed_prefill_workspace_;
  std::chrono::steady_clock::time_point next_prefill_recovery_trace_{};
  std::optional<PrefillWorkspaceTransition> pending_prefill_workspace_;
  struct PrefillWorkspaceCompletion;
  std::shared_ptr<PrefillWorkspaceCompletion> prefill_workspace_completion_;
  std::optional<PrefillWorkspaceTransition> refused_prefill_workspace_;
  struct PrefillWorkspaceCompactionRetry {
    std::size_t rows;
    std::uint64_t last_commit;
  };
  std::optional<PrefillWorkspaceCompactionRetry> prefill_workspace_compaction_retry_;
  bool prefill_workspace_pause_ = false;
  std::uint64_t prefill_workspace_authorization_cutoff_ns_ = 0;
  std::vector<std::shared_ptr<AdmissionPreparation>> prefill_workspace_cutoff_admissions_;
  const SlotGrowthRequest *prefill_workspace_cutoff_slot_growth_ = nullptr;
  std::vector<std::uint64_t> prefill_workspace_packed_runtimes_;
  bool prefill_workspace_waited_for_full_traversal_ = false;
  bool maintenance_waited_for_full_traversal_ = false;
  // Failure-only observation; never used to select or retry maintenance.
  struct MaintenanceDeferralObservation {
    const char *reason = "none";
    std::uint64_t runtime = 0;
    std::size_t workspace_bytes = 0, retiring_bytes = 0, largest_required_bytes = 0;
  } last_maintenance_deferral_;
  std::optional<PrefillWorkspacePlan> draining_workspace_plan_;
  std::optional<PrefillWorkspacePlan> preplanned_prefill_workspace_;
  KvMaintenanceDevicePlans planned_kv_maintenance_;
  std::vector<KvPhysicalPlacementDecision> planned_kv_maintenance_target_;
  std::optional<std::uint64_t> planned_kv_maintenance_revision_;
  std::vector<std::shared_ptr<AdmissionPreparation>> planned_kv_maintenance_admissions_;
  std::optional<std::uint64_t> minimum_prefill_workspace_until_progress_;
  std::size_t pressure_prefill_rows_ = 0;
  ExecutionAttentionHorizon published_attention_horizon_{0, 0};
  std::size_t funded_mtp_attention_rows_ = 0;

  struct MaintenancePauseTrace {
    struct Drain {
      QuiescentServiceGate::DrainObservation gate;
      std::size_t phases, primary, physical, deferred, observation, cancellation;
      bool operator==(const Drain &) const = default;
    };
    std::uint64_t began_ns;
    std::optional<Drain> last_drain;
    std::uint64_t exclusive_started_ns = 0;
  };
  std::optional<MaintenancePauseTrace> maintenance_pause_trace_;
  std::vector<ProviderSubmissionIdentity> maintenance_parked_returns_;
  // A physically settled traversal keeps its ready operation, exact cohort
  // and history while maintenance protects that history from relocation.
  std::vector<std::shared_ptr<RequestPagedKvState>> maintenance_parked_traversals_;
  bool maintenance_physical_submissions_closed_ = false;
  std::uint64_t startup_stop_the_world_count_ = 0;
  std::size_t last_published_backing_rows_ = 0;
  std::uint64_t width_change_count_ = 0;
  bool maintenance_retry_full_drain_ = false;
  bool coordinator_progress_slot_growth(bool &relocation_may_fit);
  const SlotGrowthRequest *coordinator_coalescible_slot_growth() const noexcept;
  std::unique_ptr<SlotGrowthRequest> pending_slot_growth_;
  // Coordinator-owned demand inventory, not accepted numerical requests. The
  // preparing caller retains the same owner until its exact grant/refusal ACK.
  std::vector<std::shared_ptr<AdmissionPreparation>> pending_admission_allocations_;
  // Counts private workspace readers and funded KV producers. Queued
  // demands must remain eligible for joint packing.
  std::atomic<std::size_t> unpublished_kv_grants_{0};
  // Coordinator-only. Publication or rollback consumes the private batch.
  std::weak_ptr<const AdmissionPreparation> preparing_gpu_fifo_head_;
  bool coordinator_maintenance_deferred_ = false;
  // Last full-pass commit examined by the nonblocking placement forecast.
  std::uint64_t coordinator_policy_review_commit_ = 0;
  std::uint64_t coordinator_policy_review_revision_ = 0;
  std::vector<KvPhysicalPlacementDecision> coordinator_policy_review_target_;
#endif
};

template <typename FamilyPackage>
class PagedTransformerMultiRequestBinding final {
public:
  using family_package_type = FamilyPackage;
  using service_type = PagedTransformerMultiRequestService;

  PagedTransformerMultiRequestBinding(
      std::shared_ptr<const FamilyPackage> package,
      std::shared_ptr<CpuLayeredKvPageManager> page_manager,
      PagedTransformerMultiRequestLimits limits,
      std::size_t prefill_chunk_tokens,
      std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime = {}
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<TransformerVulkanBackend> vulkan_backend = {},
      std::shared_ptr<VulkanRuntime> gpu_kv_runtime = {},
      int gpu_kv_tokens_per_page = 0
#endif
      ,
      std::vector<KvPageResidencyTier> fixed_physical_layer_residency = {},
      std::shared_ptr<const KvLayerPlacementStrategy> kv_placement_strategy =
          {},
      std::shared_ptr<VulkanKvFixedBufferRegistry> gpu_kv_fixed_buffers = {},
      std::size_t kv_decode_headroom_tokens = kDefaultKvDecodeHeadroomTokens
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::shared_ptr<const LocalExecutableVulkanBackendGroup> local_backends =
          {},
      bool local_gpu_kv = false, std::size_t local_gpu_kv_pool_pages = 0
#endif
      ,
      CpuTransformerGemmPolicy cpu_gemm_policy = {},
      std::optional<KvBlockFormat> kv_block_format = {})
      : package_(require_package(std::move(package))),
        service_(std::make_unique<PagedTransformerMultiRequestService>(
            package_->execution_model(), std::move(page_manager), limits,
            prefill_chunk_tokens, std::move(shared_cpu_runtime)
#ifdef VULFORMER_ENABLE_VULKAN
                                      ,
            std::move(vulkan_backend), std::move(gpu_kv_runtime),
            gpu_kv_tokens_per_page
#endif
            ,
            0, cpu_gemm_policy, std::move(fixed_physical_layer_residency),
            std::move(kv_placement_strategy), std::move(gpu_kv_fixed_buffers),
            kv_decode_headroom_tokens
#ifdef VULFORMER_ENABLE_VULKAN
            ,
            std::move(local_backends), local_gpu_kv, local_gpu_kv_pool_pages
#endif
            ,
            kv_block_format
            )) {
  }

  PagedTransformerMultiRequestBinding(
      PagedTransformerMultiRequestBinding &&) noexcept = default;
  PagedTransformerMultiRequestBinding &
  operator=(PagedTransformerMultiRequestBinding &&) noexcept = delete;
  PagedTransformerMultiRequestBinding(
      const PagedTransformerMultiRequestBinding &) = delete;
  PagedTransformerMultiRequestBinding &
  operator=(const PagedTransformerMultiRequestBinding &) = delete;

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
          "dense Transformer service binding requires a family package");
    return package;
  }

  std::shared_ptr<const FamilyPackage> package_;
  std::unique_ptr<service_type> service_;
};

} // namespace vulformer
