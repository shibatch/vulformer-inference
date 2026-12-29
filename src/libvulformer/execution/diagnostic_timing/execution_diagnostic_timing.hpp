#pragma once

#include <cstdio>

#include "execution/diagnostic_timing/vulkan_device_operation.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer {

// Carries bounded service-side timestamps for one exact provider route into
// the existing backend pipeline; zero fields mean unavailable.
struct ExecutionDiagnosticDeferredHandoff {
  std::uint64_t originating_round_retained_host_nanoseconds = 0;
  std::uint64_t complete_cohort_eligible_host_nanoseconds = 0;
  std::uint64_t deferred_round_claimed_host_nanoseconds = 0;
  std::uint64_t primary_work_published_host_nanoseconds = 0;
  std::uint64_t deferred_worker_started_host_nanoseconds = 0;
  std::uint64_t resume_slot_blocked_host_nanoseconds = 0;
  std::uint64_t resume_slot_released_host_nanoseconds = 0;
  std::uint64_t resume_slot_releasing_claim_identity = 0;
  std::uint64_t resume_slot_releasing_slot = 0;
};

class ExecutionDiagnosticCaptureGuard;

enum class ExecutionDiagnosticClock {
  HostWall,
  VulkanDeviceTimestamp,
};

enum class ExecutionDiagnosticStage : std::uint8_t {
  ArchitectureSemanticPreparation,
  EmbeddingAndFinalization,
  Projection,
  HostToDeviceTransfer,
  DeviceToHostTransfer,
  VulkanPreAttention,
  VulkanPostAttention,
  CpuAttentionContinuation,
  DenseFfn,
  RouterSelection,
  RoutedExpertExecution,
  RoutedExpertMerge,
  CpuProviderAdmission,
  CpuProviderExecution,
  CpuProviderCompletion,
  VulkanReadinessPublication,
  VulkanReadyQueueWait,
  VulkanHostPreparation,
  VulkanPreparationResourceAcquisition,
  VulkanPreparationDescriptorUpdate,
  VulkanPreparationCommandRecording,
  VulkanResidentTaskPlanning,
  VulkanResidentPageBinding,
  VulkanCompiledTaskVerification,
  VulkanQueueSubmission,
  VulkanFenceWait,
  SchedulerWait,
  SchedulerClaim,
  SchedulerSettlement,
  CoroutineResume,
  ResultSettlement,
  VulkanDeviceDispatch,
  VulkanDeviceTransfer,
  // Host residence scopes; these do not attribute GPU idle to a lock holder.
  VulkanSharedCoreBankWait,
  VulkanLayerSlotWait,
  VulkanLayerPreparationLocked,
  VulkanPreparationObjectConstruction,
  VulkanLayerValidationLocked,
  VulkanLayerContinuationLocked,
  VulkanLayerPreAttentionPreparationLane,
  VulkanLayerPostAttentionPreparationLane,
  VulkanLayerTransferPreparationLane,
  VulkanLayerPackedProjectionLane,
  VulkanLayerBridgeBindingLane,
  VulkanLayerRootBindingLane,
  VulkanLayerUnitAssemblyLane,
  VulkanLayerAdmissionLane,
  VulkanLayerFallbackUnlocked,
  VulkanLayerFallbackReacquireWait,
  VulkanFinalizationDrainWait,
  VulkanFinalizationLocked,
  VulkanFinalizationHostLocked,
  VulkanFinalizationSynchronousDeviceLocked,
  VulkanAttentionObserverLockWait,
  VulkanAttentionRouteBackendLockWait,
  VulkanAttentionRouteCollection,
  VulkanPlanningGateWithReadyWork,
  VulkanFinalizationLaneWait,
  VulkanFinalizationReservation,
  VulkanFinalizationHost,
  VulkanFinalizationSynchronousDevice,
  VulkanDecodeColdProgramPreparation,
  VulkanColdMutexAcquisition,
  VulkanColdEmbeddingSettlement,
  VulkanColdPreparationLaneWait,
  VulkanColdWaveAcquisition,
  VulkanColdGraphAcquisition,
  VulkanColdMemberPreparation,
  VulkanColdPhysicalPreparation,
  VulkanColdUnitPreparation,
  VulkanColdCompositionSubmission,
  VulkanTraversalEntranceDeferred,
  VulkanWholeTokenEntranceDeferred,
  VulkanSerialGraphEntranceDeferred,

  VulkanPhysicalDecodeUnitPreparation,
  VulkanPhysicalDecodeCommandSubmission,
  Sampling,
  KvDemotionSettlement,
  KvPromotionSettlement,
  KvEvacuation,
  WeightReload,
  // Count-only host publication facts; zero duration is intentional. These
  // distinguish input reuse/seed preparation from GPU selection or commit.
  VulkanDeviceTokenFeedbackInput,
  VulkanHostTokenInputSeed,
  VulkanSequenceStructureBuild,
  VulkanSequenceStructureReuse,
  VulkanRootCorrespondenceBuild,
  VulkanRootCorrespondenceReuse,
  VulkanImmutableRootRequirementBuild,
  VulkanImmutableRootRequirementReuse,
  VulkanAheadAttentionTaskPlanReuse,
  VulkanNextDecodeAttentionTaskPlanning,
  VulkanProgramRetirement,
  VulkanProgramConstruction,
  VulkanDecodeMemberAssembly,
  VulkanDecodeGemmAssembly,
  VulkanDecodeAttentionAssembly,
  VulkanEvaluationAssemblySubmission,
  DiagnosticSnapshotProjection,
  DiagnosticSnapshotLockedAggregation,
  KvMaintenancePause,
  KvMaintenanceExclusive,
  CpuNumericalRunnableExecution,
  CpuRegisteredCallbackExecution,
  CpuPagedAttentionCompute,
  CpuPagedAttentionReduction,
  KvPlacementReview,
  KvPlacementInventory,
  KvPlacementLayoutForecast,
  KvMaintenancePreview,
  KvLayoutSourceValidation,
  KvLayoutPacking,
  ConstraintCandidateRanking,
  ConstraintNominatedQuery,
  ConstraintCompleteQuery,
  ConstraintCommit,
  MtpProjection,
  MtpVocabulary,
  MtpAttention,
  Qwen4PlePrefillGather,
  Qwen4PleDecodeGather,
  Count,
};

inline constexpr std::size_t kExecutionDiagnosticStageCount =
    static_cast<std::size_t>(ExecutionDiagnosticStage::Count);

struct ExecutionDiagnosticStageSnapshot {
  ExecutionDiagnosticStage stage =
      ExecutionDiagnosticStage::ArchitectureSemanticPreparation;
  ExecutionDiagnosticClock clock = ExecutionDiagnosticClock::HostWall;
  std::uint64_t count = 0;
  std::uint64_t total_nanoseconds = 0;
  std::uint64_t maximum_nanoseconds = 0;
  // Measured calling-thread CPU time, not all worker CPU usage. A zero sample
  // count means unavailable/unmeasured, rather than zero CPU work.
  std::uint64_t thread_cpu_samples = 0;
  std::uint64_t thread_cpu_nanoseconds = 0;
};

using ExecutionDiagnosticTimingSnapshot =
    std::array<ExecutionDiagnosticStageSnapshot,
               kExecutionDiagnosticStageCount>;

enum class ExecutionDiagnosticTransferDirection : std::uint8_t {
  HostToDevice,
  DeviceToHost,
  DeviceToDevice,
};

enum class ExecutionDiagnosticBatchKind : std::uint8_t {
  SingleGpuGemm,
  VulkanExpert,
};

enum class ExecutionDiagnosticPipelinePhase : std::uint8_t {
  Unknown,
  VulkanPreAttention,
  VulkanPostAttention,
  VulkanCompiledDecode,
};

enum class ExecutionDiagnosticFenceRole : std::uint8_t {
  QuantizedGemm,
  Float32Dispatch,
  TransferHostToDevice,
  TransferDeviceToHost,
  PagedAttention,
  TransformerUnit,
  CompiledWholeToken,
  BufferCopy,
};

// A bounded diagnostic-only view of the common Transformer Vulkan pipeline.
// Counts are sampled at device submission/completion; they do not own or
// change scheduler, request, provider, or execution state.
struct ExecutionDiagnosticPipelineState {
  ExecutionDiagnosticPipelinePhase phase =
      ExecutionDiagnosticPipelinePhase::Unknown;
  std::uint64_t live_requests = 0;
  // Counts backend units whose own snapshot is prepared. It may include the
  // currently claimed cohort and does not mean an independent successor is
  // dependency-complete or immediately submit-ready.
  std::uint64_t prepared_gpu_requests = 0;
  std::uint64_t cpu_attention_requests = 0;
  // Provider-ready post-attention routes have settled their CPU dependency,
  // but the service has not yet claimed and resumed the provider route.
  std::uint64_t provider_ready_post_attention_requests = 0;
  std::uint64_t backend_lock_waiters = 0;
  std::uint64_t cohort_members = 0;
  // The representative physical bridge member identifies the exact request,
  // epoch, unit, layer, and cohort generation carried by this command.  Zero
  // means that the command is outside a Transformer attention cohort.
  std::uint64_t representative_request = 0;
  std::uint64_t representative_request_epoch = 0;
  std::uint64_t representative_execution_unit = 0;
  std::uint64_t representative_layer = 0;
  std::uint64_t representative_bridge_bank = 0;
  std::uint64_t representative_bridge_generation = 0;
  std::int64_t representative_first_position = -1;
  std::uint64_t representative_position_count = 0;
  // These host-clock points describe this already-claimed physical cohort:
  // backend entry, mutex acquisition, slot-predicate satisfaction, and the
  // commit that immediately precedes unlocked execution.
  std::uint64_t cohort_backend_entry_host_nanoseconds = 0;
  std::uint64_t cohort_backend_lock_acquired_host_nanoseconds = 0;
  std::uint64_t cohort_slot_ready_host_nanoseconds = 0;
  std::uint64_t cohort_execution_begin_host_nanoseconds = 0;
  // The physical command list is complete at this point and the host may
  // enter the runtime queue authority without doing more command recording.
  std::uint64_t cohort_recorded_host_nanoseconds = 0;
  // Exact decomposition of the slot-ready to execution-begin interval. A
  // continuation fallback deliberately releases the backend mutex, so its
  // device copy and the following reacquisition are never reported as locked
  // preparation.
  std::uint64_t cohort_locked_preparation_nanoseconds = 0;
  std::uint64_t cohort_unlocked_fallback_nanoseconds = 0;
  std::uint64_t cohort_fallback_reacquire_nanoseconds = 0;
  std::uint64_t cohort_fallback_copy_count = 0;
  // Same-route CPU-attention handoff points. CPU completion-ready is recorded
  // by the CPU runtime; observed/settled/committed/published/claimed are host
  // observations in the existing backend and readiness owners.
  std::uint64_t cpu_completion_ready_host_nanoseconds = 0;
  std::uint64_t cpu_completion_observed_host_nanoseconds = 0;
  std::uint64_t cpu_settlement_finished_host_nanoseconds = 0;
  std::uint64_t provider_route_committed_host_nanoseconds = 0;
  std::uint64_t provider_route_published_host_nanoseconds = 0;
  std::uint64_t provider_route_claimed_host_nanoseconds = 0;
  // The service-side continuation chain begins only when the originating
  // physical round and every selected member are both present. These points
  // distinguish provider readiness from legal deferred-work eligibility.
  std::uint64_t originating_round_retained_host_nanoseconds = 0;
  std::uint64_t complete_cohort_eligible_host_nanoseconds = 0;
  std::uint64_t deferred_round_claimed_host_nanoseconds = 0;
  std::uint64_t primary_work_published_host_nanoseconds = 0;
  std::uint64_t deferred_worker_started_host_nanoseconds = 0;
  // A nonzero blocked point means this originating round was otherwise
  // selectable while every fixed resume slot was retained. The release fields
  // identify the exact prior deferred claim whose settlement returned a slot.
  std::uint64_t resume_slot_blocked_host_nanoseconds = 0;
  std::uint64_t resume_slot_released_host_nanoseconds = 0;
  std::uint64_t resume_slot_releasing_claim_identity = 0;
  std::uint64_t resume_slot_releasing_slot = 0;
  // These values sample the backend's actual submitted/executing physical
  // cohort ownership when this command is submitted. The limit alone never
  // implies that all slots are occupied.
  std::uint64_t active_submitted_gpu_cohorts = 0;
  std::uint64_t submitted_gpu_cohort_limit = 0;

  friend bool operator==(const ExecutionDiagnosticPipelineState &,
                         const ExecutionDiagnosticPipelineState &) = default;
};

inline constexpr std::size_t kExecutionDiagnosticDeviceCapacity = 128;
inline constexpr std::size_t kExecutionDiagnosticTransferDirectionCount = 3;
inline constexpr std::size_t kExecutionDiagnosticDeviceIntervalCapacity = 65536;
inline constexpr std::size_t kExecutionDiagnosticTransferCapacity = 32;
inline constexpr std::size_t kExecutionDiagnosticBatchCapacity = 128;
inline constexpr std::size_t kExecutionDiagnosticRequestCapacity = 128;
// This bounded diagnostic histogram is not an execution or admission limit;
// larger sampled depths remain visible through explicit overflow totals.
inline constexpr std::size_t kExecutionDiagnosticSubmittedCohortDepthCapacity =
    16;
inline constexpr std::size_t kExecutionDiagnosticBatchMemberHistogramCapacity =
    kExecutionDiagnosticRequestCapacity;

// A completed device interval borrows no runtime state.  start_tick and
// elapsed_ticks use one device clock; tick_mask is the validated Vulkan
// timestamp mask and timestamp_period converts one tick to nanoseconds.
struct ExecutionDiagnosticDeviceInterval {
  std::uint64_t runtime_identity = 0;
  VulkanDeviceOperationIdentity operation;
  VulkanDeviceWorkload workload;
  std::uint64_t operation_sequence = 0;
  std::uint64_t start_tick = 0;
  std::uint64_t elapsed_ticks = 0;
  std::uint64_t tick_mask = 0;
  double timestamp_period = 0.0;
  ExecutionDiagnosticPipelineState submission_pipeline;
  ExecutionDiagnosticPipelineState completion_pipeline;
  VulkanDeviceOperationDetail detail;
  // Host-clock points bracket preparation, queue submission, and completion
  // observation for this exact operation. Device ticks remain a separate
  // clock domain and are never subtracted from these values.
  std::uint64_t prepared_host_nanoseconds = 0;
  std::uint64_t submitted_host_nanoseconds = 0;
  std::uint64_t completion_observed_host_nanoseconds = 0;
  // Every operation encoded into one physical queue submit carries the same
  // sequence and submit-call endpoints. Zero keeps uncorrelated owners
  // explicit instead of guessing a physical submission.
  std::uint64_t queue_submission_sequence = 0;
  std::uint64_t queue_submit_begin_host_nanoseconds = 0;
  std::uint64_t queue_submit_end_host_nanoseconds = 0;
  // The submission's periodically refreshed driver sample maps DEVICE ticks
  // to CLOCK_MONOTONIC. It is copied into diagnostic-only interval storage so
  // later samples cannot retroactively change this operation's bracket.
  std::uint64_t calibration_device_tick = 0;
  std::uint64_t calibration_host_nanoseconds = 0;
  std::uint64_t calibration_max_deviation_nanoseconds = 0;
  std::uint64_t calibration_submission_sequence = 0;
};

enum class ExecutionDiagnosticSubmissionGapRelation : std::uint8_t {
  SameSubmission,
  SubmitCompletedBeforeGap,
  SubmitCallOverlapsGap,
  SubmitStartedAfterGap,
  Unmatched,
};

// Groups completed timed operations by their complete diagnostic detail only
// after capture, so model-wide tensor identities do not consume the bounded
// submission aggregate table.
struct ExecutionDiagnosticDeviceDetailSnapshot {
  std::uint64_t runtime_identity = 0;
  VulkanDeviceOperationIdentity operation;
  VulkanDeviceOperationDetail detail;
  std::uint64_t timed_operations = 0;
  std::uint64_t total_device_nanoseconds = 0;
};

struct ExecutionDiagnosticQueueGapSnapshot {
  bool occupied = false;
  std::uint64_t runtime_identity = 0;
  VulkanDeviceOperationIdentity previous_operation;
  VulkanDeviceOperationIdentity next_operation;
  // These are the exact endpoint samples for the longest gap in this class.
  // Group identity uses the two phases and the nonzero availability classes
  // documented below; shorter samples never replace this diagnostic witness.
  ExecutionDiagnosticPipelineState previous_pipeline;
  ExecutionDiagnosticPipelineState next_pipeline;
  std::uint64_t previous_operation_sequence = 0;
  std::uint64_t next_operation_sequence = 0;
  VulkanDeviceOperationDetail previous_detail;
  VulkanDeviceOperationDetail next_detail;
  std::uint64_t previous_prepared_host_nanoseconds = 0;
  std::uint64_t previous_submitted_host_nanoseconds = 0;
  std::uint64_t previous_completion_observed_host_nanoseconds = 0;
  std::uint64_t next_prepared_host_nanoseconds = 0;
  std::uint64_t next_submitted_host_nanoseconds = 0;
  std::uint64_t next_completion_observed_host_nanoseconds = 0;
  std::uint64_t previous_queue_submission_sequence = 0;
  std::uint64_t next_queue_submission_sequence = 0;
  std::uint64_t next_queue_submit_begin_host_nanoseconds = 0;
  std::uint64_t next_queue_submit_end_host_nanoseconds = 0;
  std::uint64_t example_gap_begin_host_nanoseconds = 0;
  std::uint64_t example_gap_end_host_nanoseconds = 0;
  std::uint64_t example_clock_uncertainty_nanoseconds = 0;
  std::uint64_t example_submit_to_next_start_lower_nanoseconds = 0;
  std::uint64_t example_submit_to_next_start_upper_nanoseconds = 0;
  ExecutionDiagnosticSubmissionGapRelation example_submission_relation =
      ExecutionDiagnosticSubmissionGapRelation::Unmatched;
  // These point-estimate bins use both submit-call endpoints. They close the
  // observed device gap but do not claim when submission became effective.
  std::uint64_t before_submit_call_nanoseconds = 0;
  std::uint64_t submit_call_overlap_nanoseconds = 0;
  std::uint64_t after_submit_return_nanoseconds = 0;
  std::uint64_t unmatched_submission_nanoseconds = 0;
  // Host-clock intersection of this device-gap class with actual runtime
  // submission and independent physical-cohort lifetimes.  The two
  // no-outstanding/independent bins split whether an independent cohort had
  // completed command recording; together with the other bins they partition
  // every host-mappable gap. Unmappable gaps remain explicit.
  std::uint64_t outstanding_submission_nanoseconds = 0;
  std::uint64_t no_outstanding_recorded_independent_cohort_nanoseconds = 0;
  std::uint64_t no_outstanding_unrecorded_independent_cohort_nanoseconds = 0;
  std::uint64_t no_outstanding_no_independent_cohort_nanoseconds = 0;
  std::uint64_t temporal_state_unclassified_nanoseconds = 0;
  // Calibration sample deviations and the measured cross-sample residual
  // overlap the bins above; neither is an additional duration.
  std::uint64_t accumulated_clock_uncertainty_nanoseconds = 0;
  std::uint64_t accumulated_clock_residual_nanoseconds = 0;
  std::uint64_t submit_to_next_start_lower_nanoseconds = 0;
  std::uint64_t submit_to_next_start_upper_nanoseconds = 0;
  std::uint64_t gaps = 0;
  std::uint64_t total_nanoseconds = 0;
  std::uint64_t maximum_nanoseconds = 0;
};

// Queue-gap grouping distinguishes every operation kind at both ends,
// the pipeline phases at both ends, and five nonzero next-work classes.
// Capacity is the exact derived class count; M19.5 measurement accepts exactly
// one runtime and does not use exact request counters as a key.
inline constexpr std::size_t kExecutionDiagnosticPipelinePhaseCount =
    static_cast<std::size_t>(
        ExecutionDiagnosticPipelinePhase::VulkanCompiledDecode) +
    1;
inline constexpr std::size_t kExecutionDiagnosticDeviceOperationKindCount =
    static_cast<std::size_t>(VulkanDeviceOperationKind::DeviceToDeviceCopy) + 1;
inline constexpr std::size_t kExecutionDiagnosticSubmissionGapRelationCount =
    static_cast<std::size_t>(
        ExecutionDiagnosticSubmissionGapRelation::Unmatched) +
    1;
inline constexpr std::size_t kExecutionDiagnosticQueueGapClassCount =
    kExecutionDiagnosticDeviceOperationKindCount *
    kExecutionDiagnosticDeviceOperationKindCount *
    kExecutionDiagnosticPipelinePhaseCount *
    kExecutionDiagnosticPipelinePhaseCount * (1 << 5) *
    kExecutionDiagnosticSubmissionGapRelationCount;
inline constexpr std::size_t kExecutionDiagnosticQueueGapCapacity =
    kExecutionDiagnosticQueueGapClassCount;

struct ExecutionDiagnosticDeviceSnapshot {
  bool occupied = false;
  std::uint64_t runtime_identity = 0;
  VulkanDeviceOperationIdentity operation;
  VulkanDeviceWorkload workload;
  std::uint64_t submitted_operations = 0;
  std::uint64_t timed_operations = 0;
  std::uint64_t total_device_nanoseconds = 0;
};

struct ExecutionDiagnosticDeviceTimelineSnapshot {
  bool occupied = false;
  std::uint64_t runtime_identity = 0;
  std::uint64_t timed_operations = 0;
  std::uint64_t queue_submissions = 0;
  std::uint64_t recorded_queue_submission_events = 0;
  std::uint64_t recorded_queue_tail_events = 0;
  std::uint64_t queue_empty_device_nanoseconds = 0;
  std::uint64_t queue_timestamp_pairs = 0;
  std::uint64_t queue_overlapping_timestamp_pairs = 0;
  std::uint64_t queue_empty_estimated_nanoseconds = 0;
  std::uint64_t queue_empty_uncertainty_nanoseconds = 0;
  // Extrapolated calibration intervals that contradict a covering host fence.
  // The calibration call's deviation does not bound subsequent clock drift.
  std::uint64_t queue_tail_calibration_conflicts = 0;
  std::uint64_t maximum_queue_tail_calibration_conflict_nanoseconds = 0;
  std::uint64_t submission_pairs_without_tail = 0;
  // Proven queue-empty lower bound between consecutive submissions: a
  // covering fence was already observed complete before the next submit call.
  // Both bounds cover only time outside consecutive host submit calls, not
  // their ambiguous call interiors. They use host facts, never extrapolated
  // device calibration. Missing/late observations contribute no lower bound.
  std::uint64_t definitely_empty_queue_nanoseconds = 0;
  std::uint64_t empty_queue_upper_bound_nanoseconds = 0;
  std::uint64_t consecutive_submission_pairs = 0;
  std::uint64_t submission_pairs_without_completion_observation = 0;
  std::uint64_t queue_submit_nanoseconds = 0;
  std::uint64_t busy_nanoseconds = 0;
  std::uint64_t idle_nanoseconds = 0;
  std::uint64_t first_operation_sequence = 0;
  std::uint64_t last_operation_sequence = 0;
  std::uint64_t out_of_order_intervals = 0;
  // This is the smallest whole-nanosecond upper boundary for one complete
  // device timestamp cycle.  A host serving window must remain strictly below
  // it before the circular device timeline can be interpreted unambiguously.
  std::uint64_t timestamp_modulus_nanoseconds = 0;
  std::uint64_t calibration_device_tick = 0;
  std::uint64_t calibration_host_nanoseconds = 0;
  std::uint64_t calibration_max_deviation_nanoseconds = 0;
  std::uint64_t calibration_samples = 0;
  std::uint64_t maximum_calibration_age_submissions = 0;
  std::uint64_t maximum_calibration_residual_nanoseconds = 0;
  std::uint64_t same_submission_gaps = 0;
  std::uint64_t same_submission_gap_nanoseconds = 0;
  std::uint64_t submit_completed_before_gap_gaps = 0;
  std::uint64_t submit_call_overlaps_gap_gaps = 0;
  std::uint64_t submit_started_after_gap_gaps = 0;
  std::uint64_t before_submit_call_gap_nanoseconds = 0;
  std::uint64_t submit_call_overlap_gap_nanoseconds = 0;
  std::uint64_t after_submit_return_gap_nanoseconds = 0;
  std::uint64_t clock_uncertainty_nanoseconds = 0;
  std::uint64_t clock_residual_nanoseconds = 0;
  std::uint64_t unmatched_submission_gaps = 0;
  std::uint64_t unmatched_submission_gap_nanoseconds = 0;
  std::uint64_t outstanding_submission_gap_nanoseconds = 0;
  // Subset with at least two submitted-but-not-yet-device-complete commands.
  std::uint64_t at_least_two_outstanding_submissions_gap_nanoseconds = 0;
  std::uint64_t no_outstanding_recorded_independent_cohort_gap_nanoseconds = 0;
  std::uint64_t no_outstanding_unrecorded_independent_cohort_gap_nanoseconds =
      0;
  std::uint64_t no_outstanding_no_independent_cohort_gap_nanoseconds = 0;
  std::uint64_t temporal_state_unclassified_gap_nanoseconds = 0;
  // Pre- and post-submit device-idle are partitioned by the active physical-
  // cohort count sampled when the following operation was submitted. Depth
  // zero represents operations outside the common Transformer cohort owner.
  std::array<std::uint64_t,
             kExecutionDiagnosticSubmittedCohortDepthCapacity + 1>
      before_submit_gap_counts_by_active_cohort_depth{};
  std::array<std::uint64_t,
             kExecutionDiagnosticSubmittedCohortDepthCapacity + 1>
      before_submit_gap_nanoseconds_by_active_cohort_depth{};
  std::uint64_t before_submit_cohort_depth_overflow_gaps = 0;
  std::uint64_t before_submit_cohort_depth_overflow_nanoseconds = 0;
  std::array<std::uint64_t,
             kExecutionDiagnosticSubmittedCohortDepthCapacity + 1>
      post_submit_gap_counts_by_active_cohort_depth{};
  std::array<std::uint64_t,
             kExecutionDiagnosticSubmittedCohortDepthCapacity + 1>
      post_submit_gap_nanoseconds_by_active_cohort_depth{};
  std::uint64_t submitted_cohort_depth_overflow_gaps = 0;
  std::uint64_t submitted_cohort_depth_overflow_nanoseconds = 0;
  std::uint64_t maximum_submitted_gpu_cohort_limit = 0;
};

// Aggregates physical timed copy batches for one runtime and direction. Device
// unions and overlaps are non-overlapping durations on the common queue clock.
struct ExecutionDiagnosticDeviceTransferTimelineSnapshot {
  bool occupied = false;
  std::uint64_t runtime_identity = 0;
  ExecutionDiagnosticTransferDirection direction =
      ExecutionDiagnosticTransferDirection::HostToDevice;
  std::uint64_t timed_batches = 0;
  std::uint64_t copy_regions = 0;
  std::uint64_t bytes = 0;
  std::uint64_t summed_nanoseconds = 0;
  std::uint64_t union_nanoseconds = 0;
  std::uint64_t overlap_compute_nanoseconds = 0;
  std::uint64_t overlap_other_transfer_nanoseconds = 0;
  std::uint64_t minimum_nanoseconds = 0;
  std::uint64_t median_nanoseconds = 0;
  std::uint64_t p90_nanoseconds = 0;
  std::uint64_t p99_nanoseconds = 0;
  std::uint64_t maximum_nanoseconds = 0;
};

struct ExecutionDiagnosticTransferObservation {
  ExecutionDiagnosticTransferDirection direction =
      ExecutionDiagnosticTransferDirection::HostToDevice;
  std::uint32_t bridge_kind = 0;
  std::uint64_t semantic_identity = 0;
  std::uint64_t bytes = 0;
  bool staged = false;
  bool committed_kv_page = false;
  // Nonzero only for a direct mapped host write. These host-clock endpoints
  // let the diagnostic owner intersect that write with calibrated device
  // compute without making the transfer path own GPU synchronization.
  std::uint64_t runtime_identity = 0;
  std::uint64_t direct_write_begin_host_nanoseconds = 0;
  std::uint64_t direct_write_end_host_nanoseconds = 0;
  std::uint32_t mapped_memory_property_flags = 0;
  std::uint64_t mapped_arena_bytes = 0;
  std::uint64_t non_coherent_atom_size = 0;
};

struct ExecutionDiagnosticTransferSnapshot {
  bool occupied = false;
  ExecutionDiagnosticTransferDirection direction =
      ExecutionDiagnosticTransferDirection::HostToDevice;
  std::uint32_t bridge_kind = 0;
  std::uint64_t first_semantic_identity = 0;
  std::uint64_t last_semantic_identity = 0;
  std::uint64_t count = 0;
  std::uint64_t bytes = 0;
  std::uint64_t staged_count = 0;
  std::uint64_t committed_kv_page_bytes = 0;
  std::uint64_t direct_write_intervals = 0;
  std::uint64_t direct_write_nanoseconds = 0;
  std::uint64_t direct_write_intervals_overlapping_compute = 0;
  std::uint64_t direct_write_overlap_compute_nanoseconds = 0;
  std::uint64_t direct_write_overlap_compute_lower_bound_nanoseconds = 0;
  std::uint32_t mapped_memory_property_flags = 0;
  std::uint64_t mapped_arena_bytes = 0;
  std::uint64_t non_coherent_atom_size = 0;
};

// Retains one diagnostic-only direct host write until completed device
// intervals can be mapped onto the same host clock during snapshot creation.
struct ExecutionDiagnosticHostTransferInterval {
  std::uint64_t runtime_identity = 0;
  ExecutionDiagnosticTransferDirection direction =
      ExecutionDiagnosticTransferDirection::HostToDevice;
  std::uint32_t bridge_kind = 0;
  std::uint64_t begin_host_nanoseconds = 0;
  std::uint64_t end_host_nanoseconds = 0;
};

struct ExecutionDiagnosticBatchObservation {
  ExecutionDiagnosticBatchKind kind =
      ExecutionDiagnosticBatchKind::SingleGpuGemm;
  std::uint64_t compatibility_identity = 0;
  std::uint64_t members = 0;
  std::uint64_t packed_rows = 0;
  std::uint64_t member_capacity = 0;
  std::uint64_t row_capacity = 0;
};

struct ExecutionDiagnosticBatchSnapshot {
  bool occupied = false;
  ExecutionDiagnosticBatchKind kind =
      ExecutionDiagnosticBatchKind::SingleGpuGemm;
  std::uint64_t first_compatibility_identity = 0;
  std::uint64_t last_compatibility_identity = 0;
  std::uint64_t groups = 0;
  std::uint64_t members = 0;
  std::uint64_t packed_rows = 0;
  std::uint64_t member_capacity = 0;
  std::uint64_t row_capacity = 0;
  std::uint64_t maximum_members = 0;
  std::uint64_t maximum_packed_rows = 0;
  std::array<std::uint64_t, kExecutionDiagnosticBatchMemberHistogramCapacity>
      member_count_histogram{};
};

struct ExecutionDiagnosticRequestSnapshot {
  bool occupied = false;
  std::uint64_t request_identity = 0;
  std::uint64_t terminal_nanoseconds = 0;
};

// Aggregates diagnostic-only host waits by the physical owner that introduced
// the fence. A pre-signaled wait did not block the coordinating host thread.
struct ExecutionDiagnosticFenceWaitObservation {
  std::uint64_t runtime_identity = 0;
  ExecutionDiagnosticFenceRole role =
      ExecutionDiagnosticFenceRole::QuantizedGemm;
  bool pre_signaled = false;
  std::uint64_t begin_host_nanoseconds = 0;
  std::uint64_t end_host_nanoseconds = 0;
  std::uint64_t elapsed_nanoseconds = 0;
  std::uint64_t covered_operations = 0;
  // Standalone buffer movement has physical commands and no request cohort.
  std::uint64_t cohort_members = 0;
  ExecutionDiagnosticPipelineState pipeline;
  // Native OS thread identity when available, otherwise zero.
  std::uint64_t thread_id = 0;
};

struct ExecutionDiagnosticFenceWaitSnapshot {
  bool occupied = false;
  std::uint64_t runtime_identity = 0;
  ExecutionDiagnosticFenceRole role =
      ExecutionDiagnosticFenceRole::QuantizedGemm;
  std::uint64_t waits = 0;
  std::uint64_t pre_signaled_waits = 0;
  std::uint64_t blocking_waits = 0;
  std::uint64_t blocking_nanoseconds = 0;
  // Union removes overlap between completion workers. Device overlap is a
  // calibrated point estimate and its uncertainty is reported separately.
  std::uint64_t blocking_union_nanoseconds = 0;
  std::uint64_t overlap_device_work_nanoseconds = 0;
  std::uint64_t overlap_clock_uncertainty_nanoseconds = 0;
  std::uint64_t maximum_blocking_nanoseconds = 0;
  std::uint64_t blocking_waits_with_provider_ready_work = 0;
  std::uint64_t maximum_provider_ready_post_attention_requests = 0;
  std::uint64_t covered_operations = 0;
  std::uint64_t covered_cohort_members = 0;
};

inline constexpr std::size_t kExecutionDiagnosticFenceWaitCapacity = 16;

// The trigger records why the owner returned a program's resources now.
// A deferred invalidation can have an earlier, different origin. These facts
// diagnose existing policy and must never participate in cache eligibility.
enum class ExecutionDiagnosticProgramRetirementReason : std::uint8_t {
  None,
  WorkspaceShortage,
  InputRetirement,
  KvChange,
  CohortChange,
};

struct ExecutionDiagnosticProgramMetadata {
  std::uint64_t runtime = 0, program = 0, graph = 0;
  std::uint64_t replaces_program = 0;
  std::uint64_t first_layer = 0, layers = 0, members = 0, rows = 0;
  std::uint64_t workspace_slots = 0, workspace_capacity = 0;
  std::uint64_t program_workspace_slots = 0;
  std::uint64_t claimed_slots = 0, overlapping_claim_slots = 0;
  std::uint64_t bridge_banks = 0, bridge_capacity = 0;
  ExecutionDiagnosticProgramRetirementReason reason =
      ExecutionDiagnosticProgramRetirementReason::None;
  ExecutionDiagnosticProgramRetirementReason invalidated_by =
      ExecutionDiagnosticProgramRetirementReason::None;
  std::uint64_t submitted_host_nanoseconds = 0;
  bool build_in_progress = false;
};

// One program's captured construction and retirement, joined by runtime/id.
// Confirmed empty time is a host-observed lower bound, not CPU attribution.
struct ExecutionDiagnosticProgramSnapshot {
  ExecutionDiagnosticProgramMetadata identity;
  ExecutionDiagnosticProgramMetadata retirement;
  std::uint64_t last_record = 0;
  std::uint64_t build_begin = 0, build_end = 0, build_cpu_nanoseconds = 0;
  bool build_cpu_available = false;
  std::uint64_t retired_host_nanoseconds = 0;
  std::uint64_t confirmed_empty_during_build_nanoseconds = 0;
  std::uint64_t consecutive_queue_pairs = 0;
  std::uint64_t queue_pairs_without_completion = 0;
};

const char *execution_diagnostic_program_retirement_reason_name(
    ExecutionDiagnosticProgramRetirementReason reason) noexcept;

struct ExecutionDiagnosticObservationSnapshot {
  std::array<ExecutionDiagnosticDeviceSnapshot,
             kExecutionDiagnosticDeviceCapacity>
      devices{};
  std::array<ExecutionDiagnosticDeviceTimelineSnapshot,
             kExecutionDiagnosticDeviceCapacity>
      device_timelines{};
  std::array<ExecutionDiagnosticDeviceTransferTimelineSnapshot,
             kExecutionDiagnosticDeviceCapacity *
                 kExecutionDiagnosticTransferDirectionCount>
      device_transfer_timelines{};
  std::array<ExecutionDiagnosticTransferSnapshot,
             kExecutionDiagnosticTransferCapacity>
      transfers{};
  std::array<ExecutionDiagnosticBatchSnapshot,
             kExecutionDiagnosticBatchCapacity>
      batches{};
  std::array<ExecutionDiagnosticRequestSnapshot,
             kExecutionDiagnosticRequestCapacity>
      requests{};
  std::array<ExecutionDiagnosticFenceWaitSnapshot,
             kExecutionDiagnosticFenceWaitCapacity>
      fence_waits{};
  std::vector<ExecutionDiagnosticQueueGapSnapshot> queue_gaps;
  std::vector<ExecutionDiagnosticDeviceDetailSnapshot> device_details;
  std::vector<ExecutionDiagnosticProgramSnapshot> programs;
  std::uint64_t dropped_device_keys = 0;
  std::uint64_t dropped_device_intervals = 0;
  std::uint64_t dropped_queue_submission_events = 0;
  std::uint64_t dropped_queue_completion_events = 0;
  std::uint64_t dropped_transfer_keys = 0;
  std::uint64_t dropped_host_transfer_intervals = 0;
  std::uint64_t dropped_batch_keys = 0;
  std::uint64_t dropped_batch_histogram_groups = 0;
  std::uint64_t dropped_request_keys = 0;
  std::uint64_t dropped_fence_wait_keys = 0;
  std::uint64_t dropped_fence_wait_intervals = 0;
  std::uint64_t dropped_host_recording_intervals = 0;
  std::uint64_t dropped_host_phase_intervals = 0;
  std::uint64_t dropped_queue_gap_groups = 0;
  std::uint64_t dropped_queue_gap_nanoseconds = 0;
};

struct ExecutionDiagnosticQueueSubmissionEvent {
  std::uint64_t runtime_identity = 0;
  std::uint64_t sequence = 0;
  std::uint64_t submit_begin_host_nanoseconds = 0;
  std::uint64_t submit_end_host_nanoseconds = 0;
  const char *source_file = "";
  std::uint_least32_t source_line = 0;
  std::uint32_t command_buffer_count = 0;
  // Retained commands may expose aggregate kernel times without per-operation
  // intervals. Preserve their current invocation identity at the actual submit.
  ExecutionDiagnosticPipelineState pipeline;
  // Native OS thread identity when available, otherwise zero.
  std::uint64_t thread_id = 0;
};

struct ExecutionDiagnosticQueueCompletionEvent {
  std::uint64_t runtime_identity = 0;
  std::uint64_t covering_sequence = 0;
  std::uint64_t observed_host_nanoseconds = 0;
};

// Diagnostic commands bracket one physical queue submit. Both timestamps use
// the same device clock and are read after its covering fence completes.
struct ExecutionDiagnosticQueueTailEvent {
  std::uint64_t runtime_identity = 0;
  std::uint64_t sequence = 0;
  std::uint64_t start_device_tick = 0;
  std::uint64_t device_tick = 0;
  std::uint64_t tick_mask = 0;
  double timestamp_period = 0.0;
  std::uint64_t calibration_device_tick = 0;
  std::uint64_t calibration_host_nanoseconds = 0;
  std::uint64_t calibration_max_deviation_nanoseconds = 0;
};

struct ExecutionDiagnosticInterval {
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
};

enum class ExecutionDiagnosticRecordingKind : std::uint8_t {
  CommandScope,
  AttentionSecondary,
  GemmSecondary,
  OtherSecondary,
  Primary,
  Count,
};

struct ExecutionDiagnosticHostRecordingInterval {
  ExecutionDiagnosticRecordingKind kind =
      ExecutionDiagnosticRecordingKind::CommandScope;
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
};

// Selected host phases, distinct from command-recording intervals. CPU time
// belongs to the same thread; wall minus CPU also includes descheduling and
// cannot by itself distinguish a mutex from a dependency wait.
struct ExecutionDiagnosticHostPhaseInterval {
  ExecutionDiagnosticStage stage = ExecutionDiagnosticStage::VulkanDecodeColdProgramPreparation;
  std::uint64_t begin = 0, end = 0;
  std::uint64_t thread_id = 0;
  bool cpu_time_available = false;
  std::uint64_t cpu_nanoseconds = 0;
  ExecutionDiagnosticProgramMetadata program{};
};

struct ExecutionDiagnosticIntervalUnion {
  std::uint64_t busy = 0;
  std::uint64_t idle = 0;
};

struct ExecutionDiagnosticWindowUtilization {
  std::uint64_t busy = 0;
  std::uint64_t idle = 0;
};

struct ExecutionDiagnosticRequestTiming {
  std::uint64_t request_identity = 0;
  std::uint64_t submitted_nanoseconds = 0;
  std::uint64_t terminal_nanoseconds = 0;
};

ExecutionDiagnosticIntervalUnion union_execution_diagnostic_intervals(
    const ExecutionDiagnosticInterval *intervals, std::size_t count);
ExecutionDiagnosticWindowUtilization
complete_execution_diagnostic_window(std::uint64_t window_nanoseconds,
                                     std::uint64_t busy_nanoseconds);
bool execution_diagnostic_window_within_timestamp_modulus(
    std::uint64_t window_nanoseconds,
    std::uint64_t timestamp_modulus_nanoseconds) noexcept;
std::uint64_t execution_diagnostic_request_latency(
    const ExecutionDiagnosticRequestTiming &timing);
std::uint64_t execution_diagnostic_request_latency(
    const ExecutionDiagnosticObservationSnapshot &observations,
    std::uint64_t request_identity, std::uint64_t submitted_nanoseconds);
std::uint64_t execution_diagnostic_now_nanoseconds() noexcept;

const char *
execution_diagnostic_stage_name(ExecutionDiagnosticStage stage) noexcept;
const char *
execution_diagnostic_clock_name(ExecutionDiagnosticClock clock) noexcept;
const char *execution_diagnostic_fence_role_name(
    ExecutionDiagnosticFenceRole role) noexcept;
const char *execution_diagnostic_transfer_direction_name(
    ExecutionDiagnosticTransferDirection direction) noexcept;
ExecutionDiagnosticClock
execution_diagnostic_stage_clock(ExecutionDiagnosticStage stage) noexcept;

// A live cumulative sample contains no materialized device interval timeline.
// All elapsed counters are in their source clock and are scoped to the
// selected process timing capture.
struct ExecutionStatusTimingSample {
  std::chrono::steady_clock::time_point captured_at;
  std::uint64_t epoch = 0;
  ExecutionDiagnosticTimingSnapshot stages;
  std::vector<ExecutionDiagnosticDeviceSnapshot> devices;
  std::vector<ExecutionDiagnosticTransferSnapshot> transfers;
  std::vector<ExecutionDiagnosticBatchSnapshot> batches;
  std::vector<ExecutionDiagnosticFenceWaitSnapshot> fence_waits;
  std::uint64_t dropped_device_keys = 0;
  std::uint64_t dropped_transfer_keys = 0;
  std::uint64_t dropped_batch_keys = 0;
  std::uint64_t dropped_batch_histogram_groups = 0;
  std::uint64_t dropped_fence_wait_keys = 0;
};

// An application log producer can mirror already emitted records to this
// bounded owner. Readers retain immutable records, never the producer's log
// file or execution objects. A new ring starts a new sequence domain.
class RuntimeDiagnosticLog {
public:
  static constexpr std::size_t record_capacity = 100;
  static constexpr std::size_t record_bytes = 4096;
  struct Record {
    std::uint64_t sequence = 0;
    std::chrono::system_clock::time_point timestamp;
    std::string text;
    bool truncated = false;
  };
  struct Snapshot {
    std::vector<std::shared_ptr<const Record>> records;
    std::uint64_t overwritten = 0;
    std::uint64_t dropped = 0;
  };

  void append(std::string_view emitted) noexcept;
  std::optional<Snapshot> try_snapshot() const;

private:
  mutable std::mutex mutex_;
  std::array<std::shared_ptr<const Record>, record_capacity> records_{};
  std::uint64_t last_sequence_ = 0;
  std::atomic<std::uint64_t> dropped_{0};
};

class ExecutionDiagnosticTimingOwner {
public:
  explicit ExecutionDiagnosticTimingOwner(
      std::size_t device_interval_capacity = 0,
      std::size_t diagnostic_cohort_size = 0, bool stage_rendezvous = false);
  ExecutionDiagnosticTimingOwner(const ExecutionDiagnosticTimingOwner &) =
      delete;
  ExecutionDiagnosticTimingOwner &
  operator=(const ExecutionDiagnosticTimingOwner &) = delete;

  void record(ExecutionDiagnosticStage stage, std::uint64_t elapsed_nanoseconds,
              std::uint64_t expected_capture_epoch = 0,
              std::optional<std::uint64_t> thread_cpu_nanoseconds = {}) noexcept;
  void record_device_submission(std::uint64_t runtime_identity,
                                VulkanDeviceOperationIdentity operation,
                                VulkanDeviceWorkload workload = {}) noexcept;
  void record_device_interval(
      const ExecutionDiagnosticDeviceInterval &interval) noexcept;
  void record_queue_submission(
      const ExecutionDiagnosticQueueSubmissionEvent &event) noexcept;
  void record_queue_completion(
      const ExecutionDiagnosticQueueCompletionEvent &event) noexcept;
  void
  record_queue_tail(const ExecutionDiagnosticQueueTailEvent &event) noexcept;
  void record_transfer(
      const ExecutionDiagnosticTransferObservation &observation) noexcept;
  void
  record_batch(const ExecutionDiagnosticBatchObservation &observation) noexcept;
  void record_request_terminal(std::uint64_t request_identity,
                               std::uint64_t terminal_nanoseconds) noexcept;
  void record_fence_wait(
      const ExecutionDiagnosticFenceWaitObservation &observation) noexcept;
  void record_host_recording_interval(
      const ExecutionDiagnosticHostRecordingInterval &interval,
      std::uint64_t expected_capture_epoch = 0) noexcept;
  void record_host_phase_interval(
      const ExecutionDiagnosticHostPhaseInterval &interval,
      std::uint64_t expected_capture_epoch = 0) noexcept;
  void begin_capture() noexcept;
  void end_capture() noexcept;
  std::uint64_t capture_epoch() const noexcept {
    return capture_epoch_.load(std::memory_order_acquire);
  }
  std::size_t diagnostic_cohort_size() const noexcept {
    return diagnostic_cohort_size_;
  }
  bool stage_rendezvous() const noexcept { return stage_rendezvous_; }
  ExecutionDiagnosticTimingSnapshot snapshot() const noexcept;
  std::optional<ExecutionStatusTimingSample> try_status_sample() const;
  ExecutionDiagnosticObservationSnapshot observation_snapshot() const noexcept;
  // A post-capture copy for opt-in evidence export. Never reads Vulkan query
  // results or changes the completion/queue boundary.
  std::vector<ExecutionDiagnosticDeviceInterval> device_intervals_snapshot()
      const;
  std::vector<ExecutionDiagnosticQueueTailEvent> queue_tails_snapshot() const;
  std::vector<ExecutionDiagnosticQueueCompletionEvent>
  queue_completions_snapshot() const;
  std::vector<ExecutionDiagnosticQueueSubmissionEvent>
  queue_submissions_snapshot() const;
  std::vector<ExecutionDiagnosticHostRecordingInterval>
  host_recording_intervals_snapshot() const;
  std::vector<ExecutionDiagnosticHostPhaseInterval>
  host_phase_intervals_snapshot() const;
  std::vector<ExecutionDiagnosticFenceWaitObservation>
  fence_wait_intervals_snapshot() const;

private:
  friend class ExecutionDiagnosticCaptureGuard;
  bool try_begin_record(std::uint64_t expected_capture_epoch) noexcept;
  void finish_record() noexcept;

  struct Entry {
    std::atomic<std::uint64_t> count = 0;
    std::atomic<std::uint64_t> total_nanoseconds = 0;
    std::atomic<std::uint64_t> maximum_nanoseconds = 0;
    std::atomic<std::uint64_t> thread_cpu_samples = 0;
    std::atomic<std::uint64_t> thread_cpu_nanoseconds = 0;
  };
  std::array<Entry, kExecutionDiagnosticStageCount> entries_;
  mutable std::mutex observation_mutex_;
  ExecutionDiagnosticObservationSnapshot observations_;
  std::vector<ExecutionDiagnosticDeviceInterval> device_intervals_;
  mutable std::vector<ExecutionDiagnosticDeviceInterval>
      device_interval_scratch_;
  std::size_t device_interval_count_ = 0;
  std::vector<ExecutionDiagnosticQueueSubmissionEvent> queue_submissions_;
  std::vector<ExecutionDiagnosticQueueCompletionEvent> queue_completions_;
  std::vector<ExecutionDiagnosticQueueTailEvent> queue_tails_;
  std::size_t queue_submission_count_ = 0;
  std::size_t queue_completion_count_ = 0;
  std::size_t queue_tail_count_ = 0;
  std::vector<ExecutionDiagnosticHostTransferInterval> host_transfer_intervals_;
  std::size_t host_transfer_interval_count_ = 0;
  std::vector<ExecutionDiagnosticFenceWaitObservation> fence_wait_intervals_;
  std::size_t fence_wait_interval_count_ = 0;
  std::vector<ExecutionDiagnosticHostRecordingInterval>
      host_recording_intervals_;
  std::size_t host_recording_interval_count_ = 0;
  std::vector<ExecutionDiagnosticHostPhaseInterval> host_phase_intervals_;
  std::size_t host_phase_interval_count_ = 0;
  const std::size_t diagnostic_cohort_size_ = 0;
  const bool stage_rendezvous_ = false;
  std::atomic<std::uint64_t> capture_epoch_{0};
  std::atomic<std::uint64_t> active_records_{0};
  std::uint64_t next_capture_epoch_ = 0;
};

class ExecutionDiagnosticTimingSession {
public:
  explicit ExecutionDiagnosticTimingSession(
      bool enabled,
      std::size_t device_interval_capacity =
          kExecutionDiagnosticDeviceIntervalCapacity,
      bool capture_immediately = true, std::size_t diagnostic_cohort_size = 0,
      bool stage_rendezvous = false, bool queue_only = false);
  ~ExecutionDiagnosticTimingSession();
  ExecutionDiagnosticTimingSession(const ExecutionDiagnosticTimingSession &) =
      delete;
  ExecutionDiagnosticTimingSession &
  operator=(const ExecutionDiagnosticTimingSession &) = delete;

  bool enabled() const noexcept { return enabled_; }
  void begin_capture() noexcept;
  void end_capture() noexcept;
  ExecutionDiagnosticTimingSnapshot snapshot() const noexcept;
  std::optional<ExecutionStatusTimingSample> try_status_sample() const;
  ExecutionDiagnosticObservationSnapshot observation_snapshot() const noexcept;
  std::vector<ExecutionDiagnosticDeviceInterval> device_intervals_snapshot()
      const;
  std::vector<ExecutionDiagnosticQueueTailEvent> queue_tails_snapshot() const;
  std::vector<ExecutionDiagnosticQueueCompletionEvent>
  queue_completions_snapshot() const;
  std::vector<ExecutionDiagnosticQueueSubmissionEvent>
  queue_submissions_snapshot() const;
  std::vector<ExecutionDiagnosticHostRecordingInterval>
  host_recording_intervals_snapshot() const;
  std::vector<ExecutionDiagnosticHostPhaseInterval>
  host_phase_intervals_snapshot() const;
  std::vector<ExecutionDiagnosticFenceWaitObservation>
  fence_wait_intervals_snapshot() const;

private:
  ExecutionDiagnosticTimingOwner owner_;
  bool enabled_ = false;
  bool queue_only_ = false;
};

class ExecutionDiagnosticTimingScope {
public:
  explicit ExecutionDiagnosticTimingScope(
      ExecutionDiagnosticStage stage) noexcept;
  ~ExecutionDiagnosticTimingScope();
  ExecutionDiagnosticTimingScope(const ExecutionDiagnosticTimingScope &) =
      delete;
  ExecutionDiagnosticTimingScope &
  operator=(const ExecutionDiagnosticTimingScope &) = delete;

  // Only a newly constructed program tags this scope. A slow-path replay
  // remains an ordinary host phase, not a fabricated rebuild observation.
  void
  identify_program_rebuild(ExecutionDiagnosticProgramMetadata program) noexcept;
  void mark_program_submitted() noexcept;

private:
  ExecutionDiagnosticTimingOwner *owner_ = nullptr;
  std::uint64_t capture_epoch_ = 0;
  ExecutionDiagnosticStage stage_ =
      ExecutionDiagnosticStage::ArchitectureSemanticPreparation;
  std::chrono::steady_clock::time_point started_{};
  std::uint64_t recording_started_host_nanoseconds_ = 0;
  std::uint64_t phase_started_host_nanoseconds_ = 0;
  std::uint64_t phase_thread_id_ = 0;
  std::optional<std::uint64_t> phase_started_cpu_nanoseconds_;
  ExecutionDiagnosticProgramMetadata program_;
};

// Append a typed retirement point to the same bounded host-phase capture.
void record_execution_diagnostic_program_retirement(
    ExecutionDiagnosticProgramMetadata program) noexcept;

class ExecutionDiagnosticPipelineScope {
public:
  explicit ExecutionDiagnosticPipelineScope(
      ExecutionDiagnosticPipelineState state,
      const std::atomic<std::uint64_t> *backend_lock_waiters = nullptr,
      const std::atomic<std::uint64_t> *active_submitted_gpu_cohorts =
          nullptr) noexcept;
  ~ExecutionDiagnosticPipelineScope();
  ExecutionDiagnosticPipelineScope(const ExecutionDiagnosticPipelineScope &) =
      delete;
  ExecutionDiagnosticPipelineScope &
  operator=(const ExecutionDiagnosticPipelineScope &) = delete;

private:
  ExecutionDiagnosticPipelineState previous_;
  const std::atomic<std::uint64_t> *previous_backend_lock_waiters_ = nullptr;
  const std::atomic<std::uint64_t> *previous_active_submitted_gpu_cohorts_ =
      nullptr;
};

// One process log sink, enabled by the application after opening its log.
// Provider selection and timing capture never depend on this reporting switch.
// Levels: 0 disables logging, 1 retains warnings, 2 includes normal trace,
// and 3 adds detailed startup observations. The
// legacy bool setter selects 2/0 so existing callers keep their semantics.
void set_execution_diagnostic_log_level(std::uint32_t level) noexcept;
bool execution_diagnostic_warnings_enabled() noexcept;
void set_execution_diagnostic_logging_enabled(bool enabled) noexcept;
bool execution_diagnostic_logging_enabled() noexcept;
// Level-three startup observations cover nested native construction and the
// application's outer bootstrap, including provider work on other threads.
// This is reporting lifetime only: it never controls execution or capacity.
class ExecutionStartupDiagnosticScope final {
public:
  ExecutionStartupDiagnosticScope() noexcept;
  ~ExecutionStartupDiagnosticScope();
  ExecutionStartupDiagnosticScope(const ExecutionStartupDiagnosticScope &) = delete;
  ExecutionStartupDiagnosticScope &operator=(const ExecutionStartupDiagnosticScope &) = delete;
  void finish() noexcept;
private:
  bool active_ = false;
};
bool execution_diagnostic_startup_logging_enabled() noexcept;
// Component/phase/state are fixed producer labels, never external content.
// O(1) formatting and delivery; no provider query, allocation or new lock.
void execution_startup_diagnostic(
    const char *component, const char *phase, const char *state,
    int device = -1, std::uint64_t runtime = 0, std::uint64_t bytes = 0,
    std::optional<int> result = {}, std::uint64_t elapsed_ns = 0) noexcept;
// Explicit CLI experiment, independent of normal log verbosity. Set before
// runtime construction to retain allocation provenance as well as KV decisions.
void set_execution_diagnostic_kv_trace_enabled(bool enabled) noexcept;
bool execution_diagnostic_kv_trace_enabled() noexcept;
void set_execution_diagnostic_chunk_trace_enabled(bool enabled) noexcept;
bool execution_diagnostic_chunk_trace_enabled() noexcept;
void set_execution_diagnostic_command_trace_enabled(bool enabled) noexcept;
bool execution_diagnostic_command_trace_enabled() noexcept;
// Text traces are independent of timestamp collection. Serving uses periodic
// aggregates so per-operation output cannot dominate the measured workload.
void set_execution_diagnostic_detail_logging_enabled(bool enabled) noexcept;
bool execution_diagnostic_detail_logging_enabled() noexcept;
void execution_diagnostic_trace(std::FILE *stream, const char *format, ...) noexcept;

bool execution_diagnostic_timing_enabled() noexcept;
std::uint64_t execution_diagnostic_capture_epoch() noexcept;
bool execution_diagnostic_queue_timing_enabled() noexcept;
std::size_t execution_diagnostic_cohort_size() noexcept;
bool execution_diagnostic_stage_rendezvous_enabled() noexcept;
ExecutionDiagnosticPipelineState
current_execution_diagnostic_pipeline_state() noexcept;
// Marks the current physical cohort as completely recorded immediately before
// it enters the queue-submission authority; diagnostics-disabled execution is
// a no-op.
void mark_current_execution_diagnostic_cohort_recorded() noexcept;
void record_execution_diagnostic_timing(
    ExecutionDiagnosticStage stage, std::uint64_t elapsed_nanoseconds) noexcept;
void record_execution_diagnostic_device_submission(
    std::uint64_t runtime_identity, VulkanDeviceOperationIdentity operation,
    VulkanDeviceWorkload workload = {}) noexcept;
void record_execution_diagnostic_device_interval(
    const ExecutionDiagnosticDeviceInterval &interval) noexcept;
void record_execution_diagnostic_queue_submission(
    const ExecutionDiagnosticQueueSubmissionEvent &event) noexcept;
void record_execution_diagnostic_queue_completion(
    const ExecutionDiagnosticQueueCompletionEvent &event) noexcept;
void record_execution_diagnostic_queue_tail(
    const ExecutionDiagnosticQueueTailEvent &event) noexcept;
void record_execution_diagnostic_transfer(
    const ExecutionDiagnosticTransferObservation &observation) noexcept;
void record_execution_diagnostic_batch(
    const ExecutionDiagnosticBatchObservation &observation) noexcept;
void record_execution_diagnostic_request_terminal(
    std::uint64_t request_identity) noexcept;
void record_execution_diagnostic_fence_wait(
    const ExecutionDiagnosticFenceWaitObservation &observation) noexcept;
void record_execution_diagnostic_host_recording_interval(
    const ExecutionDiagnosticHostRecordingInterval &interval,
    std::uint64_t expected_capture_epoch = 0) noexcept;

} // namespace vulformer
