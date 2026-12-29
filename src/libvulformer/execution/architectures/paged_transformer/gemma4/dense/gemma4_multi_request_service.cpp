#include "core/diagnostic_record.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_multi_request_service.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/paged_transformer/common/compiled_decode_cohort_selection.hpp"

#include "execution/architectures/common/operation_driver.hpp"
#include "execution/physical_operation/provider_progress.hpp"
#include "execution/service_runtime/bounded_service_state.hpp"
#include "execution/service_runtime/cached_token_capacity.hpp"
#include "execution/service_runtime/decode_route_trace.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "execution/physical_operation/provider_readiness.hpp"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>

namespace vulformer {

namespace {


void complete_physical_operation(
    ModelExecutionRequestRuntimeController &runtime,
    ModelOperationIdentity sequence, ModelOperationResultPayload result) {
  std::visit(
      [&](auto &&value) {
        using Result = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::is_same_v<Result, std::monostate>)
          process_fatal_invariant("dense Gemma 4 empty physical result");
        else
          runtime.complete_operation(sequence,
                                     std::forward<decltype(value)>(value));
      },
      std::move(result));
}

bool result_matches_operation(OperationKind expected,
                              const ModelOperationResultPayload &result) {
  return std::visit(
      [&](const auto &value) {
        using Result = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::is_same_v<Result, std::monostate>)
          return false;
        else
          return ResultToOperationKind<Result>::kind == expected;
      },
      result);
}

Gemma4MultiRequestPhase
service_phase(Gemma4DensePhysicalTestStage stage) noexcept {
  switch (stage) {
  case Gemma4DensePhysicalTestStage::Prepared:
    return Gemma4MultiRequestPhase::Prepared;
  case Gemma4DensePhysicalTestStage::Executing:
    return Gemma4MultiRequestPhase::Executing;
  case Gemma4DensePhysicalTestStage::Executed:
    return Gemma4MultiRequestPhase::Executed;
  case Gemma4DensePhysicalTestStage::DeliveryInProgress:
    return Gemma4MultiRequestPhase::DeliveryInProgress;
  case Gemma4DensePhysicalTestStage::Delivered:
    return Gemma4MultiRequestPhase::Delivered;
  case Gemma4DensePhysicalTestStage::Idle:
    return Gemma4MultiRequestPhase::OperationRunning;
  }
  process_fatal_invariant("dense Gemma 4 physical test stage");
}

std::optional<Gemma4DensePhysicalTestStage>
physical_test_stage(Gemma4MultiRequestPhase phase) noexcept {
  switch (phase) {
  case Gemma4MultiRequestPhase::Prepared:
    return Gemma4DensePhysicalTestStage::Prepared;
  case Gemma4MultiRequestPhase::Executing:
    return Gemma4DensePhysicalTestStage::Executing;
  case Gemma4MultiRequestPhase::Executed:
    return Gemma4DensePhysicalTestStage::Executed;
  case Gemma4MultiRequestPhase::DeliveryInProgress:
    return Gemma4DensePhysicalTestStage::DeliveryInProgress;
  case Gemma4MultiRequestPhase::Delivered:
    return Gemma4DensePhysicalTestStage::Delivered;
  default:
    return std::nullopt;
  }
}

thread_local const void *active_gemma4_callback_owner = nullptr;

#ifdef VULFORMER_ENABLE_VULKAN
// Bound only attention summaries reachable by this request's actual chunks
// and the model's actual layer geometries before GPU KV is published.
std::size_t dense_gemma4_gpu_summary_bytes(
    const Gemma4DenseResolvedConfig &model, std::size_t prompt_tokens,
    std::size_t generated_tokens, int chunk_tokens, int page_tokens) {
  const auto max_int =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (!prompt_tokens || !generated_tokens || chunk_tokens <= 0 ||
      page_tokens <= 0 || prompt_tokens > max_int ||
      generated_tokens - 1 > max_int - prompt_tokens)
    throw std::overflow_error("Gemma 4 GPU attention positions overflow");
  std::size_t maximum_elements = 0;
  const auto chunk = static_cast<std::size_t>(chunk_tokens);
  for (std::size_t layer = 0; layer < model.layer_count; ++layer) {
    const auto &geometry = model.attention(layer);
    const auto visibility = geometry.kind == Gemma4DenseAttentionKind::Sliding
                                ? PagedCachedAttentionVisibility::SlidingCausal
                                : PagedCachedAttentionVisibility::FullCausal;
    const auto make_config = [&](int rows) {
      return CpuFloat32PagedCachedAttentionConfig{
          rows,
          static_cast<int>(geometry.query_head_count),
          static_cast<int>(geometry.kv_head_count),
          static_cast<int>(geometry.key_head_dimension),
          static_cast<int>(geometry.value_head_dimension),
          visibility,
          static_cast<int>(geometry.sliding_window),
          geometry.attention_scale,
          AttentionScoreTransform::None,
          0.0f,
          page_tokens};
    };
    std::size_t roots = 0;
    const auto full_chunks = prompt_tokens / chunk;
    if (full_chunks)
      roots = paged_cached_attention_peak_task_count(
          make_config(chunk_tokens), 0,
          static_cast<int>((full_chunks - 1) * chunk), chunk_tokens,
          page_tokens);
    const auto residual = prompt_tokens % chunk;
    if (residual)
      roots = std::max(roots, paged_cached_attention_peak_task_count(
                                  make_config(static_cast<int>(residual)),
                                  static_cast<int>(full_chunks * chunk),
                                  static_cast<int>(full_chunks * chunk), 1,
                                  page_tokens));
    if (generated_tokens > 1)
      roots = std::max(
          roots, paged_cached_attention_peak_task_count(
                     make_config(1), static_cast<int>(prompt_tokens),
                     static_cast<int>(prompt_tokens + generated_tokens - 2), 1,
                     page_tokens));
    const auto stride =
        checked::try_add(std::size_t{2}, geometry.value_head_dimension);
    const auto elements = stride ? checked::try_multiply(roots, stride.value())
                                 : checked::Result<std::size_t>::failure();
    if (!elements)
      throw std::overflow_error("Gemma 4 GPU summary capacity overflows");
    maximum_elements = std::max(maximum_elements, elements.value());
  }
  const auto bytes = checked::try_multiply(maximum_elements, sizeof(float));
  if (!bytes)
    throw std::overflow_error("Gemma 4 GPU summary bytes overflow");
  return bytes.value();
}
#endif

// Mark callback execution so same-thread shutdown can publish Close without
// waiting for the worker that is currently invoking the callback.
class Gemma4CallbackReentryScope {
public:
  explicit Gemma4CallbackReentryScope(const void *owner) noexcept
      : previous_(std::exchange(active_gemma4_callback_owner, owner)) {}
  ~Gemma4CallbackReentryScope() { active_gemma4_callback_owner = previous_; }

private:
  const void *previous_ = nullptr;
};

} // namespace

void Gemma4MultiRequestCounters::record_synchronous_operation_completion(
    OperationDriverExecutionReceipt receipt) noexcept {
  if (!receipt.consume())
    process_fatal_invariant("dense Gemma 4 operation receipt");
  ++completed_operations;
  ++synchronous_operation_fallbacks;
}

void Gemma4MultiRequestLimits::validate(bool cpu_math) const {
  if (!max_active_requests || !max_pending_submissions || !max_ready_work ||
      !max_batch_members || !max_packed_rows || !max_completed_results ||
      !worker_count || !max_m17_admitted_groups || !max_m17_external_ready ||
      !max_m17_internal_ready || !max_m17_completions || !max_m17_producers ||
      (cpu_math &&
       (!max_shared_workspace_bytes || !max_m17_provisional_bytes)) ||
      max_batch_members > max_ready_work ||
      max_packed_rows >
          static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("invalid Gemma 4 multi-request limits");
}

// Retain one request's coordinator-only lifecycle state and pre-admitted
// owners.
struct Gemma4MultiRequestService::Request {
  enum class ExternalStage {
    None,
    SamplingReady,
    SamplingInFlight,
    ProgressReady,
    ProgressInFlight,
    CompletionReady,
    CompletionInFlight,
    TerminalReady,
    CleanupInFlight,
  } external_stage = ExternalStage::None;
  Gemma4MultiRequestSubmission submission;
  RequestSamplerState sampler;
  Gemma4MultiRequestHandle handle;
  std::optional<BoundedServiceCoordinator::SettlementReservation>
      settlement_reservation;
  std::optional<ServingPreparedRequestBatch> scheduler_submission;
  std::size_t request_control_index = 0;
  std::size_t terminal_cell_index = 0;
  std::uint64_t applied_resume_generation = 0;
  std::uint64_t coordinator_stage_generation = 0;
  bool cancellation_requested = false;
  bool planning_in_flight = false;
  bool scheduler_submitted = false;
  std::shared_ptr<RequestPagedKvState> paged;
  std::size_t planned_kv_pages = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<VulkanKvRequestReservation> gpu_reservation;
  int direct_probe_miss_token = -1;
  CompiledDecodeProbeMissReason direct_probe_miss_reason =
      CompiledDecodeProbeMissReason::None;
  bool direct_probe_attempted = false;
  std::size_t direct_probe_expected_members = 0;
  std::size_t direct_probe_ready_members = 0;
  DecodeRouteTrace decode_route_trace;
#endif
  std::shared_ptr<Gemma4CachedModelExecutionPlan> plan;
  std::unique_ptr<ModelExecutionRequestRuntimeController> runtime;
  std::optional<ServingPreparedCpuRequestPlan> scheduler_plan;
#ifdef VULFORMER_ENABLE_VULKAN
  std::vector<TransformerVulkanDecodeLayerView> decode_layers;
  std::optional<ServingOperation> deferred_ple_conditioning_operation;
  std::optional<std::int64_t> deferred_ple_conditioning_token;
#endif
  std::optional<ServingUnitStart> unit;
  std::optional<ServingOperation> operation;
  std::optional<std::int64_t> decode_token;
  std::vector<std::int64_t> generated;
  std::size_t prefill_jobs = 0;
  std::size_t decode_jobs = 0;
  Gemma4MultiRequestPhase phase = Gemma4MultiRequestPhase::Pending;
  bool progress_blocked = false;
  TensorHandle sampling_logits;
  std::int64_t sampled_token = 0;
  bool sampled_eos = false;
  bool sampled_maximum = false;
#ifdef VULFORMER_ENABLE_VULKAN
  // A direct program keeps the scheduler job alive until progress callback
  // settlement publishes the exact next-token or terminal continuation.
  bool sampled_direct_scheduler_completion_pending = false;
#endif
  std::uint64_t callback_generation = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  bool vulkan_admitted = false;
  bool vulkan_attention_pending = false;
  ProviderSubmissionIdentity vulkan_submission;
  std::optional<ProviderReadyRoute> vulkan_ready;
#endif
  std::optional<Gemma4MultiRequestResult> result;
  std::chrono::steady_clock::time_point submitted_at;
  std::chrono::steady_clock::time_point unit_started_at;
  std::chrono::steady_clock::time_point operation_claimed_at;
  bool unit_start_awaits_claim_clock = false;
  std::chrono::steady_clock::time_point external_completed_at;
};

// Carry one fixed primary-worker claim without granting mutable service access.
struct Gemma4MultiRequestService::PrimaryWork {
  enum class Kind {
    Drive,
    Planning,
    Physical,
    Sampling,
    ProgressCallback,
    CompletionCallback
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    DeferredVulkan,
    DirectCompiledDecode
#endif
  } kind = Kind::Physical;
  std::optional<PlanningClaim> planning;
  std::optional<PhysicalRoundClaim> physical;
#ifdef VULFORMER_ENABLE_VULKAN
  std::optional<DeferredVulkanRoundClaim> deferred;
  std::optional<DirectCompiledDecodeClaim> direct_compiled_decode;
#endif
  Gemma4MultiRequestHandle handle;
  std::size_t request_index = 0;
  BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
  TensorHandle logits;
  std::size_t vocabulary_size = 0;
  const std::set<std::int64_t> *suppressed = nullptr;
  RequestSamplerState *sampler = nullptr;
  // Immutable preview transported by this exact coordinator sampling claim.
  std::optional<std::uint64_t> sampling_draw;
  GenerationLogitObserver logit_observer;
  std::optional<std::int64_t> teacher_token;
  std::shared_ptr<
      const BoundedServiceCallbackOwner<bool(std::uint64_t, std::int64_t)>>
      progress;
  std::shared_ptr<const BoundedServiceCallbackOwner<void(std::uint64_t)>>
      completion;
  std::uint64_t resume_generation_at_claim = 0;
  std::uint64_t callback_generation = 0;
  std::int64_t token = 0;
  bool callback_result = true;
  ServingJobKind job_kind = ServingJobKind::PrefillChunk;
  int logical_token_begin = 0;
  int committed_kv_tokens = 0;
  std::chrono::steady_clock::time_point completed_at;
};

// Carry request-scoped cleanup owners from coordinator retirement to
// publication.
struct Gemma4MultiRequestService::ObservationWork {
  Gemma4MultiRequestHandle handle;
  std::size_t request_index = 0;
  std::size_t terminal_cell_index = 0;
  BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
  std::unique_ptr<Request> retired_request;
  std::shared_ptr<RequestPagedKvState> paged;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> backend;
  ProviderSubmissionIdentity submission;
#endif
};

// Retire a checked-out descriptor's payload while preserving every capacity.
void Gemma4MultiRequestService::PhysicalRoundStorage::clear() noexcept {
  scheduler_round.members.clear();
  members.clear();
  expectations.clear();
  runtimes.clear();
  completion_applied.clear();
  reservations.clear();
  physical.clear();
  physical_association.reset();
#ifdef VULFORMER_ENABLE_VULKAN
  provider_submissions.clear();
  direct_decode.clear();
#endif
}

#ifdef VULFORMER_ENABLE_VULKAN
// Return a selected deferred subset without releasing its origin descriptor.
void Gemma4MultiRequestService::DeferredVulkanResumeStorage::clear() noexcept {
  members.clear();
  expectations.clear();
  runtimes.clear();
  submissions.clear();
  ready_routes.clear();
  origin_leases.clear();
  reservations.clear();
  completion_applied.clear();
  physical.clear();
  association.reset();
  backend.reset();
  physical_executor.reset();
}
#endif

// Compose the canonical E07 state with only dense Gemma 4 observation policy.
struct Gemma4MultiRequestService::MailboxState
    : BoundedServiceStateStorage<
          Gemma4MultiRequestHandle, Gemma4MultiRequestResult,
          Gemma4MultiRequestService::PrimaryWork,
          Gemma4MultiRequestService::ObservationWork,
          std::monostate,
          Gemma4MultiRequestService::PhysicalRoundStorage> {
  using Base = BoundedServiceStateStorage<
      Gemma4MultiRequestHandle, Gemma4MultiRequestResult,
      Gemma4MultiRequestService::PrimaryWork,
      Gemma4MultiRequestService::ObservationWork,
      std::monostate,
      Gemma4MultiRequestService::PhysicalRoundStorage>;

  struct PhysicalContext {
    const Gemma4MultiRequestLimits *limits = nullptr;
    Gemma4DensePhysicalExecutor *executor = nullptr;
#ifdef VULFORMER_ENABLE_VULKAN
    bool vulkan_selected = false;
#endif
  };
  enum class BlockedReason : std::uint8_t { None, Pending, Active, Ready };
  struct SnapshotFreeze {
    Gemma4MultiRequestLifecycle lifecycle =
        Gemma4MultiRequestLifecycle::Created;
    Gemma4MultiRequestCounters counters;
    std::size_t pending = 0;
    std::size_t active = 0;
    std::size_t claimed_members = 0;
    int kv_used_pages = 0;
    int kv_used_slots = 0;
    bool scheduler_idle = true;
    BlockedReason blocked_reason = BlockedReason::None;
    std::vector<Gemma4MultiRequestSnapshotEntry> requests;
    std::vector<Gemma4PackedBatchMemberSnapshot> current_packed_batch;
  };

  Gemma4MultiRequestService &owner;
  Gemma4MultiRequestLifecycle lifecycle = Gemma4MultiRequestLifecycle::Created;
  bool close_applied = false;
  mutable std::mutex worker_lifecycle_mutex;
  mutable std::mutex shutdown_mutex;
  CoordinatorCall close_call;
  std::thread worker;
  ExecutionRunnableSourceBinding primary_source;
  std::thread observation_worker;
  bool workers_started = false;

  // Wake the shared Vulkan primary source after publishing each fixed claim.
  void publish_primary_work(PrimaryWork work) noexcept {
    primary_work.publish_authorized(std::move(work));
    if (primary_source)
      primary_source.notify_ready();
  }
  mutable std::mutex snapshot_freeze_mutex;
  SnapshotFreeze snapshot_freeze;
  // Rejections can finish after cutoff but before the coordinator's final
  // freeze. Its existing snapshot mutex owns these close-side counter deltas.
  std::size_t close_submission_rejections = 0;
  std::size_t close_capacity_rejections = 0;
  mutable std::mutex physical_batcher_snapshot_mutex;
  CpuPhysicalBatcherSnapshotAccumulator physical_batcher_snapshot;
  std::vector<std::atomic<std::int64_t>> cancellation_time_ticks;

  static void prepare_physical_storage(PhysicalRoundStorage &storage,
                                       void *opaque) {
    auto &context = *static_cast<PhysicalContext *>(opaque);
    const auto &limits = *context.limits;
    storage.scheduler_round.members.reserve(limits.max_batch_members);
    storage.members.reserve(limits.max_batch_members);
    storage.expectations.reserve(limits.max_batch_members);
    storage.runtimes.reserve(limits.max_batch_members);
    storage.completion_applied.reserve(limits.max_batch_members);
    storage.reservations.reserve(limits.max_batch_members);
#ifdef VULFORMER_ENABLE_VULKAN
    if (context.vulkan_selected) {
      storage.provider_submissions.reserve(limits.max_batch_members);
      storage.direct_decode.reserve(limits.max_batch_members);
    }
#endif
    context.executor->prepare_round_result(storage.physical);
  }

  static void clear_physical_storage(PhysicalRoundStorage &storage) noexcept {
    storage.clear();
    storage.checked_out = false;
  }

  MailboxState(Gemma4MultiRequestService &owner, PhysicalContext &context,
               std::size_t readiness_sources)
      : Base(owner.limits_.max_active_requests,
             owner.limits_.max_pending_submissions,
             owner.limits_.max_completed_results, readiness_sources,
             prepare_physical_storage, clear_physical_storage, &context,
             callbacks(this), owner.limits_.max_completed_results),
        owner(owner),
        cancellation_time_ticks(owner.limits_.max_completed_results) {
    snapshot_freeze.requests.reserve(owner.limits_.max_completed_results);
    snapshot_freeze.current_packed_batch.reserve(
        owner.limits_.max_active_requests);
  }

  static BoundedServiceCoordinatorCallbacks callbacks(MailboxState *state) {
    return {
        state,
        [](void *opaque, std::size_t index) noexcept {
          static_cast<MailboxState *>(opaque)
              ->owner.coordinator_apply_request_control(index);
        },
        [](void *opaque, std::size_t index, std::uint64_t generation) noexcept {
          static_cast<MailboxState *>(opaque)
              ->owner.coordinator_apply_readiness(index, generation);
        },
        [](void *opaque) noexcept {
          static_cast<MailboxState *>(opaque)->owner.coordinator_after_event();
        },
        [](void *opaque) noexcept {
          return static_cast<MailboxState *>(opaque)
              ->owner.coordinator_drained_after_close();
        },
        [](void *opaque) noexcept {
          auto &state = *static_cast<MailboxState *>(opaque);
          state.close_outbound();
          state.lifecycle = Gemma4MultiRequestLifecycle::Stopped;
          state.owner.publish_snapshot_freeze_locked();
        }};
  }

  std::optional<std::pair<std::size_t, PhysicalRoundStorage *>>
  try_acquire_physical_storage() noexcept {
    auto acquired = physical_storage.try_acquire();
    if (!acquired)
      return std::nullopt;
    auto *storage = acquired->second;
    if (storage->checked_out || !storage->members.empty())
      process_fatal_invariant("dense Gemma 4 physical descriptor reuse");
    storage->checked_out = true;
    return acquired;
  }

  void release_physical_storage(std::size_t index,
                                PhysicalRoundStorage *storage) noexcept {
    if (!storage || !storage->checked_out)
      process_fatal_invariant("dense Gemma 4 physical descriptor release");
    physical_storage.release(index, storage);
  }
};

// Release every unpublished provisional authority unless one coordinator
// publication takes ownership.
struct Gemma4MultiRequestService::AdmissionPreparation {
  explicit AdmissionPreparation(Gemma4MultiRequestService &owner)
      : owner(owner) {}
  ~AdmissionPreparation() {
    if (!coordinator_owned)
      owner.release_unpublished_authority(*this);
  }
  void mark_coordinator_owned() noexcept { coordinator_owned = true; }

  Gemma4MultiRequestService &owner;
  std::vector<std::unique_ptr<Request>> staged_requests;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests;
  std::set<std::uint64_t> used_request_ids;
  std::vector<Gemma4MultiRequestHandle> handles;
  std::list<std::uint64_t> pending;
  std::size_t batch_kv_pages = 0;
  std::vector<BoundedServiceCoordinator::PendingReservation>
      pending_reservations;
  bool coordinator_owned = false;
};

Gemma4MultiRequestService::Gemma4MultiRequestService(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    std::shared_ptr<CpuLayeredKvPageManager> page_manager,
    Gemma4MultiRequestLimits limits, int prefill_chunk_tokens, Clock clock,
    std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend,
    std::shared_ptr<VulkanRuntime> gpu_kv_runtime, int gpu_kv_tokens_per_page
#endif
    )
    : model_(std::move(model)), page_manager_(std::move(page_manager)),
#ifdef VULFORMER_ENABLE_VULKAN
      gpu_kv_runtime_(std::move(gpu_kv_runtime)),
      gpu_kv_tokens_per_page_(gpu_kv_tokens_per_page),
#endif
      limits_(limits), prefill_chunk_tokens_(prefill_chunk_tokens),
      clock_(std::move(clock))
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      vulkan_backend_(std::move(vulkan_backend))
#endif
{
  bool cpu_math = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !vulkan_backend_;
#endif
  limits_.validate(cpu_math);
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    vulkan_route_targets_.emplace(limits_.max_active_requests);
#endif
  const bool valid_kv_owner =
#ifdef VULFORMER_ENABLE_VULKAN
      static_cast<bool>(page_manager_) != static_cast<bool>(gpu_kv_runtime_);
#else
      static_cast<bool>(page_manager_);
#endif
  if (!model_ || !valid_kv_owner || prefill_chunk_tokens_ <= 0 || !clock_)
    throw std::runtime_error("invalid Gemma 4 multi-request service input");
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_ &&
      (vulkan_backend_->profile()->lifetime_owner().get() != model_.get() ||
       vulkan_backend_->profile()->model_instance() !=
           model_->identity().model_instance))
    throw std::invalid_argument("Gemma 4 Vulkan package authority mismatch");
#endif
  const auto &config = model_->config();
  if (static_cast<std::size_t>(prefill_chunk_tokens_) > limits_.max_packed_rows)
    throw std::runtime_error("Gemma 4 packed workspace is too small");
  if (page_manager_ && (page_manager_->n_layers() !=
                            static_cast<int>(config.kv_storage_layer_count()) ||
                        page_manager_->key_dim() !=
                            static_cast<int>(config.physical_key_row_width) ||
                        page_manager_->value_dim() !=
                            static_cast<int>(config.physical_value_row_width)))
    throw std::runtime_error("Gemma 4 multi-request model/KV mismatch");
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    if (!vulkan_backend_ || gpu_kv_tokens_per_page_ <= 0 ||
        vulkan_backend_->selected_runtime() != gpu_kv_runtime_)
      throw std::invalid_argument(
          "Gemma 4 GPU KV runtime does not match backend");
    gpu_request_capacity_baseline_.emplace(
        vulkan_backend_->request_heap_capacity_baseline());
    const auto maximum = cached_token_capacity_requirement(
        config.maximum_sequence_length, 1,
        static_cast<std::size_t>(gpu_kv_tokens_per_page_));
    const auto total =
        checked::try_multiply(maximum.pages, limits_.max_active_requests);
    const auto max_int =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (!total || maximum.pages > max_int || total.value() > max_int ||
        config.maximum_sequence_length > max_int)
      throw std::overflow_error("Gemma 4 GPU KV capacity is not representable");
    gpu_kv_total_pages_ = static_cast<int>(total.value());
    scheduler_slot_reservations_ =
        std::make_unique<ServingRequestSlotTokenReservations>(
            limits_.max_active_requests,
            static_cast<int>(config.maximum_sequence_length));
  }
#endif
  scheduler_ = std::make_unique<ServingSchedulerCore>(
      PrefillChunkPlannerConfig{prefill_chunk_tokens_},
      scheduler_slot_reservations_
          ? static_cast<ServingTokenReservationAuthority &>(
                *scheduler_slot_reservations_)
          : static_cast<ServingTokenReservationAuthority &>(
                *page_manager_->underlying_manager()));
  scheduler_->reserve_request_capacity(limits_.max_active_requests);
  owns_cpu_runtime_ = !shared_cpu_runtime;
  cpu_runtime_ =
      shared_cpu_runtime
          ? std::move(shared_cpu_runtime)
          : std::make_shared<CpuAsyncExecutionRuntime>(
                CpuAsyncExecutionRuntimeConfig{
                    limits_.worker_count, limits_.max_m17_admitted_groups,
                    limits_.max_m17_external_ready,
                    limits_.max_m17_internal_ready, limits_.max_m17_completions,
                    2, limits_.max_m17_producers});
  const auto runtime_snapshot = cpu_runtime_->snapshot();
  if (runtime_snapshot.lifecycle != CpuAsyncRuntimeLifecycle::Running ||
      runtime_snapshot.worker_count != limits_.worker_count)
    throw std::runtime_error("Gemma 4 shared CPU runtime mismatch");
#ifdef VULFORMER_ENABLE_VULKAN
  const auto producer_requirement =
      checked::try_add(limits_.max_active_requests, std::size_t{1});
  if (vulkan_backend_ &&
      (!producer_requirement ||
       limits_.max_m17_admitted_groups < limits_.max_active_requests ||
       limits_.max_m17_completions < limits_.max_active_requests ||
       limits_.max_m17_producers < producer_requirement.value() ||
       runtime_snapshot.max_admitted_groups < limits_.max_active_requests ||
       runtime_snapshot.external_capacity < limits_.max_m17_external_ready ||
       runtime_snapshot.internal_capacity < limits_.max_m17_internal_ready ||
       runtime_snapshot.completion_capacity < limits_.max_active_requests ||
       runtime_snapshot.producer_capacity < producer_requirement.value()))
    throw std::runtime_error(
        "Gemma 4 Vulkan attention producer capacity is insufficient");
#endif
  physical_executor_ = std::make_shared<Gemma4DensePhysicalExecutor>(
      model_, *cpu_runtime_,
      Gemma4DensePhysicalExecutionLimits{
          limits_.max_batch_members, limits_.max_packed_rows,
          limits_.max_shared_workspace_bytes, limits_.max_m17_external_ready,
          limits_.max_m17_provisional_bytes}
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      vulkan_backend_
#endif
  );
  current_packed_batch_.reserve(limits_.max_active_requests);
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_) {
    staged_unit_starts_.reserve(limits_.max_ready_work);
    deferred_vulkan_origins_ = std::make_unique<DeferredVulkanOriginOwner>(
        limits_.max_active_requests, limits_.max_batch_members);
    deferred_vulkan_candidates_.reserve(limits_.max_active_requests);
    deferred_vulkan_resume_slots_.resize(limits_.max_active_requests);
    for (auto &slot : deferred_vulkan_resume_slots_) {
      slot.members.reserve(limits_.max_batch_members);
      slot.expectations.reserve(limits_.max_batch_members);
      slot.runtimes.reserve(limits_.max_batch_members);
      slot.submissions.reserve(limits_.max_batch_members);
      slot.ready_routes.reserve(limits_.max_batch_members);
      slot.origin_leases.reserve(limits_.max_batch_members);
      slot.reservations.reserve(limits_.max_batch_members);
      slot.completion_applied.reserve(limits_.max_batch_members);
      physical_executor_->prepare_deferred_result(slot.physical);
    }
    observed_vulkan_readiness_ =
        vulkan_backend_->attention_readiness_generation();
  }
#endif
  MailboxState::PhysicalContext physical_context{
      &limits_, physical_executor_.get()
#ifdef VULFORMER_ENABLE_VULKAN
                    ,
      static_cast<bool>(vulkan_backend_)
#endif
  };
  mailbox_ = std::make_unique<MailboxState>(*this, physical_context,
#ifdef VULFORMER_ENABLE_VULKAN
                                            vulkan_backend_ ? 1 : 0
#else
                                            0
#endif
  );
#ifdef VULFORMER_ENABLE_VULKAN
  ProviderProgressNotifier attention_progress;
  if (vulkan_backend_)
    attention_progress = mailbox_->coordinator.provider_progress_notifier(
        0, vulkan_backend_.get(), [](void *opaque) noexcept {
          return static_cast<TransformerVulkanBackend *>(opaque)
              ->attention_readiness_generation()
              .value();
        });
#endif
  mailbox_->coordinator.launch();
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    vulkan_backend_->bind_attention_readiness_signal(attention_progress);
#endif
}

// Expose only the geometry of the unique selected physical KV owner.
std::size_t Gemma4MultiRequestService::kv_tokens_per_page() const noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_)
    return static_cast<std::size_t>(gpu_kv_tokens_per_page_);
#endif
  return static_cast<std::size_t>(page_manager_->tokens_per_page());
}

std::size_t
Gemma4MultiRequestService::active_request_count_locked() const noexcept {
  std::size_t count = 0;
  for (const auto &[id, request] : requests_)
    if (!request->result && request->phase != Gemma4MultiRequestPhase::Pending)
      ++count;
  return count;
}

std::size_t Gemma4MultiRequestService::result_count_locked() const noexcept {
  std::size_t count = 0;
  for (const auto &[id, request] : requests_)
    count += request->result.has_value();
  return count;
}

Gemma4MultiRequestService::~Gemma4MultiRequestService() {
  try {
    shutdown();
  } catch (...) {
    process_fatal_invariant("dense Gemma 4 service destruction");
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    vulkan_backend_->bind_attention_readiness_signal({});
#endif
}

// Start the three fixed outbound executors once; they own no service state
// and return every transition through coordinator settlement.
void Gemma4MultiRequestService::ensure_mailbox_workers_started_locked() {
  if (mailbox_->workers_started)
    return;
  try {
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_)
      mailbox_->primary_source = cpu_runtime_->register_shared_runnable_source(
          limits_.max_active_requests,
          {this, [](void *opaque) noexcept {
             auto &service = *static_cast<Gemma4MultiRequestService *>(opaque);
             return service.worker_main(true);
           }});
    else
#endif
      mailbox_->worker = std::thread([this] { worker_main(false); });
    mailbox_->observation_worker =
        std::thread([this] { observation_worker_main(); });
    mailbox_->workers_started = true;
  } catch (...) {
    mailbox_->close_outbound();
    if (mailbox_->worker.joinable())
      mailbox_->worker.join();
    if (mailbox_->primary_source)
      mailbox_->primary_source.release();
    if (mailbox_->observation_worker.joinable())
      mailbox_->observation_worker.join();
    throw;
  }
}

Gemma4MultiRequestHandle
Gemma4MultiRequestService::submit(Gemma4MultiRequestSubmission submission) {
  try {
    auto handles = submit_batch({std::move(submission)});
    return handles.front();
  } catch (const ServiceCapacityRejection &) {
    record_submission_rejection(true);
    throw;
  } catch (...) {
    record_submission_rejection(false);
    throw;
  }
}

std::vector<Gemma4MultiRequestHandle> Gemma4MultiRequestService::submit_batch(
    std::vector<Gemma4MultiRequestSubmission> submissions) {
  validate_submission_batch(submissions);
  AdmissionPreparation preparation(*this);
  preparation.staged_requests.reserve(submissions.size());
  preparation.handles.reserve(submissions.size());
  preparation.pending_reservations.reserve(submissions.size());
  for (std::size_t index = 0; index < submissions.size(); ++index) {
    auto reservation = mailbox_->coordinator.try_reserve_pending();
    if (!reservation)
      throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                     "Gemma 4 submission capacity exhausted");
    preparation.pending_reservations.push_back(std::move(*reservation));
  }
  const auto runtime_capacity = cpu_runtime_->snapshot();
  if (runtime_capacity.lifecycle != CpuAsyncRuntimeLifecycle::Running)
    throw std::runtime_error("Gemma 4 runtime is not running");
  for (auto &submission : submissions)
    prepare_submission_request(preparation, submission, runtime_capacity);
  finalize_submission_preparation(preparation);
  // Serialize only the backend/publication boundary. Fallible request
  // preparation, including the injected clock, remains outside this mutex;
  // the coordinator's pending rights keep Close failure-atomic.
  std::lock_guard admission_lock(mailbox_->admission_mutex);
  admit_prepared_backend_requests(preparation);
  validate_prepared_admission(preparation);
  publish_prepared_admission(preparation);
  return std::move(preparation.handles);
}

void Gemma4MultiRequestService::validate_submission_batch(
    const std::vector<Gemma4MultiRequestSubmission> &submissions) {
  const bool intrinsically_too_many =
      submissions.empty() ||
      submissions.size() > limits_.max_pending_submissions ||
      submissions.size() > limits_.max_completed_results;
  struct Context {
    Gemma4MultiRequestService *service;
    std::size_t count;
    bool intrinsically_too_many;
  } context{this, submissions.size(), intrinsically_too_many};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        if (!context.count)
          throw std::invalid_argument("empty Gemma 4 submission batch");
        if (service.mailbox_->lifecycle ==
                Gemma4MultiRequestLifecycle::Stopping ||
            service.mailbox_->lifecycle == Gemma4MultiRequestLifecycle::Stopped)
          throw std::runtime_error("Gemma 4 service is stopped");
        const bool transient =
            !context.intrinsically_too_many &&
            (service.pending_.size() >
                 service.limits_.max_pending_submissions - context.count ||
             service.requests_.size() >
                 service.limits_.max_completed_results - context.count);
        if (context.intrinsically_too_many || transient)
          throw ServiceCapacityRejection(
              context.intrinsically_too_many ? ServiceCapacityCause::Permanent
                                             : ServiceCapacityCause::Transient,
              "Gemma 4 submission capacity exhausted");
      },
      &context};
  mailbox_->run_snapshot(call);

  const auto &config = model_->config();
  std::set<std::uint64_t> batch_ids;
  for (const auto &submission : submissions) {
    if (!submission.request_id.is_valid() || submission.prompt.empty() ||
        !submission.tensor_factory ||
        !batch_ids.insert(submission.request_id.raw_id()).second ||
        mailbox_->used_request_id(submission.request_id.raw_id()))
      throw std::invalid_argument("invalid Gemma 4 submission");
    submission.generation.validate();
    const std::size_t decode = submission.generation.max_new_tokens - 1;
    if (decode > config.maximum_sequence_length ||
        submission.prompt.size() > config.maximum_sequence_length - decode ||
        submission.generation.vocabulary_size != config.vocabulary_size)
      throw std::invalid_argument("invalid Gemma 4 submission shape");
    const auto required_pages =
        cached_token_capacity_requirement(submission.prompt.size(),
                                          submission.generation.max_new_tokens,
                                          kv_tokens_per_page())
            .pages;
    const auto maximum_request_pages =
#ifdef VULFORMER_ENABLE_VULKAN
        gpu_kv_runtime_ ? static_cast<std::size_t>(gpu_kv_total_pages_) /
                              limits_.max_active_requests
                        :
#endif
                        static_cast<std::size_t>(
                            page_manager_->maximum_request_page_count());
    if (required_pages > maximum_request_pages)
      throw ServiceCapacityRejection(
          ServiceCapacityCause::Permanent,
          service_capacity_diagnostic("Gemma 4 request", required_pages,
                                      maximum_request_pages,
                                      "selected KV page/slot authority"));
    const auto maximum_step_rows =
        std::min(submission.prompt.size(),
                 static_cast<std::size_t>(prefill_chunk_tokens_));
    const auto conversion_bytes =
        gemma4_dense_conversion_scratch_bytes(*model_, maximum_step_rows);
    if (conversion_bytes > limits_.max_request_conversion_scratch_bytes)
      throw ServiceCapacityRejection(
          ServiceCapacityCause::Permanent,
          service_capacity_diagnostic(
              "Gemma 4 request conversion scratch", conversion_bytes,
              limits_.max_request_conversion_scratch_bytes,
              "CPU activation conversion authority"));
    for (const auto token : submission.prompt)
      if (token < 0 ||
          static_cast<std::size_t>(token) >= config.vocabulary_size)
        throw std::invalid_argument("invalid Gemma 4 prompt token");
  }
}

void Gemma4MultiRequestService::record_submission_rejection(bool capacity) {
  struct Context {
    Gemma4MultiRequestService *service;
    bool capacity;
  } context{this, capacity};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        ++context.service->counters_.submission_attempts;
        ++context.service->counters_.rejected_submissions;
        if (context.capacity)
          ++context.service->counters_.capacity_rejections;
      },
      &context};
  if (!mailbox_->coordinator.stopped())
    if (mailbox_->try_run_snapshot(call))
      return;

  // Cutoff can reject a snapshot while earlier preparation is still failing.
  // Retain that accounting independently of the live coordinator counters;
  // every later freeze includes it without reviving post-cutoff ingress.
  std::lock_guard lock(mailbox_->snapshot_freeze_mutex);
  ++mailbox_->close_submission_rejections;
  ++mailbox_->snapshot_freeze.counters.submission_attempts;
  ++mailbox_->snapshot_freeze.counters.rejected_submissions;
  if (capacity) {
    ++mailbox_->close_capacity_rejections;
    ++mailbox_->snapshot_freeze.counters.capacity_rejections;
  }
}

void Gemma4MultiRequestService::prepare_submission_request(
    AdmissionPreparation &preparation, Gemma4MultiRequestSubmission &submission,
    const CpuAsyncExecutionRuntimeSnapshot &) {
  auto cells = mailbox_->try_reserve_public_cells();
  if (!cells)
    throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                   "Gemma 4 service capacity exhausted");
  auto settlement = mailbox_->coordinator.try_acquire_settlement(
      submission.request_id.raw_id(), 1);
  if (!settlement) {
    mailbox_->abandon_public_cells(cells->first, cells->second);
    throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                   "Gemma 4 service capacity exhausted");
  }
  std::unique_ptr<Request> request;
  try {
    request = std::make_unique<Request>();
    request->submission = std::move(submission);
    request->sampler = RequestSamplerState(
        request->submission.generation.basic_sampling);
    request->handle = {request->submission.request_id, 1};
    request->request_control_index = cells->first;
    request->terminal_cell_index = cells->second;
    request->submitted_at = sample_clock();
    request->generated.reserve(request->submission.generation.max_new_tokens);
    auto kv_config = gemma4_dense_paged_kv_config(
        model_->config(), RequestId{request->handle.request_id.raw_id()},
        static_cast<int>(kv_tokens_per_page()));
#ifdef VULFORMER_ENABLE_VULKAN
    if (gpu_kv_runtime_) {
      kv_config.residency = KvPageResidencyTier::Gpu;
      kv_config.backing = KvPageBackingKind::GpuMemory;
      request->gpu_reservation = std::make_shared<VulkanKvRequestReservation>(
          gpu_kv_runtime_, kv_config,
          gpu_kv_total_pages_ / static_cast<int>(limits_.max_active_requests),
          *gpu_request_capacity_baseline_);
      request->paged = std::make_shared<RequestPagedKvState>(
          request->gpu_reservation, std::move(kv_config));
    } else
#endif
      request->paged = std::make_shared<RequestPagedKvState>(
          page_manager_, std::move(kv_config));
#ifdef VULFORMER_ENABLE_VULKAN
    std::size_t gpu_summary_bytes = 0;
    VulkanBufferAllocationRequirement gpu_summary_requirement;
    if (gpu_kv_runtime_) {
      gpu_summary_bytes = dense_gemma4_gpu_summary_bytes(
          model_->config(), request->submission.prompt.size(),
          request->submission.generation.max_new_tokens, prefill_chunk_tokens_,
          gpu_kv_tokens_per_page_);
      const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                         vk::BufferUsageFlagBits::eTransferDst |
                         vk::BufferUsageFlagBits::eTransferSrc;
      gpu_summary_requirement = gpu_kv_runtime_->buffer_allocation_requirement(
          gpu_summary_bytes, usage);
      const auto workspace_rows =
          std::min(request->submission.prompt.size(),
                   static_cast<std::size_t>(prefill_chunk_tokens_));
      const auto backend_requirements =
          vulkan_backend_->request_allocation_requirements(workspace_rows);
      request->gpu_reservation->bind_complete_request_allocation_requirements(
          gpu_summary_bytes, gpu_summary_requirement, backend_requirements);
    }
#endif
    const auto cached = cached_token_capacity_requirement(
        request->submission.prompt.size(),
        request->submission.generation.max_new_tokens, kv_tokens_per_page());
    request->planned_kv_pages = cached.pages;
    const auto batch_pages =
        checked::try_add(preparation.batch_kv_pages, cached.pages);
    if (!batch_pages)
      throw std::overflow_error("Gemma 4 KV page admission overflows");
    preparation.batch_kv_pages = batch_pages.value();
    const auto cached_tokens = checked::try_narrow<int>(cached.tokens);
    if (!cached_tokens)
      throw ServiceCapacityRejection(
          ServiceCapacityCause::Permanent,
          "Gemma 4 cached-token capacity is not representable");
    const auto kv_reservation =
        request->paged->reserve_token_capacity(cached_tokens.value());
    if (!kv_reservation.ok) {
      if (kv_reservation.failure_reason ==
          KvPageReservationFailureReason::PermanentCapacityExceeded)
        throw ServiceCapacityRejection(
            ServiceCapacityCause::Permanent,
            "Gemma 4 physical KV capacity exhausted");
      if (kv_reservation.failure_reason ==
          KvPageReservationFailureReason::TransientCapacityExceeded) {
        const auto available =
            checked::try_narrow<std::size_t>(kv_reservation.free_pages);
        if (!available)
          process_fatal_invariant("dense Gemma 4 KV reservation availability");
        throw ServiceCapacityRejection(
            ServiceCapacityCause::Transient,
            service_capacity_diagnostic(
                "Gemma 4 request", cached.pages, available.value(),
                "currently available selected KV page/slot authority"));
      }
      throw std::runtime_error("Gemma 4 pre-admission KV reservation failed: " +
                               kv_reservation.message);
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (gpu_kv_runtime_) {
      const auto attention_status =
          request->gpu_reservation->reserve_attention_workspace(
              gpu_summary_bytes, gpu_summary_requirement);
      if (attention_status != VulkanRequestCapacityReservationStatus::Reserved)
        throw ServiceCapacityRejection(
            attention_status == VulkanRequestCapacityReservationStatus::
                                    PermanentCapacityExceeded
                ? ServiceCapacityCause::Permanent
                : ServiceCapacityCause::Transient,
            "selected GPU heap cannot retain Gemma 4 KV and attention "
            "workspace");
    }
#endif
    const ServingRequestSpec spec{
        RequestId{request->handle.request_id.raw_id()},
        static_cast<int>(request->submission.prompt.size()),
        static_cast<int>(request->submission.generation.max_new_tokens - 1),
        static_cast<int>(model_->config().layer_count),
        model_->identity().model_instance,
        ServingUnitSequenceKind::CanonicalModel,
        ServingKvReleaseOwner::RequestState,
        ServingCompletionControl::ExternallyFinalized};
    request->scheduler_submission.emplace(
        scheduler_->prepare_submit_batch(std::span(&spec, 1)));
    request->settlement_reservation.emplace(std::move(*settlement));
    preparation.staged_requests.push_back(std::move(request));
  } catch (...) {
    if (request && request->settlement_reservation)
      request->settlement_reservation->retire();
    else
      settlement->retire();
    mailbox_->abandon_public_cells(cells->first, cells->second);
    throw;
  }
}

void Gemma4MultiRequestService::finalize_submission_preparation(
    AdmissionPreparation &preparation) {
  preparation.handles.reserve(preparation.staged_requests.size());
  for (auto &request : preparation.staged_requests) {
    preparation.handles.push_back(request->handle);
    preparation.pending.push_back(request->handle.request_id.raw_id());
    preparation.used_request_ids.insert(request->handle.request_id.raw_id());
    preparation.requests.emplace(request->handle.request_id.raw_id(),
                                 std::move(request));
  }
}

void Gemma4MultiRequestService::admit_prepared_backend_requests(
    AdmissionPreparation &preparation) {
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    for (const auto handle : preparation.handles) {
      auto &request = *preparation.requests.at(handle.request_id.raw_id());
      const auto workspace_rows =
          std::min(request.submission.prompt.size(),
                   static_cast<std::size_t>(prefill_chunk_tokens_));
      try {
        request.vulkan_submission = vulkan_backend_->admit_request(
            handle.request_id, handle.request_epoch, workspace_rows);
        request.vulkan_admitted = true;
        if (!generation_needs_full_logits(request.submission.generation, /*step=*/1) &&
            generation_has_sampling_transforms(request.submission.generation))
          vulkan_backend_->configure_request_sampling(
              handle.request_id, handle.request_epoch, request.sampler,
              request.submission.generation.suppressed_token_ids);
      } catch (const std::length_error &) {
        const auto status =
            request.gpu_reservation
                ? request.gpu_reservation->classify_failed_request_allocation()
                : VulkanRequestCapacityReservationStatus::
                      TransientCapacityExceeded;
        throw ServiceCapacityRejection(
            status == VulkanRequestCapacityReservationStatus::
                          PermanentCapacityExceeded
                ? ServiceCapacityCause::Permanent
                : ServiceCapacityCause::Transient,
            "Gemma 4 service capacity exhausted");
      }
    }
#else
  (void)preparation;
#endif
}

void Gemma4MultiRequestService::release_unpublished_authority(
    AdmissionPreparation &preparation) noexcept {
  // The request objects own KV and detached scheduler state directly; only
  // externally reserved cells, settlement rights, and backend slots need an
  // explicit unpublished release here.
  const auto release = [&](std::unique_ptr<Request> &request) {
    if (!request)
      return;
#ifdef VULFORMER_ENABLE_VULKAN
    if (request->vulkan_admitted) {
      vulkan_backend_->release_request(request->handle.request_id,
                                       request->handle.request_epoch);
      request->vulkan_admitted = false;
    }
#endif
    if (request->settlement_reservation)
      request->settlement_reservation->retire();
    mailbox_->abandon_public_cells(request->request_control_index,
                                   request->terminal_cell_index);
  };
  for (auto &request : preparation.staged_requests)
    release(request);
  for (auto &[_, request] : preparation.requests)
    release(request);
  // Keep Close gated until every unpublished request has released its KV.
  preparation.staged_requests.clear();
  preparation.requests.clear();
  for (auto &reservation : preparation.pending_reservations)
    if (reservation)
      reservation.abandon();
}

void Gemma4MultiRequestService::validate_prepared_admission(
    AdmissionPreparation &preparation) {
  for (const auto &[identity, _] : preparation.requests)
    if (used_request_ids_.contains(identity))
      throw std::invalid_argument("invalid Gemma 4 submission");
  struct Context {
    Gemma4MultiRequestService *service;
    const std::map<std::uint64_t, std::unique_ptr<Request>> *requests;
    std::size_t batch_kv_pages;
  } context{this, &preparation.requests, preparation.batch_kv_pages};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        if (service.mailbox_->lifecycle ==
                Gemma4MultiRequestLifecycle::Stopping ||
            service.mailbox_->lifecycle == Gemma4MultiRequestLifecycle::Stopped)
          throw std::runtime_error("Gemma 4 service is stopped");
        if (service.pending_.size() > service.limits_.max_pending_submissions -
                                          context.requests->size() ||
            service.requests_.size() > service.limits_.max_completed_results -
                                           context.requests->size())
          throw ServiceCapacityRejection(
              ServiceCapacityCause::Transient,
              "Gemma 4 submission capacity changed during preparation");
        for (const auto &[identity, _] : *context.requests)
          if (service.requests_.count(identity))
            throw std::invalid_argument("invalid Gemma 4 submission");
#ifdef VULFORMER_ENABLE_VULKAN
        if (service.gpu_kv_runtime_) {
          const auto total =
              static_cast<std::size_t>(service.gpu_kv_total_pages_);
          if (context.batch_kv_pages > total ||
              service.planned_kv_pages_ > total - context.batch_kv_pages)
            throw ServiceCapacityRejection(
                context.batch_kv_pages > total
                    ? ServiceCapacityCause::Permanent
                    : ServiceCapacityCause::Transient,
                "Gemma 4 physical GPU KV capacity exhausted");
        }
#endif
      },
      &context};
  mailbox_->run_pending_precommit(preparation.pending_reservations.front(),
                                  call);
}

void Gemma4MultiRequestService::publish_prepared_admission(
    AdmissionPreparation &preparation) {
  struct Context {
    Gemma4MultiRequestService *service;
    AdmissionPreparation *preparation;
  } context{this, &preparation};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        auto &preparation = *context.preparation;
        // Transfer the already allocated identity nodes only inside the final
        // no-fail coordinator publication.
        service.used_request_ids_.merge(preparation.used_request_ids);
        if (!preparation.used_request_ids.empty())
          process_fatal_invariant("Gemma 4 request identity publication");
        for (auto &[_, request] : preparation.requests) {
          auto &control =
              *service.mailbox_
                   ->request_controls[request->request_control_index];
          auto &terminal =
              *service.mailbox_->terminal_cells[request->terminal_cell_index];
          control.request_id.store(request->handle.request_id.raw_id(),
                                   std::memory_order_relaxed);
          control.request_epoch.store(request->handle.request_epoch,
                                      std::memory_order_relaxed);
          {
            std::lock_guard lock(terminal.mutex);
            terminal.handle = request->handle;
          }
#ifdef VULFORMER_ENABLE_VULKAN
          if (service.vulkan_backend_)
            service.vulkan_route_targets_->bind(request->vulkan_submission,
                                                request.get());
#endif
          service.mailbox_->begin_execution_control(control);
          control.ingress.store(
              MailboxState::RequestControlCell::IngressState::Live,
              std::memory_order_release);
        }
        const auto count = preparation.requests.size();
        service.requests_.merge(preparation.requests);
        if (!preparation.requests.empty())
          process_fatal_invariant("Gemma 4 admission ownership transfer");
        service.planned_kv_pages_ += preparation.batch_kv_pages;
        service.planned_kv_slots_ += count;
        service.accepted_authorities_.fetch_add(count,
                                                std::memory_order_release);
        service.pending_.splice(service.pending_.end(), preparation.pending);
        service.counters_.submission_attempts += count;
        service.counters_.queue_high_water = std::max<std::uint64_t>(
            service.counters_.queue_high_water, service.pending_.size());
        service.mailbox_->pending_requests += count;
        service.mailbox_->publish_local_ready();
      },
      &context};
  std::uint64_t sequence = 0;
  mailbox_->coordinator.publish_pending_batch(
      preparation.pending_reservations,
      {MailboxState::CoordinatorCall::execute, &call}, sequence);
  call.wait();
  preparation.mark_coordinator_owned();
}

void Gemma4MultiRequestService::start() {
  std::lock_guard admission_lock(mailbox_->admission_mutex);
  std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
  ensure_mailbox_workers_started_locked();
  struct Context {
    Gemma4MultiRequestService *service;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &service = *static_cast<Context *>(opaque)->service;
        if (service.mailbox_->lifecycle != Gemma4MultiRequestLifecycle::Created)
          throw std::runtime_error("Gemma 4 service already started");
        service.mailbox_->lifecycle = Gemma4MultiRequestLifecycle::Running;
        service.mailbox_->publish_local_ready();
      },
      &context};
  mailbox_->run_start(call);
}

void Gemma4MultiRequestService::admit_pending_locked(
    std::chrono::steady_clock::time_point admitted_at) {
  while (!pending_.empty() &&
         active_request_count_locked() < limits_.max_active_requests) {
    const auto id = pending_.front();
    auto &admitted = *requests_.at(id);
    const auto decode = admitted.submission.generation.max_new_tokens - 1;
    counters_.total_queue_latency += admitted_at - admitted.submitted_at;
    (void)decode;
    if (!admitted.scheduler_submission)
      process_fatal_invariant("Gemma 4 detached scheduler submission");
    scheduler_->commit_prepared_submit_batch(
        std::move(*admitted.scheduler_submission));
    admitted.scheduler_submission.reset();
    admitted.scheduler_submitted = true;
    const auto epoch = scheduler_->request_state(RequestId{id}).request_epoch;
    admitted.handle = {ModelExecutionRequestId{id}, epoch};
    admitted.phase = Gemma4MultiRequestPhase::Prefill;
    pending_.pop_front();
    if (!mailbox_->pending_requests)
      process_fatal_invariant("Gemma 4 pending accounting");
    --mailbox_->pending_requests;
    ++mailbox_->executing_requests;
    ++counters_.admissions;
    counters_.active_high_water = std::max<std::uint64_t>(
        counters_.active_high_water, active_request_count_locked());
  }
}

void Gemma4MultiRequestService::publish_pending_locked(Request &request) {
  if (!request.runtime || !request.unit || !request.plan ||
      !request.runtime->has_pending_operation())
    throw std::runtime_error("Gemma 4 publication state is incomplete");
  if (scheduler_->cpu_runnable_queue_size() >=
      static_cast<int>(limits_.max_ready_work))
    return;
  const auto pending = request.runtime->get_pending_operation();
  request.operation = scheduler_->publish_current_unit_operation(
      *request.unit, pending, ServingExecutionDomain::Cpu);
  request.phase = Gemma4MultiRequestPhase::OperationReady;
  coordinator_arm_request(request);
}

std::optional<Gemma4MultiRequestService::PlanningClaim>
Gemma4MultiRequestService::claim_planning_coordinator(
    std::chrono::steady_clock::time_point claimed_at, bool &unit_polled) {
  unit_polled = false;
#ifdef VULFORMER_ENABLE_VULKAN
  if (direct_compiled_decode_probe_priority_ ||
      direct_compiled_decode_probe_waiting_)
    return std::nullopt;
#endif
  if (scheduler_->cpu_runnable_queue_size() >=
      static_cast<int>(limits_.max_ready_work))
    return std::nullopt;
  ServingUnitStartPollResult polled;
#ifdef VULFORMER_ENABLE_VULKAN
  if (!staged_unit_starts_.empty()) {
    polled.status = ServingSchedulerPollStatus::UnitStartReady;
    polled.unit_start = staged_unit_starts_.front();
    staged_unit_starts_.erase(staged_unit_starts_.begin());
  } else
#endif
  {
    polled = scheduler_->poll_next_unit_start();
  }
  if (polled.status != ServingSchedulerPollStatus::UnitStartReady)
    return std::nullopt;
  unit_polled = true;
  auto &request = *requests_.at(polled.unit_start->request.value);
  if (request.planning_in_flight || request.unit ||
      static_cast<bool>(request.plan) != static_cast<bool>(request.runtime))
    process_fatal_invariant("Gemma 4 planning claim state");
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_ &&
      polled.unit_start->job_kind == ServingJobKind::DecodeStep &&
      request.direct_probe_miss_token !=
          polled.unit_start->logical_token_begin) {
    request.direct_probe_miss_token = polled.unit_start->logical_token_begin;
    request.direct_probe_miss_reason =
        vulkan_backend_->has_compiled_decode_program()
            ? CompiledDecodeProbeMissReason::OrdinaryPlanningBeforeProbe
            : CompiledDecodeProbeMissReason::NoCompiledProgram;
    request.direct_probe_attempted = false;
    request.direct_probe_expected_members = 0;
    request.direct_probe_ready_members = 0;
  }
#endif
  request.unit = *polled.unit_start;
  if (request.plan) {
    request.unit_started_at = claimed_at;
    if (request.scheduler_plan)
      publish_prepared_semantic_unit(request);
    else {
      request.plan->semantic_program().start_current_unit(*request.runtime);
      publish_pending_locked(request);
    }
    return std::nullopt;
  }
  request.planning_in_flight = true;
  ++planning_requests_;
  std::span<const std::int64_t> prompt_tokens;
  std::int64_t decode_token = 0;
  const bool prefill = request.unit->job_kind == ServingJobKind::PrefillChunk;
  if (prefill) {
    const auto begin =
        static_cast<std::size_t>(request.unit->logical_token_begin);
    const auto count = static_cast<std::size_t>(request.unit->token_count);
    prompt_tokens = std::span(request.submission.prompt).subspan(begin, count);
  } else {
    if (!request.decode_token)
      process_fatal_invariant("Gemma 4 decode token is missing");
    decode_token = *request.decode_token;
  }
  ++active_external_phases_;
  return PlanningClaim{request.handle,
                       *request.unit,
                       prompt_tokens,
                       decode_token,
                       prefill,
                       request.paged->committed_tokens(),
                       request.submission.tensor_factory,
                       model_,
                       request.paged,
#ifdef VULFORMER_ENABLE_VULKAN
                       request.gpu_reservation,
#endif
                       claimed_at,
                       &*request.settlement_reservation};
}

Gemma4MultiRequestService::PlanningOutcome
Gemma4MultiRequestService::execute_planning(PlanningClaim claim) {
  claim.authority.consume();
  std::array<std::int64_t, 1> decode{claim.decode_token};
  const auto tokens = claim.prefill ? claim.prompt_tokens
                                    : std::span<const std::int64_t>(decode);
  auto tensors = claim.tensor_factory(static_cast<int>(tokens.size()),
                                      claim.committed_tokens);
  std::vector<std::int64_t> owned_tokens(tokens.begin(), tokens.end());
#ifdef VULFORMER_ENABLE_VULKAN
  // Physical GPU compilation needs the full semantic schedule for either KV
  // placement. CPU-only execution keeps its existing incremental preparation.
  const bool prepare_completed_decode = static_cast<bool>(vulkan_backend_);
#else
  const bool prepare_completed_decode = false;
#endif
  auto plan = std::make_shared<Gemma4CachedModelExecutionPlan>(
      claim.model, claim.paged, claim.handle.request_id,
      std::move(owned_tokens), std::move(tensors)
#ifdef VULFORMER_ENABLE_VULKAN
                                   ,
      std::move(claim.gpu_reservation)
#endif
  );
  auto runtime = plan->take_request_progression();
  std::vector<PendingModelOperation> pending_operations;
  ServingPreparedCpuRequestPlan scheduler_plan_storage;
  if (prepare_completed_decode) {
    pending_operations =
        plan->semantic_program().prepare_first_operations(*runtime);
    scheduler_plan_storage = ServingPreparedCpuRequestPlan::reserve_storage(
        pending_operations.size());
  }
  return {claim.handle,
          claim.unit,
          std::move(plan),
          std::move(runtime),
          std::move(pending_operations),
          std::move(scheduler_plan_storage),
          claim.started_at,
          claim.reservation};
}

void Gemma4MultiRequestService::settle_planning(PlanningOutcome outcome) {
  struct Context {
    Gemma4MultiRequestService *service;
    PlanningOutcome outcome;
  } context{this, std::move(outcome)};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->settle_planning_coordinator(
            std::move(context.outcome));
      },
      &context};
  mailbox_->run_settlement(*context.outcome.reservation, call);
}

void Gemma4MultiRequestService::settle_planning_coordinator(
    PlanningOutcome outcome) noexcept {
  outcome.authority.consume();
  auto *request = find_locked(outcome.handle);
  if (!request || !request->planning_in_flight || !request->unit ||
      request->unit->job != outcome.unit.job ||
      request->unit->request != outcome.unit.request ||
      request->unit->request_epoch != outcome.unit.request_epoch ||
      request->unit->unit_identity != outcome.unit.unit_identity ||
      request->plan || request->runtime || request->scheduler_plan ||
      !active_external_phases_ || !planning_requests_)
    process_fatal_invariant("Gemma 4 planning settlement");
  --active_external_phases_;
  --planning_requests_;
  request->planning_in_flight = false;
  request->unit_started_at = outcome.started_at;
  request->plan = std::move(outcome.plan);
  request->runtime = std::move(outcome.runtime);
  if (!outcome.pending_operations.empty())
    request->scheduler_plan.emplace(
        scheduler_->prepare_started_cpu_request_plan(
            *request->unit, outcome.pending_operations,
            std::move(outcome.scheduler_plan_storage)));
  ++counters_.kv_reservation_events;
  counters_.kv_peak_reserved_pages = std::max<std::uint64_t>(
      counters_.kv_peak_reserved_pages,
#ifdef VULFORMER_ENABLE_VULKAN
      gpu_kv_runtime_ ? planned_kv_pages_ :
#endif
                      static_cast<std::size_t>(page_manager_->used_pages()));
  if (request->scheduler_plan)
    publish_prepared_semantic_unit(*request);
  else {
    request->plan->semantic_program().start_current_unit(*request->runtime);
    publish_pending_locked(*request);
  }
}

void Gemma4MultiRequestService::publish_prepared_semantic_unit(
    Request &request) noexcept {
  if (!request.plan || !request.runtime || !request.scheduler_plan ||
      request.operation)
    process_fatal_invariant("Gemma 4 prepared publication state");
  request.plan->semantic_program().start_current_unit(*request.runtime);
  const auto pending = request.runtime->get_pending_operation();
  const auto claimed =
      scheduler_->publish_prepared_cpu_unit(*request.scheduler_plan);
  if (!claimed.unit || !claimed.operation ||
      claimed.unit->unit_identity != pending.unit_identity ||
      claimed.operation->model_operation != pending.sequence ||
      (request.unit && request.unit->job != claimed.unit->job))
    process_fatal_invariant("Gemma 4 prepared publication identity");
  request.unit = *claimed.unit;
  request.operation = *claimed.operation;
  request.phase = Gemma4MultiRequestPhase::OperationReady;
  coordinator_arm_request(request);
}

void Gemma4MultiRequestService::settle_unit_locked(
    Request &request, std::chrono::steady_clock::time_point settled_at,
    std::optional<std::int64_t> selected_token) {
  if (!request.runtime || !request.unit || !request.plan)
    throw std::runtime_error("Gemma 4 settlement state is incomplete");
  if (request.runtime->has_pending_operation()) {
    publish_pending_locked(request);
    return;
  }
  const bool prefill = request.unit->job_kind == ServingJobKind::PrefillChunk;
  const auto unit_token_count = request.unit->token_count;
  const auto job_kind = request.unit->job_kind;
  const int logical_token_begin = request.unit->logical_token_begin;
  const bool terminal =
      request.runtime->state() == ModelExecutionRequestRuntimeState::Terminal;
  TensorHandle logits;
  if (terminal) {
    auto result = request.runtime->take_terminal_result();
    logits = std::move(result).take_output();
    request.plan->validate_commit_preflight();
  }
  counters_.total_unit_latency += settled_at - request.unit_started_at;
  if (!terminal) {
    scheduler_->complete_current_unit(*request.unit);
    request.unit.reset();
    if (request.scheduler_plan) {
      // The coordinator cannot call the user-reentrant clock. The next
      // physical claim already samples it outside serialized ownership.
      request.unit_start_awaits_claim_clock = true;
      publish_prepared_semantic_unit(request);
    }
    return;
  }
  request.plan->commit_prevalidated();
  ++counters_.kv_commit_events;
  counters_.kv_committed_tokens += static_cast<std::uint64_t>(unit_token_count);
  if (prefill)
    ++request.prefill_jobs, ++counters_.prefill_jobs;
  else
    ++request.decode_jobs, ++counters_.decode_jobs;
  if (request.cancellation_requested) {
    scheduler_->complete_current_unit(*request.unit);
    request.unit.reset();
    const auto id = RequestId{request.submission.request_id.raw_id()};
    if (scheduler_->has_active_request(id))
      scheduler_->cancel(id);
    finish_locked(
        request,
        {request.handle, std::nullopt, true, std::move(request.generated)},
        settled_at);
    return;
  }
  const bool sample =
      !prefill || request.paged->committed_tokens() ==
                      static_cast<int>(request.submission.prompt.size());
  if (!sample) {
    if (selected_token)
      process_fatal_invariant("nonfinal Gemma4 chunk returned a sampled token");
    scheduler_->complete_current_unit(*request.unit);
    request.unit.reset();
    request.plan.reset();
    request.runtime.reset();
    request.scheduler_plan.reset();
#ifdef VULFORMER_ENABLE_VULKAN
    request.decode_layers.clear();
#endif
    return;
  }
  (void)job_kind;
  (void)logical_token_begin;
#ifdef VULFORMER_ENABLE_VULKAN
  if (selected_token) {
    settle_selected_token_locked(request, *selected_token, settled_at);
    return;
  }
#endif
  request.sampling_logits = std::move(logits);
  request.external_completed_at = settled_at;
  request.external_stage = Request::ExternalStage::SamplingReady;
  coordinator_arm_request(request);
}

// Accept randomness only after the caller's cancellation/terminal decision,
// then expose the token through the existing progress/continuation boundary.
void Gemma4MultiRequestService::coordinator_apply_sampled_token(
    Request &request, bool prescribed) {
  request.sampler.accept_selection(request.generated.size(), prescribed);
  request.generated.push_back(request.sampled_token);
  ++counters_.generated_tokens;
  if (mailbox_->progress_callback.load(std::memory_order_acquire)) {
    request.external_stage = Request::ExternalStage::ProgressReady;
    coordinator_arm_request(request);
  } else {
    apply_sampled_continuation(request);
  }
}

#ifdef VULFORMER_ENABLE_VULKAN
// Preview at the existing first-layer/direct entrance; backend preparation
// only copies data and cannot accept a token or advance this request's RNG.
void Gemma4MultiRequestService::prepare_gpu_sampling_draw(
    Request &request, int logical_begin) {
  if (!vulkan_backend_ ||
      generation_needs_full_logits(request.submission.generation, request.generated.size()) ||
      !generation_has_sampling_transforms(request.submission.generation))
    return;
  vulkan_backend_->prepare_request_sampling_draw(
      request.handle.request_id, request.handle.request_epoch, logical_begin,
      request.sampler.prepare_selection(request.generated.size(), false));
}

// Complete the semantic tail once, then use the ordinary final-unit KV/token
// settlement for both GPU-selected and full-logit CPU members of this graph.
void Gemma4MultiRequestService::settle_aggregate_decode_locked(
    Request &request, std::optional<std::int64_t> selected_token,
    std::chrono::steady_clock::time_point settled_at) {
  if (!request.runtime || !request.unit || !request.plan ||
      !request.scheduler_plan || request.operation ||
      request.unit->job_kind != ServingJobKind::DecodeStep)
    process_fatal_invariant("dense Gemma 4 compiled decode state");
  request.plan->semantic_program().complete_prevalidated_program_tail(
      *request.runtime);
  request.unit = scheduler_->advance_compiled_evaluation_to_final_unit(
      *request.scheduler_plan, *request.unit);
  if (!request.runtime->has_terminal_result())
    process_fatal_invariant("dense Gemma 4 compiled decode result");
  (void)coordinator_observe_cancellation(request);
  settle_unit_locked(request, settled_at, selected_token);
}

// GPU result data enters the same terminal arbitration and publication owner
// as the CPU sampler. The caller has already committed this traversal's KV.
void Gemma4MultiRequestService::settle_selected_token_locked(
    Request &request, std::int64_t selected_token,
    std::chrono::steady_clock::time_point settled_at,
    bool direct_scheduler_completion) {
  if (generation_needs_full_logits(request.submission.generation, request.generated.size()))
    process_fatal_invariant("GPU token supplied to a full-logit consumer");
  request.external_completed_at = settled_at;
  request.sampled_token = selected_token;
  request.sampled_eos =
      request.submission.generation.eos_token_ids.count(selected_token) != 0;
  request.sampled_maximum = request.generated.size() + 1 ==
                            request.submission.generation.max_new_tokens;
  if ((request.sampled_eos || request.sampled_maximum) &&
      !coordinator_claim_terminal_success(request)) {
    finish_locked(
        request,
        {request.handle, std::nullopt, true, std::move(request.generated)},
        settled_at);
    return;
  }
  if (test_only_sampling_capture_enabled_ &&
      test_only_sampling_observation_count_ <
          test_only_sampling_observations_.size()) {
    auto &observation = test_only_sampling_observations_
        [test_only_sampling_observation_count_++];
    observation.handle = request.handle;
    observation.job_kind = request.unit->job_kind;
    observation.logical_token_begin = request.unit->logical_token_begin;
    observation.committed_kv_tokens = request.paged->committed_tokens();
  }
  if (direct_scheduler_completion)
    request.sampled_direct_scheduler_completion_pending = true;
  coordinator_apply_sampled_token(request, false);
}
#endif

void Gemma4MultiRequestService::finish_locked(
    Request &request, Gemma4MultiRequestResult result,
    std::chrono::steady_clock::time_point finished_at) {
  mailbox_->finish_execution_control(request.request_control_index);
  const auto id = request.submission.request_id.raw_id();
  if (result.cancelled && scheduler_->has_active_request(RequestId{id}) &&
      !scheduler_->cancel(RequestId{id}))
    process_fatal_invariant("dense Gemma 4 terminal scheduler cancellation");
  if (request.progress_blocked) {
    request.progress_blocked = false;
    if (!blocked_progress_)
      process_fatal_invariant("dense Gemma 4 blocked progress accounting");
    --blocked_progress_;
  }
  if (scheduler_->has_terminal_request(RequestId{id}))
    (void)scheduler_->take_terminal_request(RequestId{id});
  request.plan.reset();
  request.runtime.reset();
  request.scheduler_plan.reset();
#ifdef VULFORMER_ENABLE_VULKAN
  request.decode_layers.clear();
#endif
  request.unit.reset();
  request.operation.reset();
  request.phase = result.cancelled ? Gemma4MultiRequestPhase::Cancelled
                                   : Gemma4MultiRequestPhase::ResultWaiting;
  counters_.total_request_latency += finished_at - request.submitted_at;
  if (result.generation)
    ++counters_.completed;
  else if (result.cancelled)
    ++counters_.cancelled;
  if (request.result)
    process_fatal_invariant("Gemma 4 duplicate terminal result");
  request.result.emplace(std::move(result));
  terminal_result_authorities_.fetch_add(1, std::memory_order_release);
  request.external_stage =
      mailbox_->completion_callback.load(std::memory_order_acquire)
          ? Request::ExternalStage::CompletionReady
          : Request::ExternalStage::TerminalReady;
  coordinator_arm_request(request);
}

std::chrono::steady_clock::time_point
Gemma4MultiRequestService::sample_clock() {
  {
    std::lock_guard lock(test_only_clock_serialization_mutex_);
    ++test_only_clock_serialization_attempts_;
    test_only_clock_serialization_cv_.notify_all();
  }
  std::unique_lock clock_lock(clock_mutex_);
  {
    std::unique_lock lock(test_only_clock_serialization_mutex_);
    --test_only_clock_serialization_attempts_;
    ++test_only_clock_serialization_holders_;
    test_only_clock_serialization_cv_.notify_all();
    test_only_clock_serialization_cv_.wait(
        lock, [&] { return !test_only_hold_after_clock_serialization_; });
  }
  try {
    const auto sampled = clock_();
    std::lock_guard lock(test_only_clock_serialization_mutex_);
    --test_only_clock_serialization_holders_;
    test_only_clock_serialization_cv_.notify_all();
    return sampled;
  } catch (...) {
    std::lock_guard lock(test_only_clock_serialization_mutex_);
    --test_only_clock_serialization_holders_;
    test_only_clock_serialization_cv_.notify_all();
    throw;
  }
}

namespace {

const void *prepared_identity(const PendingModelOperation &operation) noexcept {
  switch (operation.kind) {
  case OperationKind::Gemma4Embedding:
    return std::get<Gemma4EmbeddingRequest>(operation.payload).prepared.get();
  case OperationKind::Gemma4PleConditioning:
    return std::get<Gemma4PleConditioningRequest>(operation.payload)
        .prepared.get();
  case OperationKind::Gemma4PagedAttentionEnvelope:
    return std::get<Gemma4PagedAttentionEnvelopeRequest>(operation.payload)
        .prepared.get();
  case OperationKind::DenseFfn:
    return std::get<DenseFfnRequest>(operation.payload).prepared.get();
  case OperationKind::Gemma4Ple:
    return std::get<Gemma4PleRequest>(operation.payload).prepared.get();
  case OperationKind::Gemma4Finalization:
    return std::get<Gemma4FinalizationRequest>(operation.payload)
        .prepared.get();
  default:
    return nullptr;
  }
}

} // namespace

std::optional<Gemma4MultiRequestService::PhysicalRoundClaim>
Gemma4MultiRequestService::claim_physical_round() {
  const auto admitted_at = sample_clock();
  struct AdmissionContext {
    Gemma4MultiRequestService *service;
    std::chrono::steady_clock::time_point admitted_at;
  } admission{this, admitted_at};
  MailboxState::CoordinatorCall admission_call{
      [](void *opaque) {
        auto &context = *static_cast<AdmissionContext *>(opaque);
        context.service->admit_pending_locked(context.admitted_at);
      },
      &admission};
  if (!mailbox_->try_run_continuation(admission_call))
    return std::nullopt;
  for (;;) {
    struct PlanningContext {
      Gemma4MultiRequestService *service;
      std::chrono::steady_clock::time_point unit_started_at;
      bool unit_polled = false;
      std::optional<PlanningClaim> claim;
    } planning{this, sample_clock()};
    MailboxState::CoordinatorCall planning_call{
        [](void *opaque) {
          auto &context = *static_cast<PlanningContext *>(opaque);
          auto claim = context.service->claim_planning_coordinator(
              context.unit_started_at, context.unit_polled);
          if (claim)
            context.claim.emplace(std::move(*claim));
        },
        &planning};
    if (!mailbox_->try_run_continuation(planning_call))
      return std::nullopt;
    if (!planning.unit_polled)
      break;
    if (planning.claim)
      settle_planning(execute_planning(std::move(*planning.claim)));
  }
  if (test_only_hold_before_operation_clock_) {
    std::unique_lock lock(test_only_clock_serialization_mutex_);
    test_only_operation_clock_waiting_ = true;
    test_only_clock_serialization_cv_.notify_all();
    test_only_clock_serialization_cv_.wait(
        lock, [&] { return !test_only_hold_before_operation_clock_; });
    test_only_operation_clock_waiting_ = false;
  }
  struct Context {
    Gemma4MultiRequestService *service;
    std::chrono::steady_clock::time_point claimed_at;
    std::optional<PhysicalRoundClaim> claim;
  } context{this, sample_clock()};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto claim = context.service->claim_physical_round_coordinator(
            context.claimed_at);
        if (claim)
          context.claim.emplace(std::move(*claim));
      },
      &context};
  if (!mailbox_->try_run_continuation(call))
    return std::nullopt;
  return std::move(context.claim);
}

void Gemma4MultiRequestService::test_only_arm_direct_drive() {
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &service = *static_cast<Gemma4MultiRequestService *>(opaque);
        if (service.drive_outstanding_)
          process_fatal_invariant("AEXT7 duplicate direct drive authority");
        service.drive_outstanding_ = true;
      },
      this};
  mailbox_->run_snapshot(call);
}

#ifdef VULFORMER_ENABLE_VULKAN
// Claims only one exact warmed program. Unrelated starts remain in scheduler
// order for ordinary architecture planning, and a failed probe consumes no KV
// transaction or semantic operation.
std::optional<Gemma4MultiRequestService::DirectCompiledDecodeClaim>
Gemma4MultiRequestService::claim_direct_compiled_decode_coordinator() {
  if (!vulkan_backend_ || direct_compiled_decode_active_ ||
      planning_requests_ || claimed_physical_observation_association_ ||
      (!staged_unit_starts_.empty() && !direct_compiled_decode_probe_waiting_ &&
       !direct_compiled_decode_probe_priority_))
    return std::nullopt;
  auto acquired = mailbox_->try_acquire_physical_storage();
  if (!acquired)
    return std::nullopt;
  auto [storage_index, storage] = *acquired;
  direct_compiled_decode_probe_waiting_ = false;
  const auto make_member = [&](const ServingUnitStart &unit, bool require_ready)
      -> CompiledDecodeMemberProbe {
    const auto reject = [](CompiledDecodeProbeMissReason reason) {
      return CompiledDecodeMemberProbe{std::nullopt, reason};
    };
    const auto found = requests_.find(unit.request.value);
    if (found == requests_.end())
      return reject(CompiledDecodeProbeMissReason::MissingRequest);
    auto &request = *found->second;
    const auto &generation = request.submission.generation;
    if (unit.job_kind != ServingJobKind::DecodeStep)
      return reject(CompiledDecodeProbeMissReason::NotDecode);
    if (unit.unit_identity.unit_index != 0)
      return reject(CompiledDecodeProbeMissReason::NotFirstLayer);
    if (!request.decode_token)
      return reject(CompiledDecodeProbeMissReason::MissingToken);
    if (!request.paged)
      return reject(CompiledDecodeProbeMissReason::MissingPagedState);
    if (request.result)
      return reject(CompiledDecodeProbeMissReason::ResultPresent);
    if (coordinator_observe_cancellation(request))
      return reject(CompiledDecodeProbeMissReason::Cancelled);
    if (require_ready &&
        (request.planning_in_flight || request.plan || request.runtime ||
         request.scheduler_plan || request.operation || request.unit ||
         request.external_stage != Request::ExternalStage::None))
      return reject(CompiledDecodeProbeMissReason::RequestBusy);
    return {CompiledDecodeMember{compiled_decode_step(unit),
                                 *request.decode_token, request.paged, nullptr,
                                 nullptr,
                                 generation_needs_full_logits(generation, request.generated.size()) ||
                                     test_only_sampling_capture_enabled_},
            CompiledDecodeProbeMissReason::None};
  };

  while (staged_unit_starts_.size() < staged_unit_starts_.capacity()) {
    const auto polled = scheduler_->poll_next_unit_start();
    if (polled.status != ServingSchedulerPollStatus::UnitStartReady)
      break;
    staged_unit_starts_.push_back(*polled.unit_start);
  }
  const auto can_await_peer =
      [&](const CompiledDecodeCohortMembership::Request &identity) {
        const auto found = requests_.find(identity.id.raw_id());
        if (found == requests_.end())
          return false;
        auto &request = *found->second;
        if (request.handle.request_epoch != identity.epoch || request.result ||
            request.progress_blocked ||
            coordinator_observe_cancellation(request))
          return false;
        // Only existing external work can make a missing retained peer ready
        // without ordinary planning. Terminal callbacks cannot extend the
        // cohort.
        switch (request.external_stage) {
        case Request::ExternalStage::SamplingReady:
        case Request::ExternalStage::SamplingInFlight:
          return true;
        case Request::ExternalStage::ProgressReady:
        case Request::ExternalStage::ProgressInFlight:
          return !(request.sampled_eos || request.sampled_maximum);
        default:
          return false;
        }
      };
  const auto selection = select_compiled_decode_cohort(
      *vulkan_backend_, staged_unit_starts_, storage->direct_decode.members,
      make_member, can_await_peer, [&](const ServingUnitStart &unit) {
        auto &request = *requests_.at(unit.request.value);
        if (request.unit)
          process_fatal_invariant("compiled decode scheduler claim changed");
        request.unit = unit;
      },
      [&](const ServingUnitStart &unit,
          CompiledDecodeProbeMissReason reason, std::size_t expected_members,
          std::size_t ready_members) {
        const auto found = requests_.find(unit.request.value);
        if (found == requests_.end())
          return;
        auto &request = *found->second;
        request.direct_probe_miss_token = unit.logical_token_begin;
        request.direct_probe_miss_reason = reason;
        request.direct_probe_attempted = true;
        request.direct_probe_expected_members = expected_members;
        request.direct_probe_ready_members = ready_members;
      });
  if (selection != CompiledDecodeCohortSelection::Ready) {
    direct_compiled_decode_probe_waiting_ =
        selection == CompiledDecodeCohortSelection::Wait &&
        !scheduler_->next_cpu_ready_operation().has_value();
    direct_compiled_decode_probe_priority_ =
        direct_compiled_decode_probe_waiting_;
    mailbox_->release_physical_storage(storage_index, storage);
    return std::nullopt;
  }

  direct_compiled_decode_probe_priority_ = false;
  const auto claimed_at = sample_clock();
  for (const auto &member : storage->direct_decode.members) {
    auto &request = *requests_.at(member.unit.request.value);
    if (!request.unit || request.operation || request.plan || request.runtime ||
        request.scheduler_plan || !request.decode_token || !request.paged ||
        !request.settlement_reservation)
      process_fatal_invariant("dense Gemma 4 direct decode changed claim");
    request.unit_started_at = claimed_at;
    request.phase = Gemma4MultiRequestPhase::Decode;
    prepare_gpu_sampling_draw(request, member.unit.logical_token_begin);
    storage->reservations.push_back(&*request.settlement_reservation);
    if (const bool trace = execution_diagnostic_kv_trace_enabled();
        trace && request.decode_route_trace.changed(
                     DecodeRouteTrace::Route::FastWholeToken))
      emit_diagnostic_printf(
                   "FAST route: selected=FAST mechanism=whole_token "
                   "request=%llu epoch=%llu token=%d members=%zu\n",
                   static_cast<unsigned long long>(member.unit.request.value),
                   static_cast<unsigned long long>(member.unit.request_epoch),
                   member.unit.logical_token_begin,
                   storage->direct_decode.members.size());
  }
  direct_compiled_decode_active_ = true;
  ++active_external_phases_;
  return DirectCompiledDecodeClaim{storage_index, storage, vulkan_backend_};
}

Gemma4MultiRequestService::DirectCompiledDecodeOutcome
Gemma4MultiRequestService::execute_direct_compiled_decode(
    DirectCompiledDecodeClaim claim) {
  claim.authority.consume();
  if (!claim.storage || !claim.storage->checked_out || !claim.backend ||
      claim.storage->direct_decode.members.empty() ||
      claim.storage->direct_decode.members.size() !=
          claim.storage->reservations.size())
    process_fatal_invariant("dense Gemma 4 direct decode execution claim");
  auto &storage = *claim.storage;
  try {
    auto result = storage.direct_decode.execute(*claim.backend);
    return {claim.storage_index, claim.storage, std::move(result),
            PagedServicePhaseAuthority{}};
  } catch (const std::exception &error) {
    // Preserve the first execution failure before the unsettled mailbox
    // claim destructor can replace it with a secondary lease diagnostic.
    std::fprintf(stderr, "Gemma4 direct decode: members=%zu error=%s\n",
                 storage.direct_decode.members.size(), error.what());
    process_fatal_invariant("Gemma4 direct decode execution failed");
  }
}

void Gemma4MultiRequestService::settle_direct_compiled_decode(
    DirectCompiledDecodeOutcome outcome) {
  struct SettlementContext {
    Gemma4MultiRequestService *service = nullptr;
    DirectCompiledDecodeOutcome outcome;
  } context{this, std::move(outcome)};
  if (!context.outcome.storage)
    process_fatal_invariant("dense Gemma 4 direct decode settlement");
  MailboxState::CoordinatorCall settlement{
      [](void *opaque) {
        auto &context = *static_cast<SettlementContext *>(opaque);
        context.service->settle_direct_compiled_decode_coordinator(
            std::move(context.outcome));
      },
      &context};
  mailbox_->run_settlement_batch(context.outcome.storage->reservations,
                                 settlement);
}

void Gemma4MultiRequestService::settle_direct_compiled_decode_coordinator(
    DirectCompiledDecodeOutcome outcome) {
  outcome.authority.consume();
  if (!outcome.storage || !outcome.storage->checked_out ||
      !direct_compiled_decode_active_)
    process_fatal_invariant("dense Gemma 4 direct decode outcome");
  // Physical completion is provider-owned; only its exact neutral receipt
  // crosses into request/KV settlement, before cancellation or publication.
  if (!outcome.result.has_exact_completion())
    process_fatal_invariant("dense Gemma 4 direct-decode completion association");
  auto &storage = *outcome.storage;
  const auto count = storage.direct_decode.members.size();
  if (count == 0 || storage.direct_decode.transactions.size() != count ||
      storage.direct_decode.publications.size() != count ||
      outcome.result.tokens.size() != count ||
      outcome.result.host_logits.size() != count)
    process_fatal_invariant("dense Gemma 4 direct decode result count");
  const auto settled_at = sample_clock();
  ++counters_.vulkan_direct_compiled_decode_rounds;
  for (std::size_t index = 0; index < count; ++index) {
    const auto &member = storage.direct_decode.members[index];
    auto &request = *requests_.at(member.unit.request.value);
    if (!request.unit || request.unit->request != member.unit.request ||
        request.unit->request_epoch != member.unit.request_epoch ||
        request.unit->logical_token_begin != member.unit.logical_token_begin ||
        request.unit->unit_identity != member.unit.unit_identity ||
        request.plan || request.runtime || request.scheduler_plan ||
        request.operation)
      process_fatal_invariant("dense Gemma 4 direct decode request state");
    if (coordinator_observe_cancellation(request)) {
      storage.direct_decode.transactions[index] = {};
      finish_locked(
          request,
          {request.handle, std::nullopt, true, std::move(request.generated)},
          settled_at);
      continue;
    }
    storage.direct_decode.transactions[index].validate_commit_preflight();
    storage.direct_decode.transactions[index].commit_prevalidated();
    ++counters_.kv_commit_events;
    counters_.kv_committed_tokens +=
        static_cast<std::uint64_t>(request.unit->token_count);
    ++request.decode_jobs;
    ++counters_.decode_jobs;
    ++counters_.vulkan_direct_compiled_decode_steps;
    counters_.total_unit_latency += settled_at - request.unit_started_at;
    if (member.host_sampling) {
      if (!outcome.result.host_logits[index].is_valid() ||
          request.external_stage != Request::ExternalStage::None ||
          request.sampling_logits.is_valid())
        process_fatal_invariant("dense Gemma 4 direct host sampler state");
      request.external_completed_at = settled_at;
      request.sampling_logits =
          std::move(outcome.result.host_logits[index]);
      request.sampled_direct_scheduler_completion_pending = true;
      request.external_stage = Request::ExternalStage::SamplingReady;
      coordinator_arm_request(request);
      continue;
    }
    settle_selected_token_locked(request, outcome.result.tokens[index],
                                  settled_at, true);
  }
  const auto storage_index = outcome.storage_index;
  auto *const storage_pointer = outcome.storage;
  mailbox_->release_physical_storage(storage_index, storage_pointer);
  direct_compiled_decode_active_ = false;
  if (!active_external_phases_)
    process_fatal_invariant("dense Gemma 4 direct decode phase count");
  --active_external_phases_;
}
#endif

std::optional<Gemma4MultiRequestService::PhysicalRoundClaim>
Gemma4MultiRequestService::claim_physical_round_coordinator(
    std::chrono::steady_clock::time_point claimed_at, bool saturated_only,
    bool from_drive) {
  if (from_drive) {
    if (!drive_outstanding_)
      process_fatal_invariant("Gemma 4 drive claim authority");
    drive_outstanding_ = false;
  }
  // CPU rounds share one packed workspace. Vulkan rounds instead retain
  // independent descriptor results and may be admitted up to service capacity.
  bool executor_busy = bool(claimed_physical_observation_association_);
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    executor_busy = false;
#endif
  if (executor_busy)
    return std::nullopt;
#ifdef VULFORMER_ENABLE_VULKAN
  if (direct_compiled_decode_active_)
    return std::nullopt;
#endif
  if (test_only_hold_before_cpu_claim_)
    return std::nullopt;
  const auto next = scheduler_->next_cpu_ready_operation();
  if (!next)
    return std::nullopt;
  // A previous round can still own a descriptor after coordinator settlement
  // has made this request's next operation ready. Preserve that ready work
  // until the checked-out descriptor is returned rather than aborting.
  auto acquired = mailbox_->try_acquire_physical_storage();
  if (!acquired)
    return std::nullopt;
  auto [storage_index, storage] = *acquired;
  const auto round_limits = ServingDeviceRoundLimits{
      static_cast<int>(limits_.max_batch_members),
      static_cast<int>(physical_executor_->maximum_packed_rows())};
  const auto status =
      saturated_only ? scheduler_->poll_saturated_stage_maximal_cpu_round_into(
                           round_limits, storage->scheduler_round)
                     : scheduler_->poll_next_cpu_round_into(
                           round_limits, storage->scheduler_round);
  if (status != ServingDeviceRoundPollStatus::RoundReady) {
    mailbox_->release_physical_storage(storage_index, storage);
    return std::nullopt;
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_)
#endif
    current_packed_batch_.clear();
  for (const auto &member : storage->scheduler_round.members) {
    auto &request = *requests_.at(member.operation.request.value);
    if (!request.runtime || !request.operation ||
        *request.operation != member.operation)
      process_fatal_invariant("dense Gemma 4 physical request association");
    auto pending = request.runtime->get_pending_operation();
    if (pending.unit_identity != member.operation.unit_identity ||
        pending.sequence != member.operation.model_operation ||
        !prepared_identity(pending))
      process_fatal_invariant("dense Gemma 4 prepared operation association");
    storage->members.push_back({member, std::move(pending)});
#ifdef VULFORMER_ENABLE_VULKAN
    auto &physical_member = storage->members.back();
    const bool final_sampling =
        request.unit->job_kind == ServingJobKind::DecodeStep ||
        static_cast<std::size_t>(member.operation.required_kv_tokens) ==
            request.submission.prompt.size();
    physical_member.sampling_row_only = !test_only_sampling_capture_enabled_;
    physical_member.gpu_greedy_selection =
        vulkan_backend_ && final_sampling &&
        !generation_needs_full_logits(request.submission.generation, request.generated.size()) &&
        !test_only_sampling_capture_enabled_;
    const bool compiled_decode = vulkan_backend_ &&
        vulkan_backend_->constrained_decode_enabled() &&
        request.unit->job_kind == ServingJobKind::DecodeStep;
    if (vulkan_backend_ && final_sampling &&
        member.operation.unit_identity.unit_index == 1)
      prepare_gpu_sampling_draw(request, member.operation.logical_token_begin);
    if (compiled_decode &&
        physical_member.pending.kind == OperationKind::Gemma4PleConditioning) {
      const auto &conditioning = std::get<Gemma4PleConditioningRequest>(
          physical_member.pending.payload);
      if (!conditioning.prepared ||
          conditioning.prepared->token_ids().size() != 1 ||
          request.deferred_ple_conditioning_operation ||
          request.deferred_ple_conditioning_token)
        process_fatal_invariant("Gemma 4 deferred PLE conditioning state");
      request.deferred_ple_conditioning_operation = member.operation;
      request.deferred_ple_conditioning_token =
          conditioning.prepared->token_ids().front();
      physical_member.defer_ple_conditioning = true;
    }
    if (compiled_decode &&
        member.operation.unit_identity.unit_index == 1 &&
        physical_member.pending.kind ==
            OperationKind::Gemma4PagedAttentionEnvelope) {
      if (!request.plan || !request.scheduler_plan)
        process_fatal_invariant("Gemma 4 decode evaluation view");
      request.decode_layers = request.plan->make_vulkan_decode_layers(
          request.scheduler_plan->planned_operations());
      if (request.decode_layers.size() != model_->config().layer_count)
        process_fatal_invariant("Gemma 4 decode evaluation layer count");
      physical_member.evaluation_layers = request.decode_layers;
      physical_member.evaluation_operations =
          request.scheduler_plan->planned_operations();
      physical_member.evaluation_final_output = &request.plan->final_output();
      if (request.deferred_ple_conditioning_operation &&
          request.deferred_ple_conditioning_token) {
        physical_member.deferred_ple_conditioning_operation = std::exchange(
            request.deferred_ple_conditioning_operation, std::nullopt);
        physical_member.deferred_ple_conditioning_token = std::exchange(
            request.deferred_ple_conditioning_token, std::nullopt);
      }
    } else if (compiled_decode &&
               physical_member.pending.kind ==
                   OperationKind::Gemma4PagedAttentionEnvelope &&
               request.decode_layers.empty()) {
      std::fprintf(
          stderr,
          "Gemma 4 constrained decode not captured: request=%llu epoch=%llu "
          "unit=%llu expected_first_layer_unit=1\n",
          static_cast<unsigned long long>(member.operation.request.value),
          static_cast<unsigned long long>(member.operation.request_epoch),
          static_cast<unsigned long long>(
              member.operation.unit_identity.unit_index));
    }
#endif
    storage->expectations.push_back(
        {member.operation, storage->members.back().pending.kind,
         prepared_identity(storage->members.back().pending)});
    storage->runtimes.push_back(request.runtime.get());
    auto *reservation = &*request.settlement_reservation;
    // A physical batch may contain several operations from one request, but
    // the settlement envelope owns exactly one authority per request.
    if (std::find(storage->reservations.begin(), storage->reservations.end(),
                  reservation) == storage->reservations.end())
      storage->reservations.push_back(reservation);
    request.phase = Gemma4MultiRequestPhase::OperationRunning;
    if (request.unit_start_awaits_claim_clock) {
      request.unit_started_at = claimed_at;
      request.unit_start_awaits_claim_clock = false;
    }
    request.operation_claimed_at = claimed_at;
    current_packed_batch_.push_back(
        {request.handle, member.operation.job, member.operation.unit_identity,
         member.operation.operation, member.operation.yielded_kind,
         member.operation.logical_token_begin, member.operation.token_count,
         member.packed_row_begin, member.packed_row_count});
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_) {
      if (!request.vulkan_submission.is_valid())
        process_fatal_invariant("dense Gemma 4 Vulkan submission association");
      storage->provider_submissions.push_back(request.vulkan_submission);
    }
#endif
  }

  claimed_members_ += storage->members.size();
  bool capture_embedding_output = test_only_sampling_capture_enabled_;
#ifdef VULFORMER_ENABLE_VULKAN
  // The pre-AEXT7 Vulkan route did not publish the CPU packed-embedding
  // tester observation. Keep that behavior while freezing the capability in
  // the claim rather than consulting service state during execution.
  capture_embedding_output &= !vulkan_backend_;
#endif
  const auto observation_association =
      physical_executor_->issue_observation_association();
  storage->physical_association = observation_association;
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_)
#endif
    claimed_physical_observation_association_ = observation_association;
  ++active_external_phases_;
  return PhysicalRoundClaim{storage_index,
                            storage,
                            claimed_at,
                            model_,
                            cpu_runtime_,
                            physical_executor_,
                            observation_association,
                            capture_embedding_output
#ifdef VULFORMER_ENABLE_VULKAN
                            ,
                            vulkan_backend_
#endif
  };
}

Gemma4MultiRequestService::PhysicalRoundOutcome
Gemma4MultiRequestService::execute_physical_round(PhysicalRoundClaim claim) {
  claim.authority.consume();
  if (!claim.storage || !claim.storage->checked_out)
    process_fatal_invariant("Gemma 4 physical claim storage");
  claim.physical_executor->execute_into(
      claim.storage->members, claim.runtime, claim.observation_association,
      claim.storage->physical, claim.capture_embedding_output);
  const bool deferred = claim.storage->physical.vulkan_attention_deferred;
  const auto aggregate_metadata_count =
#ifdef VULFORMER_ENABLE_VULKAN
      claim.vulkan_backend && !deferred ? claim.storage->members.size() : 0;
#else
      std::size_t{0};
#endif
  if (claim.storage->physical.results.size() !=
          (deferred ? 0 : claim.storage->members.size()) ||
      claim.storage->physical.selected_tokens.size() !=
          aggregate_metadata_count ||
      claim.storage->physical.aggregate_decode_completed.size() !=
          aggregate_metadata_count ||
      claim.storage->runtimes.size() != claim.storage->members.size())
    process_fatal_invariant("Gemma 4 physical completion storage");
  return {claim.storage_index,
          claim.storage,
          claim.claimed_at,
          std::move(claim.model),
          std::move(claim.physical_executor),
          claim.observation_association,
          claim.capture_embedding_output
#ifdef VULFORMER_ENABLE_VULKAN
          ,
          std::move(claim.vulkan_backend)
#endif
  };
}

void Gemma4MultiRequestService::validate_physical_outcome_locked(
    std::span<const Gemma4DensePhysicalMember> members,
    std::span<const PhysicalMemberExpectation> expectations,
    std::span<ModelExecutionRequestRuntimeController *const> runtimes,
    std::span<const ModelOperationResultPayload> results,
#ifdef VULFORMER_ENABLE_VULKAN
    const std::shared_ptr<TransformerVulkanBackend> &backend,
    std::span<const ProviderSubmissionIdentity> submissions,
#endif
    bool deferred) const noexcept {
  if (members.empty() || expectations.size() != members.size() ||
      runtimes.size() != members.size() ||
      results.size() != (deferred ? 0 : members.size()))
    process_fatal_invariant("dense Gemma 4 physical outcome cardinality");
#ifdef VULFORMER_ENABLE_VULKAN
  if (backend) {
    if (backend != vulkan_backend_ || submissions.size() != members.size())
      process_fatal_invariant("dense Gemma 4 Vulkan outcome authority");
  } else if (!submissions.empty()) {
    process_fatal_invariant("dense Gemma 4 unexpected Vulkan submissions");
  }
#endif
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &member = members[index];
    const auto &expectation = expectations[index];
    for (std::size_t prior = 0; prior < index; ++prior)
      if (members[prior].serving.operation.request ==
              member.serving.operation.request ||
          members[prior].serving.operation.operation ==
              member.serving.operation.operation)
        process_fatal_invariant("dense Gemma 4 duplicate physical member");
    const auto found = requests_.find(member.serving.operation.request.value);
    if (found == requests_.end())
      process_fatal_invariant("dense Gemma 4 missing physical request");
    const auto &request = *found->second;
    if (request.result || !request.runtime ||
        request.runtime.get() != runtimes[index] || !request.operation ||
        request.handle.request_epoch !=
            member.serving.operation.request_epoch ||
        *request.operation != member.serving.operation ||
        expectation.operation != member.serving.operation ||
        expectation.kind != member.pending.kind ||
        expectation.prepared != prepared_identity(member.pending))
      process_fatal_invariant("dense Gemma 4 physical member identity");
    if (member.pending.unit_identity !=
            member.serving.operation.unit_identity ||
        member.pending.sequence != member.serving.operation.model_operation)
      process_fatal_invariant("dense Gemma 4 physical sequence identity");
#ifdef VULFORMER_ENABLE_VULKAN
    if (backend && request.vulkan_submission != submissions[index])
      process_fatal_invariant("dense Gemma 4 Vulkan member identity");
#endif
  }
}

void Gemma4MultiRequestService::apply_physical_observation_locked(
    const Gemma4DensePhysicalObservation &o) noexcept {
  counters_.common_physical_publications += o.provider_publications;
  counters_.common_physical_claims += o.provider_claims;
  counters_.common_physical_multi_member_claims +=
      o.provider_multi_member_claims;
  counters_.common_physical_deliveries += o.provider_deliveries;
  counters_.common_physical_backpressure_retries +=
      o.provider_backpressure_retries;
  counters_.m17_submissions += o.submissions;
  counters_.m17_completions += o.completions;
  counters_.m17_attention_operations += o.attention_operations;
  counters_.m17_ffn_operations += o.ffn_operations;
  counters_.m17_ple_operations += o.ple_operations;
  counters_.m17_ple_conditioning_operations += o.ple_conditioning_operations;
  counters_.m17_finalization_operations += o.finalization_operations;
  counters_.m17_gemm_n_jobs += o.gemm_n_jobs;
  counters_.m17_attention_tiles += o.attention_tiles;
  counters_.m17_attention_reductions += o.attention_reductions;
  counters_.m17_packed_gemm_batches += o.packed_gemm_batches;
  counters_.m17_packed_gemm_members += o.packed_gemm_members;
  counters_.m17_packed_gemm_rows += o.packed_gemm_rows;
  counters_.m17_packed_attention_query += o.packed_attention_query;
  counters_.m17_packed_attention_key += o.packed_attention_key;
  counters_.m17_packed_attention_value += o.packed_attention_value;
  counters_.m17_packed_attention_output += o.packed_attention_output;
  counters_.m17_packed_ffn_gate += o.packed_ffn_gate;
  counters_.m17_packed_ffn_up += o.packed_ffn_up;
  counters_.m17_packed_ffn_down += o.packed_ffn_down;
  counters_.m17_packed_ple_gate += o.packed_ple_gate;
  counters_.m17_packed_ple_projection += o.packed_ple_projection;
  counters_.m17_packed_conditioning_projection +=
      o.packed_conditioning_projection;
  counters_.m17_packed_lm_head += o.packed_lm_head;
  counters_.packed_embedding_batches += o.packed_embedding_batches;
  counters_.packed_embedding_members += o.packed_embedding_members;
  counters_.packed_embedding_rows += o.packed_embedding_rows;
  counters_.multi_member_batches += o.multi_member_batches;
  counters_.physical_packed_invocations += o.physical_packed_invocations;
#ifdef VULFORMER_ENABLE_VULKAN
  counters_.vulkan_selector_rounds =
      std::max(counters_.vulkan_selector_rounds, o.vulkan_selector_rounds);
  counters_.vulkan_selector_multi_member_rounds =
      std::max(counters_.vulkan_selector_multi_member_rounds,
               o.vulkan_selector_multi_member_rounds);
  counters_.committed_page_h2d_operations = std::max(
      counters_.committed_page_h2d_operations, o.committed_page_h2d_operations);
  counters_.committed_page_h2d_bytes =
      std::max(counters_.committed_page_h2d_bytes, o.committed_page_h2d_bytes);
#endif
}

void Gemma4MultiRequestService::validate_live_observation_locked(
    const std::optional<Gemma4DensePhysicalObservationAssociation> &expected,
    Gemma4DensePhysicalObservationAssociation actual,
    const std::shared_ptr<Gemma4DensePhysicalExecutor> &executor,
    const Gemma4DensePhysicalObservation &observation) const noexcept {
  if (!expected || *expected != actual || executor != physical_executor_ ||
      !executor->validate_observation(actual, observation))
    process_fatal_invariant("dense Gemma 4 physical observation identity");
}

void Gemma4MultiRequestService::consume_live_observation_locked(
    std::optional<Gemma4DensePhysicalObservationAssociation> &expected,
    Gemma4DensePhysicalObservationAssociation actual) noexcept {
  if (!expected || *expected != actual)
    process_fatal_invariant("dense Gemma 4 physical observation consumption");
  expected.reset();
}

// Retire the exact completed cohort while preserving independent live claims.
void Gemma4MultiRequestService::retire_claimed_members_locked(
    std::span<const Gemma4DensePhysicalMember> members) noexcept {
  if (members.size() > claimed_members_)
    process_fatal_invariant("dense Gemma 4 claimed member accounting");
  for (const auto &member : members) {
    const auto found = std::find_if(
        current_packed_batch_.begin(), current_packed_batch_.end(),
        [&](const auto &entry) {
          return entry.handle.request_id.raw_id() ==
                     member.serving.operation.request.value &&
                 entry.handle.request_epoch ==
                     member.serving.operation.request_epoch &&
                 entry.operation == member.serving.operation.operation;
        });
    if (found == current_packed_batch_.end())
      process_fatal_invariant("dense Gemma 4 claimed member identity");
    current_packed_batch_.erase(found);
  }
  claimed_members_ -= members.size();
}

void Gemma4MultiRequestService::settle_physical_round(
    PhysicalRoundOutcome outcome) {
  if (!outcome.storage)
    process_fatal_invariant("Gemma 4 physical settlement storage");
  if (!outcome.storage->members.empty() &&
      outcome.storage->members.front().pending.kind ==
          OperationKind::Gemma4Embedding) {
    std::unique_lock lock(test_only_clock_serialization_mutex_);
    test_only_claim_settlement_waiting_ = true;
    test_only_clock_serialization_cv_.notify_all();
    test_only_clock_serialization_cv_.wait(
        lock, [&] { return !test_only_hold_before_claim_settlement_; });
    test_only_claim_settlement_waiting_ = false;
  }
  const auto completed_at = sample_clock();
  struct ValidationContext {
    Gemma4MultiRequestService *service;
    PhysicalRoundOutcome *outcome;
  } validation_context{this, &outcome};
  MailboxState::CoordinatorCall validation_call{
      [](void *opaque) {
        auto &context = *static_cast<ValidationContext *>(opaque);
        context.service->validate_physical_round_for_delivery_coordinator(
            *context.outcome);
      },
      &validation_context};
  mailbox_->run_settlement_batch(outcome.storage->reservations,
                                 validation_call);

  // Coroutine resumption may allocate for a later semantic operation. Keep it
  // outside coordinator authority after the complete round is validated.
  for (std::size_t index = 0; index < outcome.storage->members.size();
       ++index) {
    auto &result = outcome.storage->physical.results[index];
    if (!outcome.storage->runtimes[index])
      process_fatal_invariant("Gemma 4 physical completion runtime");
    complete_physical_operation(
        *outcome.storage->runtimes[index],
        outcome.storage->members[index].pending.sequence, std::move(result));
    outcome.storage->completion_applied.push_back(1);
  }

  struct Context {
    Gemma4MultiRequestService *service;
    PhysicalRoundOutcome outcome;
    std::chrono::steady_clock::time_point completed_at;
  } context{this, std::move(outcome), completed_at};
  const auto storage_index = context.outcome.storage_index;
  auto *const retained_storage = context.outcome.storage;
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->settle_physical_round_coordinator(
            std::move(context.outcome), context.completed_at);
      },
      &context};
  // The settlement may publish a successor before this descriptor is free.
  // Keep Close aware of the return interval and wake selection afterward.
  auto retirement = mailbox_->coordinator.begin_outbound_retirement();
  mailbox_->run_settlement_batch(context.outcome.storage->reservations, call);
  if (test_only_hold_after_claim_settlement_.load(std::memory_order_acquire)) {
    std::unique_lock lock(test_only_clock_serialization_mutex_);
    test_only_after_claim_settlement_waiting_.fetch_add(
        1, std::memory_order_acq_rel);
    test_only_clock_serialization_cv_.notify_all();
    // This test hold occupies a real shared callback. Declare only its actual
    // wait so a one-worker pool can still deliver an independent descriptor.
    const auto released = [&] {
      return !test_only_hold_after_claim_settlement_.load(
          std::memory_order_acquire);
    };
    CpuAsyncExecutionRuntime::blocking_wait_current(released, [&] {
      test_only_clock_serialization_cv_.wait(lock, released);
    });
    test_only_after_claim_settlement_waiting_.fetch_sub(
        1, std::memory_order_acq_rel);
  }
  mailbox_->release_physical_storage(storage_index, retained_storage);
  retirement.publish_local_ready();
}

void Gemma4MultiRequestService::
    validate_physical_round_for_delivery_coordinator(
        PhysicalRoundOutcome &outcome) noexcept {
  outcome.authority.consume();
  auto &storage = *outcome.storage;
#ifdef VULFORMER_ENABLE_VULKAN
  if (storage.physical.vulkan_attention_deferred)
    process_fatal_invariant("Gemma 4 deferred round immediate settlement");
#endif
  if (outcome.model != model_)
    process_fatal_invariant("dense Gemma 4 physical model authority");
  validate_live_observation_locked(
      storage.physical_association, outcome.observation_association,
      outcome.physical_executor, storage.physical.observation);
  validate_physical_outcome_locked(storage.members, storage.expectations,
                                   storage.runtimes, storage.physical.results,
#ifdef VULFORMER_ENABLE_VULKAN
                                   outcome.vulkan_backend,
                                   storage.provider_submissions,
#endif
                                   false);
#ifdef VULFORMER_ENABLE_VULKAN
  const auto aggregate_metadata_count =
      outcome.vulkan_backend ? storage.members.size() : 0;
  if (storage.physical.selected_tokens.size() != aggregate_metadata_count ||
      storage.physical.aggregate_decode_completed.size() !=
          aggregate_metadata_count)
    process_fatal_invariant("dense Gemma 4 physical aggregate cardinality");
#endif
  if (!storage.completion_applied.empty())
    process_fatal_invariant("Gemma 4 physical completion settlement");
  for (std::size_t index = 0; index < storage.members.size(); ++index)
    if (!result_matches_operation(storage.members[index].pending.kind,
                                  storage.physical.results[index]))
      process_fatal_invariant("Gemma 4 physical result association");

  const bool embedding =
      storage.members.front().pending.kind == OperationKind::Gemma4Embedding;
  if (storage.physical.embedding.size() !=
      (embedding && outcome.capture_embedding_output ? storage.members.size()
                                                     : 0))
    process_fatal_invariant("dense Gemma 4 embedding outcome cardinality");
  for (std::size_t index = 0; index < storage.physical.embedding.size();
       ++index) {
    const auto &captured = storage.physical.embedding[index].member;
    const auto &expected = storage.members[index].serving;
    if (captured.operation != expected.operation ||
        captured.packed_row_begin != expected.packed_row_begin ||
        captured.packed_row_count != expected.packed_row_count)
      process_fatal_invariant("dense Gemma 4 embedding member association");
  }
  const auto available_embedding_observations =
      test_only_embedding_observation_count_ <=
              test_only_embedding_observations_.size()
          ? test_only_embedding_observations_.size() -
                test_only_embedding_observation_count_
          : std::size_t{0};
  if (test_only_embedding_observation_count_ >
      test_only_embedding_observations_.size())
    process_fatal_invariant("dense Gemma 4 embedding observation accounting");
  const auto published_embedding_count =
      test_only_sampling_capture_enabled_
          ? std::min(storage.physical.embedding.size(),
                     available_embedding_observations)
          : std::size_t{0};
  for (std::size_t index = 0; index < storage.physical.embedding.size();
       ++index) {
    const auto &captured = storage.physical.embedding[index];
    const auto rows =
        checked::try_narrow<std::size_t>(captured.member.packed_row_count);
    const auto expected_values =
        rows
            ? checked::try_multiply(rows.value(), model_->config().hidden_width)
            : checked::Result<std::size_t>::failure();
    const auto request =
        requests_.find(captured.member.operation.request.value);
    if (!expected_values ||
        captured.output_rows.size() != expected_values.value() ||
        request == requests_.end() || !request->second->unit ||
        (index < published_embedding_count &&
         captured.output_rows.size() >
             test_only_embedding_observations_
                 [test_only_embedding_observation_count_ + index]
                     .output_rows.capacity()))
      process_fatal_invariant("dense Gemma 4 embedding capture geometry");
  }
  consume_live_observation_locked(storage.physical_association,
                                  outcome.observation_association);
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_)
#endif
    consume_live_observation_locked(claimed_physical_observation_association_,
                                    outcome.observation_association);
}

void Gemma4MultiRequestService::settle_physical_round_coordinator(
    PhysicalRoundOutcome outcome,
    std::chrono::steady_clock::time_point completed_at) {
  outcome.settlement_authority.consume();
  if (outcome.authority.active())
    process_fatal_invariant("Gemma 4 unvalidated physical settlement");
  auto &storage = *outcome.storage;
  if (outcome.model != model_ ||
      outcome.physical_executor != physical_executor_ ||
      !outcome.physical_executor->validate_observation(
          outcome.observation_association, storage.physical.observation) ||
      storage.completion_applied.size() != storage.members.size() ||
      std::any_of(storage.completion_applied.begin(),
                  storage.completion_applied.end(),
                  [](std::uint8_t applied) { return applied != 1; }))
    process_fatal_invariant("Gemma 4 validated physical settlement");
  const bool embedding =
      storage.members.front().pending.kind == OperationKind::Gemma4Embedding;
  const auto available_embedding_observations =
      test_only_embedding_observation_count_ <=
              test_only_embedding_observations_.size()
          ? test_only_embedding_observations_.size() -
                test_only_embedding_observation_count_
          : std::size_t{0};
  const auto published_embedding_count =
      test_only_sampling_capture_enabled_
          ? std::min(storage.physical.embedding.size(),
                     available_embedding_observations)
          : std::size_t{0};
  if (test_only_sampling_capture_enabled_) {
    for (std::size_t index = 0; index < published_embedding_count; ++index) {
      const auto &captured = storage.physical.embedding[index];
      auto &request = *requests_.at(captured.member.operation.request.value);
      auto &observation = test_only_embedding_observations_
          [test_only_embedding_observation_count_++];
      observation.handle = request.handle;
      observation.job_kind = request.unit->job_kind;
      observation.logical_token_begin = request.unit->logical_token_begin;
      observation.packed_row_begin = captured.member.packed_row_begin;
      observation.packed_row_count = captured.member.packed_row_count;
      observation.output_rows.assign(captured.output_rows.begin(),
                                     captured.output_rows.end());
    }
  }
  ++counters_.batches;
  counters_.batch_members += storage.members.size();
  counters_.claimed_operations += storage.members.size();
  if (!embedding && storage.members.size() == 1)
    ++counters_.truthful_single_member_batches;
  apply_physical_observation_locked(storage.physical.observation);
  counters_.total_batch_latency += completed_at - outcome.claimed_at;
  for (std::size_t index = 0; index < storage.members.size(); ++index) {
    const auto &member = storage.members[index];
    auto &request = *requests_.at(member.serving.operation.request.value);
#ifdef VULFORMER_ENABLE_VULKAN
    const auto &operation = member.serving.operation;
    if (outcome.vulkan_backend &&
        operation.job_kind == ServingJobKind::DecodeStep &&
        operation.unit_identity.unit_index > 0 &&
        operation.unit_identity.unit_index <= model_->config().layer_count) {
      const bool trace = execution_diagnostic_kv_trace_enabled();
      if (trace && request.decode_route_trace.changed(
                       DecodeRouteTrace::Route::OrdinaryGpuDecode)) {
        const bool recorded_cause =
            request.direct_probe_miss_token == operation.logical_token_begin &&
            request.direct_probe_miss_reason !=
                CompiledDecodeProbeMissReason::None;
        const bool recorded = recorded_cause && request.direct_probe_attempted;
        std::fprintf(stderr,
                     "FAST slow path: severity=warning performance_fallback=1 architecture=gemma4 request=%llu "
                     "epoch=%llu token=%d layer=%zu "
                     "route=ordinary_gpu_decode required_kv=%d "
                     "reserved_kv=%d probe_recorded=%d "
                     "expected_members=%zu ready_members=%zu reason=%s\n",
                     static_cast<unsigned long long>(operation.request.value),
                     static_cast<unsigned long long>(
                         operation.request_epoch),
                     operation.logical_token_begin,
                     operation.unit_identity.unit_index - 1,
                     operation.required_kv_tokens,
                     request.paged->reserved_token_capacity(),
                     recorded ? 1 : 0,
                     recorded ? request.direct_probe_expected_members : 0,
                     recorded ? request.direct_probe_ready_members : 0,
                     recorded_cause ? compiled_decode_probe_miss_name(
                                    request.direct_probe_miss_reason)
                              : "direct probe not recorded before ordinary "
                                "visit");
      }
    }
#endif
    counters_.total_operation_latency +=
        completed_at - request.operation_claimed_at;
    if (scheduler_->complete_operation(member.serving.operation) !=
        ServingCompletionDisposition::Applied)
      process_fatal_invariant("dense Gemma 4 scheduler completion");
    counters_.record_provider_operation_completion();
    request.operation.reset();
#ifdef VULFORMER_ENABLE_VULKAN
    if (outcome.vulkan_backend &&
        storage.physical.aggregate_decode_completed[index]) {
      settle_aggregate_decode_locked(
          request, storage.physical.selected_tokens[index], completed_at);
    } else
#endif
    {
      settle_unit_locked(request, completed_at,
          storage.physical.selected_tokens.empty()
              ? std::optional<std::int64_t>{}
              : storage.physical.selected_tokens[index]);
    }
  }
  retire_claimed_members_locked(storage.members);
  if (!active_external_phases_)
    process_fatal_invariant("Gemma 4 physical phase accounting");
  --active_external_phases_;
  mailbox_->publish_local_ready();
}

#ifdef VULFORMER_ENABLE_VULKAN
void Gemma4MultiRequestService::retain_deferred_vulkan_round(
    PhysicalRoundOutcome outcome) {
  if (!outcome.storage)
    process_fatal_invariant("Gemma 4 deferred retention storage");
  if (test_only_hold_before_deferred_settlement_) {
    std::unique_lock lock(test_only_clock_serialization_mutex_);
    test_only_deferred_settlement_waiting_ = true;
    test_only_clock_serialization_cv_.notify_all();
    const auto released = [&] {
      return !test_only_hold_before_deferred_settlement_.load(
          std::memory_order_acquire);
    };
    CpuAsyncExecutionRuntime::blocking_wait_current(released, [&] {
      test_only_clock_serialization_cv_.wait(lock, released);
    });
    test_only_deferred_settlement_waiting_ = false;
  }
  struct Context {
    Gemma4MultiRequestService *service;
    PhysicalRoundOutcome outcome;
  } context{this, std::move(outcome)};
  auto *const retained_storage = context.outcome.storage;
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->retain_deferred_vulkan_round_coordinator(
            std::move(context.outcome));
      },
      &context};
  mailbox_->run_settlement_batch(retained_storage->reservations, call);
}

void Gemma4MultiRequestService::retain_deferred_vulkan_round_coordinator(
    PhysicalRoundOutcome outcome) {
  outcome.authority.consume();
  outcome.settlement_authority.consume();
  auto &storage = *outcome.storage;
  if (!storage.physical.vulkan_attention_deferred ||
      !storage.physical.results.empty() || !outcome.vulkan_backend ||
      outcome.model != model_ || !deferred_vulkan_origins_ ||
      deferred_vulkan_origins_->size() == deferred_vulkan_origins_->capacity())
    process_fatal_invariant("Gemma 4 deferred retention state");
  validate_live_observation_locked(
      storage.physical_association, outcome.observation_association,
      outcome.physical_executor, storage.physical.observation);
  validate_physical_outcome_locked(storage.members, storage.expectations,
                                   storage.runtimes, {}, outcome.vulkan_backend,
                                   storage.provider_submissions, true);
  for (const auto &member : storage.members) {
    auto &request = *requests_.at(member.serving.operation.request.value);
    if (request.vulkan_attention_pending)
      process_fatal_invariant("Gemma 4 duplicate deferred member");
    request.vulkan_attention_pending = true;
  }
  consume_live_observation_locked(storage.physical_association,
                                  outcome.observation_association);
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_)
#endif
    consume_live_observation_locked(claimed_physical_observation_association_,
                                    outcome.observation_association);
  ++counters_.batches;
  counters_.batch_members += storage.members.size();
  counters_.claimed_operations += storage.members.size();
  if (storage.members.size() == 1)
    ++counters_.truthful_single_member_batches;
  apply_physical_observation_locked(storage.physical.observation);
  const auto identity = next_deferred_vulkan_round_identity_++;
  if (!identity || !next_deferred_vulkan_round_identity_)
    process_fatal_invariant("dense Gemma 4 deferred origin identity");
  deferred_vulkan_origins_->retain(identity, storage.members.size(),
                                   {outcome.storage_index, outcome.storage,
                                    outcome.claimed_at, outcome.vulkan_backend,
                                    outcome.physical_executor,
                                    storage.members.size()});
  retire_claimed_members_locked(storage.members);
  if (!active_external_phases_)
    process_fatal_invariant("Gemma 4 deferred retention phase");
  --active_external_phases_;
  mailbox_->publish_local_ready();
}

std::optional<Gemma4MultiRequestService::DeferredVulkanRoundClaim>
Gemma4MultiRequestService::claim_deferred_vulkan_round() {
  struct Context {
    Gemma4MultiRequestService *service;
    std::optional<DeferredVulkanRoundClaim> claim;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto claim = context.service->claim_deferred_vulkan_round_coordinator();
        if (claim)
          context.claim.emplace(std::move(*claim));
      },
      &context};
  mailbox_->run_snapshot(call);
  return std::move(context.claim);
}

std::optional<Gemma4MultiRequestService::DeferredVulkanRoundClaim>
Gemma4MultiRequestService::claim_deferred_vulkan_round_coordinator() {
  if (!vulkan_backend_)
    return std::nullopt;
  collect_vulkan_ready_routes_locked();
  const auto slot_it =
      std::find_if(deferred_vulkan_resume_slots_.begin(),
                   deferred_vulkan_resume_slots_.end(),
                   [](const auto &slot) { return !slot.checked_out; });
  if (slot_it == deferred_vulkan_resume_slots_.end())
    return std::nullopt;
  auto &resume = *slot_it;
  resume.clear();
  deferred_vulkan_candidates_.clear();
  deferred_vulkan_origins_->for_each_with_unsettled(
      [&](std::uint64_t identity, const PendingVulkanRound &round,
          std::size_t unsettled) {
        if (!identity || !round.backend || round.backend != vulkan_backend_ ||
            round.physical_executor != physical_executor_ || !round.storage ||
            !round.storage->checked_out || !unsettled ||
            round.storage->members.size() != round.member_count ||
            round.storage->members.size() !=
                round.storage->provider_submissions.size())
          process_fatal_invariant("dense Gemma 4 deferred origin authority");
        for (std::size_t index = 0; index < round.member_count; ++index) {
          if (!round.storage->provider_submissions[index].is_valid())
            continue;
          const auto &member = round.storage->members[index];
          const auto &request =
              *requests_.at(member.serving.operation.request.value);
          const auto rows =
              checked::try_narrow<std::size_t>(member.serving.packed_row_count);
          if (!rows || !rows.value() ||
              deferred_vulkan_candidates_.size() ==
                  deferred_vulkan_candidates_.capacity())
            process_fatal_invariant(
                "dense Gemma 4 deferred candidate capacity");
          deferred_vulkan_candidates_.push_back(
              {identity, index, member.pending.unit_identity.unit_index,
               rows.value(),
               request.vulkan_ready.has_value()});
        }
      });
  const auto selected_unit = select_bounded_service_deferred_unit(
      std::span<const DeferredVulkanCandidate>(deferred_vulkan_candidates_),
      limits_.max_batch_members, physical_executor_->maximum_packed_rows(),
      BoundedServiceDeferredEligibility::IndependentlyReadyTail);
  if (!selected_unit)
    return std::nullopt;
  std::size_t selected_members = 0;
  std::size_t selected_rows = 0;
  deferred_vulkan_origins_->for_each_with_unsettled(
      [&](std::uint64_t identity, PendingVulkanRound &round,
          std::size_t unsettled) {
        if (!identity || !round.storage || !round.storage->checked_out ||
            !unsettled || round.storage->members.size() != round.member_count)
          process_fatal_invariant("dense Gemma 4 deferred selection authority");
        if (!select_ready_bounded_service_deferred_prefix(
                std::span<DeferredVulkanCandidate>(deferred_vulkan_candidates_),
                identity, *selected_unit, limits_.max_batch_members,
                physical_executor_->maximum_packed_rows(), selected_members,
                selected_rows))
          return;
        auto &origin = *round.storage;
        for (std::size_t index = 0; index < origin.members.size(); ++index) {
          if (!origin.provider_submissions[index].is_valid())
            continue;
          const auto &member = origin.members[index];
          if (member.pending.unit_identity.unit_index != *selected_unit)
            continue;
          if (!is_bounded_service_deferred_member_selected(
                  std::span<const DeferredVulkanCandidate>(
                      deferred_vulkan_candidates_),
                  identity, index))
            continue;
          const auto &operation = member.serving.operation;
          auto &request = *requests_.at(operation.request.value);
          if (!request.vulkan_ready)
            continue;
          if (request.handle.request_epoch != operation.request_epoch ||
              !request.operation || *request.operation != operation ||
              !request.vulkan_attention_pending ||
              request.vulkan_submission != origin.provider_submissions[index] ||
              request.vulkan_ready->request != request.handle.request_id ||
              request.vulkan_ready->request_epoch !=
                  request.handle.request_epoch ||
              request.vulkan_ready->provider !=
                  request.vulkan_submission.provider ||
              request.vulkan_ready->slot != request.vulkan_submission.slot)
            process_fatal_invariant("dense Gemma 4 deferred route identity");
          auto origin_lease =
              deferred_vulkan_origins_->try_acquire(identity, index);
          if (!origin_lease)
            process_fatal_invariant(
                "dense Gemma 4 deferred origin member lease");
          resume.members.push_back(member);
          resume.expectations.push_back(origin.expectations[index]);
          resume.runtimes.push_back(origin.runtimes[index]);
          resume.submissions.push_back(origin.provider_submissions[index]);
          resume.origin_leases.push_back(std::move(*origin_lease));
          resume.ready_routes.push_back(
              *std::exchange(request.vulkan_ready, std::nullopt));
          origin.provider_submissions[index] = {};
          auto *reservation = &*request.settlement_reservation;
          if (std::find(resume.reservations.begin(), resume.reservations.end(),
                        reservation) == resume.reservations.end())
            resume.reservations.push_back(reservation);
        }
      });
  if (resume.members.size() != selected_members || resume.members.empty() ||
      resume.members.size() != resume.reservations.size())
    process_fatal_invariant("dense Gemma 4 deferred selection cardinality");
  const auto observation_association =
      physical_executor_->issue_observation_association();
  resume.association = observation_association;
  resume.backend = vulkan_backend_;
  resume.physical_executor = physical_executor_;
  resume.checked_out = true;
  ++active_external_phases_;
  return DeferredVulkanRoundClaim{
      static_cast<std::size_t>(
          std::distance(deferred_vulkan_resume_slots_.begin(), slot_it)),
      &resume, observation_association};
}

Gemma4MultiRequestService::DeferredVulkanRoundOutcome
Gemma4MultiRequestService::execute_deferred_vulkan_round(
    DeferredVulkanRoundClaim claim) {
  claim.authority.consume();
  auto &resume = *claim.slot;
  if (!resume.checked_out || !resume.backend || !resume.physical_executor)
    process_fatal_invariant("Gemma 4 deferred claim storage");
  resume.physical_executor->resume_evaluation_into(
      resume.members, resume.ready_routes, resume.submissions, cpu_runtime_,
      claim.observation_association, resume.physical);
  if (resume.physical.results.size() != resume.members.size() ||
      resume.physical.cancelled.size() != resume.members.size() ||
      resume.physical.selected_tokens.size() != resume.members.size() ||
      resume.physical.aggregate_decode_completed.size() !=
          resume.members.size() ||
      resume.runtimes.size() != resume.members.size())
    process_fatal_invariant("Gemma 4 deferred completion storage");
  return {claim.slot_index, claim.slot, claim.observation_association};
}

void Gemma4MultiRequestService::settle_deferred_vulkan_round(
    DeferredVulkanRoundOutcome outcome) {
  const auto completed_at = sample_clock();
  auto &storage = *outcome.slot;
  struct ValidationContext {
    Gemma4MultiRequestService *service;
    DeferredVulkanRoundOutcome *outcome;
  } validation_context{this, &outcome};
  MailboxState::CoordinatorCall validation_call{
      [](void *opaque) {
        auto &context = *static_cast<ValidationContext *>(opaque);
        context.service->validate_deferred_round_for_delivery_coordinator(
            *context.outcome);
      },
      &validation_context};
  mailbox_->run_settlement_batch(storage.reservations, validation_call);

  // Provider resume and coroutine resume remain separate transitions. Only
  // validated non-cancelled results enter E02 outside coordinator authority.
  for (std::size_t index = 0; index < storage.members.size(); ++index) {
    if (storage.physical.cancelled[index]) {
      storage.completion_applied.push_back(0);
      continue;
    }
    if (!storage.runtimes[index])
      process_fatal_invariant("Gemma 4 deferred completion runtime");
    complete_physical_operation(*storage.runtimes[index],
                                storage.members[index].pending.sequence,
                                std::move(storage.physical.results[index]));
    storage.completion_applied.push_back(1);
  }

  struct Context {
    Gemma4MultiRequestService *service;
    DeferredVulkanRoundOutcome outcome;
    std::chrono::steady_clock::time_point completed_at;
  } context{this, std::move(outcome), completed_at};
  const auto storage_index = context.outcome.slot_index;
  auto *const retained_storage = context.outcome.slot;
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->settle_deferred_vulkan_round_coordinator(
            std::move(context.outcome), context.completed_at);
      },
      &context};
  mailbox_->run_settlement_batch(storage.reservations, call);
  if (test_only_hold_before_deferred_slot_return_.load(
          std::memory_order_acquire)) {
    std::unique_lock lock(test_only_clock_serialization_mutex_);
    test_only_deferred_slot_return_waiting_.fetch_add(
        1, std::memory_order_release);
    test_only_clock_serialization_cv_.notify_all();
    const auto released = [&] {
      return !test_only_hold_before_deferred_slot_return_.load(
          std::memory_order_acquire);
    };
    CpuAsyncExecutionRuntime::blocking_wait_current(released, [&] {
      test_only_clock_serialization_cv_.wait(lock, released);
    });
    test_only_deferred_slot_return_waiting_.fetch_sub(
        1, std::memory_order_release);
  }
  struct ReturnContext {
    Gemma4MultiRequestService *service;
    std::size_t index;
    DeferredVulkanResumeStorage *slot;
  } return_context{this, storage_index, retained_storage};
  // The settlement mailbox has finished borrowing the slot's reservation
  // span. Return its contents and capacity on the coordinator before another
  // ready subset can select this slot or Close can observe a drained phase.
  MailboxState::CoordinatorCall return_call{
      [](void *opaque) {
        auto &context = *static_cast<ReturnContext *>(opaque);
        auto &service = *context.service;
        if (context.index >= service.deferred_vulkan_resume_slots_.size() ||
            context.slot !=
                &service.deferred_vulkan_resume_slots_[context.index] ||
            !context.slot->checked_out || !service.active_external_phases_)
          process_fatal_invariant("dense Gemma 4 deferred resume slot release");
        context.slot->clear();
        context.slot->checked_out = false;
        --service.active_external_phases_;
      },
      &return_context};
  if (!mailbox_->try_run_continuation(return_call))
    process_fatal_invariant(
        "dense Gemma 4 deferred return coordinator stopped");
}

void Gemma4MultiRequestService::
    validate_deferred_round_for_delivery_coordinator(
        DeferredVulkanRoundOutcome &outcome) noexcept {
  outcome.authority.consume();
  auto &storage = *outcome.slot;
  validate_live_observation_locked(
      storage.association, outcome.observation_association,
      storage.physical_executor, storage.physical.observation);
  validate_physical_outcome_locked(storage.members, storage.expectations,
                                   storage.runtimes, storage.physical.results,
                                   storage.backend, storage.submissions, false);
  if (storage.physical.cancelled.size() != storage.members.size())
    process_fatal_invariant("dense Gemma 4 deferred cancellation cardinality");
  if (storage.physical.selected_tokens.size() != storage.members.size() ||
      storage.physical.aggregate_decode_completed.size() !=
          storage.members.size())
    process_fatal_invariant("dense Gemma 4 deferred aggregate cardinality");
  if (!storage.completion_applied.empty())
    process_fatal_invariant("Gemma 4 deferred completion settlement");
  for (std::size_t index = 0; index < storage.members.size(); ++index) {
    auto &request =
        *requests_.at(storage.members[index].serving.operation.request.value);
    // Cancellation intent can arrive after the provider has completed. Keep
    // that valid result and let the existing all-layer boundary retire the
    // request; intent does not retroactively change the provider disposition.
    // A cancelled provider must still have an actual cancellation winner.
    const bool cancellation_requested =
        coordinator_observe_cancellation(request);
    if (storage.physical.cancelled[index] && !cancellation_requested)
      process_fatal_invariant("dense Gemma 4 deferred cancellation identity");
    const auto &result = storage.physical.results[index];
    if (storage.physical.cancelled[index]
            ? !std::holds_alternative<std::monostate>(result)
            : !result_matches_operation(storage.members[index].pending.kind,
                                        result))
      process_fatal_invariant("Gemma 4 deferred result association");
  }
  consume_live_observation_locked(storage.association,
                                  outcome.observation_association);
}

void Gemma4MultiRequestService::settle_deferred_vulkan_round_coordinator(
    DeferredVulkanRoundOutcome outcome,
    std::chrono::steady_clock::time_point completed_at) {
  outcome.settlement_authority.consume();
  if (outcome.authority.active())
    process_fatal_invariant("Gemma 4 unvalidated deferred settlement");
  auto &storage = *outcome.slot;
  if (storage.backend != vulkan_backend_ ||
      storage.physical_executor != physical_executor_ ||
      !storage.physical_executor->validate_observation(
          outcome.observation_association, storage.physical.observation) ||
      storage.completion_applied.size() != storage.members.size())
    process_fatal_invariant("Gemma 4 validated deferred settlement");
  for (std::size_t index = 0; index < storage.members.size(); ++index)
    if (storage.completion_applied[index] !=
        static_cast<std::uint8_t>(!storage.physical.cancelled[index]))
      process_fatal_invariant("Gemma 4 deferred delivery association");
  apply_physical_observation_locked(storage.physical.observation);
  for (std::size_t index = 0; index < storage.members.size(); ++index) {
    const auto &member = storage.members[index];
    auto &request = *requests_.at(member.serving.operation.request.value);
    if (request.vulkan_submission != storage.submissions[index])
      process_fatal_invariant("dense Gemma 4 deferred origin submission");
    auto &origin_lease = storage.origin_leases[index];
    auto &origin = deferred_vulkan_origins_->origin(origin_lease);
    const auto member_index = origin_lease.member_index();
    if (!origin.storage || !origin.storage->checked_out ||
        member_index >= origin.member_count ||
        origin.storage->provider_submissions[member_index].is_valid() ||
        origin.storage->members[member_index].serving.operation !=
            member.serving.operation)
      process_fatal_invariant("dense Gemma 4 deferred origin settlement");
    auto settled_origin =
        deferred_vulkan_origins_->settle(std::move(origin_lease));
    if (settled_origin) {
      counters_.total_batch_latency +=
          completed_at - settled_origin->claimed_at;
      const auto origin_index = settled_origin->storage_index;
      auto *const origin_storage = settled_origin->storage;
      mailbox_->release_physical_storage(origin_index, origin_storage);
    }
    request.vulkan_attention_pending = false;
    if (storage.physical.cancelled[index]) {
      const auto id = RequestId{request.handle.request_id.raw_id()};
      if (scheduler_->has_active_request(id) && !scheduler_->cancel(id))
        process_fatal_invariant(
            "dense Gemma 4 deferred scheduler cancellation");
      finish_locked(
          request,
          {request.handle, std::nullopt, true, std::move(request.generated)},
          completed_at);
      continue;
    }
    counters_.total_operation_latency +=
        completed_at - request.operation_claimed_at;
    if (scheduler_->complete_operation(member.serving.operation) !=
        ServingCompletionDisposition::Applied)
      process_fatal_invariant("dense Gemma 4 deferred scheduler completion");
    counters_.record_provider_operation_completion();
    request.operation.reset();
    if (storage.physical.aggregate_decode_completed[index]) {
      settle_aggregate_decode_locked(
          request, storage.physical.selected_tokens[index], completed_at);
    } else {
      settle_unit_locked(request, completed_at,
                          storage.physical.selected_tokens[index]);
    }
  }
  // The worker still owns the reservation span after this settlement. Its
  // separate coordinator return retires the phase after that borrow ends.
}
#endif

bool Gemma4MultiRequestService::worker_main(bool one_claim) noexcept {
  try {
    bool processed = false;
    for (;;) {
      bool closed = false;
      auto lease = one_claim ? mailbox_->primary_work.try_take()
                             : mailbox_->primary_work.wait_take(closed);
      if (!lease) {
        if (closed || one_claim)
          break;
        continue;
      }
      processed = true;
      auto &work = lease->claim();
      const bool request_scoped =
          work.kind == PrimaryWork::Kind::Sampling ||
          work.kind == PrimaryWork::Kind::ProgressCallback ||
          work.kind == PrimaryWork::Kind::CompletionCallback;
      const auto request_index = work.request_index;
      try {
        switch (work.kind) {
        case PrimaryWork::Kind::Drive:
          if (auto claim = claim_physical_round()) {
            auto outcome = execute_physical_round(std::move(*claim));
#ifdef VULFORMER_ENABLE_VULKAN
            if (outcome.storage->physical.vulkan_attention_deferred)
              retain_deferred_vulkan_round(std::move(outcome));
            else
#endif
              settle_physical_round(std::move(outcome));
          }
          break;
        case PrimaryWork::Kind::Planning:
          settle_planning(execute_planning(std::move(*work.planning)));
          break;
        case PrimaryWork::Kind::Physical: {
          auto outcome = execute_physical_round(std::move(*work.physical));
#ifdef VULFORMER_ENABLE_VULKAN
          if (outcome.storage->physical.vulkan_attention_deferred)
            retain_deferred_vulkan_round(std::move(outcome));
          else
#endif
            settle_physical_round(std::move(outcome));
          break;
        }
#ifdef VULFORMER_ENABLE_VULKAN
        case PrimaryWork::Kind::DeferredVulkan:
          settle_deferred_vulkan_round(
              execute_deferred_vulkan_round(std::move(*work.deferred)));
          break;
        case PrimaryWork::Kind::DirectCompiledDecode:
          settle_direct_compiled_decode(execute_direct_compiled_decode(
              std::move(*work.direct_compiled_decode)));
          break;
#endif
        case PrimaryWork::Kind::Sampling:
          if (!work.reservation || !work.logits.is_valid() ||
              !work.suppressed || !work.sampler)
            process_fatal_invariant("dense Gemma 4 sampling claim");
          if (work.job_kind == ServingJobKind::DecodeStep &&
              test_only_hold_after_decode_commit_.load(
                  std::memory_order_acquire)) {
            std::unique_lock lock(test_only_clock_serialization_mutex_);
            test_only_decode_commit_waiting_.store(true,
                                                   std::memory_order_release);
            test_only_clock_serialization_cv_.notify_all();
            test_only_clock_serialization_cv_.wait(lock, [&] {
              return !test_only_hold_after_decode_commit_.load(
                  std::memory_order_acquire);
            });
            test_only_decode_commit_waiting_.store(false,
                                                   std::memory_order_release);
          }
          if (work.teacher_token) {
            work.token = *work.teacher_token;
          } else if (work.sampler->policy().temperature > 0.0f) {
            const auto *values = reinterpret_cast<const float *>(
                work.logits.storage()->host_ptr() + work.logits.offset_bytes());
            work.token = work.sampler->select_from_row_with_draw(
                std::span(values, work.logits.desc().element_count)
                    .last(work.vocabulary_size),
                work.sampling_draw.value(),
                *work.suppressed);
          } else {
            work.token = work.sampler->select_checked_greedy(
                work.logits, work.vocabulary_size, *work.suppressed);
          }
          work.logit_observer.observe(
              work.token, std::span(reinterpret_cast<const float *>(
                                        work.logits.storage()->host_ptr() +
                                        work.logits.offset_bytes()),
                                    work.logits.desc().element_count)
                              .last(work.vocabulary_size));
          if (test_only_sampling_capture_enabled_ &&
              test_only_sampling_observation_count_ <
                  test_only_sampling_observations_.size()) {
            auto &observation = test_only_sampling_observations_
                [test_only_sampling_observation_count_];
            const auto row =
                static_cast<std::size_t>(work.logits.desc().shape[0] - 1);
            const auto *values = reinterpret_cast<const float *>(
                work.logits.storage()->host_ptr() + work.logits.offset_bytes());
            observation.authoritative_last_row_logits.assign(
                values + row * work.vocabulary_size,
                values + (row + 1) * work.vocabulary_size);
            observation.selected_token = work.token;
          }
          {
            struct Context {
              Gemma4MultiRequestService *service;
              PrimaryWork *work;
            } context{this, &work};
            MailboxState::CoordinatorCall settlement{
                [](void *opaque) {
                  auto &context = *static_cast<Context *>(opaque);
                  context.service->coordinator_apply_primary(context.work);
                },
                &context};
            mailbox_->run_settlement(*work.reservation, settlement);
          }
          break;
        case PrimaryWork::Kind::ProgressCallback:
          if (work.progress) {
            Gemma4CallbackReentryScope scope(mailbox_.get());
            work.callback_result = work.progress->callback(
                work.handle.request_id.raw_id(), work.token);
          }
          work.completed_at = sample_clock();
          {
            struct Context {
              Gemma4MultiRequestService *service;
              PrimaryWork *work;
            } context{this, &work};
            MailboxState::CoordinatorCall settlement{
                [](void *opaque) {
                  auto &context = *static_cast<Context *>(opaque);
                  context.service->coordinator_apply_primary(context.work);
                },
                &context};
            mailbox_->run_settlement(*work.reservation, settlement);
          }
          break;
        case PrimaryWork::Kind::CompletionCallback:
          if (work.completion) {
            Gemma4CallbackReentryScope scope(mailbox_.get());
            work.completion->callback(work.handle.request_id.raw_id());
          }
          work.completed_at = sample_clock();
          {
            struct Context {
              Gemma4MultiRequestService *service;
              PrimaryWork *work;
            } context{this, &work};
            MailboxState::CoordinatorCall settlement{
                [](void *opaque) {
                  auto &context = *static_cast<Context *>(opaque);
                  context.service->coordinator_apply_primary(context.work);
                },
                &context};
            mailbox_->run_settlement(*work.reservation, settlement);
          }
          break;
        }
      } catch (...) {
        // Keep the live claim intact: unwinding its strict lease would hide
        // this original error behind the destructor's invariant diagnostic.
        const std::array context{
            ProcessFatalContextValue{"work_kind",
                                     static_cast<std::uint64_t>(work.kind)},
            ProcessFatalContextValue{"request_scoped", request_scoped},
            ProcessFatalContextValue{"request_index", request_index}};
        process_fatal_current_exception("dense Gemma 4 primary work", context);
      }
      auto retirement = mailbox_->coordinator.begin_outbound_retirement();
      lease->retire();
      if (request_scoped)
        retirement.publish_request_control(request_index);
      else
        retirement.publish_local_ready();
      if (one_claim)
        break;
    }
    return processed;
  } catch (...) {
    process_fatal_invariant("dense Gemma 4 primary worker");
  }
}

// Release terminal request resources outside coordinator ownership, then
// settle the exact preallocated terminal cell publication.
void Gemma4MultiRequestService::observation_worker_main() noexcept {
  try {
    for (;;) {
      bool closed = false;
      auto lease = mailbox_->observation_work.wait_take(closed);
      if (!lease) {
        if (closed)
          return;
        continue;
      }
      auto &work = lease->claim();
      if (!work.retired_request || !work.reservation ||
          work.retired_request->handle.request_id != work.handle.request_id ||
          work.retired_request->handle.request_epoch !=
              work.handle.request_epoch)
        process_fatal_invariant("dense Gemma 4 terminal cleanup claim");
#ifdef VULFORMER_ENABLE_VULKAN
      if (work.backend && work.submission.is_valid())
        work.backend->release_request(work.handle.request_id,
                                      work.handle.request_epoch);
#endif
      // No terminal publication may precede release of its retained plan,
      // physical pages and future GPU allocation claim.
      work.retired_request->runtime.reset();
      work.retired_request->plan.reset();
      work.retired_request->scheduler_plan.reset();
#ifdef VULFORMER_ENABLE_VULKAN
      work.retired_request->decode_layers.clear();
#endif
      if (work.paged)
        work.paged->discard();
      work.paged.reset();
#ifdef VULFORMER_ENABLE_VULKAN
      if (scheduler_slot_reservations_)
        (void)scheduler_slot_reservations_->release_tokens_if_reserved(
            RequestId{work.handle.request_id.raw_id()});
      work.retired_request->gpu_reservation.reset();
#endif
      struct Context {
        Gemma4MultiRequestService *service;
        ObservationWork *work;
      } context{this, &work};
      MailboxState::CoordinatorCall settlement{
          [](void *opaque) {
            auto &context = *static_cast<Context *>(opaque);
            context.service->coordinator_apply_observation(context.work);
          },
          &context};
      mailbox_->run_settlement(*work.reservation, settlement);
      work.retired_request->settlement_reservation->retire();
      work.retired_request->settlement_reservation.reset();
      const auto terminal_index = work.terminal_cell_index;
      const auto handle = work.handle;
      mailbox_->finish_terminal_cleanup(terminal_index, handle);
      auto retirement = mailbox_->coordinator.begin_outbound_retirement();
      lease->retire();
      retirement.publish_local_ready();
    }
  } catch (...) {
    process_fatal_invariant("dense Gemma 4 observation worker");
  }
}

Gemma4MultiRequestService::Request *Gemma4MultiRequestService::find_locked(
    Gemma4MultiRequestHandle handle) noexcept {
  const auto found = requests_.find(handle.request_id.raw_id());
  if (found == requests_.end() ||
      found->second->handle.request_epoch != handle.request_epoch)
    return nullptr;
  return found->second.get();
}

// Arm one request-indexed coordinator continuation without creating a second
// family-specific ready queue.
void Gemma4MultiRequestService::coordinator_arm_request(
    Request &request) noexcept {
  request.coordinator_stage_generation =
      mailbox_->publish_coordinator_stage(request.request_control_index);
}

// Requeue the same exact request stage after bounded outbound capacity was
// unavailable.
void Gemma4MultiRequestService::coordinator_rearm_request(
    Request &request) noexcept {
  mailbox_->coordinator_ready.rearm(request.request_control_index,
                                    request.coordinator_stage_generation);
}

// Read the public cancellation winner without waiting for its queued
// coordinator continuation to become the next consumed event.
bool Gemma4MultiRequestService::coordinator_observe_cancellation(
    Request &request) noexcept {
  auto &control = *mailbox_->request_controls[request.request_control_index];
  const auto ingress = control.ingress.load(std::memory_order_acquire);
  if (ingress ==
      MailboxState::RequestControlCell::IngressState::CancellationRequested)
    request.cancellation_requested = true;
  else if (ingress != MailboxState::RequestControlCell::IngressState::Live &&
           ingress != MailboxState::RequestControlCell::IngressState::Terminal)
    process_fatal_invariant("dense Gemma 4 cancellation observation");
  return request.cancellation_requested;
}

// Linearize a terminal sample before its token, result, and callbacks become
// visible so a later public cancellation cannot report success.
bool Gemma4MultiRequestService::coordinator_claim_terminal_success(
    Request &request) noexcept {
  auto &control = *mailbox_->request_controls[request.request_control_index];
  auto expected = MailboxState::RequestControlCell::IngressState::Live;
  if (control.ingress.compare_exchange_strong(
          expected, MailboxState::RequestControlCell::IngressState::Terminal,
          std::memory_order_acq_rel, std::memory_order_acquire)) {
    mailbox_->finish_execution_control(request.request_control_index);
    test_only_trace_coordinator_thread(
        Gemma4CoordinatorTestEvent::TerminalSuccessLinearized);
    return true;
  }
  if (expected !=
      MailboxState::RequestControlCell::IngressState::CancellationRequested)
    process_fatal_invariant("dense Gemma 4 terminal ingress race");
  request.cancellation_requested = true;
  return false;
}

// Complete cancellation's winning ingress transition or verify that success
// already owned the terminal outcome before result construction.
void Gemma4MultiRequestService::coordinator_publish_terminal_ingress(
    Request &request) noexcept {
  if (!request.result)
    process_fatal_invariant("dense Gemma 4 missing terminal result");
  auto &control = *mailbox_->request_controls[request.request_control_index];
  if (request.result->cancelled) {
    auto expected =
        MailboxState::RequestControlCell::IngressState::CancellationRequested;
    if (!control.ingress.compare_exchange_strong(
            expected, MailboxState::RequestControlCell::IngressState::Terminal,
            std::memory_order_acq_rel, std::memory_order_acquire))
      process_fatal_invariant("dense Gemma 4 cancelled terminal ingress");
    return;
  }
  if (control.ingress.load(std::memory_order_acquire) !=
      MailboxState::RequestControlCell::IngressState::Terminal)
    process_fatal_invariant("dense Gemma 4 successful terminal ingress");
}

// Apply one sampled token after optional callback settlement and choose only
// the existing Gemma 4 pause, terminal, or decode continuation.
void Gemma4MultiRequestService::apply_sampled_continuation(
    Request &request) noexcept {
  if (!request.unit ||
#ifdef VULFORMER_ENABLE_VULKAN
      (!request.sampled_direct_scheduler_completion_pending &&
       (!request.plan || !request.runtime))
#else
      !request.plan || !request.runtime
#endif
  )
    process_fatal_invariant("dense Gemma 4 sampled continuation");
  request.plan.reset();
  request.runtime.reset();
  request.scheduler_plan.reset();
#ifdef VULFORMER_ENABLE_VULKAN
  request.decode_layers.clear();
#endif
#ifdef VULFORMER_ENABLE_VULKAN
  if (request.sampled_direct_scheduler_completion_pending) {
    scheduler_->complete_compiled_decode_job(*request.unit,
                                             request.progress_blocked);
    request.sampled_direct_scheduler_completion_pending = false;
  } else {
#endif
    if (request.progress_blocked)
      scheduler_->complete_current_unit_and_pause(*request.unit);
    else
      scheduler_->complete_current_unit(*request.unit);
#ifdef VULFORMER_ENABLE_VULKAN
  }
#endif
  request.unit.reset();
  if (request.sampled_eos || request.sampled_maximum) {
    const auto committed = request.paged->committed_tokens();
    Gemma4GenerationResult generation{
        request.submission.prompt.size(),
        std::move(request.generated),
        request.sampled_eos ? GreedyGenerationStopReason::EndOfSequence
                            : GreedyGenerationStopReason::MaximumNewTokens,
        request.prefill_jobs,
        request.decode_jobs,
        static_cast<std::size_t>(committed)};
    scheduler_->finish_request(RequestId{request.handle.request_id.raw_id()},
                               request.handle.request_epoch);
    finish_locked(request, {request.handle, std::move(generation), false, {}},
                  request.external_completed_at);
  } else {
    request.decode_token = request.sampled_token;
    request.phase = Gemma4MultiRequestPhase::Decode;
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_ &&
        vulkan_backend_->constrained_decode_enabled() &&
        vulkan_backend_->has_compiled_decode_program())
      direct_compiled_decode_probe_priority_ = true;
#endif
  }
}

// Settle sampling or callback work while the exact request reservation is
// consumed by the canonical coordinator.
void Gemma4MultiRequestService::coordinator_apply_primary(
    void *opaque) noexcept {
  auto &work = *static_cast<PrimaryWork *>(opaque);
  auto *request = find_locked(work.handle);
  if (!request || !request->settlement_reservation ||
      work.reservation != &*request->settlement_reservation ||
      request->request_control_index != work.request_index)
    process_fatal_invariant("dense Gemma 4 primary settlement authority");
  if (!active_external_phases_)
    process_fatal_invariant("dense Gemma 4 external phase accounting");
  --active_external_phases_;
  switch (work.kind) {
  case PrimaryWork::Kind::Sampling: {
    if (request->external_stage != Request::ExternalStage::SamplingInFlight ||
        !work.logits.is_valid())
      process_fatal_invariant("dense Gemma 4 sampling settlement");
    if (test_only_sampling_capture_enabled_ &&
        test_only_sampling_observation_count_ <
            test_only_sampling_observations_.size()) {
      auto &observation = test_only_sampling_observations_
          [test_only_sampling_observation_count_++];
      observation.handle = request->handle;
      observation.job_kind = work.job_kind;
      observation.logical_token_begin = work.logical_token_begin;
      observation.committed_kv_tokens = work.committed_kv_tokens;
    }
    request->sampling_logits = {};
    request->external_completed_at = work.completed_at;
    request->sampled_token = work.token;
    request->sampled_eos =
        !work.teacher_token &&
        request->submission.generation.eos_token_ids.count(work.token) != 0;
    request->sampled_maximum = request->generated.size() + 1 ==
                               request->submission.generation.max_new_tokens;
    request->external_stage = Request::ExternalStage::None;
    if (coordinator_observe_cancellation(*request)) {
      finish_locked(
          *request,
          {request->handle, std::nullopt, true, std::move(request->generated)},
          work.completed_at);
      return;
    }
    if ((request->sampled_eos || request->sampled_maximum) &&
        !coordinator_claim_terminal_success(*request)) {
      finish_locked(
          *request,
          {request->handle, std::nullopt, true, std::move(request->generated)},
          work.completed_at);
      return;
    }
    coordinator_apply_sampled_token(*request, work.teacher_token.has_value());
    return;
  }
  case PrimaryWork::Kind::ProgressCallback: {
    if (request->external_stage != Request::ExternalStage::ProgressInFlight)
      process_fatal_invariant("dense Gemma 4 progress settlement");
    const auto resume =
        mailbox_->request_controls[request->request_control_index]
            ->resume_generation.load(std::memory_order_acquire);
    const auto settlement = settle_bounded_service_progress_resume(
        work.resume_generation_at_claim, resume);
    request->applied_resume_generation = settlement.consumed_generation;
    request->external_completed_at = work.completed_at;
    request->external_stage = Request::ExternalStage::None;
    if (coordinator_observe_cancellation(*request)) {
      finish_locked(
          *request,
          {request->handle, std::nullopt, true, std::move(request->generated)},
          work.completed_at);
      return;
    }
    if (!work.callback_result && !request->sampled_eos &&
        !request->sampled_maximum && !settlement.resumed_during_callback) {
      request->progress_blocked = true;
      ++blocked_progress_;
    }
    apply_sampled_continuation(*request);
    test_only_trace_coordinator_thread(
        request->progress_blocked
            ? Gemma4CoordinatorTestEvent::ProgressCallbackSettledBlocked
            : Gemma4CoordinatorTestEvent::ProgressCallbackSettledContinued);
    return;
  }
  case PrimaryWork::Kind::CompletionCallback:
    if (request->external_stage != Request::ExternalStage::CompletionInFlight)
      process_fatal_invariant("dense Gemma 4 completion settlement");
    request->external_stage = Request::ExternalStage::TerminalReady;
    coordinator_arm_request(*request);
    return;
  case PrimaryWork::Kind::Drive:
  case PrimaryWork::Kind::Planning:
  case PrimaryWork::Kind::Physical:
#ifdef VULFORMER_ENABLE_VULKAN
  case PrimaryWork::Kind::DeferredVulkan:
  case PrimaryWork::Kind::DirectCompiledDecode:
#endif
    process_fatal_invariant("dense Gemma 4 invalid primary settlement");
  }
  process_fatal_invariant("dense Gemma 4 unknown primary settlement");
}

// Publish the terminal result only after the worker released request-scoped
// KV and backend resources.
void Gemma4MultiRequestService::coordinator_apply_observation(
    void *opaque) noexcept {
  auto &work = *static_cast<ObservationWork *>(opaque);
  if (!work.retired_request ||
      work.retired_request->handle.request_id != work.handle.request_id ||
      work.retired_request->handle.request_epoch != work.handle.request_epoch ||
      !work.retired_request->result)
    process_fatal_invariant("dense Gemma 4 terminal cleanup settlement");
  if (work.retired_request->planned_kv_pages > planned_kv_pages_ ||
      !planned_kv_slots_)
    process_fatal_invariant("dense Gemma 4 terminal KV accounting");
  planned_kv_pages_ -= work.retired_request->planned_kv_pages;
  --planned_kv_slots_;
  work.retired_request->planned_kv_pages = 0;
  mailbox_->publish_terminal_result(work.terminal_cell_index, work.handle,
                                    work.retired_request->result);
  {
    std::lock_guard lock(mailbox_->registry_mutex);
    auto &control = *mailbox_->request_controls[work.request_index];
    if (control.ingress.load(std::memory_order_acquire) !=
            MailboxState::RequestControlCell::IngressState::Terminal ||
        control.request_id.load(std::memory_order_relaxed) !=
            work.handle.request_id.raw_id() ||
        control.request_epoch.load(std::memory_order_relaxed) !=
            work.handle.request_epoch)
      process_fatal_invariant("dense Gemma 4 terminal control authority");
    control.request_id.store(0, std::memory_order_relaxed);
    control.request_epoch.store(0, std::memory_order_relaxed);
    control.resume_generation.store(0, std::memory_order_relaxed);
    control.ingress.store(MailboxState::RequestControlCell::IngressState::Free,
                          std::memory_order_release);
    mailbox_->free_request_controls.push_authorized(work.request_index);
  }
  ++counters_.kv_release_events;
}

// Record cancellation intent and consume progress-resume ingress for one
// fixed request-control cell; active traversals retain their physical owners.
void Gemma4MultiRequestService::coordinator_apply_request_control(
    std::size_t index) noexcept {
  if (index >= mailbox_->request_controls.size())
    process_fatal_invariant("dense Gemma 4 request-control index");
  auto &cell = *mailbox_->request_controls[index];
  const auto ingress = cell.ingress.load(std::memory_order_acquire);
  if (ingress == MailboxState::RequestControlCell::IngressState::Free ||
      ingress == MailboxState::RequestControlCell::IngressState::Terminal)
    return;
  const Gemma4MultiRequestHandle handle{
      ModelExecutionRequestId(cell.request_id.load(std::memory_order_relaxed)),
      cell.request_epoch.load(std::memory_order_relaxed)};
  auto *request = find_locked(handle);
  if (!request || request->request_control_index != index)
    process_fatal_invariant("dense Gemma 4 live request-control");
  const auto resume = cell.resume_generation.load(std::memory_order_acquire);
  if (resume != request->applied_resume_generation &&
      request->external_stage != Request::ExternalStage::ProgressInFlight) {
    request->applied_resume_generation = resume;
    if (request->progress_blocked && !request->cancellation_requested) {
      scheduler_->resume_paused_request(
          RequestId{request->handle.request_id.raw_id()},
          request->handle.request_epoch);
      request->progress_blocked = false;
      if (!blocked_progress_)
        process_fatal_invariant("dense Gemma 4 blocked progress accounting");
      --blocked_progress_;
    }
  }
  if (ingress !=
      MailboxState::RequestControlCell::IngressState::CancellationRequested)
    return;
  request->cancellation_requested = true;
  const auto cancel_ticks =
      mailbox_->cancellation_time_ticks[index].load(std::memory_order_acquire);
  const auto cancelled_at = std::chrono::steady_clock::time_point(
      std::chrono::steady_clock::duration(cancel_ticks));
  // Cancellation is intent until this request's complete layer traversal
  // settles. Forwarding it to a single attention boundary can invalidate the
  // activation needed by the already prepared PLE and later layers. Existing
  // semantic/aggregate settlement consumes the intent at the all-layer end.
  if (request->external_stage == Request::ExternalStage::SamplingReady) {
    request->sampling_logits = {};
    request->external_stage = Request::ExternalStage::None;
  } else if (request->external_stage == Request::ExternalStage::ProgressReady) {
    request->external_stage = Request::ExternalStage::None;
  }
  if (request->external_stage != Request::ExternalStage::None ||
      request->planning_in_flight || request->operation
#ifdef VULFORMER_ENABLE_VULKAN
      || request->vulkan_attention_pending
#endif
  )
    return;
  if (!request->scheduler_submitted) {
    const auto found = std::find(pending_.begin(), pending_.end(),
                                 request->handle.request_id.raw_id());
    if (found == pending_.end() || !mailbox_->pending_requests)
      process_fatal_invariant("dense Gemma 4 pending cancellation");
    pending_.erase(found);
    --mailbox_->pending_requests;
  } else {
    const auto id = RequestId{request->handle.request_id.raw_id()};
    if (scheduler_->has_active_request(id) && !scheduler_->cancel(id))
      process_fatal_invariant("dense Gemma 4 scheduler cancellation");
  }
  finish_locked(
      *request,
      {request->handle, std::nullopt, true, std::move(request->generated)},
      cancelled_at);
}

// Consume local or E06 provider readiness without polling or scanning outside
// the coordinator.
void Gemma4MultiRequestService::coordinator_apply_readiness(
    std::size_t index, std::uint64_t generation) noexcept {
  if (index == 0)
    return;
#ifdef VULFORMER_ENABLE_VULKAN
  if (index != 1 || !vulkan_backend_ || !generation)
    process_fatal_invariant("dense Gemma 4 readiness source");
  collect_vulkan_ready_routes_locked();
  mailbox_->coordinator.rearm_provider_if_advanced(
      0, vulkan_backend_->attention_readiness_generation().value());
#else
  (void)generation;
  process_fatal_invariant("dense Gemma 4 readiness without Vulkan");
#endif
}

// Move one terminal request into request-scoped cleanup work; all destructive
// payload retirement then occurs outside coordinator authority.
void Gemma4MultiRequestService::prepare_terminal(Request &request) noexcept {
  if (!request.result ||
      request.external_stage != Request::ExternalStage::TerminalReady ||
      mailbox_->observation_work.live() ==
          mailbox_->observation_work.capacity()) {
    coordinator_rearm_request(request);
    return;
  }
  coordinator_publish_terminal_ingress(request);
  ObservationWork work;
  work.handle = request.handle;
  work.request_index = request.request_control_index;
  work.terminal_cell_index = request.terminal_cell_index;
  work.reservation = &*request.settlement_reservation;
  mailbox_->begin_terminal_cleanup(work.terminal_cell_index, work.handle);
#ifdef VULFORMER_ENABLE_VULKAN
  if (request.vulkan_admitted) {
    vulkan_route_targets_->unbind(request.vulkan_submission, &request);
    work.backend = vulkan_backend_;
    work.submission = request.vulkan_submission;
    request.vulkan_admitted = false;
  }
#endif
  work.paged = std::move(request.paged);
  const auto identity = request.handle.request_id.raw_id();
  auto node = requests_.extract(identity);
  if (node.empty() || node.mapped().get() != &request)
    process_fatal_invariant("dense Gemma 4 terminal extraction");
  work.retired_request = std::move(node.mapped());
  if (work.retired_request->scheduler_submitted) {
    if (!mailbox_->executing_requests)
      process_fatal_invariant("dense Gemma 4 executing retirement");
    --mailbox_->executing_requests;
  }
  work.retired_request->external_stage =
      Request::ExternalStage::CleanupInFlight;
  mailbox_->observation_work.publish_authorized(std::move(work));
}

void Gemma4MultiRequestService::publish_terminal(Request &request) noexcept {
  prepare_terminal(request);
}

// Consume request-indexed continuations, then publish at most one drive slot
// when scheduler or provider authority can make progress.
void Gemma4MultiRequestService::coordinator_after_event() noexcept {
  try {
    test_only_trace_coordinator_thread();
    const auto ready_count = mailbox_->coordinator_ready.size();
    for (std::size_t count = 0; count < ready_count; ++count) {
      const auto ready = mailbox_->coordinator_ready.try_take();
      if (!ready)
        process_fatal_invariant("dense Gemma 4 coordinator ready dequeue");
      const auto [index, generation] = *ready;
      auto &control = *mailbox_->request_controls[index];
      const Gemma4MultiRequestHandle handle{
          ModelExecutionRequestId(
              control.request_id.load(std::memory_order_relaxed)),
          control.request_epoch.load(std::memory_order_relaxed)};
      auto *request = find_locked(handle);
      if (!request || request->request_control_index != index ||
          request->coordinator_stage_generation != generation)
        process_fatal_invariant("dense Gemma 4 coordinator target generation");
      if (request->external_stage == Request::ExternalStage::TerminalReady) {
        publish_terminal(*request);
        continue;
      }
      if (request->external_stage != Request::ExternalStage::SamplingReady &&
          request->external_stage != Request::ExternalStage::ProgressReady &&
          request->external_stage != Request::ExternalStage::CompletionReady)
        continue;
      if (mailbox_->primary_work.live() == mailbox_->primary_work.capacity()) {
        coordinator_rearm_request(*request);
        break;
      }
      PrimaryWork work;
      work.handle = request->handle;
      work.request_index = request->request_control_index;
      work.reservation = &*request->settlement_reservation;
      if (request->external_stage == Request::ExternalStage::SamplingReady) {
        work.kind = PrimaryWork::Kind::Sampling;
        work.logits = std::move(request->sampling_logits);
        work.vocabulary_size = request->submission.generation.vocabulary_size;
        work.suppressed = &request->submission.generation.suppressed_token_ids;
        work.sampler = &request->sampler;
        work.logit_observer = request->submission.generation.logit_observer.for_step(
            request->generated.size());
        work.teacher_token =
            request->submission.generation.teacher_forcing.token_for_step(
                request->generated.size());
        work.sampling_draw = work.sampler->prepare_selection(
            request->generated.size(), work.teacher_token.has_value());
        work.job_kind = request->unit->job_kind;
        work.logical_token_begin = request->unit->logical_token_begin;
        work.committed_kv_tokens = request->paged->committed_tokens();
        work.completed_at = request->external_completed_at;
        request->external_stage = Request::ExternalStage::SamplingInFlight;
      } else if (request->external_stage ==
                 Request::ExternalStage::ProgressReady) {
        work.kind = PrimaryWork::Kind::ProgressCallback;
        work.progress =
            mailbox_->progress_callback.load(std::memory_order_acquire);
        work.callback_generation =
            work.progress ? work.progress->generation : 0;
        work.resume_generation_at_claim =
            control.resume_generation.load(std::memory_order_acquire);
        work.token = request->sampled_token;
        request->external_stage = Request::ExternalStage::ProgressInFlight;
      } else {
        work.kind = PrimaryWork::Kind::CompletionCallback;
        work.completion =
            mailbox_->completion_callback.load(std::memory_order_acquire);
        work.callback_generation =
            work.completion ? work.completion->generation : 0;
        request->external_stage = Request::ExternalStage::CompletionInFlight;
      }
      ++active_external_phases_;
      mailbox_->publish_primary_work(std::move(work));
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_) {
      if (mailbox_->lifecycle != Gemma4MultiRequestLifecycle::Running &&
          mailbox_->lifecycle != Gemma4MultiRequestLifecycle::Stopping) {
        publish_snapshot_freeze_locked();
        return;
      }
      // Retain provider readiness even while the physical executor is still
      // publishing its deferred round; only resume claims wait for settlement.
      collect_vulkan_ready_routes_locked();
      // Admit prepared requests, then expose each fallible semantic plan as
      // an independent bounded Runnable claim. Physical selection no longer
      // waits for the one Drive worker to finish every plan in sequence.
      admit_pending_locked(sample_clock());
      if (mailbox_->primary_work.live() < mailbox_->primary_work.capacity())
        if (auto direct = claim_direct_compiled_decode_coordinator()) {
          PrimaryWork work;
          work.kind = PrimaryWork::Kind::DirectCompiledDecode;
          work.direct_compiled_decode.emplace(std::move(*direct));
          mailbox_->publish_primary_work(std::move(work));
        }
      while (mailbox_->primary_work.live() <
             mailbox_->primary_work.capacity()) {
        bool unit_polled = false;
        auto planning = claim_planning_coordinator(sample_clock(), unit_polled);
        if (planning) {
          PrimaryWork work;
          work.kind = PrimaryWork::Kind::Planning;
          work.reservation = planning->reservation;
          work.planning.emplace(std::move(*planning));
          mailbox_->publish_primary_work(std::move(work));
        } else if (!unit_polled) {
          break;
        }
      }
      while (mailbox_->primary_work.live() <
             mailbox_->primary_work.capacity()) {
        bool deferred_published = false;
        if (has_ready_vulkan_round_locked()) {
          if (auto deferred = claim_deferred_vulkan_round_coordinator()) {
            PrimaryWork work;
            work.kind = PrimaryWork::Kind::DeferredVulkan;
            work.deferred.emplace(std::move(*deferred));
            mailbox_->publish_primary_work(std::move(work));
            deferred_published = true;
          }
        }
        if (!deferred_published) {
          if (auto physical = claim_physical_round_coordinator(
                  sample_clock(), planning_requests_ != 0, false)) {
            PrimaryWork work;
            work.kind = PrimaryWork::Kind::Physical;
            work.physical.emplace(std::move(*physical));
            mailbox_->publish_primary_work(std::move(work));
          } else {
            break;
          }
        }
      }
      publish_snapshot_freeze_locked();
      return;
    }
#endif
    if ((mailbox_->lifecycle != Gemma4MultiRequestLifecycle::Running &&
         mailbox_->lifecycle != Gemma4MultiRequestLifecycle::Stopping) ||
        mailbox_->primary_work.live() == mailbox_->primary_work.capacity() ||
        drive_outstanding_) {
      publish_snapshot_freeze_locked();
      return;
    }
// E06 readiness becomes executable only after the coordinator moves the exact
// retained round and routes into the fixed deferred-worker claim.
#ifdef VULFORMER_ENABLE_VULKAN
    if (has_ready_vulkan_round_locked()) {
      auto claim = claim_deferred_vulkan_round_coordinator();
      if (claim) {
        PrimaryWork work;
        work.kind = PrimaryWork::Kind::DeferredVulkan;
        work.deferred.emplace(std::move(*claim));
        mailbox_->publish_primary_work(std::move(work));
        publish_snapshot_freeze_locked();
        return;
      }
    }
#endif
    const bool actionable =
        (!pending_.empty() &&
         active_request_count_locked() < limits_.max_active_requests) ||
        (scheduler_->unit_start_queue_size() != 0 &&
         scheduler_->cpu_runnable_queue_size() <
             static_cast<int>(limits_.max_ready_work)) ||
        (!test_only_hold_before_cpu_claim_.load(std::memory_order_acquire) &&
         scheduler_->cpu_runnable_queue_size() != 0);
    if (actionable) {
      PrimaryWork drive;
      drive.kind = PrimaryWork::Kind::Drive;
      drive.request_index = mailbox_->request_controls.size();
      drive_outstanding_ = true;
      mailbox_->publish_primary_work(std::move(drive));
    }
    publish_snapshot_freeze_locked();
  } catch (...) {
    process_fatal_invariant("dense Gemma 4 coordinator transition");
  }
}

bool Gemma4MultiRequestService::coordinator_drained_after_close() noexcept {
  if (!mailbox_->close_applied || !requests_.empty() || !pending_.empty() ||
      active_external_phases_ || planning_requests_ ||
      mailbox_->primary_work.live() || mailbox_->observation_work.live() ||
      mailbox_->cancellation_work.live() ||
      !mailbox_->coordinator_ready.drained() || claimed_members_ ||
      claimed_physical_observation_association_
#ifdef VULFORMER_ENABLE_VULKAN
      || (deferred_vulkan_origins_ && !deferred_vulkan_origins_->empty()) ||
      !staged_unit_starts_.empty() || direct_compiled_decode_active_
#endif
  )
    return false;
  return true;
}
bool Gemma4MultiRequestService::cancel(Gemma4MultiRequestHandle handle) {
  try {
    const auto cancelled_at = sample_clock();
    std::size_t request_index = mailbox_->request_controls.size();
    {
      std::lock_guard lock(mailbox_->registry_mutex);
      for (std::size_t index = 0; index < mailbox_->request_controls.size();
           ++index) {
        auto &cell = *mailbox_->request_controls[index];
        if (cell.request_id.load(std::memory_order_relaxed) !=
                handle.request_id.raw_id() ||
            cell.request_epoch.load(std::memory_order_relaxed) !=
                handle.request_epoch)
          continue;
        auto expected = MailboxState::RequestControlCell::IngressState::Live;
        mailbox_->cancellation_time_ticks[index].store(
            cancelled_at.time_since_epoch().count(), std::memory_order_release);
        if (!cell.ingress.compare_exchange_strong(
                expected,
                MailboxState::RequestControlCell::IngressState::
                    CancellationRequested,
                std::memory_order_acq_rel, std::memory_order_acquire))
          return false;
        mailbox_->finish_execution_control(index);
        request_index = index;
        break;
      }
    }
    if (request_index == mailbox_->request_controls.size())
      return false;
    {
      std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
      ensure_mailbox_workers_started_locked();
    }
    struct Context {
      Gemma4MultiRequestService *service;
      std::size_t request_index;
      bool pending = false;
    } context{this, request_index};
    MailboxState::CoordinatorCall call{
        [](void *opaque) {
          auto &context = *static_cast<Context *>(opaque);
          auto &control = *context.service->mailbox_
                               ->request_controls[context.request_index];
          const Gemma4MultiRequestHandle handle{
              ModelExecutionRequestId(
                  control.request_id.load(std::memory_order_relaxed)),
              control.request_epoch.load(std::memory_order_relaxed)};
          auto *request = context.service->find_locked(handle);
          context.pending = request && !request->scheduler_submitted;
          context.service->coordinator_apply_request_control(
              context.request_index);
        },
        &context};
    if (!mailbox_->try_run_continuation(call))
      return true;
    if (context.pending && !mailbox_->wait_until_result_ready(handle))
      process_fatal_invariant("Gemma 4 pending cancellation publication");
    return true;
  } catch (...) {
    process_fatal_invariant("Gemma 4 cancellation ingress");
  }
}

bool Gemma4MultiRequestService::has_ready_vulkan_round_locked() const noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_)
    return false;
  if (has_new_provider_routes(*vulkan_backend_,
                                     observed_vulkan_readiness_))
    return true;
  bool ready = false;
  deferred_vulkan_origins_->for_each_with_unsettled(
      [&](std::uint64_t, const PendingVulkanRound &pending, std::size_t) {
        for (std::size_t index = 0; index < pending.member_count; ++index) {
          if (!pending.storage ||
              !pending.storage->provider_submissions[index].is_valid())
            continue;
          const auto &request = *requests_.at(
              pending.storage->members[index].serving.operation.request.value);
          ready |= request.vulkan_ready.has_value();
        }
      });
  return ready;
#else
  return false;
#endif
}

void Gemma4MultiRequestService::collect_vulkan_ready_routes_locked() noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_)
    return;
  claim_new_provider_routes(
      *vulkan_backend_, observed_vulkan_readiness_, [&](const auto &route) {
        if (test_only_hold_next_vulkan_ready_route_.exchange(
                false, std::memory_order_acq_rel)) {
          if (test_only_held_vulkan_ready_route_)
            process_fatal_invariant("dense Gemma 4 duplicate held test route");
          test_only_held_vulkan_ready_route_ = route;
          {
            std::lock_guard lock(test_only_vulkan_ready_route_mutex_);
            test_only_vulkan_ready_route_observed_ = true;
          }
          test_only_vulkan_ready_route_cv_.notify_all();
          return;
        }
        associate_vulkan_ready_route_locked(route);
      });
#endif
}

#ifdef VULFORMER_ENABLE_VULKAN
// Preserve provider identity even when readiness precedes physical retention.
void Gemma4MultiRequestService::associate_vulkan_ready_route_locked(
    ProviderReadyRoute route) noexcept {
  auto &request = vulkan_route_targets_->resolve(route);
  const bool early_for_running_attention =
      !request.vulkan_attention_pending && request.operation &&
      request.phase == Gemma4MultiRequestPhase::OperationRunning &&
      request.operation->yielded_kind ==
          ServingYieldedOperationKind::Gemma4PagedAttentionEnvelope;
  if ((!request.vulkan_attention_pending && !early_for_running_attention) ||
      request.vulkan_ready)
    process_fatal_invariant("dense Gemma 4 Vulkan readiness association");
  request.vulkan_ready = route;
  if (early_for_running_attention)
    test_only_trace_coordinator_thread(
        Gemma4CoordinatorTestEvent::EarlyVulkanReadinessRetained);
}
#endif

std::optional<Gemma4MultiRequestResult>
Gemma4MultiRequestService::take_result(Gemma4MultiRequestHandle handle) {
  auto result = mailbox_->try_take_result(handle);
  if (result) {
    retire_accepted_authority();
    if (!mailbox_->coordinator.close_requested())
      mailbox_->publish_local_ready();
  }
  return result;
}

std::optional<Gemma4MultiRequestResult>
Gemma4MultiRequestService::wait_result(Gemma4MultiRequestHandle handle) {
  auto result = mailbox_->wait_result(handle);
  if (result) {
    retire_accepted_authority();
    if (!mailbox_->coordinator.close_requested())
      mailbox_->publish_local_ready();
  }
  return result;
}

void Gemma4MultiRequestService::retire_accepted_authority() noexcept {
  const auto terminal_previous =
      terminal_result_authorities_.fetch_sub(1, std::memory_order_acq_rel);
  const auto previous =
      accepted_authorities_.fetch_sub(1, std::memory_order_acq_rel);
  if (!terminal_previous || !previous)
    process_fatal_invariant("dense Gemma 4 accepted authority retirement");
}

std::shared_ptr<const ServiceExecutionActivity>
Gemma4MultiRequestService::execution_activity() const noexcept {
  return mailbox_->execution_activity;
}

void Gemma4MultiRequestService::set_completion_callback(
    std::function<void(std::uint64_t)> completion_callback) {
  std::shared_ptr<MailboxState::CompletionCallbackOwner> prepared;
  if (completion_callback) {
    prepared = std::make_shared<MailboxState::CompletionCallbackOwner>();
    prepared->callback = std::move(completion_callback);
  }
  std::lock_guard lock(mailbox_->callback_registry_mutex);
  if (mailbox_->next_callback_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("dense Gemma 4 callback registry generation");
  const auto generation = ++mailbox_->next_callback_generation;
  if (prepared)
    prepared->generation = generation;
  mailbox_->completion_callback.store(std::move(prepared),
                                      std::memory_order_release);
}

void Gemma4MultiRequestService::set_progress_callback(
    std::function<bool(std::uint64_t, std::int64_t)> progress_callback) {
  std::shared_ptr<MailboxState::ProgressCallbackOwner> prepared;
  if (progress_callback) {
    prepared = std::make_shared<MailboxState::ProgressCallbackOwner>();
    prepared->callback = std::move(progress_callback);
  }
  std::lock_guard lock(mailbox_->callback_registry_mutex);
  if (mailbox_->next_callback_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("dense Gemma 4 callback registry generation");
  const auto generation = ++mailbox_->next_callback_generation;
  if (prepared)
    prepared->generation = generation;
  mailbox_->progress_callback.store(std::move(prepared),
                                    std::memory_order_release);
}

void Gemma4MultiRequestService::resume_progress(
    Gemma4MultiRequestHandle handle) noexcept {
  try {
    std::lock_guard lock(mailbox_->registry_mutex);
    for (std::size_t index = 0; index < mailbox_->request_controls.size();
         ++index) {
      auto &cell = *mailbox_->request_controls[index];
      if (cell.request_id.load(std::memory_order_relaxed) !=
              handle.request_id.raw_id() ||
          cell.request_epoch.load(std::memory_order_relaxed) !=
              handle.request_epoch)
        continue;
      const auto generation =
          cell.resume_generation.load(std::memory_order_relaxed);
      if (generation == std::numeric_limits<std::uint64_t>::max())
        process_fatal_invariant("Gemma 4 resume generation");
      cell.resume_generation.store(generation + 1, std::memory_order_release);
      mailbox_->coordinator.publish_request_control(index);
      return;
    }
  } catch (...) {
    process_fatal_invariant("Gemma 4 progress resume");
  }
}

// Failure-only view of the last published coordinator image, not a fresh
// snapshot barrier. Try its metadata lock once for O(R+M) formatting, then
// release it before trying the physical-owner lifetime lock. That latter lock
// protects the executor pointer while its O(M) observation tries the existing
// test-metadata lock once. R counts requests, M current packed/test members.
// No coordinator/worker/fence wait occurs; diagnostic I/O has no latency bound.
// The last published image may lag in-flight transitions.
void Gemma4MultiRequestService::test_only_report_stall() const noexcept {
  {
    std::unique_lock lock(mailbox_->snapshot_freeze_mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
      std::fprintf(stderr, "GEMMA4_TEST_STALL published_snapshot=unavailable\n");
    } else {
      const auto &freeze = mailbox_->snapshot_freeze;
      std::fprintf(stderr,
                   "GEMMA4_TEST_STALL published_snapshot=last_published "
                   "lifecycle=%u active=%zu pending=%zu claimed=%zu "
                   "scheduler_idle=%d completed=%llu\n",
                   static_cast<unsigned>(freeze.lifecycle), freeze.active,
                   freeze.pending, freeze.claimed_members, freeze.scheduler_idle,
                   static_cast<unsigned long long>(freeze.counters.completed));
      for (const auto &entry : freeze.requests)
        std::fprintf(stderr,
                     "GEMMA4_TEST_STALL request=%llu epoch=%llu phase=%u "
                     "job=%llu operation=%llu committed=%d generated=%zu "
                     "cancel=%d\n",
                     static_cast<unsigned long long>(entry.handle.request_id.raw_id()),
                     static_cast<unsigned long long>(entry.handle.request_epoch),
                     static_cast<unsigned>(entry.phase),
                     static_cast<unsigned long long>(entry.job ? entry.job->value : 0),
                     static_cast<unsigned long long>(entry.operation ? entry.operation->value : 0),
                     entry.committed_kv_tokens, entry.generated_tokens,
                     entry.cancellation_requested);
      for (const auto &member : freeze.current_packed_batch)
        std::fprintf(stderr,
                     "GEMMA4_TEST_STALL packed_request=%llu epoch=%llu "
                     "job=%llu operation=%llu unit=%llu kind=%u "
                     "row_begin=%d rows=%d\n",
                     static_cast<unsigned long long>(member.handle.request_id.raw_id()),
                     static_cast<unsigned long long>(member.handle.request_epoch),
                     static_cast<unsigned long long>(member.job.value),
                     static_cast<unsigned long long>(member.operation.value),
                     static_cast<unsigned long long>(member.unit.unit_index),
                     static_cast<unsigned>(member.kind), member.packed_row_begin,
                     member.packed_row_count);
    }
  }
  std::unique_lock lock(mailbox_->physical_batcher_snapshot_mutex,
                        std::try_to_lock);
  if (!lock.owns_lock())
    std::fprintf(stderr, "GEMMA4_TEST_STALL physical_owner=unavailable\n");
  else if (physical_executor_)
    physical_executor_->test_report_stall();
  else
    std::fprintf(stderr, "GEMMA4_TEST_STALL physical_owner=retired\n");
}

Gemma4MultiRequestSnapshot Gemma4MultiRequestService::snapshot() const {
  // Refresh the immutable public copy on its sole coordinator owner before
  // reading it. Close rejects new snapshot barriers and retains the final
  // cutoff/stopped freeze published by coordinator shutdown.
  MailboxState::CoordinatorCall refresh{
      [](void *opaque) {
        static_cast<Gemma4MultiRequestService *>(opaque)
            ->publish_snapshot_freeze_locked();
      },
      const_cast<Gemma4MultiRequestService *>(this)};
  (void)mailbox_->try_run_snapshot(refresh);
  MailboxState::SnapshotFreeze freeze;
  freeze.requests.reserve(limits_.max_completed_results);
  freeze.current_packed_batch.reserve(limits_.max_batch_members);
  Gemma4MultiRequestSnapshot result;
  result.limits = limits_;
  result.blocked_reason.reserve(64);
  {
    std::lock_guard lock(mailbox_->snapshot_freeze_mutex);
    freeze.lifecycle = mailbox_->snapshot_freeze.lifecycle;
    freeze.counters = mailbox_->snapshot_freeze.counters;
    freeze.pending = mailbox_->snapshot_freeze.pending;
    freeze.active = mailbox_->snapshot_freeze.active;
    freeze.claimed_members = mailbox_->snapshot_freeze.claimed_members;
    freeze.kv_used_pages = mailbox_->snapshot_freeze.kv_used_pages;
    freeze.kv_used_slots = mailbox_->snapshot_freeze.kv_used_slots;
    freeze.scheduler_idle = mailbox_->snapshot_freeze.scheduler_idle;
    freeze.blocked_reason = mailbox_->snapshot_freeze.blocked_reason;
    freeze.requests.assign(mailbox_->snapshot_freeze.requests.begin(),
                           mailbox_->snapshot_freeze.requests.end());
    freeze.current_packed_batch.assign(
        mailbox_->snapshot_freeze.current_packed_batch.begin(),
        mailbox_->snapshot_freeze.current_packed_batch.end());
  }
  result.lifecycle = freeze.lifecycle;
  result.pending = freeze.pending;
  // An admitted request remains publicly accepted while its terminal result
  // is retained, even after coordinator-owned execution state is retired.
  result.accepted = accepted_authorities_.load(std::memory_order_acquire);
  result.active = freeze.active;
  result.result_waiting =
      terminal_result_authorities_.load(std::memory_order_acquire);
  result.claimed_batch_members = freeze.claimed_members;
  result.scheduler_idle = freeze.scheduler_idle;
  result.counters = freeze.counters;
  result.requests = std::move(freeze.requests);
  result.current_packed_batch = std::move(freeze.current_packed_batch);
  switch (freeze.blocked_reason) {
  case MailboxState::BlockedReason::None:
    break;
  case MailboxState::BlockedReason::Pending:
    result.blocked_reason = "pending submission capacity exhausted";
    break;
  case MailboxState::BlockedReason::Active:
    result.blocked_reason = "active request capacity exhausted";
    break;
  case MailboxState::BlockedReason::Ready:
    result.blocked_reason = "ready work capacity exhausted";
    break;
  }
  result.retained_results =
      mailbox_->retained_results.load(std::memory_order_acquire);
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    result.kv_total_pages = gpu_kv_total_pages_;
    result.kv_used_pages = freeze.kv_used_pages;
    result.kv_total_slots = static_cast<int>(limits_.max_active_requests);
    result.kv_used_slots = freeze.kv_used_slots;
  } else
#endif
  {
    result.kv_total_pages = page_manager_->total_pages();
    result.kv_used_pages = page_manager_->used_pages();
    result.kv_total_slots = page_manager_->total_slots();
    result.kv_used_slots = page_manager_->used_slots();
  }
  result.counters.collected_results =
      mailbox_->collected_results.load(std::memory_order_acquire);
  result.m17_runtime = cpu_runtime_->snapshot();
  {
    std::lock_guard lock(mailbox_->physical_batcher_snapshot_mutex);
    if (physical_executor_) {
      result.shared_workspace_capacity_bytes =
          physical_executor_->shared_workspace_capacity_bytes();
      result.shared_workspace_current_bytes =
          physical_executor_->current_workspace_bytes();
      result.shared_workspace_high_water_bytes =
          physical_executor_->workspace_high_water_bytes();
      result.physical_ready = physical_executor_->ready_count();
      result.physical_outstanding_claims =
          physical_executor_->outstanding_claim_count();
      result.physical_batcher = physical_executor_->batcher_snapshot();
      for (auto &entry : result.requests)
        if (entry.phase == Gemma4MultiRequestPhase::OperationRunning)
          if (const auto stage =
                  physical_executor_->test_stage(entry.handle.request_id))
            entry.phase = service_phase(*stage);
    } else {
      result.shared_workspace_capacity_bytes =
          retired_workspace_capacity_bytes_;
      result.shared_workspace_high_water_bytes =
          retired_workspace_high_water_bytes_;
      result.physical_batcher = mailbox_->physical_batcher_snapshot.snapshot();
    }
  }
  for (auto &entry : result.requests) {
    auto phase = entry.phase;
    switch (phase) {
    case Gemma4MultiRequestPhase::OperationReady:
      ++result.ready;
      break;
    case Gemma4MultiRequestPhase::OperationRunning:
      ++result.running;
      break;
    case Gemma4MultiRequestPhase::Prepared:
      ++result.running;
      ++result.prepared;
      break;
    case Gemma4MultiRequestPhase::Executing:
      ++result.running;
      ++result.executing;
      break;
    case Gemma4MultiRequestPhase::Executed:
      ++result.running;
      ++result.executed;
      break;
    case Gemma4MultiRequestPhase::DeliveryInProgress:
      ++result.running;
      ++result.delivery_in_progress;
      break;
    case Gemma4MultiRequestPhase::Delivered:
      ++result.running;
      ++result.delivered;
      break;
    case Gemma4MultiRequestPhase::ResultWaiting:
    case Gemma4MultiRequestPhase::Cancelled:
      ++result.terminal;
      break;
    default:
      break;
    }
  }
  return result;
}

void Gemma4MultiRequestService::publish_snapshot_freeze_locked() noexcept {
  std::lock_guard lock(mailbox_->snapshot_freeze_mutex);
  auto &freeze = mailbox_->snapshot_freeze;
  freeze.lifecycle = mailbox_->lifecycle;
  freeze.counters = counters_;
  freeze.counters.submission_attempts += mailbox_->close_submission_rejections;
  freeze.counters.rejected_submissions += mailbox_->close_submission_rejections;
  freeze.counters.capacity_rejections += mailbox_->close_capacity_rejections;
  freeze.pending = pending_.size();
  freeze.active = 0;
  freeze.claimed_members = claimed_members_;
  if (planned_kv_pages_ >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      planned_kv_slots_ >
          static_cast<std::size_t>(std::numeric_limits<int>::max()))
    process_fatal_invariant("dense Gemma 4 snapshot KV capacity");
  freeze.kv_used_pages = static_cast<int>(planned_kv_pages_);
  freeze.kv_used_slots = static_cast<int>(planned_kv_slots_);
  freeze.scheduler_idle = scheduler_->idle();
  freeze.blocked_reason = MailboxState::BlockedReason::None;
  freeze.requests.clear();
  freeze.current_packed_batch.assign(current_packed_batch_.begin(),
                                     current_packed_batch_.end());
  for (const auto &[_, request] : requests_) {
    const auto phase = request->phase;
    freeze.requests.push_back(
        {request->handle, phase, request->submission.prompt.size(),
         request->generated.size(),
         request->paged ? request->paged->committed_tokens() : 0,
         request->unit ? std::optional(request->unit->job) : std::nullopt,
         request->operation ? std::optional(request->operation->operation)
                            : std::nullopt,
         request->cancellation_requested});
    if (!request->result && phase != Gemma4MultiRequestPhase::Pending)
      ++freeze.active;
  }
  if (freeze.pending >= limits_.max_pending_submissions)
    freeze.blocked_reason = MailboxState::BlockedReason::Pending;
  else if (freeze.active >= limits_.max_active_requests)
    freeze.blocked_reason = MailboxState::BlockedReason::Active;
  else if (scheduler_->cpu_runnable_queue_size() >=
           static_cast<int>(limits_.max_ready_work))
    freeze.blocked_reason = MailboxState::BlockedReason::Ready;
}

void Gemma4MultiRequestService::apply_close_on_coordinator(void *opaque) {
  auto &service = *static_cast<Gemma4MultiRequestService *>(opaque);
  auto &mailbox = *service.mailbox_;
  mailbox.lifecycle = Gemma4MultiRequestLifecycle::Stopping;
  mailbox.close_applied = true;
  const auto ticks = service.close_sampled_at_.time_since_epoch().count();
  for (auto &[_, request] : service.requests_) {
    auto &control = *mailbox.request_controls[request->request_control_index];
    auto state = control.ingress.load(std::memory_order_acquire);
    if (state == MailboxState::RequestControlCell::IngressState::Terminal)
      continue;
    if (state == MailboxState::RequestControlCell::IngressState::Live) {
      mailbox.cancellation_time_ticks[request->request_control_index].store(
          ticks, std::memory_order_release);
      if (!control.ingress.compare_exchange_strong(
              state,
              MailboxState::RequestControlCell::IngressState::
                  CancellationRequested,
              std::memory_order_acq_rel, std::memory_order_acquire))
        process_fatal_invariant("dense Gemma 4 close ingress transition");
    } else if (state != MailboxState::RequestControlCell::IngressState::
                            CancellationRequested) {
      process_fatal_invariant("dense Gemma 4 close ingress state");
    }
    service.coordinator_apply_request_control(request->request_control_index);
  }
}

// Freeze admission while gated; pending-right publication belongs outside.
std::optional<BoundedServiceCoordinator::ClosePublication>
Gemma4MultiRequestService::arm_close_cutoff_locked() {
  if (mailbox_->coordinator.stopped())
    return std::nullopt;
  ensure_mailbox_workers_started_locked();
  auto &call = mailbox_->close_call;
  if (!call.action) {
    call.action = apply_close_on_coordinator;
    call.context = this;
  }
  return mailbox_->coordinator.arm_close_cutoff(
      {MailboxState::CoordinatorCall::execute, &call});
}

// Expose only the canonical cutoff predicate to the direct lifecycle tester.
bool Gemma4MultiRequestService::test_only_close_requested() const noexcept {
  return mailbox_->coordinator.close_requested();
}

void Gemma4MultiRequestService::await_close_settlement(bool already_stopped) {
  if (!already_stopped)
    mailbox_->close_call.wait();
  mailbox_->coordinator.join();
}

void Gemma4MultiRequestService::join_mailbox_workers() {
  std::thread worker;
  std::thread observation;
  {
    std::lock_guard lock(mailbox_->worker_lifecycle_mutex);
    mailbox_->close_outbound();
    worker = std::move(mailbox_->worker);
    observation = std::move(mailbox_->observation_worker);
  }
  if (worker.joinable() && worker.get_id() != std::this_thread::get_id())
    worker.join();
  if (mailbox_->primary_source)
    mailbox_->primary_source.release();
  if (observation.joinable())
    observation.join();
}

void Gemma4MultiRequestService::shutdown_owned_cpu_runtime() {
  {
    std::lock_guard lock(mailbox_->physical_batcher_snapshot_mutex);
    if (physical_executor_) {
      retired_workspace_capacity_bytes_ =
          physical_executor_->shared_workspace_capacity_bytes();
      retired_workspace_high_water_bytes_ =
          physical_executor_->workspace_high_water_bytes();
      mailbox_->physical_batcher_snapshot.update(
          physical_executor_->batcher_snapshot());
      physical_executor_.reset();
    }
  }
#ifdef VULFORMER_ENABLE_VULKAN
  // Retained pre/post registers completion work with the shared runtime.
  // The drained service must retire that source before stopping its workers.
  if (vulkan_backend_)
    vulkan_backend_->release_runnable_sources();
#endif
  if (owns_cpu_runtime_ && cpu_runtime_ &&
      cpu_runtime_->shutdown() != CpuShutdownStatus::Complete)
    process_fatal_invariant("dense Gemma 4 CPU runtime shutdown");
}

void Gemma4MultiRequestService::shutdown() {
  const bool callback_reentry = active_gemma4_callback_owner == mailbox_.get();
  std::unique_lock shutdown_lock(mailbox_->shutdown_mutex, std::defer_lock);
  if (!callback_reentry)
    shutdown_lock.lock();
  try {
    bool already_stopped = false;
    std::optional<BoundedServiceCoordinator::ClosePublication> close;
    {
      std::lock_guard admission_lock(mailbox_->admission_mutex);
      std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
      already_stopped = mailbox_->coordinator.stopped();
      if (!already_stopped)
        close = arm_close_cutoff_locked();
    }
    // Only the cutoff owner samples the external clock. Neither clock nor
    // pending-right waiting may block admission needed by earlier submitters.
    if (close) {
      close_sampled_at_ = sample_clock();
      close->publish();
    }
    if (callback_reentry)
      return;
    await_close_settlement(already_stopped);
    join_mailbox_workers();
    shutdown_owned_cpu_runtime();
  } catch (...) {
    process_fatal_invariant("dense Gemma 4 shutdown");
  }
}

void Gemma4MultiRequestService::test_only_enable_sampling_capture(
    bool enabled, std::size_t max_observations) {
  if (!enabled) {
    struct Context {
      Gemma4MultiRequestService *service;
    } context{this};
    MailboxState::CoordinatorCall call{
        [](void *opaque) {
          auto &service = *static_cast<Context *>(opaque)->service;
          service.test_only_sampling_capture_enabled_ = false;
          service.test_only_sampling_observation_count_ = 0;
          service.test_only_embedding_observation_count_ = 0;
        },
        &context};
    mailbox_->run_snapshot(call);
    return;
  }
  if (!max_observations)
    throw std::runtime_error(
        "test sampling capture must be configured before start");
  std::vector<Gemma4MultiRequestSamplingObservation> sampling(max_observations);
  std::vector<Gemma4MultiRequestEmbeddingObservation> embedding(
      max_observations);
  for (auto &observation : sampling)
    observation.authoritative_last_row_logits.resize(
        model_->config().vocabulary_size);
  const auto maximum_embedding_values =
      checked::try_multiply(static_cast<std::size_t>(prefill_chunk_tokens_),
                            model_->config().hidden_width);
  if (!maximum_embedding_values)
    throw std::runtime_error("test embedding capture capacity overflow");
  for (auto &observation : embedding)
    observation.output_rows.resize(maximum_embedding_values.value());
  struct Context {
    Gemma4MultiRequestService *service;
    std::vector<Gemma4MultiRequestSamplingObservation> *sampling;
    std::vector<Gemma4MultiRequestEmbeddingObservation> *embedding;
  } context{this, &sampling, &embedding};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        if (service.mailbox_->lifecycle != Gemma4MultiRequestLifecycle::Created)
          throw std::runtime_error(
              "test sampling capture must be configured before start");
        service.test_only_sampling_observations_.swap(*context.sampling);
        service.test_only_embedding_observations_.swap(*context.embedding);
        service.test_only_sampling_observation_count_ = 0;
        service.test_only_embedding_observation_count_ = 0;
        service.test_only_sampling_capture_enabled_ = true;
        service.test_only_capture_capacity_.store(
            service.test_only_sampling_observations_.size(),
            std::memory_order_release);
      },
      &context};
  mailbox_->run_snapshot(call);
}

std::vector<Gemma4MultiRequestSamplingObservation>
Gemma4MultiRequestService::test_only_take_sampling_observations() {
  const auto capacity =
      test_only_capture_capacity_.load(std::memory_order_acquire);
  std::vector<Gemma4MultiRequestSamplingObservation> observations(capacity);
  for (auto &observation : observations)
    observation.authoritative_last_row_logits.resize(
        model_->config().vocabulary_size);
  std::size_t count = 0;
  struct Context {
    Gemma4MultiRequestService *service;
    std::vector<Gemma4MultiRequestSamplingObservation> *output;
    std::size_t *count;
  } context{this, &observations, &count};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        *context.count = service.test_only_sampling_observation_count_;
        if (*context.count > context.output->size())
          process_fatal_invariant("dense Gemma 4 sampling capture capacity");
        for (std::size_t index = 0;
             index < service.test_only_sampling_observation_count_; ++index)
          (*context.output)[index] =
              service.test_only_sampling_observations_[index];
        service.test_only_sampling_observation_count_ = 0;
      },
      &context};
  mailbox_->run_snapshot(call);
  observations.resize(count);
  return observations;
}

std::vector<Gemma4MultiRequestEmbeddingObservation>
Gemma4MultiRequestService::test_only_take_embedding_observations() {
  const auto capacity =
      test_only_capture_capacity_.load(std::memory_order_acquire);
  const auto maximum_embedding_values =
      checked::try_multiply(static_cast<std::size_t>(prefill_chunk_tokens_),
                            model_->config().hidden_width);
  if (!maximum_embedding_values)
    process_fatal_invariant("dense Gemma 4 embedding capture geometry");
  std::vector<Gemma4MultiRequestEmbeddingObservation> observations(capacity);
  for (auto &observation : observations)
    observation.output_rows.resize(maximum_embedding_values.value());
  std::size_t count = 0;
  struct Context {
    Gemma4MultiRequestService *service;
    std::vector<Gemma4MultiRequestEmbeddingObservation> *output;
    std::size_t *count;
  } context{this, &observations, &count};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        *context.count = service.test_only_embedding_observation_count_;
        if (*context.count > context.output->size())
          process_fatal_invariant("dense Gemma 4 embedding capture capacity");
        for (std::size_t index = 0; index < *context.count; ++index) {
          const auto &source = service.test_only_embedding_observations_[index];
          auto &destination = (*context.output)[index];
          if (source.output_rows.size() > destination.output_rows.capacity())
            process_fatal_invariant(
                "dense Gemma 4 embedding capture destination");
          destination.handle = source.handle;
          destination.job_kind = source.job_kind;
          destination.logical_token_begin = source.logical_token_begin;
          destination.packed_row_begin = source.packed_row_begin;
          destination.packed_row_count = source.packed_row_count;
          destination.output_rows.resize(source.output_rows.size());
          std::copy(source.output_rows.begin(), source.output_rows.end(),
                    destination.output_rows.begin());
        }
        service.test_only_embedding_observation_count_ = 0;
      },
      &context};
  mailbox_->run_snapshot(call);
  observations.resize(count);
  return observations;
}

void Gemma4MultiRequestService::test_only_hold_before_cpu_claim(bool hold) {
  test_only_hold_before_cpu_claim_.store(hold, std::memory_order_release);
  mailbox_->publish_local_ready();
}

void Gemma4MultiRequestService::test_only_hold_before_packed_execution(
    bool hold) {
  physical_executor_->test_hold_before_packed_execution(hold);
}

void Gemma4MultiRequestService::test_only_hold_inside_packed_execution(
    bool hold) {
  physical_executor_->test_hold_inside_packed_execution(hold);
}

void Gemma4MultiRequestService::test_only_hold_before_claim_settlement(
    bool hold) {
  test_only_hold_before_claim_settlement_.store(hold,
                                                std::memory_order_release);
  test_only_clock_serialization_cv_.notify_all();
}

void Gemma4MultiRequestService::test_only_hold_after_claim_settlement(
    bool hold) {
  std::lock_guard lock(test_only_clock_serialization_mutex_);
  test_only_hold_after_claim_settlement_.store(hold, std::memory_order_release);
  test_only_clock_serialization_cv_.notify_all();
}

// Reports failed hold-count evidence from the tester after releasing its lock.
bool Gemma4MultiRequestService::test_only_wait_after_claim_settlement(
    std::size_t count) {
  std::unique_lock lock(test_only_clock_serialization_mutex_);
  const bool reached = test_only_clock_serialization_cv_.wait_for(
      lock, std::chrono::seconds(10), [&] {
        return test_only_after_claim_settlement_waiting_.load(
                   std::memory_order_acquire) >= count;
      });
  const auto actual =
      test_only_after_claim_settlement_waiting_.load(std::memory_order_acquire);
  lock.unlock();
  if (!reached)
    std::fprintf(stderr,
                 "dense Gemma 4 settled descriptor test hold: expected=%zu "
                 "actual=%zu\n",
                 count, actual);
  return reached;
}

bool Gemma4MultiRequestService::test_only_physical_descriptor_exhausted() {
  auto acquired = mailbox_->try_acquire_physical_storage();
  if (!acquired)
    return true;
  mailbox_->release_physical_storage(acquired->first, acquired->second);
  return false;
}

void Gemma4MultiRequestService::test_only_hold_before_deferred_settlement(
    bool hold) {
  test_only_hold_before_deferred_settlement_.store(hold,
                                                   std::memory_order_release);
  test_only_clock_serialization_cv_.notify_all();
}

bool Gemma4MultiRequestService::test_only_wait_before_deferred_settlement() {
  std::unique_lock lock(test_only_clock_serialization_mutex_);
  return test_only_clock_serialization_cv_.wait_for(
      lock, std::chrono::seconds(10), [&] {
        return test_only_deferred_settlement_waiting_.load(
            std::memory_order_acquire);
      });
}

#ifdef VULFORMER_ENABLE_VULKAN
// Release a coordinator-held real route without fabricating provider state.
void Gemma4MultiRequestService::test_only_hold_next_vulkan_ready_route(
    bool hold) {
  test_only_hold_next_vulkan_ready_route_.store(hold,
                                                std::memory_order_release);
  if (hold) {
    std::lock_guard lock(test_only_vulkan_ready_route_mutex_);
    test_only_vulkan_ready_route_observed_ = false;
    return;
  }
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &service = *static_cast<Gemma4MultiRequestService *>(opaque);
        if (service.test_only_held_vulkan_ready_route_) {
          service.associate_vulkan_ready_route_locked(*std::exchange(
              service.test_only_held_vulkan_ready_route_, std::nullopt));
          service.mailbox_->publish_local_ready();
        }
      },
      this};
  mailbox_->run_snapshot(call);
}

// Wait for the exact route to be removed from normal coordinator selection.
bool Gemma4MultiRequestService::test_only_wait_for_held_vulkan_ready_route() {
  std::unique_lock lock(test_only_vulkan_ready_route_mutex_);
  return test_only_vulkan_ready_route_cv_.wait_for(
      lock, std::chrono::seconds(20),
      [&] { return test_only_vulkan_ready_route_observed_; });
}

void Gemma4MultiRequestService::test_only_hold_before_deferred_slot_return(
    bool hold) {
  {
    std::lock_guard lock(test_only_clock_serialization_mutex_);
    test_only_hold_before_deferred_slot_return_.store(
        hold, std::memory_order_release);
  }
  test_only_clock_serialization_cv_.notify_all();
}

bool Gemma4MultiRequestService::test_only_wait_before_deferred_slot_return(
    std::size_t count) {
  std::unique_lock lock(test_only_clock_serialization_mutex_);
  return test_only_clock_serialization_cv_.wait_for(
      lock, std::chrono::seconds(20), [&] {
        return test_only_deferred_slot_return_waiting_.load(
                   std::memory_order_acquire) >= count;
      });
}
#endif

void Gemma4MultiRequestService::test_only_substitute_running_operation_kind(
    Gemma4MultiRequestHandle handle, ServingYieldedOperationKind kind) {
  struct Context {
    Gemma4MultiRequestService *service;
    Gemma4MultiRequestHandle handle;
    ServingYieldedOperationKind kind;
  } context{this, handle, kind};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto *request = context.service->find_locked(context.handle);
        if (!request || !request->operation ||
            request->phase != Gemma4MultiRequestPhase::OperationRunning ||
            request->operation->yielded_kind !=
                ServingYieldedOperationKind::Gemma4PagedAttentionEnvelope)
          process_fatal_invariant(
              "dense Gemma 4 test running-operation substitution");
        request->operation->yielded_kind = context.kind;
      },
      &context};
  mailbox_->run_snapshot(call);
}

void Gemma4MultiRequestService::test_only_hold_after_packed_execution(
    bool hold) {
  physical_executor_->test_hold_after_packed_execution(hold);
}

void Gemma4MultiRequestService::test_only_hold_between_member_delivery(
    bool hold) {
  physical_executor_->test_hold_between_member_delivery(hold);
}

void Gemma4MultiRequestService::test_only_hold_before_operation_clock(
    bool hold) {
  test_only_hold_before_operation_clock_.store(hold, std::memory_order_release);
  test_only_clock_serialization_cv_.notify_all();
}

bool Gemma4MultiRequestService::test_only_wait_before_operation_clock() {
  std::unique_lock lock(test_only_clock_serialization_mutex_);
  test_only_clock_serialization_cv_.wait(lock, [&] {
    return test_only_operation_clock_waiting_.load(std::memory_order_acquire);
  });
  return true;
}

void Gemma4MultiRequestService::test_only_hold_after_clock_serialization(
    bool hold) {
  std::lock_guard lock(test_only_clock_serialization_mutex_);
  test_only_hold_after_clock_serialization_ = hold;
  test_only_clock_serialization_cv_.notify_all();
}

bool Gemma4MultiRequestService::test_only_wait_for_clock_serialization_state(
    std::size_t attempts, std::size_t holders) {
  std::unique_lock lock(test_only_clock_serialization_mutex_);
  test_only_clock_serialization_cv_.wait(lock, [&] {
    return test_only_clock_serialization_attempts_ == attempts &&
           test_only_clock_serialization_holders_ == holders;
  });
  return true;
}

bool Gemma4MultiRequestService::test_only_wait_for_claim_settlement() {
  std::unique_lock lock(test_only_clock_serialization_mutex_);
  test_only_clock_serialization_cv_.wait(lock, [&] {
    return test_only_claim_settlement_waiting_.load(std::memory_order_acquire);
  });
  return true;
}

void Gemma4MultiRequestService::test_only_hold_inside_m17_gemm(bool hold) {
  physical_executor_->test_hold_inside_m17_gemm(hold);
}

bool Gemma4MultiRequestService::test_only_wait_inside_m17_gemm() {
  return physical_executor_->test_wait_inside_m17_gemm();
}

void Gemma4MultiRequestService::test_only_hold_before_physical_admission(
    bool hold) {
  physical_executor_->test_hold_before_physical_admission(hold);
}

bool Gemma4MultiRequestService::test_only_wait_before_physical_admission() {
  return physical_executor_->test_wait_before_physical_admission();
}

void Gemma4MultiRequestService::test_only_hold_after_decode_commit(bool hold) {
  test_only_hold_after_decode_commit_.store(hold, std::memory_order_release);
  test_only_clock_serialization_cv_.notify_all();
}

bool Gemma4MultiRequestService::test_only_wait_after_decode_commit() {
  std::unique_lock lock(test_only_clock_serialization_mutex_);
  test_only_clock_serialization_cv_.wait(lock, [&] {
    return test_only_decode_commit_waiting_.load(std::memory_order_acquire);
  });
  return true;
}

bool Gemma4MultiRequestService::test_only_wait_for_packed_batch(
    std::size_t members) {
  if (!physical_executor_->test_wait_for_workspace_use())
    return false;
  struct Context {
    const Gemma4MultiRequestService *service;
    std::size_t expected;
    bool matched = false;
  } context{this, members};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.matched =
            context.service->current_packed_batch_.size() == context.expected;
      },
      &context};
  mailbox_->run_snapshot(call);
  return context.matched;
}

bool Gemma4MultiRequestService::test_only_wait_for_common_physical_backpressure(
    std::uint64_t count) {
  return physical_executor_->test_wait_for_backpressure(count);
}

bool Gemma4MultiRequestService::test_only_wait_for_phase(
    Gemma4MultiRequestHandle handle, Gemma4MultiRequestPhase phase) {
  if (const auto physical = physical_test_stage(phase))
    return physical_executor_->test_wait_for_stage(handle.request_id,
                                                   *physical);
  for (;;) {
    struct Context {
      const Gemma4MultiRequestService *service;
      Gemma4MultiRequestHandle handle;
      Gemma4MultiRequestPhase phase;
      bool matched = false;
    } context{this, handle, phase};
    MailboxState::CoordinatorCall call{
        [](void *opaque) {
          auto &context = *static_cast<Context *>(opaque);
          const auto request = context.service->requests_.find(
              context.handle.request_id.raw_id());
          context.matched = request != context.service->requests_.end() &&
                            request->second->handle.request_epoch ==
                                context.handle.request_epoch &&
                            request->second->phase == context.phase;
        },
        &context};
    if (!mailbox_->try_run_snapshot(call))
      return false;
    if (context.matched)
      return true;
    std::unique_lock lock(test_only_clock_serialization_mutex_);
    test_only_clock_serialization_cv_.wait_for(lock,
                                               std::chrono::milliseconds(1));
  }
}

void Gemma4MultiRequestService::test_only_set_coordinator_thread_hook(
    void *context, Gemma4CoordinatorTestHook hook) noexcept {
  if ((context == nullptr) != (hook == nullptr))
    process_fatal_invariant("dense Gemma 4 coordinator test hook");
  test_coordinator_hook_context_.store(context, std::memory_order_relaxed);
  test_coordinator_hook_.store(hook, std::memory_order_release);
}

void Gemma4MultiRequestService::test_only_set_terminal_wait_lookup_hook(
    void *context, void (*hook)(void *) noexcept) noexcept {
  mailbox_->test_only_set_terminal_wait_lookup_hook(context, hook);
}

void Gemma4MultiRequestService::test_only_trace_coordinator_thread(
    Gemma4CoordinatorTestEvent event) const noexcept {
  if (const auto hook = test_coordinator_hook_.load(std::memory_order_acquire))
    hook(test_coordinator_hook_context_.load(std::memory_order_relaxed), event);
}

} // namespace vulformer
