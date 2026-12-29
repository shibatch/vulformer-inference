#include "core/diagnostic_record.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "core/source_location.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_multi_request_service.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"

#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_packed_cpu_model_package.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/service_runtime/bounded_service_runnable_executor.hpp"
#include "execution/service_runtime/bounded_service_state.hpp"
#include "execution/service_runtime/cached_token_capacity.hpp"
#include "execution/service_runtime/decode_route_trace.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/compiled_decode_batch.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_deferred_activation_lease.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "execution/physical_operation/provider_readiness.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

using GptOssPhysicalParticipantExecutor =
    BoundedServiceRunnableExecutor<GptOssPhysicalParticipantRunnable>;

// E07 owns the claim until the lower generation-local work has completed;
// retirement precedes the parent-visible completion notification.
void execute_gpt_oss_physical_participant_runnable(
    void *, GptOssPhysicalParticipantExecutor::Lease &lease) noexcept {
  const auto claim = lease.claim();
  execute_gpt_oss_physical_participant(claim);
  lease.retire();
  complete_gpt_oss_physical_participant(claim);
}

// Pass only an allocation-free publication capability into the lower
// physical owner, keeping the E07 queue and lease in the service module.
GptOssPhysicalParticipantPublisher physical_participant_publisher(
    GptOssPhysicalParticipantExecutor &executor) noexcept {
  return {&executor,
          [](void *context, GptOssPhysicalParticipantRunnable claim) noexcept {
            static_cast<GptOssPhysicalParticipantExecutor *>(context)
                ->publish_authorized(claim);
          }};
}

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

CpuPhysicalBatcherConfig physical_batcher_config(
    const GptOssMultiRequestLimits &limits,
    const std::shared_ptr<const GptOssModelPackage> &model) {
  if (!model)
    throw std::invalid_argument("invalid GPT-OSS service configuration");
  const auto &config = model->config();
  const auto geometry = gpt_oss_physical_gemm_geometry(config);
  return {limits.max_batch_members, limits.max_packed_rows, geometry.maximum_k,
          geometry.maximum_n, 1};
}

#ifdef VULFORMER_ENABLE_VULKAN
// Charge the largest page-split attention summary reachable by the selected
// request's chunk/decode schedule, across its actual full/sliding layers.
std::size_t gpt_oss_gpu_summary_bytes(const GptOssResolvedConfig &model,
                                      std::size_t prompt_tokens,
                                      std::size_t generated_tokens,
                                      std::size_t chunk_tokens,
                                      int page_tokens) {
  const auto max_int =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (!prompt_tokens || !generated_tokens || !chunk_tokens ||
      page_tokens <= 0 || prompt_tokens > max_int ||
      generated_tokens - 1 > max_int - prompt_tokens ||
      chunk_tokens > max_int || model.query_head_count > max_int ||
      model.kv_head_count > max_int || model.head_dimension > max_int ||
      model.sliding_window > max_int)
    throw std::overflow_error("GPT-OSS GPU attention positions overflow");
  std::size_t maximum_roots = 0;
  for (std::size_t layer = 0; layer < model.layer_count; ++layer) {
    const bool sliding =
        model.layer_kinds.at(layer) == GptOssAttentionKind::Sliding;
    const auto make_config = [&](int rows) {
      return CpuFloat32PagedCachedAttentionConfig{
          rows,
          static_cast<int>(model.query_head_count),
          static_cast<int>(model.kv_head_count),
          static_cast<int>(model.head_dimension),
          static_cast<int>(model.head_dimension),
          sliding ? PagedCachedAttentionVisibility::SlidingCausal
                  : PagedCachedAttentionVisibility::FullCausal,
          sliding ? static_cast<int>(model.sliding_window) : 0,
          1.0f / std::sqrt(static_cast<float>(model.head_dimension)),
          AttentionScoreTransform::None,
          0.0f,
          32};
    };
    std::size_t roots = 0;
    const auto full_chunks = prompt_tokens / chunk_tokens;
    if (full_chunks)
      roots = paged_cached_attention_peak_task_count(
          make_config(static_cast<int>(chunk_tokens)), 0,
          static_cast<int>((full_chunks - 1) * chunk_tokens),
          static_cast<int>(chunk_tokens), page_tokens);
    const auto residual = prompt_tokens % chunk_tokens;
    if (residual)
      roots = std::max(roots, paged_cached_attention_peak_task_count(
                                  make_config(static_cast<int>(residual)),
                                  static_cast<int>(full_chunks * chunk_tokens),
                                  static_cast<int>(full_chunks * chunk_tokens),
                                  1, page_tokens));
    if (generated_tokens > 1)
      roots = std::max(
          roots, paged_cached_attention_peak_task_count(
                     make_config(1), static_cast<int>(prompt_tokens),
                     static_cast<int>(prompt_tokens + generated_tokens - 2), 1,
                     page_tokens));
    maximum_roots = std::max(maximum_roots, roots);
  }
  const auto stride =
      checked_add(std::size_t{2}, model.head_dimension,
                  "GPT-OSS GPU attention summary stride overflows");
  return checked_multiply(
      checked_multiply(maximum_roots, stride,
                       "GPT-OSS GPU attention summary capacity overflows"),
      sizeof(float), "GPT-OSS GPU attention summary bytes overflow");
}

bool same_provider_pending(const ProviderPendingOperation &left,
                           const ProviderPendingOperation &right) noexcept {
  return left.submission == right.submission && left.serving == right.serving;
}
#endif

thread_local const void *active_gpt_oss_callback_owner = nullptr;

// Mark callback execution so reentrant Close can publish without self-waiting.
class GptOssCallbackReentryScope {
public:
  explicit GptOssCallbackReentryScope(const void *owner) noexcept
      : previous_(std::exchange(active_gpt_oss_callback_owner, owner)) {}
  ~GptOssCallbackReentryScope() { active_gpt_oss_callback_owner = previous_; }

private:
  const void *previous_ = nullptr;
};

} // namespace

struct GptOssMultiRequestService::PrimaryWork {
  enum class Kind {
    Planning,
    Physical,
#ifdef VULFORMER_ENABLE_VULKAN
    CompiledDecode,
#endif
    ProgressCallback,
    CompletionCallback
  } kind = Kind::Physical;
  std::size_t storage_index = 0;
  PhysicalRoundStorage *storage = nullptr;
  GptOssMultiRequestHandle handle;
  std::size_t request_index = 0;
  std::size_t terminal_cell_index = 0;
  BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
  std::shared_ptr<
      const BoundedServiceCallbackOwner<bool(std::uint64_t, std::int64_t)>>
      progress;
  std::shared_ptr<const BoundedServiceCallbackOwner<void(std::uint64_t)>>
      completion;
  std::uint64_t resume_generation_at_claim = 0;
  std::uint64_t stage_generation = 0;
  std::int64_t token = 0;
  bool progress_accepted = true;
  const std::vector<std::int64_t> *prompt_tokens = nullptr;
  std::optional<std::int64_t> decode_token;
  std::shared_ptr<RequestPagedKvState> paged;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<VulkanKvRequestReservation> gpu_reservation;
#endif
  std::size_t committed_tokens = 0;
  std::uint64_t transaction_generation = 0;
  std::shared_ptr<GptOssRequestTransaction> planned_transaction;
  bool planning_cancelled = false;
};

// GPT-OSS copies diagnostic tensors during physical work; retain a bounded
// empty observation lane so every migrated service uses the same E07 storage.
struct GptOssMultiRequestService::ObservationWork {};

// Provider cancellation is forwarded independently of primary physical work.
struct GptOssMultiRequestService::CancellationWork {
  std::size_t request_index = 0;
  std::uint64_t forwarding_generation = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  GptOssMultiRequestHandle handle;
  ProviderSubmissionIdentity submission;
  std::shared_ptr<TransformerVulkanBackend> backend;
  std::function<void()> hook;
  std::function<void()> settled_hook;
#endif
};

struct GptOssMultiRequestService::Request {
  enum class ExternalStage {
    None,
    PlanningReady,
    PlanningInFlight,
    PhysicalReady,
    PhysicalInFlight,
    ProgressReady,
    ProgressInFlight,
    CompletionReady,
    CompletionInFlight,
    TerminalReady,
  } external_stage = ExternalStage::None;
  GptOssMultiRequestHandle handle;
  std::optional<BoundedServiceCoordinator::SettlementReservation>
      settlement_reservation;
  std::size_t request_control_index = 0;
  std::size_t terminal_cell_index = 0;
  bool admission_pending = true;
  std::uint64_t applied_resume_generation = 0;
  std::uint64_t coordinator_stage_generation = 0;
  bool cancellation_requested = false;
  bool detach_ready = false;
  std::int64_t sampled_token = 0;
  bool sampled_terminal = false;
  GreedyGenerationStopReason sampled_stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  std::vector<std::int64_t> prompt;
  GptOssMultiRequestGeneration generation;
  std::vector<std::int64_t> generated;
  std::shared_ptr<RequestPagedKvState> paged;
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
  std::size_t planned_kv_pages = 0;
  std::size_t planned_provisional_floats = 0;
  std::size_t planned_routed_rows = 0;
  GptOssMultiRequestPhase phase = GptOssMultiRequestPhase::Pending;
  bool progress_blocked = false;
  std::shared_ptr<GptOssRequestTransaction> transaction;
  std::uint64_t transaction_generation = 0;
  std::uint64_t suspension_generation = 0;
  std::uint64_t resume_generation = 0;
  std::uint64_t physical_cohort_generation = 0;
  std::size_t execution_committed_tokens = 0;
  int execution_cancel_unit = -1;
#ifdef VULFORMER_ENABLE_VULKAN
  ProviderSubmissionIdentity vulkan_submission;
  std::optional<ProviderPendingOperation> provider_pending;
  std::optional<ProviderReadyRoute> provider_ready;
  struct EarlyProviderRoute {
    ProviderReadyRoute route;
    std::uint64_t transaction_generation = 0;
    std::uint64_t suspension_generation = 0;
    std::uint64_t cohort_generation = 0;
  };
  std::optional<EarlyProviderRoute> early_provider_route;
  std::optional<std::size_t> deferred_vulkan_candidate_index;
  std::uint64_t cancellation_forward_generation = 0;
  bool cancellation_forwarding_published = false;
  bool cancellation_forwarding = false;
  bool cancellation_forward_result = false;
#endif
  std::optional<GptOssMultiRequestResult> result;
};

class GptOssMultiRequestService::BatchParticipant final
    : public GptOssPhysicalBatchParticipant {
public:
  BatchParticipant(GptOssMultiRequestService &service, PhysicalMember member,
                   WorkerResources &resources,
                   std::optional<BorrowedExecutionOutcome> &outcome) noexcept
      : service_(service), member_(std::move(member)), resources_(resources),
        outcome_(outcome) {}

  void execute(GptOssPhysicalBatchParticipation participation) override {
    outcome_.emplace(service_.execute_physical_member(
        std::move(member_), std::move(participation), resources_));
  }

private:
  GptOssMultiRequestService &service_;
  PhysicalMember member_;
  WorkerResources &resources_;
  std::optional<BorrowedExecutionOutcome> &outcome_;
};

struct GptOssMultiRequestService::PhysicalRoundStorage {
  std::unique_ptr<GptOssPhysicalBatchLaunchStorage> launch;
  std::vector<PhysicalMember> members;
  std::vector<BoundedServiceCoordinator::SettlementReservation *> reservations;
  std::vector<std::optional<BorrowedExecutionOutcome>> outcomes;
  std::vector<BatchParticipant> participants;
  std::vector<GptOssPhysicalBatchParticipant *> participant_views;
#ifdef VULFORMER_ENABLE_VULKAN
  CompiledDecodeBatch compiled_decode;
  std::vector<CompiledDecodeStep> compiled_frontier;
  std::vector<ProviderReadyRoute> provider_routes;
  std::vector<TransformerVulkanLayerResume> provider_dispositions;
#endif
  GptOssPhysicalBatchCoordinatorSnapshot physical;
  std::uint64_t cohort_generation = 0;
  // The descriptor freezes the largest routed-row group this cohort can form.
  std::size_t maximum_packed_rows = 0;
  bool provider_routes_retired = false;
  bool checked_out = false;

  void clear() noexcept {
    members.clear();
    reservations.clear();
    outcomes.clear();
    participants.clear();
    participant_views.clear();
#ifdef VULFORMER_ENABLE_VULKAN
    compiled_decode.clear();
    compiled_frontier.clear();
    provider_routes.clear();
    provider_dispositions.clear();
#endif
    physical = {};
    cohort_generation = 0;
    maximum_packed_rows = 0;
    provider_routes_retired = false;
  }
};

struct GptOssMultiRequestService::WorkerResources {
  std::unique_ptr<CpuPhysicalBatcher> batcher;
};

// A shared-pool callback leases one slot for exactly one claim. Its physical
// owner acquires producer and banks on first use and retains them until every
// primary callback has retired.
struct GptOssMultiRequestService::PrimaryWorkerSlot {
  std::atomic_flag occupied = ATOMIC_FLAG_INIT;
  GptOssMultiRequestService::WorkerResources resources;
};

struct GptOssMultiRequestService::MailboxState
    : BoundedServiceStateStorage<
          GptOssMultiRequestHandle, GptOssMultiRequestResult, PrimaryWork,
          ObservationWork, CancellationWork, PhysicalRoundStorage> {
  using Base = BoundedServiceStateStorage<
      GptOssMultiRequestHandle, GptOssMultiRequestResult, PrimaryWork,
      ObservationWork, CancellationWork, PhysicalRoundStorage>;
  using CoordinatorCall = Base::CoordinatorCall;

  struct SnapshotPod {
    GptOssMultiRequestLifecycle lifecycle =
        GptOssMultiRequestLifecycle::Created;
    GptOssMultiRequestCounters counters;
    std::size_t pending = 0;
    std::size_t executing = 0;
    std::size_t planned_kv_pages = 0;
    std::size_t physical_ready = 0;
    std::size_t physical_outstanding_claims = 0;
  };

  GptOssMultiRequestService &owner;
  GptOssMultiRequestLifecycle lifecycle = GptOssMultiRequestLifecycle::Created;
  bool close_applied = false;
  bool stopped = false;
  std::mutex worker_lifecycle_mutex;
  std::mutex shutdown_mutex;
  std::stop_source cpu_producer_stop;
  CoordinatorCall close_call;
  std::thread worker;
  ExecutionRunnableSourceBinding primary_source;
  std::unique_ptr<GptOssPhysicalParticipantExecutor> participant_executor;
  std::vector<std::unique_ptr<PrimaryWorkerSlot>> primary_slots;
  std::thread cancellation_worker;
  bool workers_started = false;
  std::atomic<bool> has_producer{false};
  SnapshotPod final_pod;
  SnapshotPod published_pod;
  bool final_pod_ready = false;
  mutable std::mutex snapshot_pod_mutex;
  std::size_t close_capacity_rejections = 0;
  mutable std::mutex physical_batcher_snapshot_mutex;
  CpuPhysicalBatcherSnapshotAccumulator physical_batcher_snapshot;

  static void prepare_physical(PhysicalRoundStorage &storage, void *opaque) {
    auto &owner = *static_cast<GptOssMultiRequestService *>(opaque);
    const auto &limits = owner.limits_;
    storage.launch = std::make_unique<GptOssPhysicalBatchLaunchStorage>(
        limits.max_batch_members
#ifdef VULFORMER_ENABLE_VULKAN
        ,
        owner.vulkan_backend_.get()
#endif
    );
    storage.members.reserve(limits.max_batch_members);
    storage.reservations.reserve(limits.max_batch_members);
    storage.outcomes.reserve(limits.max_batch_members);
    storage.participants.reserve(limits.max_batch_members);
    storage.participant_views.reserve(limits.max_batch_members);
#ifdef VULFORMER_ENABLE_VULKAN
    if (owner.vulkan_backend_) {
      storage.compiled_decode.reserve(limits.max_batch_members);
      storage.compiled_frontier.reserve(limits.max_active_requests);
      storage.provider_routes.reserve(limits.max_batch_members);
      storage.provider_dispositions.reserve(limits.max_batch_members);
    }
#endif
  }

  static void clear_physical(PhysicalRoundStorage &storage) noexcept {
    storage.clear();
    storage.checked_out = false;
  }

  MailboxState(GptOssMultiRequestService &owner,
               const GptOssMultiRequestLimits &limits,
               std::size_t readiness_sources)
      : Base(limits.max_active_requests, limits.max_pending_submissions,
             limits.max_completed_results, readiness_sources, prepare_physical,
             clear_physical, &owner, callbacks(this)),
        owner(owner) {}

  ~MailboxState() {
    const bool launched = coordinator.launched();
    if ((launched && (!stopped || !coordinator.stopped())) ||
        (!launched && (stopped || workers_started)) || worker.joinable() ||
        primary_source || participant_executor ||
        cancellation_worker.joinable())
      process_fatal_invariant("GPT-OSS mailbox shutdown drain");
  }

  std::optional<std::pair<std::size_t, PhysicalRoundStorage *>>
  try_acquire_physical_storage() noexcept {
    auto acquired = physical_storage.try_acquire();
    if (!acquired)
      return std::nullopt;
    const auto [index, storage] = *acquired;
    if (!storage->launch || storage->checked_out || !storage->members.empty() ||
        !storage->reservations.empty() || !storage->outcomes.empty() ||
        !storage->participants.empty() || !storage->participant_views.empty()
#ifdef VULFORMER_ENABLE_VULKAN
        || !storage->compiled_decode.members.empty() ||
        !storage->compiled_frontier.empty()
#endif
    )
      process_fatal_invariant("GPT-OSS physical descriptor reuse");
    storage->checked_out = true;
    return acquired;
  }

  std::pair<std::size_t, PhysicalRoundStorage *>
  acquire_physical_storage() noexcept {
    auto acquired = try_acquire_physical_storage();
    if (!acquired)
      process_fatal_invariant("GPT-OSS physical descriptor capacity");
    return *acquired;
  }

  void release_physical_storage(std::size_t index,
                                PhysicalRoundStorage *storage) noexcept {
    if (!storage || !storage->checked_out)
      process_fatal_invariant("GPT-OSS physical descriptor release");
    physical_storage.release(index, storage);
  }

  std::uint64_t arm_new_coordinator_stage(std::size_t index) noexcept {
    return publish_coordinator_stage(index);
  }
  void rearm_coordinator_stage(std::size_t index,
                               std::uint64_t generation) noexcept {
    coordinator_ready.rearm(index, generation);
  }
  std::optional<std::pair<std::size_t, std::uint64_t>>
  take_coordinator_ready() noexcept {
    return coordinator_ready.try_take();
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
          state.lifecycle = GptOssMultiRequestLifecycle::Stopped;
          {
            std::lock_guard lock(state.snapshot_pod_mutex);
            state.final_pod.lifecycle = state.lifecycle;
            state.final_pod.counters = state.owner.counters_;
            state.final_pod.counters.capacity_rejections +=
                state.close_capacity_rejections;
            state.final_pod.pending = state.pending_requests;
            state.final_pod.executing = state.executing_requests;
            state.final_pod.physical_ready =
                state.owner.physical_ready_.ready_count();
            state.final_pod.physical_outstanding_claims =
                state.owner.physical_ready_.outstanding_claims();
            state.final_pod_ready = true;
          }
          state.stopped = true;
        }};
  }
};

struct GptOssMultiRequestService::AdmissionPreparation {
  explicit AdmissionPreparation(GptOssMultiRequestService &owner)
      : owner(&owner) {}
  ~AdmissionPreparation() {
    if (cleanup_required)
      owner->release_unpublished_authority(*this);
  }
  void release_unpublished() noexcept {
    if (!cleanup_required)
      process_fatal_invariant("GPT-OSS duplicate unpublished release");
    owner->release_unpublished_authority(*this);
    cleanup_required = false;
  }
  void mark_coordinator_owned() noexcept { cleanup_required = false; }

  GptOssMultiRequestService *owner = nullptr;
  bool cleanup_required = true;
  std::vector<BoundedServiceCoordinator::PendingReservation>
      pending_reservations;
  std::vector<std::unique_ptr<Request>> staged_requests;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests;
  std::vector<GptOssMultiRequestHandle> handles;
  std::vector<GptOssMultiRequestHandle> backend_admitted;
  std::size_t batch_kv_pages = 0;
  std::size_t batch_provisional_floats = 0;
  std::size_t batch_routed_rows = 0;
};

void GptOssMultiRequestLimits::validate() const {
  if (!max_active_requests || !max_pending_submissions || !max_ready_work ||
      !max_batch_members || !max_packed_rows || !max_completed_results ||
      !max_prompt_tokens || !max_generation_tokens ||
      !max_provisional_float_elements || !max_attention_roots ||
      !max_routed_rows || !max_physical_workspace_float_elements ||
      !max_m17_internal_ready || !max_m17_completions ||
      !max_m17_admitted_groups || !max_m17_producers || !worker_count)
    throw std::invalid_argument("GPT-OSS service capacity is zero");
}

GptOssMultiRequestService::GptOssMultiRequestService(
    std::shared_ptr<const GptOssModelPackage> model,
    std::shared_ptr<CpuLayeredKvPageManager> page_manager,
    GptOssMultiRequestLimits limits, std::size_t prefill_chunk_tokens,
    std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend,
    std::shared_ptr<VulkanRuntime> gpu_kv_runtime, int gpu_kv_tokens_per_page
#endif
    )
    : model_(std::move(model)), page_manager_(std::move(page_manager)),
      limits_(limits),
      physical_batcher_config_(physical_batcher_config(limits_, model_)),
      prefill_chunk_tokens_(prefill_chunk_tokens),
      runtime_(std::move(shared_cpu_runtime)), owns_runtime_(!runtime_)
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      vulkan_backend_(std::move(vulkan_backend)),
      gpu_kv_runtime_(std::move(gpu_kv_runtime)),
      gpu_kv_tokens_per_page_(gpu_kv_tokens_per_page)
#endif
{
  limits_.validate();
  const bool valid_kv_owner =
#ifdef VULFORMER_ENABLE_VULKAN
      static_cast<bool>(page_manager_) != static_cast<bool>(gpu_kv_runtime_);
#else
      static_cast<bool>(page_manager_);
#endif
  if (!model_ || !valid_kv_owner || !prefill_chunk_tokens_ ||
      prefill_chunk_tokens_ > limits_.max_packed_rows)
    throw std::invalid_argument("invalid GPT-OSS service configuration");
  if (page_manager_ &&
      (page_manager_->n_layers() !=
           static_cast<int>(model_->config().layer_count) ||
       page_manager_->tokens_per_page() <= 0 ||
       page_manager_->kv_dim() !=
           static_cast<int>(checked_multiply(model_->config().kv_head_count,
                                             model_->config().head_dimension,
                                             "GPT-OSS KV width overflows"))))
    throw std::invalid_argument("invalid GPT-OSS paged-KV geometry");
  const auto workspace = physical_batcher_config_.workspace_float_elements();
  if (workspace > limits_.max_physical_workspace_float_elements)
    throw std::invalid_argument(
        "GPT-OSS physical workspace cannot contain the service batcher");
  if (!runtime_)
    runtime_ = std::make_shared<CpuAsyncExecutionRuntime>(
        CpuAsyncExecutionRuntimeConfig{
            limits_.worker_count, limits_.max_m17_admitted_groups,
            limits_.max_attention_roots, limits_.max_m17_internal_ready,
            limits_.max_m17_completions, 2, limits_.max_m17_producers});
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    if (!vulkan_backend_ || gpu_kv_tokens_per_page_ <= 0 ||
        vulkan_backend_->selected_runtime() != gpu_kv_runtime_)
      throw std::invalid_argument("GPT-OSS GPU KV runtime mismatch");
    gpu_request_capacity_baseline_.emplace(
        vulkan_backend_->request_heap_capacity_baseline());
    const auto maximum = cached_token_capacity_requirement(
        model_->config().maximum_sequence_length, 1,
        static_cast<std::size_t>(gpu_kv_tokens_per_page_));
    const auto total =
        checked::try_multiply(maximum.pages, limits_.max_active_requests);
    const auto max_int =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (!total || maximum.pages > max_int || total.value() > max_int ||
        model_->config().maximum_sequence_length > max_int)
      throw std::overflow_error("GPT-OSS GPU KV capacity is not representable");
    gpu_kv_total_pages_ = static_cast<int>(total.value());
    scheduler_slot_reservations_ =
        std::make_unique<ServingRequestSlotTokenReservations>(
            limits_.max_active_requests,
            static_cast<int>(model_->config().maximum_sequence_length));
  }
  if (vulkan_backend_) {
    vulkan_route_targets_.emplace(limits_.max_active_requests);
    deferred_vulkan_candidates_.reserve(limits_.max_active_requests);
  }
  const auto producer_requirement =
      checked::try_add(limits_.max_active_requests, std::size_t{1});
  if (vulkan_backend_ &&
      (vulkan_backend_->profile()->lifetime_owner().get() != model_.get() ||
       vulkan_backend_->profile()->model_instance() !=
           model_->identity().model_instance))
    throw std::invalid_argument("GPT-OSS Vulkan semantic owner mismatch");
  if (vulkan_backend_ &&
      (!producer_requirement ||
       limits_.max_m17_admitted_groups < limits_.max_active_requests ||
       limits_.max_m17_completions < limits_.max_active_requests ||
       limits_.max_m17_producers < producer_requirement.value() ||
       runtime_->snapshot().max_admitted_groups < limits_.max_active_requests ||
       runtime_->snapshot().completion_capacity < limits_.max_active_requests ||
       runtime_->snapshot().producer_capacity < producer_requirement.value()))
    throw std::invalid_argument(
        "GPT-OSS Vulkan attention producer capacity is insufficient");
#endif
  scheduler_ = std::make_unique<ServingSchedulerCore>(
      PrefillChunkPlannerConfig{static_cast<int>(prefill_chunk_tokens_)},
      scheduler_slot_reservations_
          ? static_cast<ServingTokenReservationAuthority &>(
                *scheduler_slot_reservations_)
          : static_cast<ServingTokenReservationAuthority &>(
                *page_manager_->underlying_manager()));
  scheduler_->reserve_request_capacity(limits_.max_active_requests);
  test_last_logits_.reserve(model_->config().vocabulary_size);
  mailbox_ = std::make_unique<MailboxState>(*this, limits_,
#ifdef VULFORMER_ENABLE_VULKAN
                                            vulkan_backend_ ? 1 : 0
#else
                                            0
#endif
  );
#ifdef VULFORMER_ENABLE_VULKAN
  ProviderProgressNotifier attention_progress;
  if (vulkan_backend_) {
    observed_vulkan_readiness_ =
        vulkan_backend_->attention_readiness_generation();
    attention_progress = mailbox_->coordinator.provider_progress_notifier(
        0, vulkan_backend_.get(), [](void *opaque) noexcept {
          return static_cast<TransformerVulkanBackend *>(opaque)
              ->attention_readiness_generation()
              .value();
        });
  }
#endif
  mailbox_->coordinator.launch();
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    vulkan_backend_->bind_attention_readiness_signal(attention_progress);
#endif
}

GptOssMultiRequestService::~GptOssMultiRequestService() {
  try {
    shutdown();
  } catch (...) {
    process_fatal_invariant("GPT-OSS service destruction");
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    vulkan_backend_->bind_attention_readiness_signal({});
#endif
}

GptOssMultiRequestHandle
GptOssMultiRequestService::submit(GptOssMultiRequestSubmission submission) {
  auto handles = submit_batch({std::move(submission)});
  return handles.front();
}

void GptOssMultiRequestService::validate_submission_batch(
    const std::vector<GptOssMultiRequestSubmission> &submissions) {
  const bool intrinsically_too_many =
      submissions.size() > limits_.max_active_requests ||
      submissions.size() > limits_.max_pending_submissions ||
      submissions.size() > limits_.max_completed_results;
  struct Context {
    GptOssMultiRequestService *service;
    std::size_t count;
    bool intrinsic;
  } context{this, submissions.size(), intrinsically_too_many};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        auto &mailbox = *service.mailbox_;
        service.counters_.submission_attempts += context.count;
        if (!context.count)
          throw std::invalid_argument("empty GPT-OSS submission batch");
        if (mailbox.lifecycle == GptOssMultiRequestLifecycle::Stopping ||
            mailbox.lifecycle == GptOssMultiRequestLifecycle::Stopped)
          throw std::runtime_error("GPT-OSS service is stopped");
        const bool transient =
            !context.intrinsic &&
            (service.requests_.size() >
                 service.limits_.max_active_requests - context.count ||
             mailbox.pending_admissions >
                 service.limits_.max_pending_submissions - context.count);
        if (context.intrinsic || transient)
          throw ServiceCapacityRejection(context.intrinsic
                                             ? ServiceCapacityCause::Permanent
                                             : ServiceCapacityCause::Transient,
                                         "GPT-OSS service capacity exhausted");
      },
      &context};
  mailbox_->run_snapshot(call);

  std::set<std::uint64_t> ids;
  for (const auto &submission : submissions) {
    const auto id = submission.request_id.raw_id();
    if (!submission.request_id.is_valid() || !ids.insert(id).second ||
        submission.prompt.empty() ||
        submission.prompt.size() > limits_.max_prompt_tokens ||
        !submission.generation.max_new_tokens ||
        submission.generation.max_new_tokens > limits_.max_generation_tokens ||
        submission.generation.max_new_tokens - 1 >
            model_->config().maximum_sequence_length ||
        submission.prompt.size() >
            model_->config().maximum_sequence_length -
                (submission.generation.max_new_tokens - 1))
      throw std::invalid_argument("invalid GPT-OSS service submission");
    const auto invalid_token = [&](std::int64_t token) {
      return token < 0 || static_cast<std::size_t>(token) >=
                              model_->config().vocabulary_size;
    };
    if (std::any_of(submission.prompt.begin(), submission.prompt.end(),
                    invalid_token) ||
        std::any_of(submission.generation.eos_token_ids.begin(),
                    submission.generation.eos_token_ids.end(), invalid_token))
      throw std::invalid_argument("GPT-OSS service token is invalid");
    if (mailbox_->used_request_id(id))
      throw std::invalid_argument("invalid GPT-OSS service submission");
  }
}

void GptOssMultiRequestService::record_capacity_rejection() {
  struct Context {
    GptOssMultiRequestService *service;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        ++static_cast<Context *>(opaque)
              ->service->counters_.capacity_rejections;
      },
      &context};
  if (mailbox_->try_run_snapshot(call))
    return;
  std::lock_guard lock(mailbox_->snapshot_pod_mutex);
  if (mailbox_->final_pod_ready)
    ++mailbox_->final_pod.counters.capacity_rejections;
  else
    ++mailbox_->close_capacity_rejections;
}

void GptOssMultiRequestService::reserve_pending_admission_rights(
    AdmissionPreparation &preparation, std::size_t count) {
  preparation.pending_reservations.reserve(count);
  preparation.staged_requests.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    auto reservation = mailbox_->coordinator.try_reserve_pending();
    if (!reservation)
      throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                     "GPT-OSS service capacity exhausted");
    preparation.pending_reservations.push_back(std::move(*reservation));
  }
}

void GptOssMultiRequestService::prepare_submission_request(
    AdmissionPreparation &preparation, GptOssMultiRequestSubmission &submission,
    const CpuAsyncExecutionRuntimeSnapshot &runtime_snapshot) {
  auto request = std::make_unique<Request>();
  auto cells = mailbox_->try_reserve_public_cells();
  if (!cells)
    throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                   "GPT-OSS service capacity exhausted");
  request->handle = {submission.request_id, 1};
  request->request_control_index = cells->first;
  request->terminal_cell_index = cells->second;
  request->settlement_reservation =
      mailbox_->coordinator.try_acquire_settlement(
          request->handle.request_id.raw_id(), request->handle.request_epoch);
  if (!request->settlement_reservation)
    process_fatal_invariant("GPT-OSS settlement reservation");
  auto &prepared = *request;
  preparation.staged_requests.push_back(std::move(request));
  prepared.prompt = std::move(submission.prompt);
  prepared.generation = std::move(submission.generation);
  prepared.generated.reserve(prepared.generation.max_new_tokens);
  const int tokens_per_page =
#ifdef VULFORMER_ENABLE_VULKAN
      gpu_kv_runtime_ ? gpu_kv_tokens_per_page_ :
#endif
                      page_manager_->tokens_per_page();
  const auto cached = cached_token_capacity_requirement(
      prepared.prompt.size(), prepared.generation.max_new_tokens,
      static_cast<std::size_t>(tokens_per_page));
  prepared.planned_kv_pages = cached.pages;
  preparation.batch_kv_pages =
      checked_add(preparation.batch_kv_pages, cached.pages,
                  "GPT-OSS KV page capacity overflows");
  auto kv_config =
      RequestPagedKvConfig{{prepared.handle.request_id.raw_id()},
                           static_cast<int>(model_->config().layer_count),
                           tokens_per_page,
                           static_cast<int>(model_->config().kv_head_count),
                           static_cast<int>(model_->config().head_dimension),
                           static_cast<int>(model_->config().head_dimension),
                           KvPageResidencyTier::Cpu,
                           KvPageBackingKind::CpuRam,
                           {}};
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    kv_config.residency = KvPageResidencyTier::Gpu;
    kv_config.backing = KvPageBackingKind::GpuMemory;
    prepared.gpu_reservation = std::make_shared<VulkanKvRequestReservation>(
        gpu_kv_runtime_, kv_config,
        gpu_kv_total_pages_ / static_cast<int>(limits_.max_active_requests),
        *gpu_request_capacity_baseline_);
    prepared.paged = std::make_shared<RequestPagedKvState>(
        prepared.gpu_reservation, std::move(kv_config));
  } else
#endif
    prepared.paged = std::make_shared<RequestPagedKvState>(
        page_manager_, std::move(kv_config));
  // Reserve the peak of every reachable prefill/decode shape, including the
  // larger attention fan-out after earlier chunks commit their KV prefix.
  const auto peak = plan_gpt_oss_m17_request_peak(
      model_->config(), prepared.paged->config(), model_->activation_storage(),
      prepared.prompt.size(), prepared.generation.max_new_tokens,
      prefill_chunk_tokens_);
  const auto &requirements = peak.step;
#ifdef VULFORMER_ENABLE_VULKAN
  std::size_t gpu_summary_bytes = 0;
  VulkanBufferAllocationRequirement gpu_summary_requirement;
  if (gpu_kv_runtime_) {
    gpu_summary_bytes = gpt_oss_gpu_summary_bytes(
        model_->config(), prepared.prompt.size(),
        prepared.generation.max_new_tokens, prefill_chunk_tokens_,
        gpu_kv_tokens_per_page_);
    const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                       vk::BufferUsageFlagBits::eTransferDst |
                       vk::BufferUsageFlagBits::eTransferSrc;
    gpu_summary_requirement = gpu_kv_runtime_->buffer_allocation_requirement(
        gpu_summary_bytes, usage);
    const auto workspace_rows =
        std::min(prepared.prompt.size(), prefill_chunk_tokens_);
    const auto backend_requirements =
        vulkan_backend_->request_allocation_requirements(workspace_rows);
    prepared.gpu_reservation->bind_complete_request_allocation_requirements(
        gpu_summary_bytes, gpu_summary_requirement, backend_requirements);
  }
#endif
  const auto cached_tokens = checked::try_narrow<int>(cached.tokens);
  if (!cached_tokens)
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Permanent,
        "GPT-OSS cached-token capacity is not representable");
  const auto kv = prepared.paged->reserve_token_capacity(cached_tokens.value());
  if (!kv.ok)
    throw ServiceCapacityRejection(
        kv.failure_reason ==
                KvPageReservationFailureReason::PermanentCapacityExceeded
            ? ServiceCapacityCause::Permanent
            : ServiceCapacityCause::Transient,
        "GPT-OSS physical KV capacity exhausted");
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    const auto attention_status =
        prepared.gpu_reservation->reserve_attention_workspace(
            gpu_summary_bytes, gpu_summary_requirement);
    if (attention_status != VulkanRequestCapacityReservationStatus::Reserved)
      throw ServiceCapacityRejection(
          attention_status == VulkanRequestCapacityReservationStatus::
                                  PermanentCapacityExceeded
              ? ServiceCapacityCause::Permanent
              : ServiceCapacityCause::Transient,
          "selected GPU heap cannot retain GPT-OSS KV and attention "
          "workspace");
  }
#endif
  prepared.planned_routed_rows = requirements.routed_selection_capacity;
  prepared.planned_provisional_floats = peak.provisional_float_capacity;
  const auto require = [&](std::size_t actual, std::size_t limit,
                           const char *owner) {
    if (actual > limit)
      throw ServiceCapacityRejection(ServiceCapacityCause::Permanent,
                                     std::string("GPT-OSS ") + owner +
                                         " capacity exceeded");
  };
  require(prepared.planned_provisional_floats,
          limits_.max_provisional_float_elements, "provisional workspace");
  require(prepared.planned_routed_rows, limits_.max_routed_rows, "routed row");
  require(requirements.attention_root_capacity, limits_.max_attention_roots,
          "attention root");
  require(requirements.physical_packed_row_capacity, limits_.max_packed_rows,
          "physical row");
  require(requirements.physical_workspace_float_capacity,
          limits_.max_physical_workspace_float_elements, "physical workspace");
  require(requirements.continuation_capacity, limits_.max_m17_internal_ready,
          "continuation");
  require(requirements.completion_capacity, limits_.max_m17_completions,
          "completion");
  require(requirements.group_capacity, limits_.max_m17_admitted_groups,
          "group");
  require(requirements.producer_capacity, limits_.max_m17_producers,
          "producer");
  if (requirements.attention_root_capacity >
          runtime_snapshot.external_capacity ||
      requirements.continuation_capacity > runtime_snapshot.internal_capacity ||
      requirements.completion_capacity > runtime_snapshot.completion_capacity ||
      requirements.group_capacity > runtime_snapshot.max_admitted_groups)
    throw ServiceCapacityRejection(ServiceCapacityCause::Permanent,
                                   "GPT-OSS static runtime capacity exhausted");
  preparation.batch_provisional_floats = checked_add(
      preparation.batch_provisional_floats, prepared.planned_provisional_floats,
      "GPT-OSS aggregate tensor capacity overflows");
  preparation.batch_routed_rows =
      checked_add(preparation.batch_routed_rows, prepared.planned_routed_rows,
                  "GPT-OSS aggregate route capacity overflows");
  require(preparation.batch_provisional_floats,
          limits_.max_provisional_float_elements,
          "aggregate provisional workspace");
  require(preparation.batch_routed_rows, limits_.max_routed_rows,
          "aggregate routed row");
}

void GptOssMultiRequestService::finalize_submission_preparation(
    AdmissionPreparation &preparation) {
  preparation.handles.reserve(preparation.staged_requests.size());
  for (auto &request : preparation.staged_requests) {
    const auto identity = request->handle.request_id.raw_id();
    preparation.handles.push_back(request->handle);
    preparation.requests.emplace(identity, std::move(request));
  }
  preparation.backend_admitted.reserve(preparation.handles.size());
}

void GptOssMultiRequestService::admit_prepared_backend_requests(
    AdmissionPreparation &preparation) {
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    for (const auto &handle : preparation.handles) {
      auto &request = *preparation.requests.at(handle.request_id.raw_id());
      const auto workspace_rows =
          std::min(request.prompt.size(), prefill_chunk_tokens_);
      try {
        request.vulkan_submission = vulkan_backend_->admit_request(
            handle.request_id, handle.request_epoch, workspace_rows);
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
            "GPT-OSS service capacity exhausted");
      } catch (const std::invalid_argument &) {
        throw std::invalid_argument("invalid GPT-OSS service submission");
      }
      preparation.backend_admitted.push_back(handle);
      if (test_backend_admission_hook_)
        test_backend_admission_hook_();
    }
#else
  (void)preparation;
#endif
}

void GptOssMultiRequestService::release_unpublished_authority(
    AdmissionPreparation &preparation) noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    for (const auto handle : preparation.backend_admitted)
      vulkan_backend_->release_request(handle.request_id, handle.request_epoch);
#endif
  const auto release = [&](std::unique_ptr<Request> &request) {
    if (!request)
      return;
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

void GptOssMultiRequestService::validate_prepared_admission(
    AdmissionPreparation &preparation) {
  struct Context {
    GptOssMultiRequestService *service;
    AdmissionPreparation *preparation;
  } context{this, &preparation};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        auto &mailbox = *service.mailbox_;
        auto &prepared = *context.preparation;
        if (mailbox.lifecycle == GptOssMultiRequestLifecycle::Stopping ||
            mailbox.lifecycle == GptOssMultiRequestLifecycle::Stopped)
          throw std::runtime_error("GPT-OSS service is stopped");
        for (const auto &handle : prepared.handles)
          if (mailbox.used_request_id(handle.request_id.raw_id()))
            throw std::invalid_argument("invalid GPT-OSS service submission");
        if (service.requests_.size() > service.limits_.max_active_requests -
                                           prepared.requests.size() ||
            mailbox.pending_admissions >
                service.limits_.max_pending_submissions -
                    prepared.requests.size())
          throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                         "GPT-OSS service capacity exhausted");
        std::size_t floats = 0;
        std::size_t rows = 0;
        for (const auto &[_, request] : service.requests_)
          if (!request->result) {
            floats += request->planned_provisional_floats;
            rows += request->planned_routed_rows;
          }
        if (prepared.batch_provisional_floats >
                service_available_capacity_or_terminate(
                    floats, service.limits_.max_provisional_float_elements) ||
            prepared.batch_routed_rows >
                service_available_capacity_or_terminate(
                    rows, service.limits_.max_routed_rows))
          throw ServiceCapacityRejection(
              ServiceCapacityCause::Transient,
              "GPT-OSS aggregate request capacity exhausted");
        const auto total =
#ifdef VULFORMER_ENABLE_VULKAN
            service.gpu_kv_runtime_
                ? static_cast<std::size_t>(service.gpu_kv_total_pages_)
                :
#endif
                static_cast<std::size_t>(
                    service.page_manager_->maximum_request_page_count());
        const auto available = service_available_capacity_or_terminate(
            service.planned_kv_pages_, total);
        if (prepared.batch_kv_pages > available)
          throw ServiceCapacityRejection(
              prepared.batch_kv_pages > total ? ServiceCapacityCause::Permanent
                                              : ServiceCapacityCause::Transient,
              "GPT-OSS physical KV capacity exhausted");
      },
      &context};
  mailbox_->run_snapshot(call);
}

void GptOssMultiRequestService::publish_prepared_admission(
    AdmissionPreparation &preparation) {
  struct Context {
    GptOssMultiRequestService *service;
    AdmissionPreparation *preparation;
  } context{this, &preparation};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        auto &mailbox = *service.mailbox_;
        auto &prepared = *context.preparation;
        for (auto &[_, request] : prepared.requests) {
          auto &control =
              *mailbox.request_controls[request->request_control_index];
          auto &terminal =
              *mailbox.terminal_cells[request->terminal_cell_index];
          control.request_id.store(request->handle.request_id.raw_id(),
                                   std::memory_order_relaxed);
          control.request_epoch.store(request->handle.request_epoch,
                                      std::memory_order_relaxed);
          control.resume_generation.store(0, std::memory_order_relaxed);
          {
            std::lock_guard lock(terminal.mutex);
            terminal.handle = request->handle;
          }
#ifdef VULFORMER_ENABLE_VULKAN
          if (service.vulkan_backend_)
            service.vulkan_route_targets_->bind(request->vulkan_submission,
                                                request.get());
#endif
          mailbox.begin_execution_control(control);
          control.ingress.store(
              MailboxState::RequestControlCell::IngressState::Live,
              std::memory_order_release);
          request->external_stage = Request::ExternalStage::PlanningReady;
        }
        const auto count = prepared.requests.size();
        service.requests_.merge(prepared.requests);
        if (!prepared.requests.empty())
          process_fatal_invariant("GPT-OSS admission ownership transfer");
        service.planned_kv_pages_ += prepared.batch_kv_pages;
        mailbox.pending_admissions += count;
        mailbox.pending_requests += count;
        service.counters_.admissions += count;
        for (const auto &handle : prepared.handles)
          service.coordinator_arm_stage(
              *service.requests_.at(handle.request_id.raw_id()));
      },
      &context};
  std::uint64_t sequence = 0;
  mailbox_->coordinator.publish_pending_batch(
      preparation.pending_reservations,
      {MailboxState::CoordinatorCall::execute, &call}, sequence);
  call.wait();
  preparation.mark_coordinator_owned();
}

std::vector<GptOssMultiRequestHandle> GptOssMultiRequestService::submit_batch(
    std::vector<GptOssMultiRequestSubmission> submissions) {
  try {
    validate_submission_batch(submissions);
    AdmissionPreparation preparation(*this);
    reserve_pending_admission_rights(preparation, submissions.size());
    const auto runtime_snapshot = runtime_->snapshot();
    if (runtime_snapshot.lifecycle != CpuAsyncRuntimeLifecycle::Running)
      throw std::runtime_error("GPT-OSS runtime is not running");
    for (auto &submission : submissions)
      prepare_submission_request(preparation, submission, runtime_snapshot);
    finalize_submission_preparation(preparation);
    test_only_wait_submission_preparation();
    // Backend admission, coordinator revalidation, and publication share the
    // Close cutoff. A failure releases only unpublished authority before the
    // cutoff can become visible to shutdown.
    std::lock_guard cutoff(mailbox_->admission_mutex);
    try {
      admit_prepared_backend_requests(preparation);
      validate_prepared_admission(preparation);
      publish_prepared_admission(preparation);
    } catch (...) {
      preparation.release_unpublished();
      throw;
    }
    return std::move(preparation.handles);
  } catch (const ServiceCapacityRejection &) {
    record_capacity_rejection();
    throw;
  }
}

void GptOssMultiRequestService::start() {
  std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
  if (mailbox_->coordinator.close_requested() ||
      mailbox_->coordinator.stopped())
    throw std::runtime_error("GPT-OSS service cannot start");
  ensure_mailbox_workers_started_locked();
  struct Context {
    MailboxState *mailbox;
  } context{mailbox_.get()};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &mailbox = *static_cast<Context *>(opaque)->mailbox;
        if (mailbox.lifecycle == GptOssMultiRequestLifecycle::Stopping ||
            mailbox.lifecycle == GptOssMultiRequestLifecycle::Stopped)
          throw std::runtime_error("GPT-OSS service cannot start");
        mailbox.lifecycle = GptOssMultiRequestLifecycle::Running;
        mailbox.publish_local_ready();
      },
      &context};
  mailbox_->run_start(call);
}

void GptOssMultiRequestService::ensure_mailbox_workers_started_locked() {
  if (mailbox_->workers_started)
    return;
  try {
    // One fixed E07 source publishes borrowed physical members to the M17
    // pool. Its slots outlive every descriptor and are released after the
    // primary parent callbacks have joined their exact generations.
    mailbox_->participant_executor =
        std::make_unique<GptOssPhysicalParticipantExecutor>(
            limits_.max_active_requests, limits_.max_active_requests, runtime_,
            nullptr, execute_gpt_oss_physical_participant_runnable,
            ServiceRunnableWorkerDomain::SharedPool);
    mailbox_->participant_executor->start();
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_) {
      // A blocked plan must not consume the only callback slot needed by an
      // independent admitted request; the common runtime adds spare workers
      // only for actual declared waits.
      const auto count = limits_.max_active_requests;
      mailbox_->primary_slots.reserve(count);
      for (std::size_t index = 0; index < count; ++index) {
        auto slot = std::make_unique<PrimaryWorkerSlot>();
        mailbox_->primary_slots.push_back(std::move(slot));
      }
      mailbox_->primary_source = runtime_->register_shared_runnable_source(
          count, {this, [](void *opaque) noexcept {
                    return static_cast<GptOssMultiRequestService *>(opaque)
                        ->run_shared_primary_claim();
                  }});
    } else
#endif
      mailbox_->worker = std::thread([this] {
        WorkerResources resources;
        worker_main(false, resources);
      });
    mailbox_->cancellation_worker =
        std::thread([this] { cancellation_worker_main(); });
    mailbox_->workers_started = true;
  } catch (...) {
    mailbox_->primary_work.close();
    mailbox_->cancellation_work.close();
    if (mailbox_->worker.joinable())
      mailbox_->worker.join();
    if (mailbox_->primary_source)
      mailbox_->primary_source.release();
    if (mailbox_->participant_executor) {
      mailbox_->participant_executor->close();
      mailbox_->participant_executor->join();
      mailbox_->participant_executor.reset();
    }
    mailbox_->primary_slots.clear();
    if (mailbox_->cancellation_worker.joinable())
      mailbox_->cancellation_worker.join();
    throw;
  }
}

GptOssMultiRequestService::Request *
GptOssMultiRequestService::find_locked(GptOssMultiRequestHandle handle) {
  const auto found = requests_.find(handle.request_id.raw_id());
  if (found == requests_.end() ||
      found->second->handle.request_epoch != handle.request_epoch)
    return nullptr;
  return found->second.get();
}

bool GptOssMultiRequestService::cancel(GptOssMultiRequestHandle handle) {
  return mailbox_->publish_cancellation(handle);
}

void GptOssMultiRequestService::release_kv(Request &request) noexcept {
  try {
    if (!request.paged)
      return;
    request.paged->discard();
#ifdef VULFORMER_ENABLE_VULKAN
    if (scheduler_slot_reservations_)
      (void)scheduler_slot_reservations_->release_tokens_if_reserved(
          RequestId{request.handle.request_id.raw_id()});
    if (vulkan_backend_) {
      vulkan_route_targets_->unbind(request.vulkan_submission, &request);
      vulkan_backend_->release_request(request.handle.request_id,
                                       request.handle.request_epoch);
      request.vulkan_submission = {};
    }
#endif
    request.paged.reset();
#ifdef VULFORMER_ENABLE_VULKAN
    request.gpu_reservation.reset();
#endif
    if (request.planned_kv_pages > planned_kv_pages_)
      process_fatal_invariant("GPT-OSS KV accounting");
    planned_kv_pages_ -= request.planned_kv_pages;
    request.planned_kv_pages = 0;
    ++counters_.kv_release_events;
  } catch (...) {
    process_fatal_invariant("GPT-OSS KV release");
  }
}

void GptOssMultiRequestService::finish_cancelled(Request &request) noexcept {
  try {
    if (request.progress_blocked) {
      request.progress_blocked = false;
      if (!blocked_progress_)
        ::vulformer::process_fatal_invariant("gpt oss multi request service invariant");
      --blocked_progress_;
    }
    coordinator_retire_active(request);
    if (request.transaction)
      process_fatal_invariant("GPT-OSS cancelled transaction still borrowed");
    release_kv(request);
    request.result = GptOssMultiRequestResult{
        request.handle, request.prompt.size(), std::move(request.generated),
        GreedyGenerationStopReason::MaximumNewTokens, true};
    request.phase = GptOssMultiRequestPhase::Cancelled;
    ++counters_.cancelled;
    prepare_terminal(request);
  } catch (...) {
    process_fatal_invariant("GPT-OSS cancellation settlement");
  }
}

// Bind a fresh coordinator-local generation to one ready request stage.
void GptOssMultiRequestService::coordinator_arm_stage(
    Request &request) noexcept {
  request.coordinator_stage_generation =
      mailbox_->arm_new_coordinator_stage(request.request_control_index);
}

// Requeue only the current request-stage generation after bounded backpressure.
void GptOssMultiRequestService::coordinator_rearm_stage(
    Request &request) noexcept {
  mailbox_->rearm_coordinator_stage(request.request_control_index,
                                    request.coordinator_stage_generation);
}

// Resolve request authority only inside the coordinator's serialized domain.
GptOssMultiRequestService::Request &
GptOssMultiRequestService::require_coordinator_request(
    std::uint64_t identity, const char *phase,
    vulformer::SourceLocation location) noexcept {
  return const_cast<Request &>(std::as_const(*this).require_coordinator_request(
      identity, phase, location));
}

const GptOssMultiRequestService::Request &
GptOssMultiRequestService::require_coordinator_request(
    std::uint64_t identity, const char *phase,
    vulformer::SourceLocation location) const noexcept {
  const auto found = requests_.find(identity);
  if (found == requests_.end() || !found->second)
    process_fatal_invariant(phase, location);
  return *found->second;
}

// Advance one borrowed transaction without accessing coordinator-owned state.
GptOssMultiRequestService::BorrowedExecutionOutcome
GptOssMultiRequestService::execute_physical_member(
    PhysicalMember member, GptOssPhysicalBatchParticipation participation,
    WorkerResources &resources) {
  member.authority.consume();
  if (!resources.batcher || !resources.batcher->execution_producer() ||
      !member.request || !member.reservation)
    process_fatal_invariant("GPT-OSS physical worker authority");

  auto transaction = member.transaction;
  if (!transaction)
    process_fatal_invariant("GPT-OSS unprepared physical transaction");

#ifdef VULFORMER_ENABLE_VULKAN
  std::optional<ProviderOperationResumption> provider_resumption;
  if (member.provider_pending || member.provider_ready) {
    if (!member.provider_pending || !member.provider_ready ||
        !member.provider_resume_disposition)
      process_fatal_invariant("GPT-OSS provider resumption authority");
    provider_resumption = ProviderOperationResumption{
        *member.provider_pending, *member.provider_ready,
        member.provider_resume_disposition};
  }
#endif
  GptOssServiceExecutionCapability capability{
      *runtime_,
      *resources.batcher->execution_producer(),
      *scheduler_,
      physical_ready_,
      *resources.batcher,
      scheduler_mutex_,
      producer_mutex_
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      vulkan_backend_.get(),
      runtime_
#endif
  };
  participation.synchronize_prepared();
#ifdef VULFORMER_ENABLE_VULKAN
  auto transaction_outcome = advance_gpt_oss_borrowed_execution(
      transaction, capability, participation.take_membership(),
      std::move(provider_resumption),
#else
  auto result = execute_gpt_oss_request_transaction(
      transaction, capability, participation.take_membership(),
#endif
      [&](std::size_t unit) {
        const auto ingress =
            mailbox_->request_controls[member.request_index]->ingress.load(
                std::memory_order_acquire);
        return ingress == MailboxState::RequestControlCell::IngressState::
                              CancellationRequested ||
               (member.cancel_unit >= 0 &&
                unit >= static_cast<std::size_t>(member.cancel_unit));
      },
      member.admitted_hook
#ifdef VULFORMER_ENABLE_VULKAN
  );
  if (auto *pending =
          std::get_if<ProviderPendingOperation>(&transaction_outcome))
    return SuspendedMember{std::move(member), std::move(*pending), {}};
  auto result = std::move(
      std::get<GptOssCompleteModelExecutionResult>(transaction_outcome));
#else
  );
#endif
  if (result.publication_suppressed)
    return CancelledMember{std::move(member), std::move(result), {}};
  if (!result.authority_drained ||
      !same_model_execution_tensor_view(result.logits,
                                        transaction->terminal_logits()))
    process_fatal_invariant("GPT-OSS terminal transaction authority");

  CompletedMember completed{std::move(member), std::move(result)};
  if (!completed.member.emits_token)
    return completed;

  const auto &logits = transaction->terminal_logits();
  const auto *values = reinterpret_cast<const float *>(
      logits.storage()->host_ptr() + logits.offset_bytes());
  const auto row = transaction->rows() - 1;
  const auto *row_values = values + row * model_->config().vocabulary_size;
  const auto predicted = static_cast<std::int64_t>(
      std::max_element(row_values,
                       row_values + model_->config().vocabulary_size) -
      row_values);
  const auto teacher =
      completed.member.request->generation.teacher_forcing.token_for_step(
          completed.member.request->generated.size());
  const auto selected = teacher.value_or(predicted);
  completed.member.request->generation.logit_observer
      .for_step(completed.member.request->generated.size())
      .observe(selected, std::span(row_values, model_->config().vocabulary_size));
  completed.selected_token = selected;
  completed.teacher_forced = teacher.has_value();
  {
    std::lock_guard lock(test_mutex_);
    if (model_->config().vocabulary_size > test_last_logits_.capacity())
      process_fatal_invariant("GPT-OSS observation capacity");
    test_last_logits_.assign(row_values,
                             row_values + model_->config().vocabulary_size);
  }
  if (test_checkpoint_enabled_) {
    const auto copy_float_tensor = [](const TensorHandle &tensor) {
      if (!tensor.is_valid() || !tensor.storage()->is_host_storage())
        process_fatal_invariant("GPT-OSS checkpoint tensor");
      const auto *begin = reinterpret_cast<const float *>(
          tensor.storage()->host_ptr() + tensor.offset_bytes());
      return std::vector<float>(begin, begin + tensor.desc().element_count);
    };
    constexpr std::size_t layer = 0;
    TestExecutionCheckpoint checkpoint;
    const auto experts = transaction->layer_selected_experts(layer);
    checkpoint.selected_experts.assign(experts.begin(), experts.end());
    checkpoint.selected_weights =
        copy_float_tensor(transaction->layer_selected_weights(layer));
    checkpoint.gate_up = copy_float_tensor(transaction->layer_gate_up(layer));
    checkpoint.activated_gate =
        copy_float_tensor(transaction->layer_activated_gate(layer));
    checkpoint.gated_product =
        copy_float_tensor(transaction->layer_gated_product(layer));
    checkpoint.expert_output =
        copy_float_tensor(transaction->layer_expert_output(layer));
    checkpoint.weighted_output =
        copy_float_tensor(transaction->layer_weighted_output(layer));
    checkpoint.routed_output =
        copy_float_tensor(transaction->layer_routed_output(layer));
    checkpoint.layer_output =
        copy_float_tensor(transaction->layer_output(layer));
    std::lock_guard lock(test_mutex_);
    test_last_checkpoint_ = std::move(checkpoint);
  }
  return completed;
}

// Acquire producer and banks through the callback's physical owner. Close may
// stop planning acquisition, but an already-admitted physical claim must retain
// the ability to acquire its producer until that claim settles.
bool GptOssMultiRequestService::ensure_worker_physical_resources(
    WorkerResources &resources, bool admitted_physical_work) {
  if (!resources.batcher) {
    auto producer = runtime_->create_producer(
        admitted_physical_work ? std::stop_token{}
                               : mailbox_->cpu_producer_stop.get_token());
    if (!producer)
      return false;
    resources.batcher = std::make_unique<CpuPhysicalBatcher>(
        physical_batcher_config_, std::move(*producer));
    mailbox_->has_producer.store(true, std::memory_order_release);
  }
  return true;
}

// Construct one request's exact current-step authority before cohort claim.
void GptOssMultiRequestService::execute_planning(PrimaryWork &work,
                                                 WorkerResources &resources) {
  if (!work.paged || work.planned_transaction)
    process_fatal_invariant("GPT-OSS transaction preparation authority");
  if (!ensure_worker_physical_resources(resources, false)) {
    work.planning_cancelled = true;
    return;
  }
  {
    std::unique_lock lock(test_mutex_);
    if (test_hold_planning_) {
      test_planning_entered_ = true;
      test_condition_.notify_all();
      test_condition_.wait(lock, [&] { return !test_hold_planning_; });
      test_condition_.notify_all();
    }
  }
  if (const auto hook = test_planning_hook_.load(std::memory_order_acquire))
    hook(test_planning_hook_context_.load(std::memory_order_relaxed));
  std::vector<std::int64_t> tokens;
  if (work.prompt_tokens) {
    if (work.committed_tokens >= work.prompt_tokens->size())
      process_fatal_invariant("GPT-OSS prefill slice authority");
    const auto rows =
        std::min(prefill_chunk_tokens_,
                 work.prompt_tokens->size() - work.committed_tokens);
    tokens.assign(work.prompt_tokens->begin() + work.committed_tokens,
                  work.prompt_tokens->begin() + work.committed_tokens + rows);
  } else if (work.decode_token)
    tokens.push_back(*work.decode_token);
  else
    process_fatal_invariant("GPT-OSS planning token authority");
  auto tensors = make_gpt_oss_complete_request_tensors(
      model_->config(), tokens.size(), work.committed_tokens,
      model_->activation_storage());
  const auto requirements = plan_gpt_oss_m17_complete_model(
      model_->config(), *work.paged, tensors, tokens.size());
  GptOssM17CompleteLimits execution_limits = requirements;
  execution_limits.request_tensor_float_capacity =
      limits_.max_provisional_float_elements;
  execution_limits.terminal_logit_float_capacity =
      limits_.max_provisional_float_elements;
  execution_limits.attention_root_capacity = limits_.max_attention_roots;
  execution_limits.continuation_capacity = limits_.max_m17_internal_ready;
  execution_limits.routed_selection_capacity = limits_.max_routed_rows;
  execution_limits.physical_packed_row_capacity = limits_.max_packed_rows;
  execution_limits.physical_workspace_float_capacity =
      limits_.max_physical_workspace_float_elements;
  execution_limits.group_capacity = limits_.max_m17_admitted_groups;
  execution_limits.completion_capacity = limits_.max_m17_completions;
  execution_limits.producer_capacity = limits_.max_m17_producers;
  execution_limits.worker_capacity = limits_.worker_count;
  std::vector<int> logical_to_physical(model_->config().expert_count);
  if (const auto *packed = model_->packed_cpu_authority())
    std::copy(packed->logical_to_physical().begin(),
              packed->logical_to_physical().end(), logical_to_physical.begin());
  else
    for (std::size_t expert = 0; expert < logical_to_physical.size(); ++expert)
      logical_to_physical[expert] = static_cast<int>(expert);
  work.planned_transaction = std::make_shared<GptOssRequestTransaction>(
      model_, work.paged, std::move(tokens), std::move(tensors),
      GptOssTransactionPreparationContext{
          *runtime_,
          physical_ready_,
          *resources.batcher,
          {limits_.max_batch_members, limits_.max_packed_rows},
          work.prompt_tokens && work.committed_tokens != 0
#ifdef VULFORMER_ENABLE_VULKAN
          ,
          work.gpu_reservation
#endif
      },
      execution_limits, std::move(logical_to_physical));
}

#ifdef VULFORMER_ENABLE_VULKAN
// Probe existing program membership before constructing any layer transaction.
// The coordinator still owns request eligibility and publication; the common
// selector only groups exact retained peers and never creates scheduler work.
CompiledDecodeCohortSelection
GptOssMultiRequestService::claim_compiled_decode_coordinator() {
  const auto ordinary = CompiledDecodeCohortSelection::Ordinary;
  if (!vulkan_backend_ || planning_requests_ ||
      mailbox_->lifecycle != GptOssMultiRequestLifecycle::Running ||
      test_hold_physical_claim_ || test_checkpoint_enabled_ ||
      test_cancel_unit_index_ >= 0 || test_admitted_work_hook_)
    return ordinary;
  // Do not enter the backend from the coordinator while another physical
  // claim owns execution. Its settlement notification will reopen admission.
  for (const auto &[_, request] : requests_)
    if (request->external_stage == Request::ExternalStage::PhysicalInFlight ||
        request->transaction || request->provider_pending)
      return ordinary;
  if (!vulkan_backend_->has_compiled_decode_program())
    return ordinary;
  auto acquired = mailbox_->try_acquire_physical_storage();
  if (!acquired)
    return ordinary;
  const auto [storage_index, storage] = *acquired;
  const auto ready_count = mailbox_->coordinator_ready.size();
  for (std::size_t count = 0; count < ready_count; ++count) {
    const auto ready = mailbox_->take_coordinator_ready();
    if (!ready)
      process_fatal_invariant("GPT-OSS compiled frontier");
    auto &request = coordinator_resolve_ready(ready->first, ready->second);
    if (request.external_stage == Request::ExternalStage::PlanningReady &&
        request.paged && !request.generated.empty())
      storage->compiled_frontier.emplace_back(
          request.handle.request_id, request.handle.request_epoch,
          request.paged->committed_tokens());
    coordinator_rearm_stage(request);
  }
  const auto make_member =
      [&](const CompiledDecodeStep &step,
          bool) -> CompiledDecodeMemberProbe {
    auto *request =
        find_locked({step.unit_identity.request_id, step.request_epoch});
    const auto reject = [](CompiledDecodeProbeMissReason reason) {
      return CompiledDecodeMemberProbe{std::nullopt, reason};
    };
    if (!request)
      return reject(CompiledDecodeProbeMissReason::MissingRequest);
    if (request->external_stage != Request::ExternalStage::PlanningReady ||
        request->transaction || request->provider_pending ||
        request->progress_blocked)
      return reject(CompiledDecodeProbeMissReason::RequestBusy);
    if (request->result)
      return reject(CompiledDecodeProbeMissReason::ResultPresent);
    if (!request->paged)
      return reject(CompiledDecodeProbeMissReason::MissingPagedState);
    if (request->generated.empty())
      return reject(CompiledDecodeProbeMissReason::MissingToken);
    if (request->generation.logit_observer.observes_step(request->generated.size()))
      return reject(CompiledDecodeProbeMissReason::LogitObserver);
    if (!request->generation.teacher_forcing.tokens.empty())
      return reject(CompiledDecodeProbeMissReason::TeacherForcing);
    if (coordinator_observe_cancellation(*request))
      return reject(CompiledDecodeProbeMissReason::Cancelled);
    return {CompiledDecodeMember{step, request->generated.back(),
                                 request->paged, nullptr},
            CompiledDecodeProbeMissReason::None};
  };
  const auto await_peer =
      [&](const CompiledDecodeCohortMembership::Request &peer) {
        auto *request = find_locked({peer.id, peer.epoch});
        return request && !request->result && !request->progress_blocked &&
               !request->sampled_terminal &&
               !coordinator_observe_cancellation(*request) &&
               (request->external_stage ==
                    Request::ExternalStage::ProgressReady ||
                request->external_stage ==
                    Request::ExternalStage::ProgressInFlight);
      };
  const auto selection = select_compiled_decode_cohort(
      *vulkan_backend_, storage->compiled_frontier,
      storage->compiled_decode.members, make_member, await_peer,
      [](const CompiledDecodeStep &) {},
      [&](const CompiledDecodeStep &step,
          CompiledDecodeProbeMissReason reason, std::size_t expected_members,
          std::size_t ready_members) {
        auto *request = find_locked(
            {step.unit_identity.request_id, step.request_epoch});
        if (!request)
          return;
        request->direct_probe_miss_token = step.logical_token_begin;
        request->direct_probe_miss_reason = reason;
        request->direct_probe_attempted = true;
        request->direct_probe_expected_members = expected_members;
        request->direct_probe_ready_members = ready_members;
      });
  if (selection != CompiledDecodeCohortSelection::Ready) {
    mailbox_->release_physical_storage(storage_index, storage);
    return selection;
  }
  // Backend admission canonicalizes members with their KV owners. Retain the
  // settlement reservations in exactly that same order.
  for (const auto &member : storage->compiled_decode.members) {
    auto &request = require_coordinator_request(member.unit.request.value,
                                                "GPT-OSS compiled claim");
    if (!request.settlement_reservation)
      process_fatal_invariant("GPT-OSS compiled settlement reservation");
    coordinator_begin_execution(request);
    request.phase = GptOssMultiRequestPhase::Executing;
    request.external_stage = Request::ExternalStage::PhysicalInFlight;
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
                   storage->compiled_decode.members.size());
  }
  PrimaryWork work;
  work.kind = PrimaryWork::Kind::CompiledDecode;
  work.storage_index = storage_index;
  work.storage = storage;
  mailbox_->primary_work.publish_authorized(std::move(work));
  if (mailbox_->primary_source)
    mailbox_->primary_source.notify_ready();
  return selection;
}

// PhysicalInFlight retains requests and their GPU KV through this synchronous
// common program execution. Cancellation is checked by the coordinator only
// after every publication is physically settled, before any request commits.
void GptOssMultiRequestService::execute_compiled_decode(
    std::size_t index, PhysicalRoundStorage *storage) {
  if (!storage || !storage->checked_out || !vulkan_backend_)
    process_fatal_invariant("GPT-OSS compiled execution storage");
  auto result = storage->compiled_decode.execute(*vulkan_backend_);
  struct Context {
    GptOssMultiRequestService *service;
    PhysicalRoundStorage *storage;
    CompiledDecodeResult result;
  } context{this, storage, std::move(result)};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->settle_compiled_decode_coordinator(context.storage,
                                                            context.result);
      },
      &context};
  mailbox_->run_settlement_batch(storage->reservations, call);
  mailbox_->release_physical_storage(index, storage);
}

// Rejoin the same sampling/callback/terminal policy used by cold execution.
// A cancelled member abandons its aggregate transaction without blocking peers.
void GptOssMultiRequestService::settle_compiled_decode_coordinator(
    PhysicalRoundStorage *storage, const CompiledDecodeResult &result) {
  // The worker-local result survives the synchronous coordinator call; its
  // exact neutral receipt precedes all request mutation and KV commit.
  if (!result.has_exact_completion())
    process_fatal_invariant("GPT-OSS compiled completion association");
  auto &batch = storage->compiled_decode;
  if (batch.members.empty() ||
      batch.members.size() != batch.transactions.size() ||
      batch.members.size() != result.tokens.size())
    process_fatal_invariant("GPT-OSS compiled result count");
  ++counters_.vulkan_direct_compiled_decode_rounds;
  ++counters_.vulkan_execution_batches;
  ++counters_.vulkan_multi_request_execution_batches;
  counters_.vulkan_maximum_execution_batch_members = std::max<std::uint64_t>(
      counters_.vulkan_maximum_execution_batch_members, batch.members.size());
  for (std::size_t index = 0; index < batch.members.size(); ++index) {
    const auto &member = batch.members[index];
    auto &request = require_coordinator_request(member.unit.request.value,
                                                "GPT-OSS compiled result");
    if (request.handle.request_epoch != member.unit.request_epoch ||
        request.external_stage != Request::ExternalStage::PhysicalInFlight ||
        request.transaction || request.provider_pending ||
        request.paged != member.paged ||
        request.paged->committed_tokens() != member.unit.logical_token_begin)
      process_fatal_invariant("GPT-OSS compiled request association");
    request.external_stage = Request::ExternalStage::None;
    if (coordinator_observe_cancellation(request)) {
      batch.transactions[index] = {};
      finish_cancelled(request);
      continue;
    }
    batch.transactions[index].validate_commit_preflight();
    batch.transactions[index].commit_prevalidated();
    ++counters_.kv_reservation_events;
    ++counters_.kv_commit_events;
    ++counters_.decode_steps;
    ++counters_.vulkan_direct_compiled_decode_steps;
    const auto selected = result.tokens[index];
    const bool eos = request.generation.eos_token_ids.count(selected) != 0;
    request.sampled_terminal = eos || request.generated.size() + 1 ==
                                          request.generation.max_new_tokens;
    request.sampled_stop_reason =
        eos ? GreedyGenerationStopReason::EndOfSequence
            : GreedyGenerationStopReason::MaximumNewTokens;
    apply_sampled_token(request, selected);
  }
}
#endif

bool GptOssMultiRequestService::claim_and_publish_physical_round_coordinator() {
  using PublicationReservation =
      BoundedServiceClaimOwner<PrimaryWork>::PublicationReservation;

#ifdef VULFORMER_ENABLE_VULKAN
  const auto compiled = claim_compiled_decode_coordinator();
  if (compiled == CompiledDecodeCohortSelection::Ready)
    return true;
  const bool await_compiled_peers =
      compiled == CompiledDecodeCohortSelection::Wait;
#else
  const bool await_compiled_peers = false;
#endif
  // Drain every currently ready planning stage before admitting a physical
  // cohort. A settled request must not outrun a peer whose exact-step planning
  // wake was already visible but happened to be ordered later in the ready
  // queue.
  const auto planning_scan_count = mailbox_->coordinator_ready.size();
  bool observed_planning_ready = false;
  for (std::size_t count = 0; count < planning_scan_count; ++count) {
    auto ready = mailbox_->take_coordinator_ready();
    if (!ready)
      process_fatal_invariant("GPT-OSS planning ready set");
    const auto [index, generation] = *ready;
    auto &request = coordinator_resolve_ready(index, generation);
    if (request.external_stage == Request::ExternalStage::PhysicalReady) {
      coordinator_rearm_stage(request);
      continue;
    }
    const bool planning_ready =
        request.external_stage == Request::ExternalStage::PlanningReady;
    observed_planning_ready = observed_planning_ready || planning_ready;
    if (planning_ready && await_compiled_peers)
      coordinator_rearm_stage(request);
    else
      coordinator_process_ready_request(index);
  }
  if (await_compiled_peers)
    return false;
  const auto ready_count = mailbox_->coordinator_ready.size();
  const auto member_limit =
      std::min(limits_.max_ready_work, limits_.max_batch_members);
  const bool planning_pending = observed_planning_ready || planning_requests_;
#ifdef VULFORMER_ENABLE_VULKAN
  bool prefer_resumed = false;
#endif
  if (planning_pending) {
#ifdef VULFORMER_ENABLE_VULKAN
    if (!vulkan_backend_)
      return false;
    // Inspect, but do not detach, the ready population. An unfinished plan
    // may add members to a fresh cohort; only a saturated fresh cohort or an
    // already-resumable provider round may cross this boundary.
    std::size_t fresh_members = 0;
    std::size_t fresh_rows = 0;
    for (std::size_t count = 0; count < ready_count; ++count) {
      auto ready = mailbox_->take_coordinator_ready();
      if (!ready)
        process_fatal_invariant("GPT-OSS physical preflight ready set");
      auto &request = coordinator_resolve_ready(ready->first, ready->second);
      if (request.external_stage == Request::ExternalStage::PhysicalReady &&
          request.transaction && !request.cancellation_requested) {
        if (request.transaction->physical_execution_active()) {
          if (request.provider_pending && request.provider_ready)
            prefer_resumed = true;
        } else if (fresh_members < member_limit) {
          const auto rows = checked_multiply(
              request.transaction->rows(), model_->config().experts_per_token,
              "GPT-OSS cohort packed row capacity overflows");
          if (rows <= limits_.max_packed_rows - fresh_rows) {
            ++fresh_members;
            fresh_rows += rows;
          }
        }
      }
      coordinator_rearm_stage(request);
    }
    if (!prefer_resumed && fresh_members != member_limit &&
        fresh_rows != limits_.max_packed_rows)
      return false;
#else
    return false;
#endif
  }
  std::optional<std::pair<std::size_t, PhysicalRoundStorage *>> descriptor;
  std::optional<PublicationReservation> publication;
  std::optional<bool> resumed_cohort;
  std::optional<std::size_t> resumed_unit;
  for (std::size_t count = 0; count < ready_count; ++count) {
    auto ready = mailbox_->take_coordinator_ready();
    if (!ready)
      process_fatal_invariant("GPT-OSS coordinator ready set");
    const auto [index, generation] = *ready;
    auto *request = &coordinator_resolve_ready(index, generation);
    if (request->external_stage != Request::ExternalStage::PhysicalReady) {
      coordinator_process_ready_request(index);
      continue;
    }
    if (test_hold_physical_claim_) {
      coordinator_rearm_stage(*request);
      continue;
    }
    if (mailbox_->lifecycle == GptOssMultiRequestLifecycle::Created) {
      coordinator_rearm_stage(*request);
      continue;
    }
    if (mailbox_->lifecycle == GptOssMultiRequestLifecycle::Stopping)
      request->cancellation_requested = true;
    if (coordinator_observe_cancellation(*request)) {
      coordinator_schedule_cancellation(*request);
#ifdef VULFORMER_ENABLE_VULKAN
      if (request->provider_pending) {
        if (!request->provider_ready) {
          request->external_stage = Request::ExternalStage::None;
          continue;
        }
      } else {
        request->external_stage = Request::ExternalStage::None;
        finish_cancelled(*request);
        continue;
      }
#else
      request->external_stage = Request::ExternalStage::None;
      finish_cancelled(*request);
      continue;
#endif
    }
    if (!request->transaction)
      process_fatal_invariant("GPT-OSS unprepared physical request");
    const bool resumed = request->transaction->physical_execution_active();
#ifdef VULFORMER_ENABLE_VULKAN
    if (planning_pending && resumed != prefer_resumed) {
      coordinator_rearm_stage(*request);
      continue;
    }
#endif
    std::optional<std::size_t> unit;
#ifdef VULFORMER_ENABLE_VULKAN
    if (resumed) {
      if (!request->provider_pending || !request->provider_ready)
        process_fatal_invariant("GPT-OSS resumed provider association");
      if (!request->deferred_vulkan_candidate_index)
        process_fatal_invariant("GPT-OSS resumed provider candidate");
      unit = static_cast<std::size_t>(
          request->provider_pending->serving.unit_identity.unit_index);
    }
#endif
    if (resumed_cohort &&
        (*resumed_cohort != resumed || (resumed && resumed_unit != unit))) {
      coordinator_rearm_stage(*request);
      continue;
    }
    if (!descriptor) {
      publication = mailbox_->primary_work.try_reserve_publication();
      if (!publication) {
        coordinator_rearm_stage(*request);
        break;
      }
      descriptor = mailbox_->acquire_physical_storage();
      if (test_physical_prelaunch_begin_)
        test_physical_prelaunch_begin_();
      if (next_cohort_generation_ == std::numeric_limits<std::uint64_t>::max())
        process_fatal_invariant("GPT-OSS cohort generation");
      descriptor->second->cohort_generation = next_cohort_generation_++;
      resumed_cohort = resumed;
      resumed_unit = unit;
    }
    auto &storage = *descriptor->second;
    if (storage.members.size() == member_limit) {
      coordinator_rearm_stage(*request);
      continue;
    }
    const auto member_packed_rows = checked_multiply(
        request->transaction->rows(), model_->config().experts_per_token,
        "GPT-OSS cohort packed row capacity overflows");
    const auto next_packed_rows =
        checked_add(storage.maximum_packed_rows, member_packed_rows,
                    "GPT-OSS cohort packed row capacity overflows");
    if (next_packed_rows > limits_.max_packed_rows) {
      if (storage.members.empty())
        process_fatal_invariant("GPT-OSS admitted request packed rows");
      coordinator_rearm_stage(*request);
      continue;
    }
    PhysicalMember member;
    member.request = request;
    member.handle = request->handle;
    member.request_index = request->request_control_index;
    member.transaction = request->transaction;
    member.reservation = &*request->settlement_reservation;
    member.transaction_generation = request->transaction_generation;
    member.suspension_generation = request->suspension_generation;
    member.resume_generation = request->resume_generation;
    member.cohort_generation = storage.cohort_generation;
    member.participant = storage.members.size();
    member.committed_tokens =
        static_cast<std::size_t>(request->paged->committed_tokens());
    member.is_prefill = member.committed_tokens < request->prompt.size();
    member.emits_token = !member.is_prefill ||
                         member.transaction->rows() ==
                             request->prompt.size() - member.committed_tokens;
    member.cancel_unit = request->execution_cancel_unit;
    if (!resumed) {
      member.cancel_unit = request->execution_cancel_unit;
      member.admitted_hook = std::move(test_admitted_work_hook_);
    } else {
      if (request->resume_generation ==
          std::numeric_limits<std::uint64_t>::max())
        process_fatal_invariant("GPT-OSS resume generation");
      member.resume_generation = ++request->resume_generation;
#ifdef VULFORMER_ENABLE_VULKAN
      member.provider_pending = request->provider_pending;
      member.provider_ready = request->provider_ready;
      member.provider_ready_claim_hook =
          std::move(test_provider_ready_claim_hook_);
      const auto candidate =
          coordinator_take_deferred_vulkan_candidate(*request);
      if (candidate.unit != unit || candidate.round == 0 || !candidate.ready ||
          !candidate.armed)
        process_fatal_invariant("GPT-OSS provider candidate claim");
#endif
    }
    request->external_stage = Request::ExternalStage::PhysicalInFlight;
    if (request->physical_cohort_generation
#ifdef VULFORMER_ENABLE_VULKAN
        || request->early_provider_route
#endif
    )
      process_fatal_invariant("GPT-OSS physical generation reuse");
    request->physical_cohort_generation = storage.cohort_generation;
    coordinator_begin_execution(*request);
    request->phase = GptOssMultiRequestPhase::Executing;
    storage.reservations.push_back(member.reservation);
    storage.members.push_back(std::move(member));
    storage.maximum_packed_rows = next_packed_rows;
  }
#ifdef VULFORMER_ENABLE_VULKAN
  // Claiming one complete provider round removes its candidate records. Arm
  // the next complete round immediately so bounded service batches cannot
  // strand already-published readiness behind a missing provider wake.
  if (vulkan_backend_)
    coordinator_arm_deferred_vulkan_unit();
#endif
  if (descriptor && descriptor->second->members.empty()) {
    mailbox_->release_physical_storage(descriptor->first, descriptor->second);
    publication->release_unpublished();
    return false;
  }
  if (!descriptor)
    return false;
  if (!publication)
    process_fatal_invariant("GPT-OSS physical publication reservation");
  {
    std::lock_guard lock(test_mutex_);
    test_preparation_snapshot_.published_cohort_members =
        descriptor->second->members.size();
    test_preparation_snapshot_.published_prepared_members =
        static_cast<std::size_t>(
            std::count_if(descriptor->second->members.begin(),
                          descriptor->second->members.end(),
                          [](const PhysicalMember &member) {
                            return member.transaction != nullptr;
                          }));
    test_preparation_snapshot_.published_maximum_packed_rows =
        descriptor->second->maximum_packed_rows;
  }
  PrimaryWork work;
  work.kind = PrimaryWork::Kind::Physical;
  work.storage_index = descriptor->first;
  work.storage = descriptor->second;
  publication->publish(std::move(work));
  if (mailbox_->primary_source)
    mailbox_->primary_source.notify_ready();
  return true;
}

GptOssMultiRequestService::Request &
GptOssMultiRequestService::coordinator_resolve_ready(
    std::size_t index, std::uint64_t generation) noexcept {
  auto &control = *mailbox_->request_controls[index];
  const GptOssMultiRequestHandle handle{
      ModelExecutionRequestId(
          control.request_id.load(std::memory_order_relaxed)),
      control.request_epoch.load(std::memory_order_relaxed)};
  auto *request = find_locked(handle);
  if (!request || request->request_control_index != index ||
      request->coordinator_stage_generation != generation) {
    std::fprintf(stderr,
                 "GPT-OSS coordinator target mismatch: index=%zu "
                 "request=%llu epoch=%llu ready_generation=%llu "
                 "request_generation=%llu found=%d\n",
                 index,
                 static_cast<unsigned long long>(handle.request_id.raw_id()),
                 static_cast<unsigned long long>(handle.request_epoch),
                 static_cast<unsigned long long>(generation),
                 static_cast<unsigned long long>(
                     request ? request->coordinator_stage_generation : 0),
                 request ? 1 : 0);
    process_fatal_invariant("GPT-OSS coordinator target generation");
  }
  return *request;
}

void GptOssMultiRequestService::execute_physical_round(
    std::size_t, PhysicalRoundStorage *storage, WorkerResources &resources) {
  if (!storage || !storage->checked_out || storage->members.empty())
    process_fatal_invariant("GPT-OSS physical round claim");
  if (!storage->launch)
    process_fatal_invariant("GPT-OSS physical launch storage");
  if (test_before_physical_producer_hook_)
    test_before_physical_producer_hook_(resources.batcher != nullptr);
  if (!ensure_worker_physical_resources(resources, true))
    process_fatal_invariant("GPT-OSS planned producer authority");
#ifdef VULFORMER_ENABLE_VULKAN
  std::optional<TransformerVulkanDeferredActivationLease> activation_lease;
  if (vulkan_backend_ && storage->members.front().provider_ready) {
    for (const auto &member : storage->members) {
      if (!member.provider_ready || !member.provider_pending)
        process_fatal_invariant("GPT-OSS provider cohort completeness");
      if (member.provider_ready_claim_hook)
        member.provider_ready_claim_hook();
      storage->provider_routes.push_back(*member.provider_ready);
    }
    // The borrowed transaction consumes the routed tail after post. Keep
    // the same activation owner until those physical participants finish.
    activation_lease.emplace(vulkan_backend_,
                             std::span(storage->provider_routes));
    activation_lease->acquire_all();
    storage->provider_dispositions.resize(storage->members.size());
    vulkan_backend_->resume_layer_batch(storage->provider_routes,
                                        storage->provider_dispositions);
    storage->provider_routes_retired = true;
    for (std::size_t index = 0; index < storage->members.size(); ++index)
      storage->members[index].provider_resume_disposition =
          storage->provider_dispositions[index] ==
                  TransformerVulkanLayerResume::Completed
              ? ProviderCompletionDisposition::Completed
              : ProviderCompletionDisposition::Cancelled;
  }
#endif
  const PhysicalGemmCandidateLimits cohort_limits{storage->members.size(),
                                                  storage->maximum_packed_rows};
  for (auto &member : storage->members) {
    if (!member.transaction)
      process_fatal_invariant("GPT-OSS prepared cohort member");
    member.transaction->bind_physical_cohort_limits(physical_ready_,
                                                    cohort_limits);
  }
#ifdef VULFORMER_ENABLE_VULKAN
  // Cold whole-program adoption uses the already claimed service cohort and
  // its persistent transaction reservations. Observers and explicit test
  // cancellation checkpoints retain the ordinary materialized-output route.
  const bool compiled_eligible = vulkan_backend_ &&
      std::all_of(storage->members.begin(), storage->members.end(),
                  [&](const auto &member) {
        return member.transaction->rows() == 1 && member.emits_token &&
               member.cancel_unit < 0 && !member.admitted_hook &&
               !test_checkpoint_enabled_ &&
               !member.request->generation.logit_observer.observes_step(
                   member.request->generated.size()) &&
               member.request->generation.teacher_forcing.tokens.empty();
      });
  if (compiled_eligible) {
    std::vector<GptOssCompiledCohortMember> compiled_members;
    for (const auto &member : storage->members) {
      std::optional<ProviderOperationResumption> resumption;
      if (member.provider_pending) {
        if (!member.provider_ready || !member.provider_resume_disposition)
          process_fatal_invariant("GPT-OSS compiled provider association");
        resumption.emplace(ProviderOperationResumption{
            *member.provider_pending, *member.provider_ready,
            member.provider_resume_disposition});
      }
      compiled_members.push_back({member.transaction, std::move(resumption)});
    }
    GptOssServiceExecutionCapability capability{
        *runtime_,
        *resources.batcher->execution_producer(),
        *scheduler_,
        physical_ready_,
        *resources.batcher,
        scheduler_mutex_,
        producer_mutex_,
        vulkan_backend_.get(),
        runtime_};
    if (auto results = advance_gpt_oss_compiled_cohort(compiled_members, capability)) {
      if (results->size() != storage->members.size())
        process_fatal_invariant("GPT-OSS compiled physical result count");
      storage->outcomes.resize(results->size());
      for (std::size_t index = 0; index < results->size(); ++index) {
        auto &member = storage->members[index];
        member.authority.consume();
        if (auto *pending = std::get_if<ProviderPendingOperation>(&(*results)[index])) {
          storage->outcomes[index].emplace(SuspendedMember{
              std::move(member), std::move(*pending), {}});
        } else {
          auto result = std::move(std::get<GptOssCompleteModelExecutionResult>((*results)[index]));
          if (result.publication_suppressed) {
            storage->outcomes[index].emplace(CancelledMember{
                std::move(member), std::move(result), {}});
            continue;
          }
          const auto selected = result.device_selected_token;
          if (!selected || !result.authority_drained)
            process_fatal_invariant("GPT-OSS compiled terminal result");
          storage->outcomes[index].emplace(CompletedMember{
              std::move(member), std::move(result), selected, false, {}});
        }
      }
      return;
    }
  }
#endif
  storage->outcomes.resize(storage->members.size());
  for (std::size_t index = 0; index < storage->members.size(); ++index) {
    storage->participants.emplace_back(*this,
                                       std::move(storage->members[index]),
                                       resources, storage->outcomes[index]);
    storage->participant_views.push_back(&storage->participants.back());
  }
  storage->physical = run_prepared_gpt_oss_physical_batch(
      *storage->launch,
      physical_participant_publisher(*mailbox_->participant_executor),
      physical_ready_, *resources.batcher, storage->maximum_packed_rows,
      storage->participant_views
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      vulkan_backend_.get()
#endif
          ,
      test_physical_prelaunch_end_);
  {
    std::lock_guard lock(mailbox_->physical_batcher_snapshot_mutex);
    mailbox_->physical_batcher_snapshot.update(resources.batcher->snapshot());
  }
}

void GptOssMultiRequestService::settle_physical_round(
    std::size_t storage_index, PhysicalRoundStorage *storage) {
  if (test_physical_settlement_hook_)
    test_physical_settlement_hook_();
  struct Context {
    GptOssMultiRequestService *service;
    std::size_t index;
    PhysicalRoundStorage *storage;
  } context{this, storage_index, storage};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->settle_physical_round_coordinator(context.index,
                                                           context.storage);
      },
      &context};
  mailbox_->run_settlement_batch(storage->reservations, call);
  mailbox_->release_physical_storage(storage_index, storage);
}

void GptOssMultiRequestService::settle_physical_round_coordinator(
    std::size_t, PhysicalRoundStorage *storage) noexcept {
  if (!storage || !storage->checked_out || storage->reservations.empty())
    process_fatal_invariant("GPT-OSS physical settlement input");
  if (storage->outcomes.size() != storage->reservations.size())
    process_fatal_invariant("GPT-OSS physical outcome count");
  counters_.common_physical_members += storage->physical.physical_members;
  counters_.common_physical_multi_member_claims +=
      storage->physical.multi_member_claims;
  counters_.common_physical_maximum_claim_members =
      std::max<std::uint64_t>(counters_.common_physical_maximum_claim_members,
                              storage->physical.maximum_claim_members);
  counters_.common_physical_maximum_packed_rows =
      std::max<std::uint64_t>(counters_.common_physical_maximum_packed_rows,
                              storage->physical.maximum_packed_rows);
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_) {
    ++counters_.vulkan_execution_batches;
    if (storage->outcomes.size() > 1)
      ++counters_.vulkan_multi_request_execution_batches;
    counters_.vulkan_maximum_execution_batch_members = std::max<std::uint64_t>(
        counters_.vulkan_maximum_execution_batch_members,
        storage->outcomes.size());
  }
#endif
  for (std::size_t index = 0; index < storage->outcomes.size(); ++index) {
    if (!storage->outcomes[index])
      process_fatal_invariant("GPT-OSS missing physical member outcome");
    auto outcome = std::move(*storage->outcomes[index]);
    const auto validate = [&](const PhysicalMember &member) -> Request & {
      auto &request = require_coordinator_request(
          member.handle.request_id.raw_id(), "GPT-OSS member request");
      if (&request != member.request ||
          request.handle.request_epoch != member.handle.request_epoch ||
          request.request_control_index != member.request_index ||
          !request.settlement_reservation ||
          &*request.settlement_reservation != member.reservation ||
          request.external_stage != Request::ExternalStage::PhysicalInFlight ||
          request.transaction_generation != member.transaction_generation ||
          request.suspension_generation != member.suspension_generation ||
          request.resume_generation != member.resume_generation ||
          request.physical_cohort_generation != storage->cohort_generation ||
          member.cohort_generation != storage->cohort_generation ||
          member.participant != index || !member.transaction)
        process_fatal_invariant("GPT-OSS physical member association");
#ifdef VULFORMER_ENABLE_VULKAN
      if (member.provider_pending &&
          (!request.provider_pending || !request.provider_ready ||
           !same_provider_pending(*member.provider_pending,
                                  *request.provider_pending) ||
           *member.provider_ready != *request.provider_ready))
        process_fatal_invariant("GPT-OSS provider member association");
#endif
      return request;
    };
    if (auto *suspended = std::get_if<SuspendedMember>(&outcome)) {
      suspended->authority.consume();
      auto &request = validate(suspended->member);
#ifdef VULFORMER_ENABLE_VULKAN
      if (!suspended->pending.is_valid() ||
          suspended->pending.submission.request != request.handle.request_id ||
          suspended->pending.submission.request_epoch !=
              request.handle.request_epoch)
        process_fatal_invariant("GPT-OSS provider suspension identity");
      request.transaction = suspended->member.transaction;
      request.execution_committed_tokens = suspended->member.committed_tokens;
      request.execution_cancel_unit = suspended->member.cancel_unit;
      request.provider_pending = std::move(suspended->pending);
      request.provider_ready.reset();
      if (request.suspension_generation ==
          std::numeric_limits<std::uint64_t>::max())
        process_fatal_invariant("GPT-OSS suspension generation");
      ++request.suspension_generation;
      coordinator_add_deferred_vulkan_candidate(
          request, storage->cohort_generation, suspended->member.participant);
      request.external_stage = Request::ExternalStage::None;
      coordinator_apply_early_provider_route(request,
                                             storage->cohort_generation);
      request.physical_cohort_generation = 0;
      request.phase = GptOssMultiRequestPhase::Executing;
      coordinator_observe_cancellation(request);
      coordinator_schedule_cancellation(request);
#else
      (void)request;
      process_fatal_invariant("GPT-OSS CPU provider suspension");
#endif
      continue;
    }
    if (auto *cancelled = std::get_if<CancelledMember>(&outcome)) {
      cancelled->authority.consume();
      auto &request = validate(cancelled->member);
      if (!cancelled->result.publication_suppressed ||
          !cancelled->result.authority_drained)
        process_fatal_invariant("GPT-OSS cancelled transaction result");
      auto &control =
          *mailbox_->request_controls[request.request_control_index];
      auto expected = MailboxState::RequestControlCell::IngressState::Live;
      if (!control.ingress.compare_exchange_strong(
              expected,
              MailboxState::RequestControlCell::IngressState::
                  CancellationRequested,
              std::memory_order_acq_rel, std::memory_order_acquire) &&
          expected != MailboxState::RequestControlCell::IngressState::
                          CancellationRequested)
        process_fatal_invariant("GPT-OSS cancelled transaction ingress");
      request.cancellation_requested = true;
      request.transaction.reset();
#ifdef VULFORMER_ENABLE_VULKAN
      if (request.early_provider_route)
        process_fatal_invariant("GPT-OSS cancelled early provider route");
      request.provider_pending.reset();
      request.provider_ready.reset();
#endif
      request.physical_cohort_generation = 0;
      request.external_stage = Request::ExternalStage::None;
      finish_cancelled(request);
      continue;
    }
    auto completed = std::get<CompletedMember>(std::move(outcome));
    completed.authority.consume();
    auto &request = validate(completed.member);
    const auto &result = completed.result;
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_ && request.gpu_reservation &&
        !completed.member.is_prefill) {
      const bool trace = execution_diagnostic_kv_trace_enabled();
      if (trace && request.decode_route_trace.changed(
                       DecodeRouteTrace::Route::OrdinaryGpuDecode)) {
        const auto token = static_cast<int>(completed.member.committed_tokens);
        const bool recorded_cause = request.direct_probe_miss_token ==
                                        token &&
                                    request.direct_probe_miss_reason !=
                                        CompiledDecodeProbeMissReason::None;
        const bool recorded = recorded_cause && request.direct_probe_attempted;
        std::fprintf(stderr,
                     "FAST slow path: severity=warning performance_fallback=1 architecture=gpt_oss request=%llu "
                     "epoch=%llu token=%d route=ordinary_decode_service "
                     "reserved_kv=%d probe_recorded=%d "
                     "expected_members=%zu ready_members=%zu reason=%s\n",
                     static_cast<unsigned long long>(
                         request.handle.request_id.raw_id()),
                     static_cast<unsigned long long>(
                         request.handle.request_epoch),
                     token,
                     request.paged->reserved_token_capacity(),
                     recorded ? 1 : 0,
                     recorded ? request.direct_probe_expected_members : 0,
                     recorded ? request.direct_probe_ready_members : 0,
                     recorded_cause ? compiled_decode_probe_miss_name(
                                    request.direct_probe_miss_reason)
                              : "direct probe not recorded before ordinary visit");
      }
    }
#endif
    if (completed.member.is_prefill)
      ++counters_.prefill_steps;
    else
      ++counters_.decode_steps;
    ++counters_.kv_reservation_events;
    ++counters_.kv_commit_events;
    counters_.kv_peak_reserved_pages = std::max<std::uint64_t>(
        counters_.kv_peak_reserved_pages, request.planned_kv_pages);
    counters_.m17_admitted_groups += result.admitted_groups;
    counters_.m17_completed_groups += result.completed_groups;
    counters_.m17_acknowledged_groups += result.acknowledged_groups;
    counters_.m17_attention_groups += result.attention_groups;
    counters_.m17_attention_tiles += result.attention_tiles;
    counters_.m17_attention_reductions += result.attention_reductions;
    counters_.model_coroutine_units += result.scheduler_units;
    counters_.scheduler_operations += result.scheduler_units;
    counters_.common_physical_claims += result.physical_claims;
    counters_.common_physical_deliveries += result.physical_claims;
    counters_.routed_rows += completed.member.transaction->rows() *
                             model_->config().experts_per_token *
                             model_->config().layer_count;
    request.transaction.reset();
#ifdef VULFORMER_ENABLE_VULKAN
    if (request.early_provider_route)
      process_fatal_invariant("GPT-OSS completed early provider route");
    request.provider_pending.reset();
    request.provider_ready.reset();
#endif
    request.physical_cohort_generation = 0;
    request.external_stage = Request::ExternalStage::None;
    if (!completed.selected_token) {
      if (!completed.member.is_prefill || completed.member.emits_token ||
          completed.member.committed_tokens >= request.prompt.size() ||
          completed.member.transaction->rows() >=
              request.prompt.size() - completed.member.committed_tokens ||
          static_cast<std::size_t>(request.paged->committed_tokens()) !=
              completed.member.committed_tokens +
                  completed.member.transaction->rows())
        process_fatal_invariant("GPT-OSS intermediate prefill settlement");
      if (coordinator_observe_cancellation(request)) {
        finish_cancelled(request);
        continue;
      }
      coordinator_publish_pending(request);
      request.external_stage = Request::ExternalStage::PlanningReady;
      coordinator_arm_stage(request);
      continue;
    }
    if (!completed.member.emits_token ||
        (completed.member.is_prefill &&
         static_cast<std::size_t>(request.paged->committed_tokens()) !=
             request.prompt.size()))
      process_fatal_invariant("GPT-OSS final prefill settlement");
    // The test observer sees the committed prompt before terminal sampling
    // can advance or retire its request-owned pages.
    if (completed.member.is_prefill && test_final_prefill_kv_hook_)
      test_final_prefill_kv_hook_(*request.paged);
    const bool eos =
        !completed.teacher_forced &&
        request.generation.eos_token_ids.count(*completed.selected_token) != 0;
    request.sampled_terminal = eos || request.generated.size() + 1 ==
                                          request.generation.max_new_tokens;
    request.sampled_stop_reason =
        eos ? GreedyGenerationStopReason::EndOfSequence
            : GreedyGenerationStopReason::MaximumNewTokens;
    apply_sampled_token(request, *completed.selected_token);
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    coordinator_arm_deferred_vulkan_unit();
#endif
}

std::vector<float> GptOssMultiRequestService::test_only_last_logits() const {
  std::lock_guard lock(test_mutex_);
  return test_last_logits_;
}

void GptOssMultiRequestService::test_only_enable_checkpoint() {
  struct Context {
    GptOssMultiRequestService *service;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &service = *static_cast<Context *>(opaque)->service;
        if (service.mailbox_->lifecycle != GptOssMultiRequestLifecycle::Created)
          throw std::logic_error(
              "GPT-OSS checkpoint must be enabled before start");
        service.test_checkpoint_enabled_ = true;
      },
      &context};
  mailbox_->run_snapshot(call);
}

GptOssMultiRequestService::TestExecutionCheckpoint
GptOssMultiRequestService::test_only_last_checkpoint() const {
  std::lock_guard lock(test_mutex_);
  return test_last_checkpoint_;
}

#ifdef VULFORMER_ENABLE_VULKAN
void GptOssMultiRequestService::test_only_wait_vulkan_attention_pending(
    std::size_t count) {
  for (;;) {
    struct Context {
      GptOssMultiRequestService *service;
      std::size_t count = 0;
    } context{this};
    MailboxState::CoordinatorCall call{
        [](void *opaque) {
          auto &context = *static_cast<Context *>(opaque);
          context.count = std::count_if(
              context.service->requests_.begin(),
              context.service->requests_.end(), [](const auto &entry) {
                return entry.second->provider_pending.has_value();
              });
        },
        &context};
    mailbox_->run_snapshot(call);
    if (context.count >= count)
      return;
    std::unique_lock lock(test_mutex_);
    test_condition_.wait_for(lock, std::chrono::milliseconds(20));
  }
}

void GptOssMultiRequestService::
    test_only_wait_incomplete_ready_cohort_deferral() {
  for (;;) {
    const auto current = snapshot();
    if (current.counters.vulkan_incomplete_ready_cohort_deferrals)
      return;
    std::unique_lock lock(test_mutex_);
    test_condition_.wait_for(lock, std::chrono::milliseconds(20));
  }
}

std::size_t GptOssMultiRequestService::test_only_vulkan_ready_members() const {
  struct Context {
    const GptOssMultiRequestService *service;
    std::size_t count = 0;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.count = std::count_if(context.service->requests_.begin(),
                                      context.service->requests_.end(),
                                      [](const auto &entry) {
                                        return entry.second->provider_pending &&
                                               entry.second->provider_ready;
                                      });
        if (context.service->vulkan_backend_)
          context.count +=
              context.service->vulkan_backend_->test_only_ready_route_count();
      },
      &context};
  const_cast<MailboxState *>(mailbox_.get())->run_snapshot(call);
  return context.count;
}

std::size_t GptOssMultiRequestService::test_only_early_provider_routes() const {
  struct Context {
    const GptOssMultiRequestService *service;
    std::size_t count = 0;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.count = std::count_if(
            context.service->requests_.begin(),
            context.service->requests_.end(), [](const auto &entry) {
              return entry.second->early_provider_route.has_value();
            });
      },
      &context};
  const_cast<MailboxState *>(mailbox_.get())->run_snapshot(call);
  return context.count;
}

void GptOssMultiRequestService::test_only_hold_vulkan_ready_dispatch(
    bool hold) {
  bool replay_deferred = false;
  {
    std::lock_guard lock(test_mutex_);
    test_hold_vulkan_ready_dispatch_ = hold;
    // A release without a deferred provider generation must not arm replay.
    replay_deferred = !hold && test_deferred_vulkan_ready_dispatch_;
  }
  if (replay_deferred)
    mailbox_->publish_local_ready();
}

void GptOssMultiRequestService::test_only_wait_cancellation_requested(
    GptOssMultiRequestHandle handle) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (;;) {
    struct Context {
      GptOssMultiRequestService *service;
      GptOssMultiRequestHandle handle;
      bool applied = false;
    } context{this, handle};
    MailboxState::CoordinatorCall call{
        [](void *opaque) {
          auto &context = *static_cast<Context *>(opaque);
          const auto *request = context.service->find_locked(context.handle);
          context.applied = !request || request->cancellation_requested;
        },
        &context};
    // Close seals ordinary snapshots before it applies cancellation. An
    // internal continuation remains admissible until all requests drain;
    // stopped means there is no remaining cancellation owner to observe.
    if (!mailbox_->try_run_continuation(call) || context.applied)
      return;
    std::unique_lock lock(test_mutex_);
    if (std::chrono::steady_clock::now() >= deadline)
      throw std::runtime_error("GPT-OSS cancellation control was not applied");
    test_condition_.wait_for(lock, std::chrono::milliseconds(20));
  }
}

void GptOssMultiRequestService::test_only_set_provider_ready_claim_hook(
    std::function<void()> hook) {
  struct Context {
    GptOssMultiRequestService *service;
    std::function<void()> hook;
  } context{this, std::move(hook)};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->test_provider_ready_claim_hook_ =
            std::move(context.hook);
      },
      &context};
  mailbox_->run_snapshot(call);
}

void GptOssMultiRequestService::test_only_set_backend_admission_hook(
    std::function<void()> hook) {
  test_backend_admission_hook_ = std::move(hook);
}

void GptOssMultiRequestService::
    test_only_corrupt_deferred_candidate_operation() {
  struct Context {
    GptOssMultiRequestService *service;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &service = *static_cast<Context *>(opaque)->service;
        const auto found =
            std::find_if(service.deferred_vulkan_candidates_.begin(),
                         service.deferred_vulkan_candidates_.end(),
                         [](const auto &candidate) {
                           return candidate.handle.request_id.is_valid() &&
                                  candidate.round != 0;
                         });
        if (found == service.deferred_vulkan_candidates_.end())
          process_fatal_invariant("GPT-OSS test deferred candidate");
        found->serving.yielded_kind = ServingYieldedOperationKind::TestModel;
      },
      &context};
  mailbox_->run_snapshot(call);
}

void GptOssMultiRequestService::
    test_only_corrupt_deferred_candidate_generation() {
  struct Context {
    GptOssMultiRequestService *service;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &service = *static_cast<Context *>(opaque)->service;
        const auto found =
            std::find_if(service.deferred_vulkan_candidates_.begin(),
                         service.deferred_vulkan_candidates_.end(),
                         [](const auto &candidate) {
                           return candidate.handle.request_id.is_valid() &&
                                  candidate.round != 0;
                         });
        if (found == service.deferred_vulkan_candidates_.end() ||
            found->suspension_generation ==
                std::numeric_limits<std::uint64_t>::max())
          process_fatal_invariant("GPT-OSS test deferred generation");
        ++found->suspension_generation;
      },
      &context};
  mailbox_->run_snapshot(call);
}

void GptOssMultiRequestService::
    test_only_set_provider_cancellation_forward_hook(
        std::function<void()> hook) {
  struct Context {
    GptOssMultiRequestService *service;
    std::function<void()> hook;
  } context{this, std::move(hook)};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->test_provider_cancellation_forward_hook_ =
            std::move(context.hook);
      },
      &context};
  mailbox_->run_snapshot(call);
}

void GptOssMultiRequestService::
    test_only_set_provider_cancellation_settled_hook(
        std::function<void()> hook) {
  struct Context {
    GptOssMultiRequestService *service;
    std::function<void()> hook;
  } context{this, std::move(hook)};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->test_provider_cancellation_settled_hook_ =
            std::move(context.hook);
      },
      &context};
  mailbox_->run_snapshot(call);
}
#endif

// Primary execution owns physical work and callbacks, never service state.
bool GptOssMultiRequestService::run_shared_primary_claim() noexcept {
  for (auto &slot : mailbox_->primary_slots) {
    if (slot->occupied.test_and_set(std::memory_order_acquire))
      continue;
    const bool processed = worker_main(true, slot->resources);
    slot->occupied.clear(std::memory_order_release);
    return processed;
  }
  process_fatal_invariant("GPT-OSS shared primary slot exhaustion");
}

bool GptOssMultiRequestService::worker_main(
    bool one_claim, WorkerResources &resources) noexcept {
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
      switch (work.kind) {
      case PrimaryWork::Kind::Planning: {
        execute_planning(work, resources);
        struct Context {
          GptOssMultiRequestService *service;
          PrimaryWork *work;
        } context{this, &work};
        MailboxState::CoordinatorCall call{
            [](void *opaque) {
              auto &context = *static_cast<Context *>(opaque);
              context.service->coordinator_apply_primary(context.work);
            },
            &context};
        mailbox_->run_settlement(*work.reservation, call);
        break;
      }
#ifdef VULFORMER_ENABLE_VULKAN
      case PrimaryWork::Kind::CompiledDecode:
        execute_compiled_decode(work.storage_index, work.storage);
        break;
#endif
      case PrimaryWork::Kind::Physical:
        if (!work.storage)
          process_fatal_invariant("GPT-OSS physical work claim");
        execute_physical_round(work.storage_index, work.storage, resources);
        settle_physical_round(work.storage_index, work.storage);
        break;
      case PrimaryWork::Kind::ProgressCallback: {
        if (work.progress) {
          GptOssCallbackReentryScope scope(mailbox_.get());
          work.progress_accepted = work.progress->callback(
              work.handle.request_id.raw_id(), work.token);
        }
        struct Context {
          GptOssMultiRequestService *service;
          PrimaryWork *work;
        } context{this, &work};
        MailboxState::CoordinatorCall call{
            [](void *opaque) {
              auto &context = *static_cast<Context *>(opaque);
              context.service->coordinator_apply_primary(context.work);
            },
            &context};
        mailbox_->run_settlement(*work.reservation, call);
        break;
      }
      case PrimaryWork::Kind::CompletionCallback: {
        if (work.completion) {
          GptOssCallbackReentryScope scope(mailbox_.get());
          work.completion->callback(work.handle.request_id.raw_id());
        }
        struct Context {
          GptOssMultiRequestService *service;
          PrimaryWork *work;
        } context{this, &work};
        MailboxState::CoordinatorCall call{
            [](void *opaque) {
              auto &context = *static_cast<Context *>(opaque);
              context.service->coordinator_apply_primary(context.work);
            },
            &context};
        mailbox_->run_settlement(*work.reservation, call);
        break;
      }
      }
      const bool retired_planning_claim =
          work.kind == PrimaryWork::Kind::Planning;
      auto retirement = mailbox_->coordinator.begin_outbound_retirement();
      lease->retire();
      // Settlement already applied every request-scoped state transition.
      // Returning primary capacity therefore needs only the untargeted
      // scheduler wake; publishing the retired request index would create a
      // stale control record after terminal detachment.
      retirement.publish_local_ready();
      if (retired_planning_claim && test_after_planning_retirement_hook_)
        test_after_planning_retirement_hook_();
      if (one_claim)
        break;
    }
    if (!one_claim) {
      resources.batcher.reset();
      mailbox_->has_producer.store(false, std::memory_order_release);
    }
    return processed;
  } catch (...) {
    process_fatal_invariant("GPT-OSS primary worker");
  }
}

// The cancellation worker forwards provider cancellation without owning state.
void GptOssMultiRequestService::cancellation_worker_main() noexcept {
  try {
    for (;;) {
      bool closed = false;
      auto lease = mailbox_->cancellation_work.wait_take(closed);
      if (!lease) {
        if (closed)
          break;
        continue;
      }
      auto &work = lease->claim();
      auto &cell = *mailbox_->request_controls[work.request_index];
#ifdef VULFORMER_ENABLE_VULKAN
      if (work.hook)
        work.hook();
      const bool result = work.backend->cancel_layer(work.handle.request_id,
                                                     work.handle.request_epoch);
      if (work.settled_hook)
        work.settled_hook();
      cell.forwarding_result = result;
#endif
      const auto request_index = work.request_index;
      const auto generation = work.forwarding_generation;
      auto retirement = mailbox_->coordinator.begin_outbound_retirement();
      lease->retire();
      retirement.publish_request_control(
          request_index, cell.forwarding_completed_generation, generation);
    }
  } catch (...) {
    process_fatal_invariant("GPT-OSS cancellation worker");
  }
}

bool GptOssMultiRequestService::coordinator_observe_cancellation(
    Request &request) noexcept {
  const auto state =
      mailbox_->request_controls[request.request_control_index]->ingress.load(
          std::memory_order_acquire);
  if (state ==
      MailboxState::RequestControlCell::IngressState::CancellationRequested)
    request.cancellation_requested = true;
  else if (state != MailboxState::RequestControlCell::IngressState::Live &&
           state != MailboxState::RequestControlCell::IngressState::Terminal)
    process_fatal_invariant("GPT-OSS cancellation ingress");
  return request.cancellation_requested;
}

void GptOssMultiRequestService::coordinator_schedule_cancellation(
    Request &request) noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_ || !request.cancellation_requested ||
      !request.provider_pending || request.cancellation_forwarding_published)
    return;
  if (request.cancellation_forward_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("GPT-OSS cancellation generation");
  ++request.cancellation_forward_generation;
  request.cancellation_forwarding_published = true;
  request.cancellation_forwarding = true;
  CancellationWork work;
  work.request_index = request.request_control_index;
  work.forwarding_generation = request.cancellation_forward_generation;
  work.handle = request.handle;
  work.submission = request.vulkan_submission;
  work.backend = vulkan_backend_;
  work.hook = std::move(test_provider_cancellation_forward_hook_);
  work.settled_hook = std::move(test_provider_cancellation_settled_hook_);
  mailbox_->cancellation_work.publish_authorized(std::move(work));
#else
  (void)request;
#endif
}

void GptOssMultiRequestService::coordinator_begin_execution(
    Request &request) noexcept {
  if (request.phase == GptOssMultiRequestPhase::Executing)
    return;
  if (!mailbox_->pending_requests || request.result)
    process_fatal_invariant("GPT-OSS begin execution accounting");
  if (request.admission_pending) {
    if (!mailbox_->pending_admissions)
      process_fatal_invariant("GPT-OSS pending admission accounting");
    --mailbox_->pending_admissions;
    request.admission_pending = false;
  }
  --mailbox_->pending_requests;
  ++mailbox_->executing_requests;
}

void GptOssMultiRequestService::coordinator_publish_pending(
    Request &request) noexcept {
  if (!mailbox_->executing_requests || request.result)
    process_fatal_invariant("GPT-OSS pending accounting");
  --mailbox_->executing_requests;
  ++mailbox_->pending_requests;
  request.phase = GptOssMultiRequestPhase::Pending;
}

void GptOssMultiRequestService::coordinator_retire_active(
    Request &request) noexcept {
  mailbox_->finish_execution_control(request.request_control_index);
  if (request.result)
    process_fatal_invariant("GPT-OSS active retirement");
  if (request.phase == GptOssMultiRequestPhase::Pending) {
    if (!mailbox_->pending_requests)
      process_fatal_invariant("GPT-OSS pending retirement");
    --mailbox_->pending_requests;
  } else {
    if (!mailbox_->executing_requests)
      process_fatal_invariant("GPT-OSS executing retirement");
    --mailbox_->executing_requests;
  }
  if (request.admission_pending) {
    if (!mailbox_->pending_admissions)
      process_fatal_invariant("GPT-OSS pending admission retirement");
    --mailbox_->pending_admissions;
    request.admission_pending = false;
  }
}

void GptOssMultiRequestService::apply_sampled_token(
    Request &request, std::int64_t selected) noexcept {
  // A completed GPU program may retire before the cancellation worker acquires
  // its execution lease. Physical completion does not override an already
  // accepted request cancellation, including a nonterminal sampled token.
  if (coordinator_observe_cancellation(request)) {
    finish_cancelled(request);
    return;
  }
  if (request.sampled_terminal) {
    auto &cell = *mailbox_->request_controls[request.request_control_index];
    auto expected = MailboxState::RequestControlCell::IngressState::Live;
    if (!cell.ingress.compare_exchange_strong(
            expected, MailboxState::RequestControlCell::IngressState::Terminal,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
      if (expected !=
          MailboxState::RequestControlCell::IngressState::CancellationRequested)
        process_fatal_invariant("GPT-OSS terminal ingress race");
      request.cancellation_requested = true;
      finish_cancelled(request);
      return;
    }
  }
  if (request.sampled_terminal)
    mailbox_->finish_execution_control(request.request_control_index);
  request.sampled_token = selected;
  request.generated.push_back(selected);
  ++counters_.generated_tokens;
  if (mailbox_->progress_callback.load(std::memory_order_acquire)) {
    request.external_stage = Request::ExternalStage::ProgressReady;
    coordinator_arm_stage(request);
    return;
  }
  if (request.sampled_terminal) {
    coordinator_retire_active(request);
    release_kv(request);
    request.result = GptOssMultiRequestResult{
        request.handle, request.prompt.size(), std::move(request.generated),
        request.sampled_stop_reason, false};
    request.phase = GptOssMultiRequestPhase::ResultWaiting;
    ++counters_.completed;
    prepare_terminal(request);
    return;
  }
  coordinator_publish_pending(request);
  request.external_stage = Request::ExternalStage::PlanningReady;
  coordinator_arm_stage(request);
}

void GptOssMultiRequestService::prepare_terminal(Request &request) noexcept {
  if (!request.result || request.external_stage != Request::ExternalStage::None)
    process_fatal_invariant("GPT-OSS terminal preparation");
  coordinator_publish_terminal_ingress(request);
  request.external_stage =
      mailbox_->completion_callback.load(std::memory_order_acquire)
          ? Request::ExternalStage::CompletionReady
          : Request::ExternalStage::TerminalReady;
  coordinator_arm_stage(request);
}

void GptOssMultiRequestService::coordinator_publish_terminal_ingress(
    Request &request) noexcept {
  auto &cell = *mailbox_->request_controls[request.request_control_index];
  if (request.result->cancelled) {
    auto expected =
        MailboxState::RequestControlCell::IngressState::CancellationRequested;
    if (!cell.ingress.compare_exchange_strong(
            expected, MailboxState::RequestControlCell::IngressState::Terminal,
            std::memory_order_acq_rel, std::memory_order_acquire))
      process_fatal_invariant("GPT-OSS cancelled terminal ingress");
    return;
  }
  if (cell.ingress.load(std::memory_order_acquire) !=
      MailboxState::RequestControlCell::IngressState::Terminal)
    process_fatal_invariant("GPT-OSS terminal ingress");
}

void GptOssMultiRequestService::publish_terminal(Request &request) noexcept {
  if (!request.result ||
      request.external_stage != Request::ExternalStage::TerminalReady)
    process_fatal_invariant("GPT-OSS terminal publication");
  mailbox_->publish_terminal_result(request.terminal_cell_index, request.handle,
                                    request.result);
  auto &control = *mailbox_->request_controls[request.request_control_index];
  control.ingress.store(MailboxState::RequestControlCell::IngressState::Free,
                        std::memory_order_release);
  request.external_stage = Request::ExternalStage::None;
  request.detach_ready = true;
}

void GptOssMultiRequestService::coordinator_apply_primary(
    void *opaque) noexcept {
  auto &work = *static_cast<PrimaryWork *>(opaque);
  auto *request = find_locked(work.handle);
  if (!request || !request->settlement_reservation ||
      work.reservation != &*request->settlement_reservation ||
      request->request_control_index != work.request_index ||
      request->terminal_cell_index != work.terminal_cell_index ||
      request->coordinator_stage_generation != work.stage_generation)
    process_fatal_invariant("GPT-OSS primary settlement association");
  if (work.kind == PrimaryWork::Kind::Planning) {
    if (request->external_stage != Request::ExternalStage::PlanningInFlight ||
        request->transaction ||
        request->transaction_generation != work.transaction_generation ||
        request->paged != work.paged ||
        request->execution_committed_tokens != work.committed_tokens)
      process_fatal_invariant("GPT-OSS planning settlement state");
    if (!planning_requests_)
      process_fatal_invariant("GPT-OSS planning accounting");
    --planning_requests_;
    if (work.planning_cancelled) {
      if (work.planned_transaction ||
          !mailbox_->cpu_producer_stop.stop_requested() ||
          !coordinator_observe_cancellation(*request))
        process_fatal_invariant("GPT-OSS interrupted planning settlement");
      request->external_stage = Request::ExternalStage::None;
      finish_cancelled(*request);
      return;
    }
    if (!work.planned_transaction)
      process_fatal_invariant("GPT-OSS missing planning outcome");
    request->transaction = std::move(work.planned_transaction);
    {
      std::lock_guard lock(test_mutex_);
      auto &snapshot = test_preparation_snapshot_;
      snapshot.previous_transaction_generation =
          snapshot.current_transaction_generation;
      snapshot.previous_rows = snapshot.current_rows;
      snapshot.current_transaction_generation = work.transaction_generation;
      snapshot.current_rows = request->transaction->rows();
      ++snapshot.planning_settlements;
    }
    request->external_stage = Request::ExternalStage::None;
    if (coordinator_observe_cancellation(*request)) {
      request->transaction.reset();
      finish_cancelled(*request);
      return;
    }
    request->external_stage = Request::ExternalStage::PhysicalReady;
    coordinator_arm_stage(*request);
    return;
  }
  if (work.kind == PrimaryWork::Kind::ProgressCallback) {
    if (request->external_stage != Request::ExternalStage::ProgressInFlight)
      process_fatal_invariant("GPT-OSS progress callback state");
    request->external_stage = Request::ExternalStage::None;
    const auto resume =
        mailbox_->request_controls[request->request_control_index]
            ->resume_generation.load(std::memory_order_acquire);
    const auto settlement = settle_bounded_service_progress_resume(
        work.resume_generation_at_claim, resume);
    request->applied_resume_generation = settlement.consumed_generation;
    if (coordinator_observe_cancellation(*request)) {
      finish_cancelled(*request);
      return;
    }
    if (!work.progress_accepted && !request->sampled_terminal &&
        !settlement.resumed_during_callback) {
      request->progress_blocked = true;
      ++blocked_progress_;
      return;
    }
    if (request->sampled_terminal) {
      coordinator_retire_active(*request);
      release_kv(*request);
      request->result = GptOssMultiRequestResult{
          request->handle, request->prompt.size(),
          std::move(request->generated), request->sampled_stop_reason, false};
      request->phase = GptOssMultiRequestPhase::ResultWaiting;
      ++counters_.completed;
      prepare_terminal(*request);
    } else {
      coordinator_publish_pending(*request);
      request->external_stage = Request::ExternalStage::PlanningReady;
      coordinator_arm_stage(*request);
    }
    return;
  }
  if (work.kind == PrimaryWork::Kind::CompletionCallback) {
    if (request->external_stage != Request::ExternalStage::CompletionInFlight)
      process_fatal_invariant("GPT-OSS completion callback state");
    request->external_stage = Request::ExternalStage::TerminalReady;
    coordinator_arm_stage(*request);
    return;
  }
  process_fatal_invariant("GPT-OSS unexpected primary settlement");
}

bool GptOssMultiRequestService::coordinator_process_ready_request(
    std::size_t index) noexcept {
  auto &control = *mailbox_->request_controls[index];
  const GptOssMultiRequestHandle handle{
      ModelExecutionRequestId(
          control.request_id.load(std::memory_order_relaxed)),
      control.request_epoch.load(std::memory_order_relaxed)};
  auto *request = find_locked(handle);
  if (!request || request->request_control_index != index)
    process_fatal_invariant("GPT-OSS ready request association");
  if (request->external_stage == Request::ExternalStage::TerminalReady)
    publish_terminal(*request);
  if (request->detach_ready) {
#ifdef VULFORMER_ENABLE_VULKAN
    // A published cancellation-forwarding claim keeps the request/control
    // association alive until its exact worker acknowledgement is consumed.
    if (request->cancellation_forwarding)
      return true;
#endif
    {
      std::lock_guard lock(mailbox_->registry_mutex);
      // Cell retirement shares the registry-to-inbound lock order used by
      // public control publication. A request therefore cannot be detached
      // after its identity was accepted but before its wake became visible.
      if (mailbox_->coordinator.request_control_pending(index)) {
        coordinator_rearm_stage(*request);
        return true;
      }
      request->settlement_reservation->retire();
      request->settlement_reservation.reset();
      control.request_id.store(0, std::memory_order_relaxed);
      control.request_epoch.store(0, std::memory_order_relaxed);
      control.resume_generation.store(0, std::memory_order_relaxed);
      control.forwarding_completed_generation.store(0,
                                                    std::memory_order_relaxed);
      mailbox_->free_request_controls.push_authorized(index);
    }
    if (requests_.erase(handle.request_id.raw_id()) != 1)
      process_fatal_invariant("GPT-OSS request detachment");
    return true;
  }
  if (request->external_stage != Request::ExternalStage::PlanningReady &&
      request->external_stage != Request::ExternalStage::ProgressReady &&
      request->external_stage != Request::ExternalStage::CompletionReady)
    return true;
  if (request->external_stage == Request::ExternalStage::PlanningReady &&
      mailbox_->lifecycle == GptOssMultiRequestLifecycle::Created) {
    coordinator_rearm_stage(*request);
    return true;
  }
  if (mailbox_->primary_work.live() == mailbox_->primary_work.capacity()) {
    coordinator_rearm_stage(*request);
    return false;
  }
  PrimaryWork work;
  work.handle = request->handle;
  work.request_index = request->request_control_index;
  work.terminal_cell_index = request->terminal_cell_index;
  work.reservation = &*request->settlement_reservation;
  work.stage_generation = request->coordinator_stage_generation;
  if (request->external_stage == Request::ExternalStage::PlanningReady) {
    if (request->transaction
#ifdef VULFORMER_ENABLE_VULKAN
        || request->provider_pending
#endif
    )
      process_fatal_invariant("GPT-OSS planning request state");
    if (next_transaction_generation_ ==
        std::numeric_limits<std::uint64_t>::max())
      process_fatal_invariant("GPT-OSS transaction generation");
    request->transaction_generation = next_transaction_generation_++;
    request->execution_committed_tokens =
        static_cast<std::size_t>(request->paged->committed_tokens());
    request->execution_cancel_unit = std::exchange(test_cancel_unit_index_, -1);
    work.kind = PrimaryWork::Kind::Planning;
    work.transaction_generation = request->transaction_generation;
    work.committed_tokens = request->execution_committed_tokens;
    work.paged = request->paged;
#ifdef VULFORMER_ENABLE_VULKAN
    work.gpu_reservation = request->gpu_reservation;
#endif
    if (work.committed_tokens < request->prompt.size())
      work.prompt_tokens = &request->prompt;
    else {
      if (request->generated.empty())
        process_fatal_invariant("GPT-OSS decode planning token authority");
      work.decode_token = request->generated.back();
#ifdef VULFORMER_ENABLE_VULKAN
      if (vulkan_backend_ && request->direct_probe_miss_token !=
                                 static_cast<int>(work.committed_tokens)) {
        request->direct_probe_miss_token =
            static_cast<int>(work.committed_tokens);
        request->direct_probe_miss_reason =
            vulkan_backend_->has_compiled_decode_program()
                ? CompiledDecodeProbeMissReason::OrdinaryPlanningBeforeProbe
                : CompiledDecodeProbeMissReason::NoCompiledProgram;
        request->direct_probe_attempted = false;
        request->direct_probe_expected_members = 0;
        request->direct_probe_ready_members = 0;
      }
#endif
    }
    request->external_stage = Request::ExternalStage::PlanningInFlight;
    ++planning_requests_;
  } else if (request->external_stage == Request::ExternalStage::ProgressReady) {
    work.kind = PrimaryWork::Kind::ProgressCallback;
    work.token = request->sampled_token;
    work.progress = mailbox_->progress_callback.load(std::memory_order_acquire);
    work.resume_generation_at_claim =
        control.resume_generation.load(std::memory_order_acquire);
    request->external_stage = Request::ExternalStage::ProgressInFlight;
  } else {
    work.kind = PrimaryWork::Kind::CompletionCallback;
    work.completion =
        mailbox_->completion_callback.load(std::memory_order_acquire);
    request->external_stage = Request::ExternalStage::CompletionInFlight;
  }
  mailbox_->primary_work.publish_authorized(std::move(work));
  if (mailbox_->primary_source)
    mailbox_->primary_source.notify_ready();
  return true;
}

void GptOssMultiRequestService::coordinator_apply_request_control(
    std::size_t index) noexcept {
  if (index >= mailbox_->request_controls.size())
    process_fatal_invariant("GPT-OSS request control index");
  auto &cell = *mailbox_->request_controls[index];
  const GptOssMultiRequestHandle handle{
      ModelExecutionRequestId(cell.request_id.load(std::memory_order_relaxed)),
      cell.request_epoch.load(std::memory_order_relaxed)};
  auto *request = find_locked(handle);
  if (!request || request->request_control_index != index)
    process_fatal_invariant("GPT-OSS request control association");
  const auto ingress = cell.ingress.load(std::memory_order_acquire);
#ifdef VULFORMER_ENABLE_VULKAN
  const auto forwarded =
      cell.forwarding_completed_generation.load(std::memory_order_acquire);
  if (forwarded) {
    if (!request->cancellation_forwarding ||
        forwarded != request->cancellation_forward_generation)
      process_fatal_invariant("GPT-OSS cancellation forwarding association");
    request->cancellation_forward_result = cell.forwarding_result;
    request->cancellation_forwarding = false;
    cell.forwarding_completed_generation.store(0, std::memory_order_relaxed);
  }
#endif
  if (ingress == MailboxState::RequestControlCell::IngressState::Free) {
    if (!request->detach_ready)
      process_fatal_invariant("GPT-OSS free request control state");
#ifdef VULFORMER_ENABLE_VULKAN
    if (request->cancellation_forwarding)
      return;
#endif
    coordinator_arm_stage(*request);
    return;
  }
  coordinator_observe_cancellation(*request);
  const auto resume = cell.resume_generation.load(std::memory_order_acquire);
  if (resume != request->applied_resume_generation &&
      request->external_stage != Request::ExternalStage::ProgressInFlight) {
    request->applied_resume_generation = resume;
    if (request->progress_blocked && !request->cancellation_requested) {
      request->progress_blocked = false;
      if (!blocked_progress_)
        process_fatal_invariant("GPT-OSS blocked progress accounting");
      --blocked_progress_;
      request->external_stage = Request::ExternalStage::PlanningReady;
      coordinator_arm_stage(*request);
    }
  }
  if (!request->cancellation_requested)
    return;
  coordinator_schedule_cancellation(*request);
  if (request->external_stage == Request::ExternalStage::ProgressReady)
    request->external_stage = Request::ExternalStage::None;
#ifdef VULFORMER_ENABLE_VULKAN
  if (request->provider_pending || request->cancellation_forwarding)
    return;
#endif
  if (request->external_stage != Request::ExternalStage::PlanningInFlight &&
      request->external_stage != Request::ExternalStage::PhysicalInFlight &&
      !request->result) {
    request->external_stage = Request::ExternalStage::None;
    request->transaction.reset();
    finish_cancelled(*request);
  }
  test_condition_.notify_all();
}

#ifdef VULFORMER_ENABLE_VULKAN
void GptOssMultiRequestService::
    collect_vulkan_ready_routes_coordinator() noexcept {
  if (!vulkan_backend_)
    return;
  for (;;) {
    auto route = vulkan_backend_->claim_attention_ready_route();
    if (!route)
      break;
    auto &request = vulkan_route_targets_->resolve(*route);
    // A physical generation may publish its next provider route before its
    // borrowed transaction has returned for coordinator settlement. Retain
    // only that exact request/generation; unrelated routes can progress now.
    if (request.external_stage == Request::ExternalStage::PhysicalInFlight) {
      if (!request.physical_cohort_generation || !request.transaction ||
          request.early_provider_route ||
          (request.provider_ready &&
           request.provider_ready->generation.value() >=
               route->generation.value()))
        process_fatal_invariant("GPT-OSS early provider route generation");
      request.early_provider_route = Request::EarlyProviderRoute{
          *route, request.transaction_generation, request.suspension_generation,
          request.physical_cohort_generation};
      continue;
    }
    coordinator_commit_provider_route(request, *route);
  }
  coordinator_arm_deferred_vulkan_unit();
  test_condition_.notify_all();
}

// The same exact pending/candidate association validates both ordinary and
// generation-staged routes before readiness becomes scheduler-visible.
void GptOssMultiRequestService::coordinator_commit_provider_route(
    Request &request, const ProviderReadyRoute &route) noexcept {
  if (!request.transaction)
    process_fatal_invariant("GPT-OSS provider route transaction");
  if (!request.provider_pending)
    process_fatal_invariant("GPT-OSS provider route pending operation");
  if (request.provider_ready)
    process_fatal_invariant("GPT-OSS duplicate provider ready route");
  if (request.provider_pending->submission.provider != route.provider ||
      request.provider_pending->submission.request != route.request ||
      request.provider_pending->submission.request_epoch !=
          route.request_epoch ||
      request.provider_pending->submission.slot != route.slot)
    process_fatal_invariant("GPT-OSS provider route submission association");
  if (!request.deferred_vulkan_candidate_index ||
      *request.deferred_vulkan_candidate_index >=
          deferred_vulkan_candidates_.size())
    process_fatal_invariant("GPT-OSS provider route candidate");
  const auto &candidate =
      deferred_vulkan_candidates_[*request.deferred_vulkan_candidate_index];
  if (candidate.handle.request_id != request.handle.request_id ||
      candidate.handle.request_epoch != request.handle.request_epoch ||
      candidate.request_index != request.request_control_index ||
      candidate.transaction_generation != request.transaction_generation ||
      candidate.suspension_generation != request.suspension_generation ||
      candidate.serving != request.provider_pending->serving ||
      candidate.unit != static_cast<std::size_t>(
                            candidate.serving.unit_identity.unit_index) ||
      !request.transaction->matches_current_operation(candidate.serving))
    process_fatal_invariant("GPT-OSS provider route operation association");
  request.provider_ready = route;
  coordinator_mark_deferred_vulkan_ready(request);
}

void GptOssMultiRequestService::coordinator_apply_early_provider_route(
    Request &request, std::uint64_t cohort) noexcept {
  if (!request.early_provider_route)
    return;
  const auto early = *request.early_provider_route;
  if (!request.provider_pending || !request.deferred_vulkan_candidate_index ||
      !request.physical_cohort_generation ||
      request.external_stage != Request::ExternalStage::None ||
      early.transaction_generation != request.transaction_generation ||
      early.cohort_generation != cohort ||
      request.physical_cohort_generation != cohort ||
      !request.suspension_generation ||
      early.suspension_generation != request.suspension_generation - 1 ||
      request.provider_pending->submission.provider != early.route.provider ||
      request.provider_pending->submission.request != early.route.request ||
      request.provider_pending->submission.request_epoch !=
          early.route.request_epoch ||
      request.provider_pending->submission.slot != early.route.slot)
    process_fatal_invariant("GPT-OSS early provider route association");
  request.early_provider_route.reset();
  coordinator_commit_provider_route(request, early.route);
}

void GptOssMultiRequestService::coordinator_add_deferred_vulkan_candidate(
    Request &request, std::uint64_t round, std::size_t member) noexcept {
  if (!request.provider_pending || request.provider_ready ||
      request.deferred_vulkan_candidate_index || !round ||
      deferred_vulkan_candidates_.size() ==
          deferred_vulkan_candidates_.capacity())
    process_fatal_invariant("GPT-OSS deferred provider candidate insertion");
  const auto rows = request.transaction ? request.transaction->rows() : 0;
  const auto unit = static_cast<std::size_t>(
      request.provider_pending->serving.unit_identity.unit_index);
  if (!rows || rows > limits_.max_packed_rows)
    process_fatal_invariant("GPT-OSS deferred provider candidate rows");
  request.deferred_vulkan_candidate_index = deferred_vulkan_candidates_.size();
  deferred_vulkan_candidates_.push_back(
      {request.handle, request.request_control_index, round, member, unit, rows,
       request.transaction_generation, request.suspension_generation,
       request.provider_pending->serving, false, false});
}

GptOssMultiRequestService::DeferredVulkanCandidate
GptOssMultiRequestService::coordinator_take_deferred_vulkan_candidate(
    Request &request) noexcept {
  if (!request.deferred_vulkan_candidate_index ||
      *request.deferred_vulkan_candidate_index >=
          deferred_vulkan_candidates_.size())
    process_fatal_invariant("GPT-OSS deferred provider candidate take");
  const auto index = *request.deferred_vulkan_candidate_index;
  auto candidate = deferred_vulkan_candidates_[index];
  if (candidate.handle.request_id != request.handle.request_id ||
      candidate.handle.request_epoch != request.handle.request_epoch ||
      candidate.request_index != request.request_control_index ||
      candidate.transaction_generation != request.transaction_generation ||
      candidate.suspension_generation != request.suspension_generation ||
      !request.provider_pending ||
      candidate.serving != request.provider_pending->serving ||
      !request.transaction ||
      !request.transaction->matches_current_operation(candidate.serving))
    process_fatal_invariant("GPT-OSS deferred provider candidate association");
  request.deferred_vulkan_candidate_index.reset();
  if (index + 1 != deferred_vulkan_candidates_.size()) {
    deferred_vulkan_candidates_[index] = deferred_vulkan_candidates_.back();
    auto &moved = deferred_vulkan_candidates_[index];
    auto &moved_request = require_coordinator_request(
        moved.handle.request_id.raw_id(),
        "GPT-OSS moved deferred provider candidate");
    if (moved_request.handle.request_epoch != moved.handle.request_epoch ||
        moved_request.request_control_index != moved.request_index ||
        !moved_request.deferred_vulkan_candidate_index ||
        *moved_request.deferred_vulkan_candidate_index !=
            deferred_vulkan_candidates_.size() - 1)
      process_fatal_invariant("GPT-OSS moved provider candidate association");
    moved_request.deferred_vulkan_candidate_index = index;
  }
  deferred_vulkan_candidates_.pop_back();
  return candidate;
}

void GptOssMultiRequestService::coordinator_mark_deferred_vulkan_ready(
    Request &request) noexcept {
  if (!request.deferred_vulkan_candidate_index ||
      *request.deferred_vulkan_candidate_index >=
          deferred_vulkan_candidates_.size())
    process_fatal_invariant("GPT-OSS deferred provider readiness target");
  auto &candidate =
      deferred_vulkan_candidates_[*request.deferred_vulkan_candidate_index];
  if (candidate.ready || candidate.armed ||
      candidate.handle.request_id != request.handle.request_id ||
      candidate.handle.request_epoch != request.handle.request_epoch ||
      candidate.request_index != request.request_control_index)
    process_fatal_invariant("GPT-OSS deferred provider readiness association");
  candidate.ready = true;
}

void GptOssMultiRequestService::
    coordinator_arm_deferred_vulkan_unit() noexcept {
  const auto max_members =
      std::min(limits_.max_ready_work, limits_.max_batch_members);
  std::optional<std::size_t> selected;
  std::size_t selected_members = 0;
  std::size_t selected_rows = 0;
  for (const auto &candidate : deferred_vulkan_candidates_) {
    if (!candidate.armed)
      continue;
    if (selected && *selected != candidate.unit)
      process_fatal_invariant("GPT-OSS armed provider unit consistency");
    selected = candidate.unit;
    if (selected_members == max_members ||
        candidate.rows > limits_.max_packed_rows - selected_rows)
      process_fatal_invariant("GPT-OSS armed provider capacity");
    ++selected_members;
    selected_rows += candidate.rows;
  }
  if (!selected)
    selected = select_bounded_service_deferred_unit(
        std::span<const DeferredVulkanCandidate>(deferred_vulkan_candidates_),
        max_members, limits_.max_packed_rows);
  if (!selected) {
    if (std::any_of(deferred_vulkan_candidates_.begin(),
                    deferred_vulkan_candidates_.end(),
                    [](const auto &candidate) { return candidate.ready; }))
      ++counters_.vulkan_incomplete_ready_cohort_deferrals;
    return;
  }
  for (std::size_t round_seed = 0;
       round_seed < deferred_vulkan_candidates_.size(); ++round_seed) {
    const auto round = deferred_vulkan_candidates_[round_seed].round;
    if (deferred_vulkan_candidates_[round_seed].unit != *selected ||
        std::any_of(deferred_vulkan_candidates_.begin(),
                    deferred_vulkan_candidates_.begin() + round_seed,
                    [&](const auto &prior) {
                      return prior.unit == *selected && prior.round == round;
                    }))
      continue;
    if (!reserve_ready_bounded_service_deferred_round(
            std::span<const DeferredVulkanCandidate>(
                deferred_vulkan_candidates_),
            round, *selected, max_members, limits_.max_packed_rows,
            selected_members, selected_rows,
            [](const auto &candidate) noexcept { return !candidate.armed; }))
      continue;
    for (auto &candidate : deferred_vulkan_candidates_) {
      if (candidate.unit != *selected || candidate.round != round)
        continue;
      if (!candidate.ready || candidate.armed)
        continue;
      auto &request = require_coordinator_request(
          candidate.handle.request_id.raw_id(),
          "GPT-OSS deferred provider candidate arm");
      if (request.handle.request_epoch != candidate.handle.request_epoch ||
          request.request_control_index != candidate.request_index ||
          !request.deferred_vulkan_candidate_index ||
          &candidate != &deferred_vulkan_candidates_
                            [*request.deferred_vulkan_candidate_index] ||
          request.external_stage != Request::ExternalStage::None)
        process_fatal_invariant("GPT-OSS deferred provider arm association");
      candidate.armed = true;
      request.external_stage = Request::ExternalStage::PhysicalReady;
      coordinator_arm_stage(request);
    }
  }
}

#endif

void GptOssMultiRequestService::coordinator_apply_readiness(
    std::size_t index, std::uint64_t generation) noexcept {
  if (index == 0)
    return;
#ifdef VULFORMER_ENABLE_VULKAN
  if (index != 1 || !vulkan_backend_)
    process_fatal_invariant("GPT-OSS readiness source");
  observed_vulkan_readiness_ = ProviderReadinessGeneration(generation);
  {
    std::lock_guard lock(test_mutex_);
    if (test_hold_vulkan_ready_dispatch_) {
      test_deferred_vulkan_ready_dispatch_ = true;
      return;
    }
  }
  collect_vulkan_ready_routes_coordinator();
  mailbox_->coordinator.rearm_provider_if_advanced(
      0, vulkan_backend_->attention_readiness_generation().value());
#else
  (void)index;
  (void)generation;
  process_fatal_invariant("GPT-OSS unexpected readiness");
#endif
}

void GptOssMultiRequestService::coordinator_after_event() noexcept {
  try {
#ifdef VULFORMER_ENABLE_VULKAN
    bool replay_ready = false;
    {
      std::lock_guard lock(test_mutex_);
      if (!test_hold_vulkan_ready_dispatch_ &&
          test_deferred_vulkan_ready_dispatch_) {
        test_deferred_vulkan_ready_dispatch_ = false;
        replay_ready = true;
      }
    }
    if (replay_ready) {
      collect_vulkan_ready_routes_coordinator();
      mailbox_->coordinator.rearm_provider_if_advanced(
          0, vulkan_backend_->attention_readiness_generation().value());
    }
#endif
    while (mailbox_->primary_work.live() < mailbox_->primary_work.capacity() &&
           claim_and_publish_physical_round_coordinator()) {
    }
  } catch (...) {
    process_fatal_invariant("GPT-OSS coordinator transition");
  }
}

void GptOssMultiRequestService::publish_snapshot_pod() noexcept {
  MailboxState::SnapshotPod pod;
  pod.lifecycle = mailbox_->lifecycle;
  pod.counters = counters_;
  pod.pending = mailbox_->pending_requests;
  pod.executing = mailbox_->executing_requests;
  pod.planned_kv_pages = planned_kv_pages_;
  pod.physical_ready = physical_ready_.ready_count();
  pod.physical_outstanding_claims = physical_ready_.outstanding_claims();
  std::lock_guard lock(mailbox_->snapshot_pod_mutex);
  mailbox_->published_pod = pod;
}

bool GptOssMultiRequestService::coordinator_drained_after_close() noexcept {
  return mailbox_->close_applied && requests_.empty() && !planning_requests_ &&
         !mailbox_->pending_admissions && !mailbox_->pending_requests &&
         !mailbox_->executing_requests && !mailbox_->primary_work.live() &&
         !mailbox_->cancellation_work.live() &&
         mailbox_->coordinator_ready.drained()
#ifdef VULFORMER_ENABLE_VULKAN
         && deferred_vulkan_candidates_.empty()
#endif
      ;
}

std::optional<GptOssMultiRequestResult>
GptOssMultiRequestService::wait_result(GptOssMultiRequestHandle handle) {
  return mailbox_->wait_result(handle);
}

std::shared_ptr<const ServiceExecutionActivity>
GptOssMultiRequestService::execution_activity() const noexcept {
  return mailbox_->execution_activity;
}

void GptOssMultiRequestService::set_completion_callback(
    std::function<void(std::uint64_t)> completion_callback) {
  std::shared_ptr<MailboxState::CompletionCallbackOwner> prepared;
  if (completion_callback) {
    prepared = std::make_shared<MailboxState::CompletionCallbackOwner>();
    prepared->callback = std::move(completion_callback);
  }
  std::lock_guard lock(mailbox_->callback_registry_mutex);
  if (mailbox_->next_callback_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("GPT-OSS callback generation");
  const auto generation = ++mailbox_->next_callback_generation;
  if (prepared)
    prepared->generation = generation;
  mailbox_->completion_callback.store(std::move(prepared),
                                      std::memory_order_release);
}

void GptOssMultiRequestService::set_progress_callback(
    std::function<bool(std::uint64_t, std::int64_t)> progress_callback) {
  std::shared_ptr<MailboxState::ProgressCallbackOwner> prepared;
  if (progress_callback) {
    prepared = std::make_shared<MailboxState::ProgressCallbackOwner>();
    prepared->callback = std::move(progress_callback);
  }
  std::lock_guard lock(mailbox_->callback_registry_mutex);
  if (mailbox_->next_callback_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("GPT-OSS callback generation");
  const auto generation = ++mailbox_->next_callback_generation;
  if (prepared)
    prepared->generation = generation;
  mailbox_->progress_callback.store(std::move(prepared),
                                    std::memory_order_release);
}

void GptOssMultiRequestService::resume_progress(
    GptOssMultiRequestHandle handle) noexcept {
  try {
    std::lock_guard lock(mailbox_->registry_mutex);
    for (std::size_t index = 0; index < mailbox_->request_controls.size();
         ++index) {
      auto &cell = *mailbox_->request_controls[index];
      const auto ingress = cell.ingress.load(std::memory_order_acquire);
      if ((ingress != MailboxState::RequestControlCell::IngressState::Live &&
           ingress != MailboxState::RequestControlCell::IngressState::
                          CancellationRequested) ||
          cell.request_id.load(std::memory_order_relaxed) !=
              handle.request_id.raw_id() ||
          cell.request_epoch.load(std::memory_order_relaxed) !=
              handle.request_epoch)
        continue;
      const auto generation =
          cell.resume_generation.load(std::memory_order_relaxed);
      if (generation == std::numeric_limits<std::uint64_t>::max())
        process_fatal_invariant("GPT-OSS progress resume generation");
      cell.resume_generation.store(generation + 1, std::memory_order_release);
      mailbox_->coordinator.publish_request_control(index);
      return;
    }
  } catch (...) {
    process_fatal_invariant("GPT-OSS progress resume");
  }
}

GptOssMultiRequestSnapshot GptOssMultiRequestService::snapshot() const {
  struct Context {
    const GptOssMultiRequestService *service;
    MailboxState::SnapshotPod pod;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        const auto &service = *context.service;
        context.pod.lifecycle = service.mailbox_->lifecycle;
        context.pod.counters = service.counters_;
        context.pod.pending = service.mailbox_->pending_requests;
        context.pod.executing = service.mailbox_->executing_requests;
        context.pod.physical_ready = service.physical_ready_.ready_count();
        context.pod.physical_outstanding_claims =
            service.physical_ready_.outstanding_claims();
      },
      &context};
  auto &mailbox = *const_cast<MailboxState *>(mailbox_.get());
  if (!mailbox.coordinator.stopped() && mailbox.try_run_snapshot(call)) {
  } else if (mailbox.coordinator.stopped()) {
    std::lock_guard lock(mailbox.snapshot_pod_mutex);
    if (!mailbox.final_pod_ready)
      process_fatal_invariant("GPT-OSS final snapshot");
    context.pod = mailbox.final_pod;
  } else {
    mailbox.close_call.wait();
    std::lock_guard lock(mailbox.snapshot_pod_mutex);
    context.pod = mailbox.coordinator.stopped() ? mailbox.final_pod
                                                : mailbox.published_pod;
  }

  GptOssMultiRequestSnapshot result;
  result.lifecycle = context.pod.lifecycle;
  result.limits = limits_;
  result.owns_cpu_runtime = owns_runtime_;
  result.has_producer = mailbox_->has_producer.load(std::memory_order_acquire);
  result.counters = context.pod.counters;
  result.counters.collected_results =
      mailbox_->collected_results.load(std::memory_order_acquire);
  result.pending = context.pod.pending;
  result.executing = context.pod.executing;
  result.retained_results =
      mailbox_->retained_results.load(std::memory_order_acquire);
  if (page_manager_) {
    result.kv_total_pages = page_manager_->total_pages();
    result.kv_used_pages = page_manager_->used_pages();
    result.kv_total_slots = page_manager_->total_slots();
    result.kv_used_slots = page_manager_->used_slots();
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    result.kv_total_pages = gpu_kv_total_pages_;
    result.kv_used_pages = static_cast<int>(context.pod.planned_kv_pages);
    result.kv_total_slots = static_cast<int>(limits_.max_active_requests);
    result.kv_used_slots =
        static_cast<int>(context.pod.pending + context.pod.executing);
  }
#endif
  result.m17_runtime = runtime_->snapshot();
  {
    std::lock_guard lock(mailbox_->physical_batcher_snapshot_mutex);
    result.physical_batcher = mailbox_->physical_batcher_snapshot.snapshot();
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_) {
    const auto vulkan = vulkan_backend_->snapshot();
    result.vulkan_backend_ready = vulkan.ready;
    result.vulkan_compiled_decode_program_builds =
        vulkan.dense_decode_program_builds;
    result.vulkan_packed_expert_gemm_operations =
        vulkan.packed_expert_gemm_operations;
    result.vulkan_packed_expert_input_d2h_operations =
        vulkan.packed_expert_input_d2h_operations;
    result.vulkan_packed_expert_output_h2d_operations =
        vulkan.packed_expert_output_h2d_operations;
    result.vulkan_cpu_expert_projection_fallbacks =
        vulkan.cpu_expert_projection_fallbacks;
    result.vulkan_committed_page_h2d_operations =
        vulkan.committed_page_h2d_operations;
    result.vulkan_occupied_request_slots = vulkan.occupied_request_slots;
  }
#endif
  return result;
}

// Apply the irreversible Close transition on the coordinator thread.
void GptOssMultiRequestService::apply_close_on_coordinator(void *opaque) {
  auto &service = *static_cast<GptOssMultiRequestService *>(opaque);
  auto &mailbox = *service.mailbox_;
  mailbox.lifecycle = GptOssMultiRequestLifecycle::Stopping;
  mailbox.close_applied = true;
  for (auto &[_, request] : service.requests_) {
    auto &control = *mailbox.request_controls[request->request_control_index];
    auto expected = MailboxState::RequestControlCell::IngressState::Live;
    if (!control.ingress.compare_exchange_strong(
            expected,
            MailboxState::RequestControlCell::IngressState::
                CancellationRequested,
            std::memory_order_acq_rel, std::memory_order_acquire) &&
        expected != MailboxState::RequestControlCell::IngressState::
                        CancellationRequested &&
        expected != MailboxState::RequestControlCell::IngressState::Terminal)
      process_fatal_invariant("GPT-OSS close ingress transition");
    if (expected == MailboxState::RequestControlCell::IngressState::Terminal)
      continue;
    request->cancellation_requested = true;
    service.coordinator_schedule_cancellation(*request);
#ifdef VULFORMER_ENABLE_VULKAN
    if (request->provider_pending || request->cancellation_forwarding)
      continue;
#endif
    if (request->external_stage != Request::ExternalStage::PlanningInFlight &&
        request->external_stage != Request::ExternalStage::PhysicalInFlight &&
        request->external_stage != Request::ExternalStage::ProgressInFlight &&
        !request->result) {
      request->external_stage = Request::ExternalStage::None;
      request->transaction.reset();
      service.finish_cancelled(*request);
    }
  }
  mailbox.cpu_producer_stop.request_stop();
  service.publish_snapshot_pod();
}

// Bind the existing split Close to E07's exact publication owner.
std::optional<BoundedServiceCoordinator::ClosePublication>
GptOssMultiRequestService::arm_close_cutoff_locked() {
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

void GptOssMultiRequestService::await_close_settlement(bool already_stopped) {
  if (!already_stopped)
    mailbox_->close_call.wait();
  mailbox_->coordinator.join();
}

void GptOssMultiRequestService::join_mailbox_workers() {
  std::thread worker;
  std::thread cancellation_worker;
  {
    std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
    mailbox_->primary_work.close();
    mailbox_->observation_work.close();
    mailbox_->cancellation_work.close();
    worker = std::move(mailbox_->worker);
    cancellation_worker = std::move(mailbox_->cancellation_worker);
  }
  if (worker.joinable() && worker.get_id() != std::this_thread::get_id())
    worker.join();
  if (mailbox_->primary_source)
    mailbox_->primary_source.release();
  if (mailbox_->participant_executor) {
    mailbox_->participant_executor->close();
    mailbox_->participant_executor->join();
    mailbox_->participant_executor.reset();
  }
  for (auto &slot : mailbox_->primary_slots) {
    if (slot->occupied.test(std::memory_order_acquire))
      process_fatal_invariant("GPT-OSS primary slot still active at Close");
    slot->resources.batcher.reset();
  }
  mailbox_->primary_slots.clear();
  mailbox_->has_producer.store(false, std::memory_order_release);
  if (cancellation_worker.joinable() &&
      cancellation_worker.get_id() != std::this_thread::get_id())
    cancellation_worker.join();
}

void GptOssMultiRequestService::shutdown_owned_cpu_runtime() {
#ifdef VULFORMER_ENABLE_VULKAN
  // Service drain precedes retirement of the backend's retained completion
  // sources; those sources must not keep an owned CPU runtime alive.
  if (vulkan_backend_)
    vulkan_backend_->release_runnable_sources();
#endif
  if (owns_runtime_ && runtime_->shutdown() != CpuShutdownStatus::Complete)
    process_fatal_invariant("GPT-OSS CPU runtime shutdown");
}

void GptOssMultiRequestService::shutdown() {
  const bool callback_reentry = active_gpt_oss_callback_owner == mailbox_.get();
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
    if (close)
      close->publish();
    if (callback_reentry)
      return;
    await_close_settlement(already_stopped);
    join_mailbox_workers();
    shutdown_owned_cpu_runtime();
  } catch (...) {
    process_fatal_invariant("GPT-OSS shutdown");
  }
}

void GptOssMultiRequestService::test_only_set_next_admitted_work_hook(
    std::function<void()> hook) {
  struct Context {
    GptOssMultiRequestService *service;
    std::function<void()> hook;
  } context{this, std::move(hook)};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->test_admitted_work_hook_ = std::move(context.hook);
      },
      &context};
  mailbox_->run_snapshot(call);
}

void GptOssMultiRequestService::test_only_hold_next_before_admission(
    bool hold) {
  std::lock_guard lock(test_mutex_);
  test_hold_before_admission_ = hold;
  test_before_admission_entered_ = false;
  test_before_admission_released_ = !hold;
  if (!hold)
    test_condition_.notify_all();
}

bool GptOssMultiRequestService::test_only_wait_before_admission() {
  std::unique_lock lock(test_mutex_);
  return test_condition_.wait_for(lock, std::chrono::seconds(5), [&] {
    return test_before_admission_entered_;
  });
}

void GptOssMultiRequestService::test_only_hold_next_planning(bool hold) {
  std::lock_guard lock(test_mutex_);
  test_hold_planning_ = hold;
  if (hold) {
    test_planning_entered_ = false;
  }
  test_condition_.notify_all();
}

bool GptOssMultiRequestService::test_only_wait_planning_in_flight() {
  std::unique_lock lock(test_mutex_);
  return test_condition_.wait_for(lock, std::chrono::seconds(5),
                                  [&] { return test_planning_entered_; });
}

// Install a non-owning test checkpoint before admission; removal follows
// worker drain so no callback can observe a destroyed checkpoint.
void GptOssMultiRequestService::test_only_set_planning_hook(
    void *context, void (*hook)(void *) noexcept) noexcept {
  if (!hook) {
    test_planning_hook_.store(nullptr, std::memory_order_release);
    test_planning_hook_context_.store(nullptr, std::memory_order_relaxed);
    return;
  }
  test_planning_hook_context_.store(context, std::memory_order_relaxed);
  test_planning_hook_.store(hook, std::memory_order_release);
}

GptOssMultiRequestService::TestPreparationSnapshot
GptOssMultiRequestService::test_only_preparation_snapshot() const {
  std::lock_guard lock(test_mutex_);
  return test_preparation_snapshot_;
}

void GptOssMultiRequestService::test_only_set_physical_prelaunch_hooks(
    std::function<void()> begin, std::function<void()> end) {
  std::lock_guard lock(test_mutex_);
  test_physical_prelaunch_begin_ = std::move(begin);
  test_physical_prelaunch_end_ = std::move(end);
}

void GptOssMultiRequestService::test_only_set_physical_settlement_hook(
    std::function<void()> hook) {
  if (mailbox_->workers_started)
    throw std::logic_error("GPT-OSS settlement hook requires idle workers");
  test_physical_settlement_hook_ = std::move(hook);
}

void GptOssMultiRequestService::test_only_set_final_prefill_kv_hook(
    std::function<void(const RequestPagedKvState &)> hook) {
  if (mailbox_->workers_started)
    throw std::logic_error("GPT-OSS KV hook requires idle workers");
  test_final_prefill_kv_hook_ = std::move(hook);
}

// Freeze controlled transition checkpoints before starting shared callbacks;
// their lifetime extends through worker drain during service shutdown.
void GptOssMultiRequestService::test_only_set_primary_transition_hooks(
    std::function<void()> after_planning_retirement,
    std::function<void(bool)> before_physical_producer) {
  if (mailbox_->workers_started)
    throw std::logic_error("GPT-OSS transition hooks require idle workers");
  test_after_planning_retirement_hook_ = std::move(after_planning_retirement);
  test_before_physical_producer_hook_ = std::move(before_physical_producer);
}

void GptOssMultiRequestService::test_only_hold_physical_claim(bool hold) {
  struct Context {
    GptOssMultiRequestService *service;
    bool hold;
  } context{this, hold};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->test_hold_physical_claim_ = context.hold;
      },
      &context};
  mailbox_->run_snapshot(call);
}

bool GptOssMultiRequestService::test_only_close_requested() const noexcept {
  return mailbox_->coordinator.close_requested();
}

void GptOssMultiRequestService::test_only_wait_submission_preparation() {
  std::unique_lock lock(test_mutex_);
  if (!std::exchange(test_hold_before_admission_, false))
    return;
  test_before_admission_entered_ = true;
  test_condition_.notify_all();
  test_condition_.wait(lock, [&] { return test_before_admission_released_; });
}

void GptOssMultiRequestService::test_only_cancel_at_unit_index(int unit_index) {
  if (unit_index < 0 ||
      static_cast<std::size_t>(unit_index) >= model_->config().layer_count + 2)
    throw std::invalid_argument("invalid GPT-OSS cancellation unit index");
  struct Context {
    GptOssMultiRequestService *service;
    int unit;
  } context{this, unit_index};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->test_cancel_unit_index_ = context.unit;
      },
      &context};
  mailbox_->run_snapshot(call);
}

} // namespace vulformer
