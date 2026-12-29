#include "core/diagnostic_record.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "core/source_location.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_multi_request_service.hpp"
#include "execution/architectures/common/generation_selection.hpp"
#include "core/checked/checked.hpp"
#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/paged_transformer/common/compiled_decode_cohort_selection.hpp"
#include "execution/architectures/paged_transformer/common/prepared_semantic_evaluation.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "execution/physical_operation/provider_progress.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "execution/service_runtime/bounded_service_state.hpp"
#include "execution/service_runtime/cached_token_capacity.hpp"
#include "execution/service_runtime/decode_route_trace.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_deferred_activation_lease.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "execution/physical_operation/provider_readiness.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

std::size_t checked_multiply(std::size_t lhs, std::size_t rhs,
                             const char *message) {
  const auto result = checked::try_multiply(lhs, rhs);
  if (!result)
    throw std::invalid_argument(message);
  return result.value();
}

std::size_t checked_add(std::size_t lhs, std::size_t rhs, const char *message) {
  const auto result = checked::try_add(lhs, rhs);
  if (!result)
    throw std::invalid_argument(message);
  return result.value();
}

CpuPhysicalBatcherConfig physical_batcher_config(
    const Gemma4MoeMultiRequestLimits &limits,
    const std::shared_ptr<const Gemma4MoeModelPackage> &model) {
  if (!model)
    throw std::invalid_argument("invalid Gemma4Moe service configuration");
  const auto &config = model->config();
  return {limits.max_batch_members, limits.max_routed_rows,
          config.maximum_gemm_input_width(), config.maximum_gemm_output_width(),
          limits.max_gemm_roots};
}

bool gemma4_moe_request_fits_sequence(const Gemma4MoeModelPackage &model,
                                      std::size_t prompt_tokens,
                                      std::size_t maximum_new_tokens) noexcept {
  if (!prompt_tokens || !maximum_new_tokens)
    return false;
  const auto generated_after_prompt = maximum_new_tokens - 1;
  return prompt_tokens <= model.config().maximum_sequence_length &&
         generated_after_prompt <=
             model.config().maximum_sequence_length - prompt_tokens;
}

} // namespace

// Resolve every step before admission so a later attention-tile boundary
// cannot exceed the request's retained workspace authority.
Gemma4MoePhysicalRequirements plan_gemma4_moe_service_request(
    const Gemma4MoeModelPackage &model,
    const RequestPagedKvState &empty_request_state, std::size_t prompt_tokens,
    std::size_t maximum_new_tokens, std::size_t prefill_chunk_tokens,
    std::size_t gemm_split_capacity, std::size_t physical_page_tokens) {
  if (!gemma4_moe_request_fits_sequence(model, prompt_tokens,
                                        maximum_new_tokens) ||
      !prefill_chunk_tokens || empty_request_state.committed_tokens() != 0)
    throw std::invalid_argument("invalid Gemma4Moe request plan");
  const auto first_rows = std::min(prefill_chunk_tokens, prompt_tokens);
  auto requirements = plan_r8_1_gemma4_moe_step(
      model, empty_request_state, first_rows, gemm_split_capacity);
  const auto &config = model.config();
  const auto attention_config = [&](std::size_t rows, std::size_t layer) {
    const bool sliding =
        config.layer_kinds.at(layer) == Gemma4MoeAttentionKind::Sliding;
    return CpuFloat32PagedCachedAttentionConfig{
        static_cast<int>(rows),
        static_cast<int>(config.query_heads(layer)),
        static_cast<int>(config.kv_heads(layer)),
        static_cast<int>(config.attention_head_dimension(layer)),
        static_cast<int>(config.attention_head_dimension(layer)),
        sliding ? PagedCachedAttentionVisibility::SlidingCausal
                : PagedCachedAttentionVisibility::FullCausal,
        sliding ? static_cast<int>(config.sliding_window) : 0,
        1.0f,
        AttentionScoreTransform::None,
        0.0f,
        empty_request_state.config().tokens_per_page};
  };
  std::size_t maximum_attention_roots = 0;
  // Retain one exact step maximum without combining a row maximum from one
  // step with an unrelated attention-task maximum from another.
  const auto observe_step = [&](std::span<const int> positions) {
    const auto rows = positions.size();
    std::size_t step_attention_roots = 0;
    for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
      const auto roots = paged_cached_attention_task_count(
          attention_config(rows, layer), positions, physical_page_tokens);
      step_attention_roots = std::max(step_attention_roots, roots);
      requirements.maximum_attention_summary_float_elements = std::max(
          requirements.maximum_attention_summary_float_elements,
          checked_multiply(
              roots,
              checked_add(2, config.attention_head_dimension(layer),
                          "Gemma4Moe attention summary stride overflows"),
              "Gemma4Moe attention summary capacity overflows"));
    }
    maximum_attention_roots =
        std::max(maximum_attention_roots, step_attention_roots);
    const auto workspace = plan_gemma4_moe_step_workspace(
        config, rows, step_attention_roots, model.activation_storage(),
        physical_page_tokens == 0);
    requirements.provisional_float_capacity =
        std::max(requirements.provisional_float_capacity,
                 workspace.provisional_float_capacity);
    requirements.conversion_scratch_float_capacity =
        std::max(requirements.conversion_scratch_float_capacity,
                 workspace.conversion_scratch_float_capacity);
  };
  std::size_t committed = 0;
  while (committed < prompt_tokens) {
    const auto rows = std::min(prefill_chunk_tokens, prompt_tokens - committed);
    std::vector<int> positions(rows);
    std::iota(positions.begin(), positions.end(), static_cast<int>(committed));
    observe_step(positions);
    committed += rows;
  }
  for (std::size_t generated = 1; generated < maximum_new_tokens; ++generated) {
    const std::array position{static_cast<int>(committed)};
    observe_step(position);
    ++committed;
  }
  requirements.maximum_attention_roots = maximum_attention_roots;
  requirements.external_root_capacity =
      std::max(requirements.maximum_gemm_roots, maximum_attention_roots);
  return requirements;
}

namespace {

thread_local const void *active_gemma4_moe_callback_owner = nullptr;

// Mark callback execution so reentrant Close can publish without self-waiting.
class Gemma4MoeCallbackReentryScope {
public:
  // Install the service identity for the duration of one external callback.
  explicit Gemma4MoeCallbackReentryScope(const void *owner) noexcept
      : previous_(std::exchange(active_gemma4_moe_callback_owner, owner)) {}

  // Restore a preceding nested callback identity without allocating.
  ~Gemma4MoeCallbackReentryScope() {
    active_gemma4_moe_callback_owner = previous_;
  }

private:
  const void *previous_ = nullptr;
};

} // namespace

struct Gemma4MoeMultiRequestService::PrimaryWork {
  enum class Kind {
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
  Gemma4MoeMultiRequestHandle handle;
  std::size_t request_index = 0;
  std::size_t terminal_cell_index = 0;
  BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
  TensorHandle logits;
  const std::set<std::int64_t> *eos_token_ids = nullptr;
  RequestSamplerState *sampler = nullptr;
  // Immutable preview transported by this exact coordinator sampling claim.
  std::optional<std::uint64_t> sampling_draw;
  GenerationLogitObserver logit_observer;
  std::optional<std::int64_t> teacher_token;
  std::size_t generated_count = 0;
  std::size_t maximum_new_tokens = 0;
  std::shared_ptr<
      const BoundedServiceCallbackOwner<bool(std::uint64_t, std::int64_t)>>
      progress;
  std::shared_ptr<const BoundedServiceCallbackOwner<void(std::uint64_t)>>
      completion;
  std::uint64_t callback_generation = 0;
  std::uint64_t resume_generation_at_claim = 0;
  std::uint64_t observation_generation = 0;
  std::uint64_t stage_generation = 0;
  std::int64_t token = 0;
  bool terminal = false;
  bool progress_accepted = true;
  bool release_cpu_resources = false;
  GreedyGenerationStopReason stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
};

// Large tester evidence has an independent fixed executor. The coordinator
// alone transfers validated sampling tensor authority into this claim.
struct Gemma4MoeMultiRequestService::ObservationWork {
  Gemma4MoeMultiRequestHandle handle;
  std::size_t request_index = 0;
  BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
  TensorHandle logits;
  std::uint64_t generation = 0;
  std::uint64_t stage_generation = 0;
};

// Cancellation forwarding is independent of the request's primary claim.
struct Gemma4MoeMultiRequestService::CancellationWork {
  std::size_t request_index = 0;
  std::uint64_t forwarding_generation = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  Gemma4MoeMultiRequestHandle handle;
  ProviderSubmissionIdentity submission;
  std::shared_ptr<TransformerVulkanBackend> backend;
#endif
};

struct Gemma4MoeMultiRequestService::MailboxState
    : BoundedServiceStateStorage<
          Gemma4MoeMultiRequestHandle, Gemma4MoeMultiRequestResult,
          Gemma4MoeMultiRequestService::PrimaryWork,
          Gemma4MoeMultiRequestService::ObservationWork,
          Gemma4MoeMultiRequestService::CancellationWork,
          Gemma4MoeMultiRequestService::PhysicalRoundStorage> {
  using Base = BoundedServiceStateStorage<
      Gemma4MoeMultiRequestHandle, Gemma4MoeMultiRequestResult,
      Gemma4MoeMultiRequestService::PrimaryWork,
      Gemma4MoeMultiRequestService::ObservationWork,
      Gemma4MoeMultiRequestService::CancellationWork,
      Gemma4MoeMultiRequestService::PhysicalRoundStorage>;
  using PrimaryWork = Gemma4MoeMultiRequestService::PrimaryWork;
  using ObservationWork = Gemma4MoeMultiRequestService::ObservationWork;
  using CancellationWork = Gemma4MoeMultiRequestService::CancellationWork;

  struct SnapshotPod {
    Gemma4MoeMultiRequestLifecycle lifecycle =
        Gemma4MoeMultiRequestLifecycle::Created;
    Gemma4MoeMultiRequestCounters counters;
    std::size_t pending = 0;
    std::size_t executing = 0;
    std::size_t retained_results = 0;
    std::size_t physical_ready = 0;
    std::size_t physical_outstanding_claims = 0;
    std::size_t kv_used_pages = 0;
    std::size_t kv_used_slots = 0;
  };

  Gemma4MoeMultiRequestService &owner;
  Gemma4MoeMultiRequestLifecycle lifecycle =
      Gemma4MoeMultiRequestLifecycle::Created;
  bool close_applied = false;
  bool stopped = false;
  std::mutex worker_lifecycle_mutex;
  std::mutex shutdown_mutex;
  std::stop_source cpu_producer_stop;
  CoordinatorCall close_call;
  std::vector<std::thread> workers;
  ExecutionRunnableSourceBinding primary_source;
  std::thread observation_worker;
  std::thread cancellation_worker;
  bool workers_started = false;
  SnapshotPod final_pod;
  bool final_pod_ready = false;
  mutable std::mutex snapshot_pod_mutex;
  std::size_t close_capacity_rejections = 0;
  SnapshotPod published_pod;
  mutable std::mutex physical_batcher_snapshot_mutex;
  CpuPhysicalBatcherSnapshotAccumulator physical_batcher_snapshot;

  // Preserve the public legacy distinction: Pending means accepted but not
  // yet submitted to E06, while Executing covers every other live request.
  std::size_t public_pending() const noexcept { return pending_admissions; }
  std::size_t public_executing() const noexcept {
    const auto active = pending_requests + executing_requests;
    if (active < pending_admissions)
      process_fatal_invariant("Gemma4Moe public request accounting");
    return active - pending_admissions;
  }

  static void prepare_physical_storage(PhysicalRoundStorage &storage,
                                       void *opaque) {
    const auto &owner =
        *static_cast<const Gemma4MoeMultiRequestService *>(opaque);
    const auto &limits = owner.limits_;
    storage.scheduler_round.members.reserve(limits.max_batch_members);
    storage.members.reserve(limits.max_batch_members);
    storage.reservations.reserve(limits.max_batch_members);
    storage.results.reserve(limits.max_batch_members);
    storage.delivery.reserve(limits.max_batch_members);
    storage.metrics.expert_memberships.resize(
        owner.model_->config().expert_count);
#ifdef VULFORMER_ENABLE_VULKAN
    if (owner.vulkan_backend_) {
      storage.provider_submissions.reserve(limits.max_batch_members);
      storage.direct_decode.reserve(limits.max_batch_members);
    }
#endif
  }

  static void clear_physical_storage(PhysicalRoundStorage &storage) noexcept {
    storage.clear();
    storage.checked_out = false;
  }

  MailboxState(Gemma4MoeMultiRequestService &owner,
               const Gemma4MoeMultiRequestLimits &limits,
               std::size_t readiness_sources)
      : Base(limits.max_active_requests, limits.max_pending_submissions,
             limits.max_completed_results, readiness_sources,
             prepare_physical_storage, clear_physical_storage, &owner,
             callbacks(this)),
        owner(owner) {}

  ~MailboxState() {
    const bool launched = coordinator.launched();
    if ((launched && (!stopped || !coordinator.stopped())) ||
        (!launched && (stopped || workers_started)) || !workers.empty() ||
        primary_source || observation_worker.joinable() ||
        cancellation_worker.joinable())
      process_fatal_invariant("Gemma4Moe mailbox shutdown drain");
  }

  // Claim one preallocated physical descriptor under the outbound queue lock.
  std::optional<std::pair<std::size_t, PhysicalRoundStorage *>>
  try_acquire_physical_storage() noexcept {
    const auto acquired = physical_storage.try_acquire();
    if (!acquired)
      return std::nullopt;
    auto [index, storage] = *acquired;
    if (storage->checked_out || !storage->members.empty() ||
        !storage->scheduler_round.members.empty() ||
        !storage->reservations.empty() || !storage->results.empty()
#ifdef VULFORMER_ENABLE_VULKAN
        || !storage->provider_submissions.empty()
#endif
    )
      process_fatal_invariant("Gemma4Moe physical descriptor reuse");
    storage->checked_out = true;
    return std::pair{index, storage};
  }

  std::pair<std::size_t, PhysicalRoundStorage *>
  acquire_physical_storage() noexcept {
    auto acquired = try_acquire_physical_storage();
    if (!acquired)
      process_fatal_invariant(
          "Gemma4Moe admitted physical descriptor capacity");
    return *acquired;
  }

  // Clear exclusive payload first, then return its index in one short lock.
  void release_physical_storage(std::size_t index,
                                PhysicalRoundStorage *storage) noexcept {
    if (!storage || !storage->checked_out)
      process_fatal_invariant("Gemma4Moe physical descriptor release");
    physical_storage.release(index, storage);
  }

  // Wake the M17 shared source after the bounded primary claim is visible.
  void publish_primary_work(PrimaryWork work) noexcept {
    primary_work.publish_authorized(std::move(work));
    if (primary_source)
      primary_source.notify_ready();
  }

  // Allocate the next slot-local generation and coalesce its ready target.
  std::uint64_t arm_new_coordinator_stage(std::size_t index) noexcept {
    const auto generation = publish_coordinator_stage(index);
    owner.test_only_trace_coordinator_event(
        Gemma4MoeCoordinatorTestEvent::CoordinatorReadyInserted, index,
        generation);
    return generation;
  }

  // Requeue only the exact generation previously created by the coordinator.
  void rearm_coordinator_stage(std::size_t index,
                               std::uint64_t generation) noexcept {
    coordinator_ready.rearm(index, generation);
  }

  // Transfer one coalesced index together with its immutable stage generation.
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
          state.lifecycle = Gemma4MoeMultiRequestLifecycle::Stopped;
          {
            std::lock_guard lock(state.snapshot_pod_mutex);
            state.final_pod.lifecycle = state.lifecycle;
            state.final_pod.counters = state.owner.counters_;
            state.final_pod.counters.capacity_rejections +=
                state.close_capacity_rejections;
            state.final_pod.pending = state.public_pending();
            state.final_pod.executing = state.public_executing();
            state.final_pod.retained_results =
                state.retained_results.load(std::memory_order_acquire);
            state.final_pod.physical_ready =
                state.owner.physical_ready_.ready_count();
            state.final_pod.physical_outstanding_claims =
                state.owner.physical_ready_.outstanding_claims();
            state.final_pod.kv_used_pages = state.owner.kv_used_page_count();
            state.final_pod.kv_used_slots = state.owner.kv_used_slot_count();
            state.final_pod_ready = true;
          }
          state.stopped = true;
        }};
  }

  // Wake scheduling after a primary lease has released outbound capacity.
  void publish_primary_capacity_available(
      BoundedServiceCoordinator::OutboundRetirementHandoff retirement,
      std::size_t request_index, std::uint64_t generation) noexcept {
    owner.test_only_trace_coordinator_event(
        Gemma4MoeCoordinatorTestEvent::PrimaryCapacityAvailable, request_index,
        generation);
    retirement.publish_local_ready();
  }

  // Wake scheduling after an observation lease has released outbound capacity.
  void publish_observation_capacity_available(
      BoundedServiceCoordinator::OutboundRetirementHandoff retirement,
      std::size_t request_index, std::uint64_t generation) noexcept {
    owner.test_only_trace_coordinator_event(
        Gemma4MoeCoordinatorTestEvent::ObservationCapacityAvailable,
        request_index, generation);
    retirement.publish_local_ready();
  }
};

struct Gemma4MoeMultiRequestService::Request {
  enum class ExternalStage {
    None,
    SamplingReady,
    SamplingInFlight,
    ObservationReady,
    ObservationInFlight,
    ProgressReady,
    ProgressInFlight,
    CompletionReady,
    CompletionInFlight,
    TerminalReady,
  } external_stage = ExternalStage::None;
  Gemma4MoeMultiRequestHandle handle;
  std::optional<BoundedServiceCoordinator::SettlementReservation>
      settlement_reservation;
  std::size_t request_control_index = 0;
  std::size_t terminal_cell_index = 0;
  std::uint64_t applied_resume_generation = 0;
  bool cancellation_requested = false;
  bool detach_ready = false;
  TensorHandle sampling_logits;
  std::uint64_t observation_generation = 0;
  std::uint64_t coordinator_stage_generation = 0;
  std::int64_t sampled_token = 0;
  bool sampled_terminal = false;
  bool sampled_direct_scheduler_completion_pending = false;
  bool compiled_decode_in_flight = false;
  GreedyGenerationStopReason sampled_stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  std::vector<std::int64_t> prompt;
  Gemma4MoeMultiRequestGeneration generation;
  RequestSamplerState sampler;
  std::size_t prompt_offset = 0;
  std::optional<std::int64_t> decode_token;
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
  std::shared_ptr<Gemma4MoeStepPlan> plan;
  std::unique_ptr<ModelExecutionRequestRuntimeController> runtime;
  std::optional<ServingPreparedCpuRequestPlan> scheduler_plan;
  std::optional<ServingUnitStart> unit;
  std::optional<ServingOperation> operation;
  bool plan_prefill = false;
  bool planning_in_flight = false;
  bool scheduler_submitted = false;
  std::size_t planned_kv_pages = 0;
  std::size_t planned_provisional_floats = 0;
  Gemma4MoeMultiRequestPhase phase = Gemma4MoeMultiRequestPhase::Pending;
  bool progress_blocked = false;
  bool vulkan_attention_pending = false;
#ifdef VULFORMER_ENABLE_VULKAN
  ProviderSubmissionIdentity vulkan_submission;
  std::optional<ProviderReadyRoute> vulkan_ready;
  std::uint64_t cancellation_forward_generation = 0;
  bool cancellation_forwarding_published = false;
  bool cancellation_forwarding = false;
  bool cancellation_forward_result = false;
  bool provider_cancellation_settled = false;
#endif
  std::optional<Gemma4MoeMultiRequestResult> result;
};

// Retain every fallible admission authority until coordinator publication;
// destruction releases only authority that was never made externally visible.
struct Gemma4MoeMultiRequestService::AdmissionPreparation {
  // Bind this unpublished transaction to the service that must release it.
  explicit AdmissionPreparation(Gemma4MoeMultiRequestService &owner)
      : owner(&owner) {}
  AdmissionPreparation(const AdmissionPreparation &) = delete;
  AdmissionPreparation &operator=(const AdmissionPreparation &) = delete;
  ~AdmissionPreparation() {
    if (cleanup_required)
      owner->release_unpublished_authority(*this);
  }

  // Release a failed backend admission while the admission/Close cutoff is
  // still held, then disarm destructor cleanup.
  void release_unpublished() noexcept {
    if (!cleanup_required)
      return;
    owner->release_unpublished_authority(*this);
    cleanup_required = false;
  }

  // End unpublished ownership after the complete batch becomes
  // coordinator-owned.
  void mark_coordinator_owned() noexcept { cleanup_required = false; }

  Gemma4MoeMultiRequestService *owner = nullptr;
  bool cleanup_required = true;
  std::vector<BoundedServiceCoordinator::PendingReservation>
      pending_reservations;
  std::vector<std::unique_ptr<Request>> staged_requests;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests;
  std::vector<Gemma4MoeMultiRequestHandle> handles;
  std::vector<ServingRequestSpec> scheduler_specs;
  std::optional<ServingPreparedRequestBatch> scheduler_batch;
  std::vector<Gemma4MoeMultiRequestHandle> backend_admitted;
  std::size_t batch_kv_pages = 0;
  std::size_t batch_provisional_floats = 0;
};

// Bind a new coordinator-owned request stage; capacity wakes cannot create one.
void Gemma4MoeMultiRequestService::coordinator_arm_stage(
    Request &request) noexcept {
  request.coordinator_stage_generation =
      mailbox_->arm_new_coordinator_stage(request.request_control_index);
}

// Requeue a blocked stage without manufacturing a new readiness transition.
void Gemma4MoeMultiRequestService::coordinator_rearm_stage(
    Request &request) noexcept {
  mailbox_->rearm_coordinator_stage(request.request_control_index,
                                    request.coordinator_stage_generation);
}

void Gemma4MoeMultiRequestService::PhysicalRoundStorage::clear() noexcept {
  scheduler_round.layer_index = 0;
  scheduler_round.total_packed_rows = 0;
  scheduler_round.members.clear();
  members.clear();
  reservations.clear();
  results.clear();
  delivery.clear();
  metrics.admitted_groups = 0;
  metrics.completed_groups = 0;
  metrics.acknowledged_groups = 0;
  metrics.gemm_n_jobs = 0;
  metrics.physical_publications = 0;
  metrics.physical_claims = 0;
  metrics.physical_multi_member_claims = 0;
  metrics.physical_deliveries = 0;
  metrics.physical_gemm_rows = 0;
  metrics.expert_routed_rows = 0;
  std::fill(metrics.expert_memberships.begin(),
            metrics.expert_memberships.end(), 0);
  metrics.expert_multi_request_claims = 0;
  metrics.expert_different_m_claims = 0;
  metrics.attention_tiles = 0;
  metrics.attention_reductions = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  metrics.vulkan_attention_deferred = false;
#endif
#ifdef VULFORMER_ENABLE_VULKAN
  provider_submissions.clear();
  direct_decode.clear();
#endif
}

#ifdef VULFORMER_ENABLE_VULKAN
void Gemma4MoeMultiRequestService::DeferredVulkanResumeSlot::clear() noexcept {
  candidates.clear();
  members.clear();
  reservations.clear();
  results.clear();
  delivery.clear();
  submissions.clear();
  origin_leases.clear();
  resume_routes.clear();
  resume_dispositions.clear();
  completed_operations.clear();
  completed_members.clear();
}
#endif

Gemma4MoeMultiRequestService::ResumedUnitAuthority::ResumedUnitAuthority(
    Request &request, TensorHandle logits, std::size_t token_count,
    bool terminal) noexcept
    : request(&request), logits(std::move(logits)), token_count(token_count),
      terminal(terminal) {}

Gemma4MoeMultiRequestService::SamplingAuthority::SamplingAuthority(
    Request &request, TensorHandle logits) noexcept
    : request(&request), logits(std::move(logits)) {}

Gemma4MoeMultiRequestService::Gemma4MoeMultiRequestService(
    std::shared_ptr<const Gemma4MoeModelPackage> model,
    std::shared_ptr<CpuLayeredKvPageManager> page_manager,
    Gemma4MoeMultiRequestLimits limits, std::size_t prefill_chunk_tokens,
    std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    std::shared_ptr<TransformerVulkanBackend> vulkan_backend,
    std::shared_ptr<VulkanRuntime> gpu_kv_runtime, int gpu_kv_tokens_per_page
#endif
    )
    : model_(std::move(model)), page_manager_(std::move(page_manager)),
      limits_(limits),
      physical_batcher_config_(
#ifdef VULFORMER_ENABLE_VULKAN
          vulkan_backend
              ? std::nullopt
              :
#endif
              std::optional{physical_batcher_config(limits_, model_)}),
      prefill_chunk_tokens_(prefill_chunk_tokens),
      runtime_(std::move(shared_cpu_runtime)), owns_runtime_(!runtime_)
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      vulkan_backend_(std::move(vulkan_backend)),
      gpu_kv_runtime_(std::move(gpu_kv_runtime)),
      gpu_kv_tokens_per_page_(gpu_kv_tokens_per_page)
#endif
{
  bool cpu_math = true;
#ifdef VULFORMER_ENABLE_VULKAN
  cpu_math = !vulkan_backend_;
#endif
  limits_.validate(cpu_math);
#ifdef VULFORMER_ENABLE_VULKAN
  const bool valid_kv_owner =
      static_cast<bool>(page_manager_) != static_cast<bool>(gpu_kv_runtime_);
#else
  const bool valid_kv_owner = static_cast<bool>(page_manager_);
#endif
  if (!model_ || !valid_kv_owner || !prefill_chunk_tokens_ ||
      prefill_chunk_tokens_ > limits_.max_prompt_tokens)
    throw std::invalid_argument("invalid Gemma4Moe service configuration");
  if (page_manager_ &&
      (page_manager_->n_layers() !=
           static_cast<int>(model_->config().layer_count) ||
       page_manager_->tokens_per_page() <= 0 ||
       page_manager_->kv_dim() !=
           static_cast<int>(model_->config().widest_kv_projection())))
    throw std::invalid_argument("invalid Gemma4Moe paged-KV geometry");
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    if (!vulkan_backend_ || gpu_kv_tokens_per_page_ <= 0 ||
        vulkan_backend_->selected_runtime() != gpu_kv_runtime_)
      throw std::invalid_argument(
          "Gemma4Moe GPU KV runtime does not match backend");
    gpu_request_capacity_baseline_.emplace(
        vulkan_backend_->request_heap_capacity_baseline());
    const auto maximum_tokens = checked_add(
        limits_.max_prompt_tokens, limits_.max_generation_tokens - 1,
        "Gemma4Moe GPU KV token capacity overflows");
    const auto maximum = cached_token_capacity_requirement(
        maximum_tokens, 1, static_cast<std::size_t>(gpu_kv_tokens_per_page_));
    const auto max_int =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    gpu_kv_total_pages_ =
        checked_multiply(maximum.pages, limits_.max_active_requests,
                         "Gemma4Moe GPU KV page capacity overflows");
    if (maximum_tokens > max_int || maximum.pages > max_int ||
        gpu_kv_total_pages_ > max_int)
      throw std::overflow_error(
          "Gemma4Moe GPU KV capacity is not representable");
    scheduler_slot_reservations_ =
        std::make_unique<ServingRequestSlotTokenReservations>(
            limits_.max_active_requests, static_cast<int>(maximum_tokens));
  }
#endif
  // CPU and Vulkan consume the same retained source description. Resolve it
  // once here; GPU work already retains its backend profile and CPU operations
  // are prepared only for an actually selected CPU execution path.
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_)
#endif
    cpu_model_ = adapt_gemma4_moe_for_common_execution(model_);
  if (physical_batcher_config_ &&
      physical_batcher_config_->workspace_float_elements() >
          limits_.max_physical_workspace_float_elements)
    throw std::invalid_argument(
        "Gemma4Moe physical workspace cannot contain the service batcher");
  if (!runtime_)
    runtime_ = std::make_shared<CpuAsyncExecutionRuntime>(
        CpuAsyncExecutionRuntimeConfig{
            limits_.worker_count, limits_.max_m17_admitted_groups,
            std::max(limits_.max_gemm_roots, limits_.max_attention_roots),
            limits_.max_m17_internal_ready, limits_.max_m17_completions, 1,
            limits_.max_m17_producers});
  scheduler_ = std::make_unique<ServingSchedulerCore>(
      PrefillChunkPlannerConfig{static_cast<int>(prefill_chunk_tokens_)},
      scheduler_slot_reservations_
          ? static_cast<ServingTokenReservationAuthority &>(
                *scheduler_slot_reservations_)
          : static_cast<ServingTokenReservationAuthority &>(
                *page_manager_->underlying_manager()));
  scheduler_->reserve_request_capacity(limits_.max_active_requests);
  execution_model_identity_ = static_cast<std::uint64_t>(
      reinterpret_cast<std::uintptr_t>(model_.get()));
  if (!execution_model_identity_)
    throw std::invalid_argument("Gemma4Moe execution model identity is null");
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_) {
    vulkan_route_targets_.emplace(limits_.max_active_requests);
    const auto maximum_cohorts =
        1 + (limits_.max_active_requests - 1) / limits_.max_batch_members;
    cohort_worker_count_ = std::max<std::size_t>(
        1, std::min(limits_.worker_count, maximum_cohorts));
  }
  const auto producer_requirement =
      checked::try_add(limits_.max_active_requests, std::size_t{1});
  if (vulkan_backend_ &&
      (vulkan_backend_->profile()->lifetime_owner().get() != model_.get() ||
       vulkan_backend_->profile()->model_instance() !=
           model_->model_instance()))
    throw std::invalid_argument("Gemma4Moe Vulkan package authority mismatch");
  if (vulkan_backend_ &&
      (!producer_requirement ||
       limits_.max_m17_admitted_groups < limits_.max_active_requests ||
       limits_.max_m17_completions < limits_.max_active_requests ||
       limits_.max_m17_producers < producer_requirement.value() ||
       runtime_->snapshot().max_admitted_groups < limits_.max_active_requests ||
       runtime_->snapshot().completion_capacity < limits_.max_active_requests ||
       runtime_->snapshot().producer_capacity < producer_requirement.value()))
    throw std::invalid_argument(
        "Gemma4Moe Vulkan attention producer capacity is insufficient");
  if (vulkan_backend_) {
    deferred_vulkan_origins_ = std::make_unique<DeferredVulkanOriginOwner>(
        limits_.max_active_requests, limits_.max_batch_members);
    deferred_vulkan_predicate_candidates_.reserve(limits_.max_active_requests);
    deferred_vulkan_resume_slots_.reserve(cohort_worker_count_);
    staged_unit_starts_.reserve(limits_.max_ready_work);
    for (std::size_t index = 0; index < cohort_worker_count_; ++index) {
      DeferredVulkanResumeSlot slot;
      slot.candidates.reserve(limits_.max_active_requests);
      slot.members.reserve(limits_.max_batch_members);
      slot.reservations.reserve(limits_.max_batch_members);
      slot.results.reserve(limits_.max_batch_members);
      slot.delivery.reserve(limits_.max_batch_members);
      slot.submissions.reserve(limits_.max_batch_members);
      slot.origin_leases.reserve(limits_.max_batch_members);
      slot.resume_routes.reserve(limits_.max_batch_members);
      slot.resume_dispositions.reserve(limits_.max_batch_members);
      slot.completed_operations.reserve(limits_.max_batch_members);
      slot.completed_members.reserve(limits_.max_batch_members);
      deferred_vulkan_resume_slots_.emplace_back(std::move(slot));
    }
  }
#endif
  counters_.expert_memberships.resize(model_->config().expert_count);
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
  // Mailbox callbacks may dereference service-owned state, so launch only
  // after the complete mailbox has been assigned to its enclosing owner. All
  // fallible notifier preparation precedes launch; only noexcept binding may
  // follow it during construction.
  mailbox_->coordinator.launch();
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    vulkan_backend_->bind_attention_readiness_signal(attention_progress);
#endif
}

Gemma4MoeMultiRequestService::~Gemma4MoeMultiRequestService() {
  try {
    shutdown();
  } catch (...) {
    process_fatal_invariant("Gemma4Moe service destruction");
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    vulkan_backend_->bind_attention_readiness_signal({});
#endif
}

// Resolve the physical page shape from exactly one selected request KV owner.
std::size_t Gemma4MoeMultiRequestService::kv_tokens_per_page() const noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_)
    return static_cast<std::size_t>(gpu_kv_tokens_per_page_);
#endif
  return static_cast<std::size_t>(page_manager_->tokens_per_page());
}

// Keep logical page admission distinct from runtime-local physical bytes.
std::size_t
Gemma4MoeMultiRequestService::kv_total_page_capacity() const noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_)
    return gpu_kv_total_pages_;
#endif
  return static_cast<std::size_t>(page_manager_->maximum_request_page_count());
}

// Observe coordinator-owned logical pages; the runtime tracks GPU allocations.
std::size_t Gemma4MoeMultiRequestService::kv_used_page_count() const noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_)
    return planned_kv_pages_;
#endif
  return static_cast<std::size_t>(page_manager_->used_pages());
}

// Snapshot live logical slots while the coordinator owns the request map.
std::size_t Gemma4MoeMultiRequestService::kv_used_slot_count() const noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_)
    return requests_.size();
#endif
  return static_cast<std::size_t>(page_manager_->used_slots());
}

Gemma4MoeMultiRequestHandle Gemma4MoeMultiRequestService::submit(
    Gemma4MoeMultiRequestSubmission submission) {
  auto handles = submit_batch({std::move(submission)});
  return handles.front();
}

std::vector<Gemma4MoeMultiRequestHandle>
Gemma4MoeMultiRequestService::submit_batch(
    std::vector<Gemma4MoeMultiRequestSubmission> submissions) {
  try {
    validate_submission_batch(submissions);
    AdmissionPreparation preparation(*this);
    reserve_pending_admission_rights(preparation, submissions.size());
    test_only_wait_submission_preparation();
    const auto runtime_capacity = runtime_->snapshot();
    if (runtime_capacity.lifecycle != CpuAsyncRuntimeLifecycle::Running)
      throw std::runtime_error("Gemma4Moe runtime is not running");
    for (auto &submission : submissions)
      prepare_submission_request(preparation, submission, runtime_capacity);
    finalize_submission_preparation(preparation);
    // Only backend admission, coordinator revalidation, and publication share
    // the Close cutoff. Fallible planning above owns no service mutex.
    std::lock_guard admission_lock(mailbox_->admission_mutex);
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

// Validate batch input and current coordinator capacity before preparation.
void Gemma4MoeMultiRequestService::validate_submission_batch(
    const std::vector<Gemma4MoeMultiRequestSubmission> &submissions) {
  const bool intrinsically_too_many =
      submissions.size() > limits_.max_pending_submissions ||
      submissions.size() > limits_.max_active_requests ||
      submissions.size() > limits_.max_completed_results;
  struct PreflightContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    std::size_t request_count = 0;
    bool intrinsically_too_many = false;
  } preflight{this, submissions.size(), intrinsically_too_many};
  MailboxState::CoordinatorCall preflight_call{
      [](void *opaque) {
        auto &context = *static_cast<PreflightContext *>(opaque);
        auto &service = *context.service;
        auto &mailbox = *service.mailbox_;
        service.counters_.submission_attempts += context.request_count;
        if (!context.request_count)
          throw std::invalid_argument("empty Gemma4Moe submission batch");
        if (mailbox.lifecycle == Gemma4MoeMultiRequestLifecycle::Stopping ||
            mailbox.lifecycle == Gemma4MoeMultiRequestLifecycle::Stopped)
          throw std::runtime_error("Gemma4Moe service is stopped");
        const bool transient_exhaustion =
            !context.intrinsically_too_many &&
            (mailbox.pending_admissions >
                 service.limits_.max_pending_submissions -
                     context.request_count ||
             service.requests_.size() >
                 service.limits_.max_active_requests - context.request_count ||
             service.requests_.size() >
                 service.limits_.max_completed_results - context.request_count);
        if (context.intrinsically_too_many || transient_exhaustion) {
          throw ServiceCapacityRejection(
              context.intrinsically_too_many ? ServiceCapacityCause::Permanent
                                             : ServiceCapacityCause::Transient,
              "Gemma4Moe service capacity exhausted");
        }
      },
      &preflight};
  mailbox_->run_snapshot(preflight_call);
  std::set<std::uint64_t> batch_ids;
  for (const auto &submission : submissions) {
    const auto id = submission.request_id.raw_id();
    if (!submission.request_id.is_valid() || !batch_ids.insert(id).second ||
        submission.prompt.empty() ||
        submission.prompt.size() > limits_.max_prompt_tokens ||
        !submission.generation.max_new_tokens ||
        submission.generation.max_new_tokens > limits_.max_generation_tokens ||
        !gemma4_moe_request_fits_sequence(*model_, submission.prompt.size(),
                                          submission.generation.max_new_tokens))
      throw std::invalid_argument("invalid Gemma4Moe service submission");
    const auto invalid_token = [&](std::int64_t token) {
      return token < 0 || static_cast<std::size_t>(token) >=
                              model_->config().vocabulary_size;
    };
    if (std::any_of(submission.prompt.begin(), submission.prompt.end(),
                    invalid_token) ||
        std::any_of(submission.generation.eos_token_ids.begin(),
                    submission.generation.eos_token_ids.end(), invalid_token))
      throw std::invalid_argument("Gemma4Moe service token is invalid");
  }

  for (const auto &submission : submissions)
    if (mailbox_->used_request_id(submission.request_id.raw_id()))
      throw std::invalid_argument("invalid Gemma4Moe service submission");

  std::size_t batch_kv_pages = 0;
  for (const auto &submission : submissions) {
    const auto cached = cached_token_capacity_requirement(
        submission.prompt.size(), submission.generation.max_new_tokens,
        kv_tokens_per_page());
    const auto next = checked::try_add(batch_kv_pages, cached.pages);
    if (!next)
      throw ServiceCapacityRejection(
          ServiceCapacityCause::Permanent,
          "Gemma4Moe request batch KV capacity overflows");
    batch_kv_pages = next.value();
  }
  const auto total_kv_pages = kv_total_page_capacity();
  if (batch_kv_pages > total_kv_pages) {
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Permanent,
        service_capacity_diagnostic("Gemma4Moe request batch", batch_kv_pages,
                                    total_kv_pages,
                                    "empty selected KV page/slot authority"));
  }
}

// Record one public rejection without exposing coordinator-confined counters.
void Gemma4MoeMultiRequestService::record_capacity_rejection() {
  struct RejectionContext {
    Gemma4MoeMultiRequestService *service = nullptr;
  } rejection{this};
  MailboxState::CoordinatorCall rejection_call{
      [](void *opaque) {
        auto &context = *static_cast<RejectionContext *>(opaque);
        ++context.service->counters_.capacity_rejections;
      },
      &rejection};
  if (mailbox_->try_run_snapshot(rejection_call))
    return;

  // Close may win before this off-coordinator rejection is accounted. The
  // stopped snapshot remains mutable under its own short lock so the original
  // capacity result is preserved without reviving coordinator work.
  std::lock_guard lock(mailbox_->snapshot_pod_mutex);
  if (mailbox_->final_pod_ready)
    ++mailbox_->final_pod.counters.capacity_rejections;
  else
    ++mailbox_->close_capacity_rejections;
}

// Reserve every pending-ingress right before allocating request payloads.
void Gemma4MoeMultiRequestService::reserve_pending_admission_rights(
    AdmissionPreparation &preparation, std::size_t count) {
  preparation.pending_reservations.reserve(count);
  preparation.staged_requests.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    auto reservation = mailbox_->coordinator.try_reserve_pending();
    if (!reservation)
      throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                     "Gemma4Moe service capacity exhausted");
    preparation.pending_reservations.push_back(std::move(*reservation));
  }
}

// Prepare one request and all of its fallible pre-admission ownership.
void Gemma4MoeMultiRequestService::prepare_submission_request(
    AdmissionPreparation &preparation,
    Gemma4MoeMultiRequestSubmission &submission,
    const CpuAsyncExecutionRuntimeSnapshot &runtime_capacity) {
  auto request = std::make_unique<Request>();
  auto cells = mailbox_->try_reserve_public_cells();
  if (!cells)
    throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                   "Gemma4Moe service capacity exhausted");
  // ServingSchedulerCore owns its request-local transition epoch and currently
  // admits each public request identity once with epoch one.
  request->handle = {submission.request_id, 1};
  request->request_control_index = cells->first;
  request->terminal_cell_index = cells->second;
  request->settlement_reservation =
      mailbox_->coordinator.try_acquire_settlement(
          request->handle.request_id.raw_id(), request->handle.request_epoch);
  if (!request->settlement_reservation)
    process_fatal_invariant("Gemma4Moe settlement reservation");
  auto &prepared_request = *request;
  preparation.staged_requests.push_back(std::move(request));
  prepared_request.prompt = std::move(submission.prompt);
  prepared_request.generation = std::move(submission.generation);
  prepared_request.sampler =
      RequestSamplerState(prepared_request.generation.basic_sampling);
  prepared_request.generated.reserve(
      prepared_request.generation.max_new_tokens);
  const auto cached = cached_token_capacity_requirement(
      prepared_request.prompt.size(),
      prepared_request.generation.max_new_tokens, kv_tokens_per_page());
  prepared_request.planned_kv_pages = cached.pages;
  const auto next_batch_kv_pages = checked::try_add(
      preparation.batch_kv_pages, prepared_request.planned_kv_pages);
  if (!next_batch_kv_pages)
    throw std::runtime_error("Gemma4Moe KV page plan overflows");
  preparation.batch_kv_pages = next_batch_kv_pages.value();
  std::vector<RequestPagedKvLayerConfig> layer_geometry;
  layer_geometry.reserve(model_->config().layer_count);
  for (std::size_t layer = 0; layer < model_->config().layer_count; ++layer) {
    const auto heads = static_cast<int>(model_->config().kv_heads(layer));
    const auto head =
        static_cast<int>(model_->config().attention_head_dimension(layer));
    layer_geometry.push_back({heads, head, head});
  }
  const auto physical_kv_width =
      static_cast<int>(model_->config().widest_kv_projection());
  RequestPagedKvConfig kv_config{{prepared_request.handle.request_id.raw_id()},
                                 static_cast<int>(model_->config().layer_count),
                                 static_cast<int>(kv_tokens_per_page()),
                                 1,
                                 physical_kv_width,
                                 physical_kv_width,
                                 KvPageResidencyTier::Cpu,
                                 KvPageBackingKind::CpuRam,
                                 std::move(layer_geometry)};
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    kv_config.residency = KvPageResidencyTier::Gpu;
    kv_config.backing = KvPageBackingKind::GpuMemory;
    const auto maximum_pages =
        gpu_kv_total_pages_ / limits_.max_active_requests;
    prepared_request.gpu_reservation =
        std::make_shared<VulkanKvRequestReservation>(
            gpu_kv_runtime_, kv_config, static_cast<int>(maximum_pages),
            *gpu_request_capacity_baseline_);
    prepared_request.paged = std::make_shared<RequestPagedKvState>(
        prepared_request.gpu_reservation, std::move(kv_config));
  } else
#endif
    prepared_request.paged = std::make_shared<RequestPagedKvState>(
        page_manager_, std::move(kv_config));
  const auto physical_page_tokens =
#ifdef VULFORMER_ENABLE_VULKAN
      gpu_kv_runtime_ ? kv_tokens_per_page() : 0;
#else
      std::size_t{0};
#endif
  const auto requirements = plan_gemma4_moe_service_request(
      *model_, *prepared_request.paged, prepared_request.prompt.size(),
      prepared_request.generation.max_new_tokens, prefill_chunk_tokens_,
      std::max<std::size_t>(4, limits_.worker_count), physical_page_tokens);
#ifdef VULFORMER_ENABLE_VULKAN
  std::size_t gpu_summary_bytes = 0;
  VulkanBufferAllocationRequirement gpu_summary_requirement;
  if (gpu_kv_runtime_) {
    gpu_summary_bytes = checked_multiply(
        requirements.maximum_attention_summary_float_elements, sizeof(float),
        "Gemma4Moe GPU summary byte count overflows");
    const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                       vk::BufferUsageFlagBits::eTransferDst |
                       vk::BufferUsageFlagBits::eTransferSrc;
    gpu_summary_requirement = gpu_kv_runtime_->buffer_allocation_requirement(
        gpu_summary_bytes, usage);
    const auto workspace_rows =
        std::min(prepared_request.prompt.size(), prefill_chunk_tokens_);
    const auto backend_requirements =
        vulkan_backend_->request_allocation_requirements(workspace_rows);
    prepared_request.gpu_reservation
        ->bind_complete_request_allocation_requirements(
            gpu_summary_bytes, gpu_summary_requirement, backend_requirements);
  }
#endif
  const auto cached_tokens = checked::try_narrow<int>(cached.tokens);
  if (!cached_tokens)
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Permanent,
        "Gemma4Moe cached-token capacity is not representable");
  const auto kv_reservation =
      prepared_request.paged->reserve_token_capacity(cached_tokens.value());
  if (!kv_reservation.ok) {
    if (kv_reservation.failure_reason ==
        KvPageReservationFailureReason::PermanentCapacityExceeded)
      throw ServiceCapacityRejection(
          ServiceCapacityCause::Permanent,
          "Gemma4Moe physical KV capacity exhausted");
    if (kv_reservation.failure_reason ==
        KvPageReservationFailureReason::TransientCapacityExceeded) {
      const auto available =
          checked::try_narrow<std::size_t>(kv_reservation.free_pages);
      if (!available)
        process_fatal_invariant("Gemma4Moe KV reservation availability");
      throw ServiceCapacityRejection(
          ServiceCapacityCause::Transient,
          service_capacity_diagnostic(
              "Gemma4Moe request batch", prepared_request.planned_kv_pages,
              available.value(),
              "currently available selected KV page/slot authority"));
    }
    throw std::runtime_error("Gemma4Moe pre-admission KV reservation failed: " +
                             kv_reservation.message);
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    const auto attention_status =
        prepared_request.gpu_reservation->reserve_attention_workspace(
            gpu_summary_bytes, gpu_summary_requirement);
    if (attention_status != VulkanRequestCapacityReservationStatus::Reserved) {
      record_capacity_rejection();
      throw ServiceCapacityRejection(
          attention_status == VulkanRequestCapacityReservationStatus::
                                  PermanentCapacityExceeded
              ? ServiceCapacityCause::Permanent
              : ServiceCapacityCause::Transient,
          "selected GPU heap cannot retain Gemma4Moe KV and attention "
          "workspace");
    }
  }
#endif
  if (requirements.provisional_float_capacity >
          limits_.max_provisional_float_elements ||
      requirements.maximum_gemm_roots > limits_.max_gemm_roots ||
      requirements.maximum_attention_roots > limits_.max_attention_roots ||
      requirements.routed_row_capacity > limits_.max_routed_rows ||
      (physical_batcher_config_ &&
       (requirements.expert_workspace_float_capacity >
            limits_.max_expert_workspace_float_elements ||
        requirements.physical_workspace_float_capacity >
            limits_.max_physical_workspace_float_elements)) ||
      requirements.continuation_capacity > limits_.max_m17_internal_ready ||
      requirements.completion_capacity > limits_.max_m17_completions ||
      requirements.group_capacity > limits_.max_m17_admitted_groups ||
      requirements.producer_capacity > limits_.max_m17_producers)
    throw ServiceCapacityRejection(ServiceCapacityCause::Permanent,
                                   "Gemma4Moe physical capacity exhausted");
  if (requirements.external_root_capacity >
          runtime_capacity.external_capacity ||
      requirements.continuation_capacity > runtime_capacity.internal_capacity ||
      requirements.completion_capacity > runtime_capacity.completion_capacity ||
      requirements.group_capacity > runtime_capacity.max_admitted_groups ||
      requirements.producer_capacity > runtime_capacity.producer_capacity)
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Permanent,
        "Gemma4Moe static runtime capacity exhausted");
  prepared_request.planned_provisional_floats =
      requirements.provisional_float_capacity;
  const auto add_bounded = [](std::size_t current, std::size_t added,
                              std::size_t limit) -> std::optional<std::size_t> {
    const auto total = checked::try_add(current, added);
    if (!total || total.value() > limit)
      return std::nullopt;
    return total.value();
  };
  const auto provisional =
      add_bounded(preparation.batch_provisional_floats,
                  prepared_request.planned_provisional_floats,
                  limits_.max_provisional_float_elements);
  if (!provisional)
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Permanent,
        "Gemma4Moe aggregate physical capacity exhausted");
  preparation.batch_provisional_floats = *provisional;
}

// Freeze handles and scheduler specifications after request preparation.
void Gemma4MoeMultiRequestService::finalize_submission_preparation(
    AdmissionPreparation &preparation) {
  preparation.handles.reserve(preparation.staged_requests.size());
  for (auto &request : preparation.staged_requests) {
    const auto identity = request->handle.request_id.raw_id();
    preparation.handles.push_back(request->handle);
    preparation.requests.emplace(identity, std::move(request));
  }
  preparation.scheduler_specs.reserve(preparation.handles.size());
  preparation.backend_admitted.reserve(preparation.handles.size());
  for (const auto &handle : preparation.handles) {
    const auto &request = *preparation.requests.at(handle.request_id.raw_id());
    preparation.scheduler_specs.push_back(
        {RequestId{handle.request_id.raw_id()},
         static_cast<int>(request.prompt.size()),
         static_cast<int>(request.generation.max_new_tokens - 1),
         static_cast<int>(model_->config().layer_count),
         model_->model_instance(), ServingUnitSequenceKind::CanonicalModel,
         ServingKvReleaseOwner::RequestState,
         ServingCompletionControl::ExternallyFinalized});
  }
  preparation.scheduler_batch.emplace(
      scheduler_->prepare_submit_batch(preparation.scheduler_specs));
}

// Admit every prepared request to the selected backend before publication.
void Gemma4MoeMultiRequestService::admit_prepared_backend_requests(
    AdmissionPreparation &preparation) {
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_) {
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
            "Gemma4Moe service capacity exhausted");
      } catch (const std::invalid_argument &) {
        throw std::invalid_argument("invalid Gemma4Moe service submission");
      }
      preparation.backend_admitted.push_back(handle);
      if (!generation_needs_full_logits(request.generation, /*step=*/1) &&
          generation_has_sampling_transforms(request.generation))
        vulkan_backend_->configure_request_sampling(
            handle.request_id, handle.request_epoch, request.sampler, {});
    }
  }
#else
  (void)preparation;
#endif
}

// Release all pre-publication ownership after a recoverable failure.
void Gemma4MoeMultiRequestService::release_unpublished_authority(
    AdmissionPreparation &preparation) noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_)
    for (const auto handle : preparation.backend_admitted)
      vulkan_backend_->release_request(handle.request_id, handle.request_epoch);
#endif
  const auto release_request = [&](std::unique_ptr<Request> &request) {
    if (!request)
      return;
    if (request->settlement_reservation)
      request->settlement_reservation->retire();
    mailbox_->abandon_public_cells(request->request_control_index,
                                   request->terminal_cell_index);
  };
  for (auto &request : preparation.staged_requests)
    release_request(request);
  for (auto &[_, request] : preparation.requests)
    release_request(request);
  // Keep Close gated until every unpublished request has released its KV.
  preparation.staged_requests.clear();
  preparation.requests.clear();
  for (auto &reservation : preparation.pending_reservations)
    if (reservation)
      reservation.abandon();
}

// Revalidate mutable coordinator capacity after fallible preparation.
void Gemma4MoeMultiRequestService::validate_prepared_admission(
    AdmissionPreparation &preparation) {
  // The admission gate excludes another submit. The retained pending right
  // prevents Close consumption throughout revalidation and final publication.
  struct AdmissionPrecommitContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    const std::map<std::uint64_t, std::unique_ptr<Request>> *prepared = nullptr;
    std::size_t batch_kv_pages = 0;
    std::size_t batch_provisional_floats = 0;
  } precommit{this, &preparation.requests, preparation.batch_kv_pages,
              preparation.batch_provisional_floats};
  MailboxState::CoordinatorCall precommit_call{
      [](void *opaque) {
        auto &context = *static_cast<AdmissionPrecommitContext *>(opaque);
        auto &service = *context.service;
        auto &mailbox = *service.mailbox_;
        const auto &prepared = *context.prepared;
        if (mailbox.lifecycle == Gemma4MoeMultiRequestLifecycle::Stopping ||
            mailbox.lifecycle == Gemma4MoeMultiRequestLifecycle::Stopped)
          throw std::runtime_error("Gemma4Moe service is stopped");
        if (service.requests_.size() >
                service.limits_.max_active_requests - prepared.size() ||
            mailbox.pending_admissions >
                service.limits_.max_pending_submissions - prepared.size()) {
          throw ServiceCapacityRejection(
              ServiceCapacityCause::Transient,
              "Gemma4Moe service capacity exhausted");
        }
        for (const auto &[identity, _] : prepared)
          if (service.requests_.count(identity))
            throw std::invalid_argument("invalid Gemma4Moe service submission");
        std::size_t owned_provisional_floats = 0;
        for (const auto &[_, request] : service.requests_) {
          if (request->result)
            continue;
          owned_provisional_floats += request->planned_provisional_floats;
        }
        const auto aggregate_fits = [](std::size_t current, std::size_t added,
                                       std::size_t limit) noexcept {
          return current <= limit && added <= limit - current;
        };
        if (!aggregate_fits(owned_provisional_floats,
                            context.batch_provisional_floats,
                            service.limits_.max_provisional_float_elements)) {
          throw ServiceCapacityRejection(
              ServiceCapacityCause::Transient,
              "Gemma4Moe aggregate physical capacity exhausted");
        }
        const auto total_kv_pages = service.kv_total_page_capacity();
        const auto available_kv_pages = service_available_capacity_or_terminate(
            service.planned_kv_pages_, total_kv_pages);
        if (context.batch_kv_pages > total_kv_pages ||
            context.batch_kv_pages > available_kv_pages) {
          const bool permanent = context.batch_kv_pages > total_kv_pages;
          throw ServiceCapacityRejection(
              permanent ? ServiceCapacityCause::Permanent
                        : ServiceCapacityCause::Transient,
              service_capacity_diagnostic(
                  "Gemma4Moe request batch", context.batch_kv_pages,
                  permanent ? total_kv_pages : available_kv_pages,
                  permanent
                      ? "empty selected KV page/slot authority"
                      : "currently available selected KV page/slot authority"));
        }
      },
      &precommit};
  mailbox_->run_pending_precommit(preparation.pending_reservations.front(),
                                  precommit_call);
}

// Publish one fully prepared batch through the no-fail coordinator boundary.
void Gemma4MoeMultiRequestService::publish_prepared_admission(
    AdmissionPreparation &preparation) {
  struct AdmissionContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    std::map<std::uint64_t, std::unique_ptr<Request>> *prepared = nullptr;
    std::vector<Gemma4MoeMultiRequestHandle> *handles = nullptr;
    std::optional<ServingPreparedRequestBatch> *scheduler_batch = nullptr;
    std::size_t batch_kv_pages = 0;
  } context{this, &preparation.requests, &preparation.handles,
            &preparation.scheduler_batch, preparation.batch_kv_pages};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<AdmissionContext *>(opaque);
        auto &service = *context.service;
        auto &mailbox = *service.mailbox_;
        auto &prepared = *context.prepared;
        if (mailbox.lifecycle == Gemma4MoeMultiRequestLifecycle::Stopping ||
            mailbox.lifecycle == Gemma4MoeMultiRequestLifecycle::Stopped ||
            service.requests_.size() >
                service.limits_.max_active_requests - prepared.size() ||
            mailbox.pending_admissions >
                service.limits_.max_pending_submissions - prepared.size())
          process_fatal_invariant("Gemma4Moe admission publication capacity");
        for (const auto &[identity, _] : prepared)
          if (service.requests_.count(identity))
            process_fatal_invariant("Gemma4Moe admission publication identity");
        const auto total_kv_pages = service.kv_total_page_capacity();
        const auto available_kv_pages = service_available_capacity_or_terminate(
            service.planned_kv_pages_, total_kv_pages);
        if (context.batch_kv_pages > total_kv_pages ||
            context.batch_kv_pages > available_kv_pages)
          process_fatal_invariant(
              "Gemma4Moe admission publication KV capacity");
        if (!context.scheduler_batch || !*context.scheduler_batch)
          process_fatal_invariant("Gemma4Moe scheduler admission preparation");
        // Detached scheduler nodes become visible in the same serialized
        // transaction as their service request owners. Construction-time
        // request capacity makes this commit allocation-free.
        service.scheduler_->commit_prepared_submit_batch(
            std::move(**context.scheduler_batch));
        for (auto &[_, request] : prepared) {
          auto &control =
              *mailbox.request_controls[request->request_control_index];
          auto &terminal =
              *mailbox.terminal_cells[request->terminal_cell_index];
          control.request_id.store(request->handle.request_id.raw_id(),
                                   std::memory_order_relaxed);
          control.request_epoch.store(request->handle.request_epoch,
                                      std::memory_order_relaxed);
          control.resume_generation.store(0, std::memory_order_relaxed);
          control.ingress.store(
              MailboxState::RequestControlCell::IngressState::Free,
              std::memory_order_relaxed);
          control.forwarding_completed_generation.store(
              0, std::memory_order_relaxed);
          control.forwarding_result = false;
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
        }
        const auto count = prepared.size();
        service.requests_.merge(prepared);
        if (!prepared.empty())
          process_fatal_invariant("Gemma4Moe admission ownership transfer");
        service.planned_kv_pages_ += context.batch_kv_pages;
        mailbox.pending_admissions += count;
        mailbox.pending_requests += count;
        service.counters_.admissions += count;
        mailbox.publish_local_ready();
      },
      &context};
  std::uint64_t sequence = 0;
  mailbox_->coordinator.publish_pending_batch(
      preparation.pending_reservations,
      {MailboxState::CoordinatorCall::execute, &call}, sequence);
  call.wait();
  preparation.mark_coordinator_owned();
}

// Create the fixed outbound executors while the lifecycle gate is held.
void Gemma4MoeMultiRequestService::ensure_mailbox_workers_started_locked() {
  if (mailbox_->workers_started)
    return;
  const auto count =
#ifdef VULFORMER_ENABLE_VULKAN
      vulkan_backend_ ? std::size_t{0} : std::size_t{1};
#else
      std::size_t{1};
#endif
  try {
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_)
      mailbox_->primary_source = runtime_->register_shared_runnable_source(
          limits_.max_active_requests,
          {this, [](void *opaque) noexcept {
             auto &service =
                 *static_cast<Gemma4MoeMultiRequestService *>(opaque);
             return service.worker_main(true);
           }});
#endif
    mailbox_->workers.reserve(count);
    for (std::size_t index = 0; index < count; ++index)
      mailbox_->workers.emplace_back([this] { worker_main(false); });
    if (test_logits_observation_enabled_.load(std::memory_order_acquire))
      mailbox_->observation_worker =
          std::thread([this] { observation_worker_main(); });
    mailbox_->cancellation_worker =
        std::thread([this] { cancellation_worker_main(); });
    mailbox_->workers_started = true;
  } catch (...) {
    mailbox_->primary_work.close();
    mailbox_->observation_work.close();
    mailbox_->cancellation_work.close();
    for (auto &worker : mailbox_->workers)
      if (worker.joinable())
        worker.join();
    if (mailbox_->primary_source)
      mailbox_->primary_source.release();
    if (mailbox_->observation_worker.joinable())
      mailbox_->observation_worker.join();
    if (mailbox_->cancellation_worker.joinable())
      mailbox_->cancellation_worker.join();
    mailbox_->workers.clear();
    throw;
  }
}

void Gemma4MoeMultiRequestService::start() {
  std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
  if (mailbox_->coordinator.close_requested() ||
      mailbox_->coordinator.stopped())
    throw std::runtime_error("Gemma4Moe service cannot start");
  ensure_mailbox_workers_started_locked();
  struct StartContext {
    MailboxState *mailbox = nullptr;
  } context{mailbox_.get()};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &mailbox = *static_cast<StartContext *>(opaque)->mailbox;
        if (mailbox.lifecycle == Gemma4MoeMultiRequestLifecycle::Stopping ||
            mailbox.lifecycle == Gemma4MoeMultiRequestLifecycle::Stopped)
          throw std::runtime_error("Gemma4Moe service cannot start");
        mailbox.lifecycle = Gemma4MoeMultiRequestLifecycle::Running;
        mailbox.publish_local_ready();
      },
      &context};
  mailbox_->run_start(call);
}

Gemma4MoeMultiRequestService::Request *
Gemma4MoeMultiRequestService::find_locked(Gemma4MoeMultiRequestHandle handle) {
  const auto it = requests_.find(handle.request_id.raw_id());
  if (it == requests_.end() ||
      it->second->handle.request_epoch != handle.request_epoch)
    return nullptr;
  return it->second.get();
}

// Resolve request authority only inside the coordinator's serialized domain.
Gemma4MoeMultiRequestService::Request &
Gemma4MoeMultiRequestService::require_coordinator_request(
    std::uint64_t identity, const char *phase,
    vulformer::SourceLocation location) noexcept {
  return const_cast<Request &>(std::as_const(*this).require_coordinator_request(
      identity, phase, location));
}

const Gemma4MoeMultiRequestService::Request &
Gemma4MoeMultiRequestService::require_coordinator_request(
    std::uint64_t identity, const char *phase,
    vulformer::SourceLocation location) const noexcept {
  const auto it = requests_.find(identity);
  if (it == requests_.end() || !it->second)
    process_fatal_invariant(phase, location);
  return *it->second;
}

bool Gemma4MoeMultiRequestService::cancel(Gemma4MoeMultiRequestHandle handle) {
  return mailbox_->publish_cancellation(handle);
}

void Gemma4MoeMultiRequestService::release_kv(Request &request) noexcept {
  try {
    if (!request.paged)
      return;
    const auto pages = request.paged->reserved_page_count();
    if (pages)
      ++counters_.kv_release_events;
    request.paged->discard();
    request.paged.reset();
#ifdef VULFORMER_ENABLE_VULKAN
    if (scheduler_slot_reservations_)
      (void)scheduler_slot_reservations_->release_tokens_if_reserved(
          RequestId{request.handle.request_id.raw_id()});
    request.gpu_reservation.reset();
#endif
    if (request.planned_kv_pages > planned_kv_pages_)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    planned_kv_pages_ -= request.planned_kv_pages;
    request.planned_kv_pages = 0;
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_) {
      vulkan_route_targets_->unbind(request.vulkan_submission, &request);
      vulkan_backend_->release_request(request.handle.request_id,
                                       request.handle.request_epoch);
      request.vulkan_submission = {};
    }
#endif
  } catch (...) {
    process_fatal_invariant("Gemma4Moe KV release");
  }
}

void Gemma4MoeMultiRequestService::finish_cancelled(Request &request) noexcept {
  try {
    // Both unlocked execution forms borrow request-local authority until
    // settlement. Their owners must return it before terminal cleanup.
    if (request.planning_in_flight || request.compiled_decode_in_flight)
      process_fatal_invariant(
          "Gemma4 MoE cancellation during active execution");
#ifdef VULFORMER_ENABLE_VULKAN
    if (request.cancellation_forwarding)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
#endif
    coordinator_retire_active(request);
    if (!request.scheduler_submitted) {
      if (!mailbox_->pending_admissions)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      --mailbox_->pending_admissions;
    }
    if (request.progress_blocked) {
      request.progress_blocked = false;
      if (!blocked_progress_)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      request.operation.reset();
    }
    const auto scheduler_id = RequestId{request.handle.request_id.raw_id()};
    if (scheduler_ && scheduler_->has_active_request(scheduler_id) &&
        !scheduler_->cancel(scheduler_id))
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    // Destroying an uncommitted step plan discards its candidate KV
    // transaction. Release the request KV owner first so cancellation records
    // the one authoritative release even when that transaction is still live.
    request.operation.reset();
    request.unit.reset();
    request.runtime.reset();
    release_kv(request);
    request.scheduler_plan.reset();
    request.plan.reset();
    request.planned_provisional_floats = 0;
    request.result = Gemma4MoeMultiRequestResult{
        request.handle, request.prompt.size(), std::move(request.generated),
        GreedyGenerationStopReason::MaximumNewTokens, true};
    request.phase = Gemma4MoeMultiRequestPhase::Cancelled;
    ++counters_.cancelled;
    prepare_terminal(request);
  } catch (...) {
    process_fatal_invariant("Gemma4Moe cancellation settlement");
  }
}

void Gemma4MoeMultiRequestService::prepare_terminal(Request &request) noexcept {
  if (!request.result || request.external_stage != Request::ExternalStage::None)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  coordinator_publish_terminal_ingress(request);
  request.external_stage =
      mailbox_->completion_callback.load(std::memory_order_acquire)
          ? Request::ExternalStage::CompletionReady
          : Request::ExternalStage::TerminalReady;
  coordinator_arm_stage(request);
}

// The ingress cell, rather than coordinator event order, is the cancellation
// linearization authority. Every coordinator phase calls this immediately
// before authorizing further logical work or publishing a worker outcome.
bool Gemma4MoeMultiRequestService::coordinator_observe_cancellation(
    Request &request) noexcept {
  if (request.request_control_index >= mailbox_->request_controls.size())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  const auto state =
      mailbox_->request_controls[request.request_control_index]->ingress.load(
          std::memory_order_acquire);
  if (state ==
      MailboxState::RequestControlCell::IngressState::CancellationRequested)
    request.cancellation_requested = true;
  else if (state != MailboxState::RequestControlCell::IngressState::Live &&
           state != MailboxState::RequestControlCell::IngressState::Terminal)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  return request.cancellation_requested;
}

// Terminal publication competes with cancel in the same atomic cell. A normal
// result must have claimed Terminal before token/result construction; a
// cancelled result consumes the already-published cancellation intent here.
void Gemma4MoeMultiRequestService::coordinator_publish_terminal_ingress(
    Request &request) noexcept {
  auto &cell = *mailbox_->request_controls[request.request_control_index];
  if (request.result->cancelled) {
    auto expected =
        MailboxState::RequestControlCell::IngressState::CancellationRequested;
    if (!cell.ingress.compare_exchange_strong(
            expected, MailboxState::RequestControlCell::IngressState::Terminal,
            std::memory_order_acq_rel, std::memory_order_acquire))
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    return;
  }
  if (cell.ingress.load(std::memory_order_acquire) !=
      MailboxState::RequestControlCell::IngressState::Terminal)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
}

void Gemma4MoeMultiRequestService::publish_terminal(Request &request) noexcept {
  if (!request.result ||
      request.external_stage != Request::ExternalStage::TerminalReady ||
      request.terminal_cell_index >= mailbox_->terminal_cells.size())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  mailbox_->publish_terminal_result(request.terminal_cell_index, request.handle,
                                    request.result);
  {
    std::lock_guard lock(mailbox_->registry_mutex);
    auto &control = *mailbox_->request_controls[request.request_control_index];
    if (control.ingress.load(std::memory_order_acquire) !=
            MailboxState::RequestControlCell::IngressState::Terminal ||
        control.request_id.load(std::memory_order_relaxed) !=
            request.handle.request_id.raw_id() ||
        control.request_epoch.load(std::memory_order_relaxed) !=
            request.handle.request_epoch)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    control.ingress.store(MailboxState::RequestControlCell::IngressState::Free,
                          std::memory_order_release);
  }
  request.external_stage = Request::ExternalStage::None;
  request.detach_ready = true;
}

void Gemma4MoeMultiRequestService::execute_one(std::uint64_t identity) {
  (void)identity;
#ifdef VULFORMER_ENABLE_VULKAN
  if (auto claim = claim_deferred_vulkan_round()) {
    settle_deferred_vulkan_round(
        execute_deferred_vulkan_round(std::move(*claim)));
    return;
  }
#endif
  auto claim = claim_physical_round();
  if (!claim)
    return;
  auto outcome = execute_physical_round(std::move(*claim));
#ifdef VULFORMER_ENABLE_VULKAN
  if (outcome.storage->metrics.vulkan_attention_deferred) {
    retain_deferred_vulkan_round(std::move(outcome));
    return;
  }
#endif
  settle_physical_round(std::move(outcome));
}

std::optional<Gemma4MoeMultiRequestService::PhysicalRoundClaim>
Gemma4MoeMultiRequestService::claim_physical_round() {
  // The direct phase companion performs the same external planning step as a
  // primary worker before asking the coordinator for a physical round.
  for (;;) {
    struct PlanningContext {
      Gemma4MoeMultiRequestService *service = nullptr;
      std::optional<PlanningClaim> result;
    } planning{this};
    MailboxState::CoordinatorCall planning_call{
        [](void *opaque) {
          auto &context = *static_cast<PlanningContext *>(opaque);
          auto result = context.service->claim_planning_coordinator();
          if (result)
            context.result.emplace(std::move(*result));
        },
        &planning};
    mailbox_->run_snapshot(planning_call);
    if (!planning.result)
      break;
    settle_planning(execute_planning(std::move(*planning.result)));
  }
  struct ClaimContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    std::optional<PhysicalRoundClaim> result;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<ClaimContext *>(opaque);
        auto result = context.service->claim_physical_round_coordinator();
        if (result)
          context.result.emplace(std::move(*result));
      },
      &context};
  mailbox_->run_snapshot(call);
  return std::move(context.result);
}

std::optional<Gemma4MoeMultiRequestService::PlanningClaim>
Gemma4MoeMultiRequestService::claim_planning_coordinator() {
#ifdef VULFORMER_ENABLE_VULKAN
  if (direct_compiled_decode_probe_priority_ ||
      direct_compiled_decode_probe_waiting_)
    return std::nullopt;
#endif
  while (scheduler_->cpu_runnable_queue_size() <
         static_cast<int>(limits_.max_ready_work)) {
    ServingUnitStartPollResult polled;
#ifdef VULFORMER_ENABLE_VULKAN
    if (!staged_unit_starts_.empty()) {
      polled.status = ServingSchedulerPollStatus::UnitStartReady;
      polled.unit_start = staged_unit_starts_.front();
      staged_unit_starts_.erase(staged_unit_starts_.begin());
    } else
#endif
      polled = scheduler_->poll_next_unit_start();
    if (polled.status != ServingSchedulerPollStatus::UnitStartReady)
      return std::nullopt;
    auto &request = require_coordinator_request(
        polled.unit_start->request.value,
        "Gemma4Moe scheduler-poll request authority");
    if (request.result || request.planning_in_flight || request.operation ||
        request.unit || (bool(request.plan) != bool(request.runtime)))
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    if (coordinator_observe_cancellation(request)) {
      finish_cancelled(request);
      continue;
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_ &&
        polled.unit_start->job_kind == ServingJobKind::DecodeStep &&
        request.direct_probe_miss_token !=
            polled.unit_start->logical_token_begin) {
      request.direct_probe_miss_token =
          polled.unit_start->logical_token_begin;
      request.direct_probe_miss_reason =
          vulkan_backend_->has_compiled_decode_program()
              ? CompiledDecodeProbeMissReason::OrdinaryPlanningBeforeProbe
              : CompiledDecodeProbeMissReason::NoCompiledProgram;
      request.direct_probe_attempted = false;
      request.direct_probe_expected_members = 0;
      request.direct_probe_ready_members = 0;
    }
#endif
    coordinator_begin_execution(request);
    request.unit = *polled.unit_start;
    if (request.plan)
      process_fatal_invariant(
          "Gemma4Moe prepared unit escaped direct publication");
    request.plan_prefill =
        request.unit->job_kind == ServingJobKind::PrefillChunk;
    request.phase = request.plan_prefill ? Gemma4MoeMultiRequestPhase::Prefill
                                         : Gemma4MoeMultiRequestPhase::Decode;
    std::span<const std::int64_t> prompt_tokens;
    std::int64_t decode_token = 0;
    if (request.plan_prefill) {
      const auto begin =
          static_cast<std::size_t>(request.unit->logical_token_begin);
      const auto count = static_cast<std::size_t>(request.unit->token_count);
      if (begin > request.prompt.size() ||
          count > request.prompt.size() - begin)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      prompt_tokens =
          std::span<const std::int64_t>(request.prompt).subspan(begin, count);
    } else {
      if (!request.decode_token)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      decode_token = *request.decode_token;
    }
    if (!request.settlement_reservation)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    request.planning_in_flight = true;
    ++mailbox_->planning_requests;
    active_service_phases_ =
        checked_add(active_service_phases_, std::size_t{1},
                    "Gemma4Moe active service phases overflow");
    return PlanningClaim{request.handle,
                         *request.unit,
                         prompt_tokens,
                         decode_token,
                         request.plan_prefill,
                         request.planned_provisional_floats,
                         model_,
                         cpu_model_,
                         request.paged,
#ifdef VULFORMER_ENABLE_VULKAN
                         request.gpu_reservation,
#endif
                         &*request.settlement_reservation};
  }
  return std::nullopt;
}

#ifdef VULFORMER_ENABLE_VULKAN
// Probe only at a clean provider boundary. Failed probes retain every polled
// scheduler unit for ordinary planning, so the experimental route never
// changes request availability or fallback order.
std::optional<Gemma4MoeMultiRequestService::DirectCompiledDecodeClaim>
Gemma4MoeMultiRequestService::claim_direct_compiled_decode_coordinator() {
  ExecutionDiagnosticTimingScope claim_timing(
      ExecutionDiagnosticStage::SchedulerClaim);
  // Probe scheduler-visible unit starts directly. The scheduler's coarse
  // ready-operation hint is also true for the complete unplanned cohort this
  // route needs to claim; using it as a precondition would force every c24
  // token through semantic planning before this exact probe could run.
  if (!vulkan_backend_ || active_service_phases_ ||
      mailbox_->planning_requests ||
      (!staged_unit_starts_.empty() && !direct_compiled_decode_probe_waiting_ &&
       !direct_compiled_decode_probe_priority_))
    return std::nullopt;

  // Deferred ordinary cohorts can retain descriptors after their worker phase
  // has ended. A speculative warm probe must respect that owner's occupancy.
  auto acquired = mailbox_->try_acquire_physical_storage();
  if (!acquired)
    return std::nullopt;
  auto [storage_index, storage] = *acquired;
  direct_compiled_decode_probe_waiting_ = false;
  const auto selection = claim_compiled_decode_batch(
      *vulkan_backend_, *scheduler_, staged_unit_starts_,
      storage->direct_decode, storage->reservations,
      [&](std::uint64_t id) -> Request * {
        const auto found = requests_.find(id);
        return found == requests_.end() ? nullptr : found->second.get();
      },
      [](Request &request) -> Request & { return request; },
      [](const Request &request) -> const Gemma4MoeMultiRequestHandle & {
        return request.handle;
      },
      [](const Request &request) -> const Gemma4MoeMultiRequestGeneration & {
        return request.generation;
      },
      [](const Request &request) -> const std::shared_ptr<RequestPagedKvState> & {
        return request.paged;
      },
      [&](Request &request) {
        return coordinator_observe_cancellation(request);
      },
      [](Request &, const ServingUnitStart &) { return true; },
      [&](Request &request) {
        coordinator_begin_execution(request);
        request.phase = Gemma4MoeMultiRequestPhase::Executing;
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
      },
      true);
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
  for (auto &member : storage->direct_decode.members) {
    // Explicit conformance capture is a full-row consumer, just like an
    // ordinary observer. It must retain its existing CPU publication path.
    member.host_sampling = member.host_sampling ||
        test_logits_observation_enabled_.load(std::memory_order_acquire);
    auto &request = require_coordinator_request(
        member.unit.request.value, "Gemma4Moe sampling draw authority");
    prepare_gpu_sampling_draw(request, member.unit.logical_token_begin);
  }
  if (const bool trace = execution_diagnostic_kv_trace_enabled(); trace)
    for (const auto &member : storage->direct_decode.members) {
      auto &request = require_coordinator_request(
          member.unit.request.value, "Gemma4Moe direct decode route trace");
      if (!request.decode_route_trace.changed(
              DecodeRouteTrace::Route::FastWholeToken))
        continue;
      emit_diagnostic_printf(
                   "FAST route: selected=FAST mechanism=whole_token "
                   "request=%llu epoch=%llu token=%d members=%zu\n",
                   static_cast<unsigned long long>(member.unit.request.value),
                   static_cast<unsigned long long>(member.unit.request_epoch),
                   member.unit.logical_token_begin,
                   storage->direct_decode.members.size());
    }

  active_service_phases_ =
      checked_add(active_service_phases_, std::size_t{1},
                  "Gemma4Moe direct-decode service phase overflows");
  return DirectCompiledDecodeClaim{storage_index, storage, vulkan_backend_,
                                   PagedServicePhaseAuthority{}};
}
#endif

Gemma4MoeMultiRequestService::PlanningOutcome
Gemma4MoeMultiRequestService::execute_planning(PlanningClaim claim) {
  claim.authority.consume();
  // This optional test interlock runs outside coordinator ownership so a
  // separate ready Vulkan claim can prove progress during unlocked planning.
  if (const auto hook = test_planning_hook_.load(std::memory_order_acquire))
    hook(test_planning_hook_context_.load(std::memory_order_relaxed));
  if (!claim.model || !claim.paged || !claim.reservation ||
      !claim.handle.request_id.is_valid() ||
      claim.unit.request.value != claim.handle.request_id.raw_id() ||
      claim.unit.request_epoch != claim.handle.request_epoch)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  std::vector<std::int64_t> tokens;
  if (claim.prefill) {
    if (claim.prompt_tokens.empty() ||
        claim.prompt_tokens.size() !=
            static_cast<std::size_t>(claim.unit.token_count))
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    tokens.assign(claim.prompt_tokens.begin(), claim.prompt_tokens.end());
  } else {
    if (!claim.prompt_tokens.empty() || claim.unit.token_count != 1)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    tokens.push_back(claim.decode_token);
  }
  auto plan = std::make_shared<Gemma4MoeStepPlan>(
      claim.model, claim.paged, claim.handle.request_id, std::move(tokens),
      claim.tensor_arena_float_capacity, Gemma4MoeRoutingTraceObserver{}
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      std::move(claim.gpu_reservation), vulkan_backend_
#endif
      ,
      std::move(claim.cpu_model));
  auto runtime = plan->take_request_progression();
  plan->begin_step();
  auto pending = plan->semantic_program().prepare_first_operations(*runtime);
  auto storage = ServingPreparedCpuRequestPlan::reserve_storage(pending.size());
  return {claim.handle,       claim.unit,         claim.prefill,
          std::move(plan),    std::move(runtime), std::move(pending),
          std::move(storage), claim.reservation};
}

void Gemma4MoeMultiRequestService::settle_planning(PlanningOutcome outcome) {
  struct SettlementContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    PlanningOutcome outcome;
  } context{this, std::move(outcome)};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<SettlementContext *>(opaque);
        context.service->settle_planning_coordinator(
            std::move(context.outcome));
      },
      &context};
  if (!context.outcome.reservation)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  mailbox_->run_settlement(*context.outcome.reservation, call);
}

void Gemma4MoeMultiRequestService::settle_planning_coordinator(
    PlanningOutcome outcome) noexcept {
  outcome.authority.consume();
  auto *request = find_locked(outcome.handle);
  if (!request || !request->planning_in_flight || !request->unit ||
      request->unit->job != outcome.unit.job ||
      request->unit->request != outcome.unit.request ||
      request->unit->request_epoch != outcome.unit.request_epoch ||
      request->unit->unit_identity != outcome.unit.unit_identity ||
      request->plan_prefill != outcome.prefill ||
      !request->settlement_reservation ||
      outcome.reservation != &*request->settlement_reservation ||
      !outcome.plan || !outcome.runtime || request->plan || request->runtime ||
      request->operation)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  request->planning_in_flight = false;
  if (!mailbox_->planning_requests)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  --mailbox_->planning_requests;
  if (!active_service_phases_)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  --active_service_phases_;
  if (coordinator_observe_cancellation(*request)) {
    finish_cancelled(*request);
    return;
  }
  request->plan = std::move(outcome.plan);
  request->runtime = std::move(outcome.runtime);
  request->scheduler_plan.emplace(scheduler_->prepare_started_cpu_request_plan(
      *request->unit, outcome.pending_operations,
      std::move(outcome.scheduler_plan_storage)));
  publish_prepared_semantic_unit(*request);
  ++counters_.kv_reservation_events;
  counters_.kv_peak_reserved_pages = std::max<std::uint64_t>(
      counters_.kv_peak_reserved_pages, kv_used_page_count());
}

void Gemma4MoeMultiRequestService::publish_prepared_semantic_unit(
    Request &request) noexcept {
  if (!request.plan || !request.runtime || !request.scheduler_plan ||
      request.operation)
    process_fatal_invariant("Gemma4Moe prepared publication state");
  const auto claimed = publish_prepared_semantic_evaluation_unit(
      request.plan->semantic_program(), *request.runtime, *scheduler_,
      *request.scheduler_plan, request.unit);
  request.unit = *claimed.unit;
  request.operation = *claimed.operation;
  request.phase = Gemma4MoeMultiRequestPhase::Executing;
  ++counters_.model_coroutine_units;
}

std::optional<Gemma4MoeMultiRequestService::PhysicalRoundClaim>
Gemma4MoeMultiRequestService::claim_physical_round_coordinator(
    PhysicalRoundCompleteness completeness) {
  bool needs_producer = false;
  std::function<void()> admitted_work_hook;
  for (auto &[_, owned] : requests_) {
    auto &request = *owned;
    // The unlocked planner still borrows this request until settlement.
    if (request.result || request.scheduler_submitted ||
        request.planning_in_flight)
      continue;
    if (coordinator_observe_cancellation(request)) {
      finish_cancelled(request);
      continue;
    }
    if (!mailbox_->pending_admissions)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    --mailbox_->pending_admissions;
    request.scheduler_submitted = true;
  }
  for (auto &[_, owned] : requests_) {
    auto &request = *owned;
    if (!request.result && request.scheduler_submitted &&
        !request.planning_in_flight && !request.compiled_decode_in_flight &&
        !request.plan && coordinator_observe_cancellation(request))
      finish_cancelled(request);
  }
  if (!scheduler_->next_cpu_ready_operation())
    return std::nullopt;
  test_only_trace_coordinator_event(
      Gemma4MoeCoordinatorTestEvent::SchedulerPoll);
  auto [storage_index, storage] = mailbox_->acquire_physical_storage();
  // Keep every origin cohort within its later post-attention resume width;
  // routed expert capacity may be larger and cannot authorize that resume.
  const ServingDeviceRoundLimits round_limits{
      static_cast<int>(
          std::min(limits_.max_ready_work, limits_.max_batch_members)),
      static_cast<int>(
          std::min(limits_.max_packed_rows, limits_.max_routed_rows))};
  // A pending plan may add a compatible member; detach only a cohort whose
  // member or row limit makes its existing membership immutable.
  const auto round_status =
      completeness == PhysicalRoundCompleteness::SaturatedOnly
          ? scheduler_->poll_saturated_stage_maximal_cpu_round_into(
                round_limits, storage->scheduler_round)
          : scheduler_->poll_next_cpu_round_into(round_limits,
                                                 storage->scheduler_round);
  if (completeness == PhysicalRoundCompleteness::SaturatedOnly &&
      round_status == ServingDeviceRoundPollStatus::NoReadyWork) {
    mailbox_->release_physical_storage(storage_index, storage);
    return std::nullopt;
  }
  if (round_status != ServingDeviceRoundPollStatus::RoundReady)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  if (storage->scheduler_round.members.size() > storage->members.capacity() ||
      storage->scheduler_round.members.size() >
          storage->reservations.capacity())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  for (const auto &member : storage->scheduler_round.members) {
    auto &request = require_coordinator_request(
        member.operation.request.value,
        "Gemma4Moe physical-claim request authority");
    const auto pending = request.runtime->get_pending_operation();
    Gemma4MoePhysicalMember physical{
        member.operation,
        std::get<Gemma4MoeUnitRequest>(pending.payload).prepared};
#ifdef VULFORMER_ENABLE_VULKAN
    const bool final_sampling =
        !request.plan_prefill ||
        (request.prompt_offset < request.prompt.size() &&
         request.prompt.size() - request.prompt_offset ==
             static_cast<std::size_t>(member.operation.token_count));
    physical.sampling_row_only =
        !test_logits_observation_enabled_.load(std::memory_order_acquire);
    physical.gpu_greedy_selection = vulkan_backend_ && final_sampling &&
        !generation_needs_full_logits(request.generation, request.generated.size()) &&
        !test_logits_observation_enabled_.load(std::memory_order_acquire);
    if (vulkan_backend_ && final_sampling &&
        member.operation.unit_identity.unit_index == 1)
      prepare_gpu_sampling_draw(request, member.operation.logical_token_begin);
    if (vulkan_backend_ && vulkan_backend_->constrained_decode_enabled() &&
        member.operation.unit_identity.unit_index == 1) {
      physical.evaluation_units = request.plan->prepared_units();
      physical.evaluation_operations =
          request.scheduler_plan->planned_operations();
    }
#endif
    storage->members.push_back(std::move(physical));
    if (!request.settlement_reservation)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    storage->reservations.push_back(&*request.settlement_reservation);
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_) {
    if (storage->members.size() > storage->provider_submissions.capacity())
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    for (const auto &member : storage->members) {
      const auto &request = require_coordinator_request(
          member.serving_operation.request.value,
          "Gemma4Moe provider-submission request authority");
      if (!request.vulkan_submission.is_valid())
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      storage->provider_submissions.push_back(request.vulkan_submission);
    }
  }
#endif
  needs_producer =
      storage->members.front().serving_operation.unit_identity.unit_index != 0
#ifdef VULFORMER_ENABLE_VULKAN
      && !vulkan_backend_
#endif
      ;
  admitted_work_hook = std::move(test_admitted_work_hook_);
  active_service_phases_ =
      checked_add(active_service_phases_, std::size_t{1},
                  "Gemma4Moe active service phases overflow");
  return PhysicalRoundClaim{storage_index,
                            storage,
                            needs_producer,
                            std::move(admitted_work_hook),
                            model_,
                            runtime_
#ifdef VULFORMER_ENABLE_VULKAN
                            ,
                            vulkan_backend_
#endif
  };
}

Gemma4MoeMultiRequestService::PhysicalRoundOutcome
Gemma4MoeMultiRequestService::execute_physical_round(PhysicalRoundClaim claim) {
  // The ordinary round owns one producer and its scratch until all consumers
  // settle. Retained GPU callbacks use their separate, longer-lived owners.
  std::unique_ptr<CpuPhysicalBatcher> physical_batcher;
  if (claim.needs_producer) {
    physical_batcher = std::make_unique<CpuPhysicalBatcher>(
        physical_batcher_config_.value(), claim.runtime->create_producer(),
        CpuPhysicalBatcherSnapshotObserver{
            this,
            &Gemma4MoeMultiRequestService::publish_physical_batcher_snapshot});
  }
  auto outcome = execute_physical_round_with_resources(
      std::move(claim),
      physical_batcher ? physical_batcher->execution_producer() : nullptr,
      physical_batcher.get());
  physical_batcher.reset();
  return outcome;
}

// Return one claimed CPU round through its retained settlement reservations
// when Close interrupts producer-capacity acquisition before execution.
Gemma4MoeMultiRequestService::PhysicalRoundOutcome
Gemma4MoeMultiRequestService::cancel_physical_round_before_execution(
    PhysicalRoundClaim claim) noexcept {
  claim.authority.consume();
  if (!claim.needs_producer || !claim.storage || !claim.storage->checked_out ||
      claim.storage->members.empty() ||
      claim.storage->members.size() != claim.storage->reservations.size() ||
      !mailbox_->cpu_producer_stop.stop_requested())
    process_fatal_invariant("Gemma4Moe interrupted physical claim");
  PhysicalRoundObservation observation;
  observation.metrics = &claim.storage->metrics;
  observation.cancelled_before_execution = true;
  return {claim.storage_index, claim.storage, std::move(observation),
          std::move(claim.model)
#ifdef VULFORMER_ENABLE_VULKAN
              ,
          std::move(claim.vulkan_backend)
#endif
  };
}

Gemma4MoeMultiRequestService::PhysicalRoundOutcome
Gemma4MoeMultiRequestService::execute_physical_round_with_resources(
    PhysicalRoundClaim claim, CpuExecutionProducer *producer,
    CpuPhysicalBatcher *physical_batcher) {
  claim.authority.consume();
  if (!claim.storage || !claim.storage->checked_out ||
      claim.storage->members.empty() ||
      claim.storage->members.size() != claim.storage->reservations.size())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  PhysicalRoundObservation observation;
  observation.metrics = &claim.storage->metrics;
  {
    std::unique_lock gate_lock(test_mutex_);
    if (std::exchange(test_hold_before_admission_, false)) {
      test_before_admission_entered_ = true;
      test_condition_.notify_all();
      test_condition_.wait(gate_lock,
                           [&] { return test_before_admission_released_; });
    }
  }
  {
    std::unique_lock gate_lock(test_mutex_);
    if (claim.needs_producer && std::exchange(test_hold_work_, false)) {
      test_work_entered_ = true;
      test_condition_.notify_all();
      test_condition_.wait(gate_lock, [&] { return test_work_released_; });
    }
  }
  if (claim.admitted_work_hook)
    claim.admitted_work_hook();
  Gemma4MoePhysicalExecutionContext context{physical_ready_,
                                            physical_batcher,
                                            execution_model_identity_,
                                            limits_.max_batch_members,
                                            limits_.max_routed_rows,
                                            limits_.max_gemm_roots,
                                            {},
                                            nullptr
#ifdef VULFORMER_ENABLE_VULKAN
                                            ,
                                            claim.vulkan_backend.get(),
                                            claim.runtime
#endif
  };
  std::unique_lock conformance_lock(test_mutex_, std::defer_lock);
  if (test_conformance_capture_enabled_) {
    conformance_lock.lock();
    context.test_expert_claim_capture = &test_expert_claim_capture_;
  }
  execute_gemma4_moe_unit_round(claim.needs_producer ? producer : nullptr,
                                next_group_identity_, claim.storage->members,
                                context, claim.storage->metrics,
                                claim.storage->results);
#ifdef VULFORMER_ENABLE_VULKAN
  if (claim.vulkan_backend) {
    const auto backend = claim.vulkan_backend->snapshot();
    observation.vulkan_selector_rounds = backend.selector_rounds;
    observation.vulkan_selector_multi_member_rounds =
        backend.selector_multi_member_rounds;
    observation.committed_page_h2d_operations =
        backend.committed_page_h2d_operations;
    observation.committed_page_h2d_bytes = backend.committed_page_h2d_bytes;
  }
#endif
  return {claim.storage_index, claim.storage, std::move(observation),
          std::move(claim.model)
#ifdef VULFORMER_ENABLE_VULKAN
              ,
          std::move(claim.vulkan_backend)
#endif
  };
}

#ifdef VULFORMER_ENABLE_VULKAN
Gemma4MoeMultiRequestService::DirectCompiledDecodeOutcome
Gemma4MoeMultiRequestService::execute_direct_compiled_decode(
    DirectCompiledDecodeClaim claim) {
  claim.authority.consume();
  if (!claim.storage || !claim.storage->checked_out || !claim.backend ||
      claim.storage->direct_decode.members.empty() ||
      claim.storage->direct_decode.members.size() !=
          claim.storage->reservations.size())
    process_fatal_invariant("Gemma4Moe direct-decode execution claim");
  auto &storage = *claim.storage;
  auto result = storage.direct_decode.execute(*claim.backend);
  return {claim.storage_index, claim.storage, std::move(result),
          PagedServicePhaseAuthority{}};
}

std::optional<Gemma4MoeMultiRequestService::DirectCompiledDecodeClaim>
Gemma4MoeMultiRequestService::settle_direct_compiled_decode(
    DirectCompiledDecodeOutcome outcome) {
  ExecutionDiagnosticTimingScope settlement_timing(
      ExecutionDiagnosticStage::ResultSettlement);
  struct SettlementContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    DirectCompiledDecodeOutcome outcome;
    std::optional<DirectCompiledDecodeClaim> continuation;
  } context{this, std::move(outcome)};
  if (!context.outcome.storage)
    process_fatal_invariant("Gemma4Moe direct-decode settlement");
  MailboxState::CoordinatorCall settlement{
      [](void *opaque) {
        auto &context = *static_cast<SettlementContext *>(opaque);
        context.service->settle_direct_compiled_decode_coordinator(
            std::move(context.outcome));
        if (context.service->mailbox_->lifecycle ==
            Gemma4MoeMultiRequestLifecycle::Running)
          if (auto continuation =
                  context.service->claim_direct_compiled_decode_coordinator())
            context.continuation.emplace(std::move(*continuation));
      },
      &context};
  mailbox_->run_settlement_batch(context.outcome.storage->reservations,
                                 settlement);
  return std::move(context.continuation);
}

void Gemma4MoeMultiRequestService::settle_direct_compiled_decode_coordinator(
    DirectCompiledDecodeOutcome outcome) {
  outcome.authority.consume();
  if (!outcome.storage || !outcome.storage->checked_out)
    process_fatal_invariant("Gemma4Moe direct-decode outcome");
  // Physical completion is provider-owned; only its exact neutral receipt
  // crosses into request/KV settlement, before cancellation or publication.
  if (!outcome.result.has_exact_completion())
    process_fatal_invariant("Gemma4Moe direct-decode completion association");
  auto &storage = *outcome.storage;
  const auto count = storage.direct_decode.members.size();
  if (count == 0 || storage.direct_decode.transactions.size() != count ||
      storage.direct_decode.publications.size() != count ||
      outcome.result.tokens.size() != count ||
      outcome.result.host_logits.size() != count)
    process_fatal_invariant("Gemma4Moe direct-decode result count");
  ++counters_.vulkan_direct_compiled_decode_rounds;
  for (std::size_t index = 0; index < count; ++index) {
    const auto &member = storage.direct_decode.members[index];
    auto &request = require_coordinator_request(
        member.unit.request.value, "Gemma4Moe direct-decode result");
    if (!request.unit || request.unit->request != member.unit.request ||
        request.unit->request_epoch != member.unit.request_epoch ||
        request.unit->logical_token_begin != member.unit.logical_token_begin ||
        request.unit->unit_identity != member.unit.unit_identity ||
        request.plan || request.runtime || request.scheduler_plan ||
        request.operation)
      process_fatal_invariant("Gemma4Moe direct-decode request state");
    request.compiled_decode_in_flight = false;
    if (coordinator_observe_cancellation(request)) {
      storage.direct_decode.transactions[index] = {};
      finish_cancelled(request);
      continue;
    }
    storage.direct_decode.transactions[index].validate_commit_preflight();
    storage.direct_decode.transactions[index].commit_prevalidated();
    ++counters_.kv_commit_events;
    ++counters_.decode_steps;
    ++counters_.vulkan_direct_compiled_decode_steps;
    if (member.host_sampling) {
      if (!outcome.result.host_logits[index].is_valid() ||
          request.external_stage != Request::ExternalStage::None ||
          request.sampling_logits.is_valid())
        process_fatal_invariant("Gemma4Moe direct host sampler state");
      request.sampling_logits =
          std::move(outcome.result.host_logits[index]);
      request.sampled_direct_scheduler_completion_pending = true;
      request.external_stage = Request::ExternalStage::SamplingReady;
      coordinator_arm_stage(request);
      continue;
    }
    const auto selected = outcome.result.tokens[index];
    const bool eos = request.generation.eos_token_ids.count(selected) != 0;
    request.sampled_token = selected;
    request.sampled_terminal = eos || request.generated.size() + 1 ==
                                          request.generation.max_new_tokens;
    request.sampled_stop_reason =
        eos ? GreedyGenerationStopReason::EndOfSequence
            : GreedyGenerationStopReason::MaximumNewTokens;
    request.sampled_direct_scheduler_completion_pending = true;
    coordinator_apply_sampled_token(request);
  }
  const auto storage_index = outcome.storage_index;
  auto *const storage_pointer = outcome.storage;
  mailbox_->release_physical_storage(storage_index, storage_pointer);
  if (!active_service_phases_)
    process_fatal_invariant("Gemma4Moe direct-decode phase count");
  --active_service_phases_;
}
#endif

void Gemma4MoeMultiRequestService::settle_physical_round(
    PhysicalRoundOutcome outcome) {
  struct SettlementContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    PhysicalRoundOutcome outcome;
  } context{this, std::move(outcome)};
  MailboxState::CoordinatorCall validation{
      [](void *opaque) {
        auto &context = *static_cast<SettlementContext *>(opaque);
        context.service->validate_physical_round_for_delivery_coordinator(
            context.outcome);
      },
      &context};
  if (!context.outcome.storage)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  auto *const storage = context.outcome.storage;
  mailbox_->run_settlement_batch(storage->reservations, validation);
  if (!context.outcome.observation.cancelled_before_execution)
    storage->delivery.deliver(
        std::span(storage->results), this,
        [](void *context, std::size_t member) noexcept {
          static_cast<Gemma4MoeMultiRequestService *>(context)
              ->test_only_trace_coordinator_event(
                  Gemma4MoeCoordinatorTestEvent::PhysicalE02MemberDelivered,
                  member, 0);
        });
  MailboxState::CoordinatorCall commit{
      [](void *opaque) {
        auto &context = *static_cast<SettlementContext *>(opaque);
        context.service->settle_physical_round_coordinator(
            std::move(context.outcome));
      },
      &context};
  mailbox_->run_settlement_batch(storage->reservations, commit);
}

// Freeze all member and provider identities before any E02 continuation runs
// without the coordinator; cancellation-before-execution has no E02 result.
void Gemma4MoeMultiRequestService::
    validate_physical_round_for_delivery_coordinator(
        PhysicalRoundOutcome &outcome) {
  outcome.authority.consume();
  if (!outcome.storage || !outcome.storage->checked_out ||
      outcome.model != model_)
    process_fatal_invariant("Gemma4Moe physical delivery origin");
  auto &storage = *outcome.storage;
  if (outcome.observation.cancelled_before_execution)
    return;
#ifdef VULFORMER_ENABLE_VULKAN
  if (storage.metrics.vulkan_attention_deferred)
    process_fatal_invariant("Gemma4Moe deferred physical settlement");
  if (outcome.vulkan_backend) {
    if (outcome.vulkan_backend != vulkan_backend_ ||
        storage.members.size() != storage.provider_submissions.size())
      process_fatal_invariant("Gemma4Moe physical provider association");
    for (std::size_t index = 0; index < storage.members.size(); ++index) {
      const auto &request = require_coordinator_request(
          storage.members[index].serving_operation.request.value,
          "Gemma4Moe physical-outcome request authority");
      if (request.vulkan_submission != storage.provider_submissions[index])
        process_fatal_invariant("Gemma4Moe physical submission association");
    }
  } else if (!storage.provider_submissions.empty()) {
    process_fatal_invariant("Gemma4Moe unexpected provider submissions");
  }
#endif
  bind_unit_delivery_locked(storage.members, storage.results, storage.delivery);
}

#ifdef VULFORMER_ENABLE_VULKAN
// The coordinator previews one raw draw at the first-layer/direct entrance.
// Copying that input does not advance RNG state; accepted publication does.
void Gemma4MoeMultiRequestService::prepare_gpu_sampling_draw(
    Request &request, int logical_begin) {
  if (!vulkan_backend_ || generation_needs_full_logits(request.generation, request.generated.size()) ||
      !generation_has_sampling_transforms(request.generation))
    return;
  vulkan_backend_->prepare_request_sampling_draw(
      request.handle.request_id, request.handle.request_epoch, logical_begin,
      request.sampler.prepare_selection(request.generated.size(), false));
}

void Gemma4MoeMultiRequestService::record_ordinary_gpu_decode_visit(
    const ServingOperation &operation) {
  if (operation.job_kind != ServingJobKind::DecodeStep ||
      operation.unit_identity.unit_index == 0 ||
      operation.unit_identity.unit_index > model_->config().layer_count)
    return;
  auto &request = require_coordinator_request(
      operation.request.value, "Gemma4Moe ordinary decode trace");
  const bool trace = execution_diagnostic_kv_trace_enabled();
  if (!trace || !request.decode_route_trace.changed(
                    DecodeRouteTrace::Route::OrdinaryGpuDecode))
    return;
  const bool recorded_cause = request.direct_probe_miss_token ==
                                  operation.logical_token_begin &&
                              request.direct_probe_miss_reason !=
                                  CompiledDecodeProbeMissReason::None;
  const bool recorded = recorded_cause && request.direct_probe_attempted;
  std::fprintf(stderr,
               "FAST slow path: severity=warning performance_fallback=1 architecture=gemma4_moe request=%llu "
               "epoch=%llu token=%d layer=%zu "
               "route=ordinary_gpu_decode required_kv=%d "
               "reserved_kv=%d probe_recorded=%d "
               "expected_members=%zu ready_members=%zu reason=%s\n",
               static_cast<unsigned long long>(operation.request.value),
               static_cast<unsigned long long>(operation.request_epoch),
               operation.logical_token_begin,
               operation.unit_identity.unit_index - 1,
               operation.required_kv_tokens,
               request.paged->reserved_token_capacity(),
               recorded ? 1 : 0,
               recorded ? request.direct_probe_expected_members : 0,
               recorded ? request.direct_probe_ready_members : 0,
               recorded_cause ? compiled_decode_probe_miss_name(
                                request.direct_probe_miss_reason)
                          : "direct probe not recorded before ordinary visit");
}
#endif

void Gemma4MoeMultiRequestService::settle_physical_round_coordinator(
    PhysicalRoundOutcome outcome) {
  if (outcome.authority.active())
    process_fatal_invariant("Gemma4Moe unvalidated delivery");
  if (!outcome.storage || !outcome.storage->checked_out ||
      outcome.model != model_)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  auto &storage = *outcome.storage;
  if (outcome.observation.cancelled_before_execution) {
    for (const auto &member : storage.members) {
      auto &request = require_coordinator_request(
          member.serving_operation.request.value,
          "Gemma4Moe interrupted physical settlement");
      if (!coordinator_observe_cancellation(request))
        process_fatal_invariant("Gemma4Moe interrupted physical cancellation");
      finish_cancelled(request);
    }
    mailbox_->release_physical_storage(outcome.storage_index, outcome.storage);
    if (!active_service_phases_)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    --active_service_phases_;
    return;
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (outcome.vulkan_backend)
    for (const auto &member : storage.members)
      record_ordinary_gpu_decode_visit(member.serving_operation);
#endif
  settle_unit_results(storage.members, storage.delivery,
                      std::move(outcome.observation), true, storage.results);
  mailbox_->release_physical_storage(outcome.storage_index, outcome.storage);
  if (!active_service_phases_)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  --active_service_phases_;
}

#ifdef VULFORMER_ENABLE_VULKAN
std::optional<std::size_t>
Gemma4MoeMultiRequestService::select_deferred_vulkan_unit(
    std::span<const DeferredVulkanCandidate> candidates,
    std::size_t max_members, std::size_t max_rows) noexcept {
  return select_bounded_service_deferred_unit(candidates, max_members,
      max_rows, BoundedServiceDeferredEligibility::IndependentlyReadyTail);
}

void Gemma4MoeMultiRequestService::populate_deferred_vulkan_candidates_locked(
    std::vector<DeferredVulkanCandidate> &candidates) const noexcept {
  candidates.clear();
  deferred_vulkan_origins_->for_each_with_unsettled(
      [&](std::uint64_t identity, const DeferredVulkanRound &round,
          std::size_t unsettled) {
        if (!identity || !round.backend || round.backend != vulkan_backend_ ||
            !round.storage || !round.storage->checked_out ||
            round.storage->members.size() != round.member_count ||
            round.storage->provider_submissions.size() != round.member_count ||
            !unsettled)
          ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
        for (std::size_t index = 0; index < round.member_count; ++index) {
          if (!round.storage->provider_submissions[index].is_valid())
            continue;
          const auto &member = round.storage->members[index];
          const auto &request = require_coordinator_request(
              member.serving_operation.request.value,
              "Gemma4Moe deferred-candidate request authority");
          if (!request.unit || request.unit->token_count <= 0)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          const auto rows = static_cast<std::size_t>(request.unit->token_count);
          if (!rows || rows > limits_.max_packed_rows ||
              candidates.size() == candidates.capacity())
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          candidates.push_back({identity, index, member.prepared->unit_index(),
                                rows, request.vulkan_ready.has_value()});
        }
      });
}

std::optional<Gemma4MoeMultiRequestService::DeferredVulkanRoundClaim>
Gemma4MoeMultiRequestService::claim_deferred_vulkan_round() {
  struct ClaimContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    std::optional<DeferredVulkanRoundClaim> result;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<ClaimContext *>(opaque);
        auto result =
            context.service->claim_deferred_vulkan_round_coordinator();
        if (result)
          context.result.emplace(std::move(*result));
      },
      &context};
  mailbox_->run_snapshot(call);
  return std::move(context.result);
}

std::optional<Gemma4MoeMultiRequestService::DeferredVulkanRoundClaim>
Gemma4MoeMultiRequestService::claim_deferred_vulkan_round_coordinator() {
  if (!vulkan_backend_)
    return std::nullopt;
  collect_vulkan_ready_routes_locked();

  const auto slot_it =
      std::find_if(deferred_vulkan_resume_slots_.begin(),
                   deferred_vulkan_resume_slots_.end(),
                   [](const auto &slot) { return slot.has_value(); });
  if (slot_it == deferred_vulkan_resume_slots_.end())
    return std::nullopt;

  std::size_t selected_members = 0;
  std::size_t selected_rows = 0;
  auto resume = std::move(**slot_it);
  slot_it->reset();
  resume.clear();
  populate_deferred_vulkan_candidates_locked(resume.candidates);
  const auto selected_unit = select_deferred_vulkan_unit(
      resume.candidates, limits_.max_batch_members, limits_.max_packed_rows);
  if (!selected_unit) {
    resume.clear();
    slot_it->emplace(std::move(resume));
    return std::nullopt;
  }
  deferred_vulkan_origins_->for_each_with_unsettled(
      [&](std::uint64_t identity, DeferredVulkanRound &round,
          std::size_t unsettled) {
        if (!identity || !round.backend || round.backend != vulkan_backend_ ||
            !round.storage || !round.storage->checked_out ||
            round.storage->members.size() != round.member_count ||
            round.storage->provider_submissions.size() != round.member_count ||
            !unsettled)
          ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
        if (!select_ready_bounded_service_deferred_prefix(
                std::span<DeferredVulkanCandidate>(resume.candidates), identity,
                *selected_unit, limits_.max_batch_members,
                limits_.max_packed_rows, selected_members, selected_rows))
          return;
        for (std::size_t member_index = 0; member_index < round.member_count;
             ++member_index) {
          if (!round.storage->provider_submissions[member_index].is_valid())
            continue;
          auto &member = round.storage->members[member_index];
          const auto &operation = member.serving_operation;
          auto &request = require_coordinator_request(
              operation.request.value,
              "Gemma4Moe deferred-selection request authority");
          if (!request.vulkan_ready)
            continue;
          const auto unit = member.prepared->unit_index();
          if (!request.unit || request.unit->token_count <= 0)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          const auto rows = static_cast<std::size_t>(request.unit->token_count);
          if (!rows || rows > limits_.max_packed_rows)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          if (*selected_unit != unit)
            continue;
          if (!is_bounded_service_deferred_member_selected(
                  std::span<const DeferredVulkanCandidate>(resume.candidates),
                  identity, member_index))
            continue;
          if (request.handle.request_epoch != operation.request_epoch ||
              !request.operation || *request.operation != operation ||
              !request.vulkan_attention_pending ||
              request.vulkan_submission !=
                  round.storage->provider_submissions[member_index] ||
              request.vulkan_ready->request != request.handle.request_id ||
              request.vulkan_ready->request_epoch !=
                  request.handle.request_epoch ||
              request.vulkan_ready->provider !=
                  request.vulkan_submission.provider ||
              request.vulkan_ready->slot != request.vulkan_submission.slot)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          auto origin_lease =
              deferred_vulkan_origins_->try_acquire(identity, member_index);
          if (!origin_lease)
            process_fatal_invariant("Gemma4Moe deferred origin member lease");
          resume.members.push_back(std::move(member));
          member = {};
          resume.submissions.push_back(
              round.storage->provider_submissions[member_index]);
          resume.origin_leases.push_back(std::move(*origin_lease));
          resume.resume_routes.push_back(
              *std::exchange(request.vulkan_ready, std::nullopt));
          round.storage->provider_submissions[member_index] = {};
        }
      });
  if (resume.members.size() != selected_members)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  if (resume.members.empty()) {
    resume.clear();
    slot_it->emplace(std::move(resume));
    return std::nullopt;
  }
  resume.resume_dispositions.resize(resume.members.size());
  for (const auto &member : resume.members) {
    auto &request = require_coordinator_request(
        member.serving_operation.request.value,
        "Gemma4Moe deferred-reservation request authority");
    if (!request.settlement_reservation ||
        resume.reservations.size() == resume.reservations.capacity())
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    resume.reservations.push_back(&*request.settlement_reservation);
  }
  const auto slot = static_cast<std::size_t>(
      std::distance(deferred_vulkan_resume_slots_.begin(), slot_it));
  active_service_phases_ =
      checked_add(active_service_phases_, std::size_t{1},
                  "Gemma4Moe active service phases overflow");
  return DeferredVulkanRoundClaim{slot, vulkan_backend_, std::move(resume)};
}

Gemma4MoeMultiRequestService::DeferredVulkanRoundOutcome
Gemma4MoeMultiRequestService::execute_deferred_vulkan_round(
    DeferredVulkanRoundClaim claim) {
  claim.authority.consume();
  auto resume = std::move(claim.resume);
  if (!claim.backend || resume.members.empty() ||
      resume.members.size() != resume.submissions.size() ||
      resume.members.size() != resume.origin_leases.size() ||
      resume.members.size() != resume.resume_routes.size() ||
      resume.members.size() != resume.resume_dispositions.size() ||
      resume.members.size() != resume.reservations.size() ||
      !resume.results.empty() || !resume.completed_operations.empty() ||
      !resume.completed_members.empty())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  TransformerVulkanDeferredActivationLease activation_lease(
      claim.backend, std::span(resume.resume_routes));
  activation_lease.acquire_all();
  try {
    resume_gemma4_moe_unit_round(
        *claim.backend, runtime_, next_group_identity_,
        model_->config().ple_width,
        {resume.members, resume.submissions, resume.resume_routes,
         resume.resume_dispositions, resume.results, resume.completed_operations,
         resume.completed_members});
  } catch (const std::exception &error) {
    // Report the execution failure before retained-member lease destruction
    // can replace it with a secondary unsettled-owner invariant.
    std::fprintf(stderr, "Gemma4Moe deferred execution: members=%zu error=%s\n",
                 resume.members.size(), error.what());
    process_fatal_invariant("Gemma4Moe deferred execution failed");
  }
  return {claim.slot, std::move(claim.backend), std::move(resume)};
}

void Gemma4MoeMultiRequestService::settle_deferred_vulkan_round(
    DeferredVulkanRoundOutcome outcome) {
  struct SettlementContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    DeferredVulkanRoundOutcome outcome;
  } context{this, std::move(outcome)};
  MailboxState::CoordinatorCall validation{
      [](void *opaque) {
        auto &context = *static_cast<SettlementContext *>(opaque);
        context.service->validate_deferred_round_for_delivery_coordinator(
            context.outcome);
      },
      &context};
  mailbox_->run_settlement_batch(context.outcome.resume.reservations,
                                 validation);
  auto &resume = context.outcome.resume;
  resume.delivery.deliver(
      std::span(resume.results), this,
      [](void *context, std::size_t member) noexcept {
        static_cast<Gemma4MoeMultiRequestService *>(context)
            ->test_only_trace_coordinator_event(
                Gemma4MoeCoordinatorTestEvent::DeferredE02MemberDelivered,
                member, 0);
      });
  MailboxState::CoordinatorCall commit{
      [](void *opaque) {
        auto &context = *static_cast<SettlementContext *>(opaque);
        context.service->settle_deferred_vulkan_round_coordinator(
            std::move(context.outcome));
      },
      &context};
  mailbox_->run_settlement_batch(resume.reservations, commit);
}

// Validate the whole deferred cohort, including origin and provider leases,
// before releasing E07 coordination for exact E02 delivery.
void Gemma4MoeMultiRequestService::
    validate_deferred_round_for_delivery_coordinator(
        DeferredVulkanRoundOutcome &outcome) {
  outcome.authority.consume();
  auto &resume = outcome.resume;
  if (!outcome.backend || outcome.backend != vulkan_backend_ ||
      outcome.slot >= deferred_vulkan_resume_slots_.size() ||
      deferred_vulkan_resume_slots_[outcome.slot] || resume.members.empty() ||
      resume.members.size() != resume.results.size() ||
      resume.members.size() != resume.reservations.size() ||
      resume.members.size() != resume.submissions.size() ||
      resume.members.size() != resume.origin_leases.size())
    process_fatal_invariant("Gemma4Moe deferred delivery cardinality");
  validate_unit_results_locked(resume.members, resume.results);
  for (std::size_t index = 0; index < resume.members.size(); ++index) {
    const auto &operation = resume.members[index].serving_operation;
    const auto &request = require_coordinator_request(
        operation.request.value, "Gemma4Moe deferred-delivery request");
    if (request.vulkan_submission != resume.submissions[index])
      process_fatal_invariant("Gemma4Moe deferred submission association");
    const auto &origin =
        deferred_vulkan_origins_->origin(resume.origin_leases[index]);
    const auto member_index = resume.origin_leases[index].member_index();
    if (!origin.storage || !origin.storage->checked_out ||
        member_index >= origin.member_count ||
        origin.storage->provider_submissions[member_index].is_valid() ||
        origin.storage->members[member_index].prepared ||
        origin.storage->members[member_index].serving_operation.operation.value)
      process_fatal_invariant("Gemma4Moe deferred origin association");
  }
  bind_unit_delivery_locked(resume.members, resume.results, resume.delivery);
}

void Gemma4MoeMultiRequestService::settle_deferred_vulkan_round_coordinator(
    DeferredVulkanRoundOutcome outcome) {
  if (outcome.authority.active())
    process_fatal_invariant("Gemma4Moe unvalidated deferred delivery");
  auto &resume = outcome.resume;
  if (!outcome.backend || outcome.backend != vulkan_backend_ ||
      outcome.slot >= deferred_vulkan_resume_slots_.size() ||
      deferred_vulkan_resume_slots_[outcome.slot] || resume.members.empty() ||
      resume.members.size() != resume.results.size() ||
      resume.members.size() != resume.reservations.size() ||
      resume.members.size() != resume.submissions.size() ||
      resume.members.size() != resume.origin_leases.size())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  for (std::size_t index = 0; index < resume.members.size(); ++index) {
    const auto &operation = resume.members[index].serving_operation;
    const auto &request = require_coordinator_request(
        operation.request.value,
        "Gemma4Moe deferred-settlement request authority");
    if (request.vulkan_submission != resume.submissions[index])
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    auto &origin_lease = resume.origin_leases[index];
    auto &origin = deferred_vulkan_origins_->origin(origin_lease);
    const auto member_index = origin_lease.member_index();
    if (!origin.storage || !origin.storage->checked_out ||
        member_index >= origin.member_count ||
        origin.storage->provider_submissions[member_index].is_valid() ||
        origin.storage->members[member_index].prepared ||
        origin.storage->members[member_index].serving_operation.operation.value)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    origin.storage->members[member_index].serving_operation = operation;
    auto settled_origin =
        deferred_vulkan_origins_->settle(std::move(origin_lease));
    if (settled_origin) {
      apply_unit_observation_locked(settled_origin->member_count,
                                    std::move(settled_origin->observation));
      const auto storage_index = settled_origin->storage_index;
      auto *const storage = settled_origin->storage;
      mailbox_->release_physical_storage(storage_index, storage);
    }
  }
  for (const auto &member : resume.members)
    record_ordinary_gpu_decode_visit(member.serving_operation);
  settle_unit_results(resume.members, resume.delivery, {}, false,
                      resume.results);
  resume.clear();
  deferred_vulkan_resume_slots_[outcome.slot].emplace(std::move(resume));
  if (!active_service_phases_)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  --active_service_phases_;
}

void Gemma4MoeMultiRequestService::retain_deferred_vulkan_round(
    PhysicalRoundOutcome outcome) {
  test_only_trace_coordinator_event(
      Gemma4MoeCoordinatorTestEvent::DeferredOriginPrepared);
  struct SettlementContext {
    Gemma4MoeMultiRequestService *service = nullptr;
    PhysicalRoundOutcome outcome;
  } context{this, std::move(outcome)};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<SettlementContext *>(opaque);
        context.service->retain_deferred_vulkan_round_coordinator(
            std::move(context.outcome));
      },
      &context};
  if (!context.outcome.storage)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  mailbox_->run_settlement_batch(context.outcome.storage->reservations, call);
}

void Gemma4MoeMultiRequestService::retain_deferred_vulkan_round_coordinator(
    PhysicalRoundOutcome outcome) {
  outcome.authority.consume();
  if (!outcome.storage || !outcome.storage->checked_out ||
      outcome.model != model_)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  auto &storage = *outcome.storage;
  if (!storage.metrics.vulkan_attention_deferred || !storage.results.empty())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  auto backend = std::move(outcome.vulkan_backend);
  if (!backend || storage.provider_submissions.size() != storage.members.size())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  if (backend != vulkan_backend_ || !deferred_vulkan_origins_ ||
      deferred_vulkan_origins_->size() == deferred_vulkan_origins_->capacity())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  for (std::size_t index = 0; index < storage.members.size(); ++index) {
    const auto &request = require_coordinator_request(
        storage.members[index].serving_operation.request.value,
        "Gemma4Moe deferred-retention validation authority");
    if (request.vulkan_submission != storage.provider_submissions[index])
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  }
  const auto identity = next_deferred_vulkan_round_identity_++;
  if (!identity || !next_deferred_vulkan_round_identity_)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  const auto member_count = storage.members.size();
  deferred_vulkan_origins_->retain(identity, member_count,
                                   {outcome.storage_index, outcome.storage,
                                    std::move(outcome.observation), backend,
                                    member_count});
  for (const auto &member : storage.members) {
    auto &request = require_coordinator_request(
        member.serving_operation.request.value,
        "Gemma4Moe deferred-retention request authority");
    if (request.vulkan_attention_pending || !request.operation ||
        *request.operation != member.serving_operation)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    request.vulkan_attention_pending = true;
    if (coordinator_observe_cancellation(request))
      coordinator_schedule_cancellation(request);
  }
  if (!active_service_phases_)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  --active_service_phases_;
  test_only_trace_coordinator_event(
      Gemma4MoeCoordinatorTestEvent::DeferredOriginRetained);
}
#endif

void Gemma4MoeMultiRequestService::settle_unit_results(
    std::vector<Gemma4MoePhysicalMember> &members,
    BoundedServiceValidatedDeliveryBatch &delivery,
    PhysicalRoundObservation observation, bool record_observation,
    std::span<const Gemma4MoeUnitResult> physical_results) {
  if (delivery.size() != members.size() ||
      (!physical_results.empty() && physical_results.size() != members.size()))
    process_fatal_invariant("Gemma4Moe delivery commit cardinality");
  if (record_observation)
    apply_unit_observation_locked(members.size(), std::move(observation));
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto resumed =
        resume_unit_runtime_locked(members[index], delivery.outcome(index));
    if (!resumed)
      continue;
    const auto selected = physical_results.empty()
                              ? std::optional<std::int64_t>{}
                              : physical_results[index].compiled_token;
    if (!physical_results.empty() &&
        physical_results[index].aggregate_decode_completed &&
        !resumed->terminal) {
      resumed->authority.consume();
      auto &request = *resumed->request;
      complete_prepared_semantic_evaluation_tail(
          request.plan->semantic_program(), *request.runtime, *scheduler_,
          *request.scheduler_plan, request.unit);
      request.plan->validate_commit_preflight();
      auto output = request.runtime->take_terminal_result().take_output();
      resumed.reset();
      resumed.emplace(request, std::move(output), request.unit->token_count,
                      true);
    }
    auto sampling = settle_unit_kv_locked(std::move(*resumed));
    if (!sampling)
      continue;
    auto &request = *sampling->request;
    if (selected) {
      sampling->authority.consume();
      const bool eos = request.generation.eos_token_ids.count(*selected) != 0;
      request.sampled_token = *selected;
      request.sampled_terminal = eos || request.generated.size() + 1 ==
                                            request.generation.max_new_tokens;
      request.sampled_stop_reason =
          eos ? GreedyGenerationStopReason::EndOfSequence
              : GreedyGenerationStopReason::MaximumNewTokens;
      coordinator_apply_sampled_token(request);
      continue;
    }
    if (request.external_stage != Request::ExternalStage::None ||
        request.sampling_logits.is_valid())
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    request.sampling_logits = std::move(sampling->logits);
    request.external_stage = Request::ExternalStage::SamplingReady;
    coordinator_arm_stage(request);
  }
}

// Bind only exact, live E02 targets after complete family/provider preflight;
// no request state is mutated until every member has passed validation.
void Gemma4MoeMultiRequestService::bind_unit_delivery_locked(
    const std::vector<Gemma4MoePhysicalMember> &members,
    const std::vector<Gemma4MoeUnitResult> &results,
    BoundedServiceValidatedDeliveryBatch &delivery) {
  validate_unit_results_locked(members, results);
  delivery.preflight_unique(std::span<const Gemma4MoePhysicalMember>(members),
                            [](const auto &member) {
                              return member.serving_operation.request.value;
                            });
  for (const auto &member : members)
    coordinator_observe_cancellation(require_coordinator_request(
        member.serving_operation.request.value,
        "Gemma4Moe delivery cancellation authority"));
  delivery.clear();
  for (const auto &member : members) {
    const auto &operation = member.serving_operation;
    auto &request = require_coordinator_request(operation.request.value,
                                                "Gemma4Moe delivery request");
    delivery.bind(*request.runtime, request.handle.request_id,
                  operation.unit_identity, operation.model_operation,
                  request.cancellation_requested);
  }
}

// Validate exact request/epoch/unit/operation/runtime association while the
// coordinator exclusively owns every request and pending semantic operation.
void Gemma4MoeMultiRequestService::validate_unit_results_locked(
    const std::vector<Gemma4MoePhysicalMember> &members,
    const std::vector<Gemma4MoeUnitResult> &results) const {
  if (members.empty() || members.size() != results.size())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &operation = members[index].serving_operation;
    for (std::size_t prior = 0; prior < index; ++prior)
      if (members[prior].serving_operation.request == operation.request ||
          members[prior].serving_operation == operation)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    const auto request_it = requests_.find(operation.request.value);
    if (request_it == requests_.end())
      process_fatal_invariant("Gemma4Moe settlement request");
    const auto &request = *request_it->second;
    if (request.handle.request_id !=
            ModelExecutionRequestId(operation.request.value) ||
        request.handle.request_epoch != operation.request_epoch)
      process_fatal_invariant("Gemma4Moe settlement request epoch");
    if (!request.unit || request.unit->unit_identity != operation.unit_identity)
      process_fatal_invariant("Gemma4Moe settlement unit");
    if (!request.operation || *request.operation != operation)
      process_fatal_invariant("Gemma4Moe settlement operation");
    if (!request.runtime ||
        request.runtime->request_id() != request.handle.request_id)
      process_fatal_invariant("Gemma4Moe settlement runtime");
#ifdef VULFORMER_ENABLE_VULKAN
    if (request.request_control_index >= mailbox_->request_controls.size())
      process_fatal_invariant("Gemma4Moe delivery control index");
    if (request.vulkan_attention_pending && !results[index].output.is_valid() &&
        !request.cancellation_requested &&
        !mailbox_->request_controls[request.request_control_index]
             ->cancellation_visible())
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
#endif
    const auto pending = request.runtime->get_pending_operation();
    if (pending.unit_identity != operation.unit_identity ||
        pending.sequence != operation.model_operation ||
        std::get<Gemma4MoeUnitRequest>(pending.payload).prepared !=
            members[index].prepared)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  }
}

// Publish round observations only after validation, preserving the existing
// CPU-runtime delta and Vulkan provider snapshot authority.
void Gemma4MoeMultiRequestService::apply_unit_observation_locked(
    std::size_t member_count, PhysicalRoundObservation observation) {
  if (!observation.metrics)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  const auto &metrics = *observation.metrics;
  if (metrics.expert_memberships.size() != counters_.expert_memberships.size())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  counters_.m17_admitted_groups += metrics.admitted_groups;
  counters_.m17_completed_groups += metrics.completed_groups;
  counters_.m17_acknowledged_groups += metrics.acknowledged_groups;
  counters_.m17_gemm_n_jobs += metrics.gemm_n_jobs;
  counters_.m17_attention_tiles += metrics.attention_tiles;
  counters_.m17_attention_reductions += metrics.attention_reductions;
  counters_.scheduler_operations += member_count;
  counters_.common_physical_publications += metrics.physical_publications;
  counters_.common_physical_claims += metrics.physical_claims;
  counters_.common_physical_multi_member_claims +=
      metrics.physical_multi_member_claims;
  counters_.common_physical_deliveries += metrics.physical_deliveries;
  counters_.common_physical_gemm_rows += metrics.physical_gemm_rows;
  counters_.expert_routed_rows += metrics.expert_routed_rows;
  for (std::size_t expert = 0; expert < counters_.expert_memberships.size();
       ++expert)
    counters_.expert_memberships[expert] += metrics.expert_memberships[expert];
  counters_.expert_multi_request_claims += metrics.expert_multi_request_claims;
  counters_.expert_different_m_claims += metrics.expert_different_m_claims;
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_backend_) {
    counters_.vulkan_selector_rounds = std::max(
        counters_.vulkan_selector_rounds, observation.vulkan_selector_rounds);
    counters_.vulkan_selector_multi_member_rounds =
        std::max(counters_.vulkan_selector_multi_member_rounds,
                 observation.vulkan_selector_multi_member_rounds);
    counters_.committed_page_h2d_operations =
        std::max(counters_.committed_page_h2d_operations,
                 observation.committed_page_h2d_operations);
    counters_.committed_page_h2d_bytes =
        std::max(counters_.committed_page_h2d_bytes,
                 observation.committed_page_h2d_bytes);
  }
#endif
}

// Publish worker-local batcher state through a lock independent of both the
// coordinator and the bounded outbound mailbox.
void Gemma4MoeMultiRequestService::publish_physical_batcher_snapshot(
    void *context, const CpuPhysicalBatcherSnapshot &snapshot) noexcept {
  auto &service = *static_cast<Gemma4MoeMultiRequestService *>(context);
  std::lock_guard snapshot_lock(
      service.mailbox_->physical_batcher_snapshot_mutex);
  service.mailbox_->physical_batcher_snapshot.update(snapshot);
}

// Consume one validated physical result, complete its scheduler operation, and
// either republish the next semantic operation or return complete unit
// authority. Coordinator confinement keeps the retained Request pointer live
// through this complete non-yielding transition.
std::optional<Gemma4MoeMultiRequestService::ResumedUnitAuthority>
Gemma4MoeMultiRequestService::resume_unit_runtime_locked(
    const Gemma4MoePhysicalMember &member,
    ModelExecutionUnitDelivery &outcome) {
  auto &request =
      require_coordinator_request(member.serving_operation.request.value,
                                  "Gemma4Moe unit-resume request authority");
#ifdef VULFORMER_ENABLE_VULKAN
  if (request.vulkan_attention_pending) {
    request.vulkan_attention_pending = false;
    if (outcome.skip_cancelled && !coordinator_observe_cancellation(request))
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  }
#endif
  if (coordinator_observe_cancellation(request)) {
#ifdef VULFORMER_ENABLE_VULKAN
    if (request.cancellation_forwarding) {
      request.provider_cancellation_settled = true;
      return std::nullopt;
    }
#endif
    finish_cancelled(request);
    return std::nullopt;
  }
  if (request.runtime.get() != outcome.runtime || !outcome.delivered ||
      outcome.skip_cancelled)
    process_fatal_invariant("Gemma4Moe missing E02 delivery");
  if (scheduler_->complete_operation(member.serving_operation) !=
      ServingCompletionDisposition::Applied)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  request.operation.reset();
  if (request.runtime->has_pending_operation()) {
    const auto current = request.runtime->get_pending_operation();
    request.operation = scheduler_->publish_current_unit_operation(
        *request.unit, current, ServingExecutionDomain::Cpu);
    return std::nullopt;
  }
  const bool terminal = outcome.terminal;
  if (terminal) {
    request.plan->validate_commit_preflight();
  }
  return ResumedUnitAuthority(request, std::move(outcome.logits),
                              request.unit->token_count, terminal);
}

// Settle current-unit and paged-KV authority before sampling. Chunk
// continuation and cancellation consume the resumed authority here; only a
// committed final chunk can produce SamplingAuthority.
std::optional<Gemma4MoeMultiRequestService::SamplingAuthority>
Gemma4MoeMultiRequestService::settle_unit_kv_locked(
    ResumedUnitAuthority resumed) {
  resumed.authority.consume();
  auto &request = *resumed.request;
  if (test_cancel_unit_index_ >= 0 &&
      static_cast<std::uint64_t>(test_cancel_unit_index_) ==
          request.unit->unit_identity.unit_index) {
    test_cancel_unit_index_ = -1;
    auto &control = *mailbox_->request_controls[request.request_control_index];
    auto expected = MailboxState::RequestControlCell::IngressState::Live;
    if (!control.ingress.compare_exchange_strong(
            expected,
            MailboxState::RequestControlCell::IngressState::
                CancellationRequested,
            std::memory_order_acq_rel, std::memory_order_acquire))
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  }
  if (coordinator_observe_cancellation(request)) {
    finish_cancelled(request);
    return std::nullopt;
  }
  if (!resumed.terminal) {
    scheduler_->complete_current_unit(*request.unit);
    request.unit.reset();
    publish_prepared_semantic_unit(request);
    return std::nullopt;
  }
  request.plan->commit_prevalidated();
  ++counters_.kv_commit_events;
  if (request.plan_prefill) {
    request.prompt_offset += resumed.token_count;
    ++counters_.prefill_steps;
  } else {
    ++counters_.decode_steps;
  }
  if (request.plan_prefill && request.prompt_offset < request.prompt.size()) {
    scheduler_->complete_current_unit(*request.unit);
    request.unit.reset();
    request.scheduler_plan.reset();
    request.plan.reset();
    request.runtime.reset();
    coordinator_publish_pending(request);
    return std::nullopt;
  }
  return SamplingAuthority(request, std::move(resumed.logits));
}

// Apply only the bounded sampling result on the coordinator. Vocabulary-wide
// selection and diagnostic copying have already completed in a primary
// executor, while the request reservation kept this continuation admissible.
void Gemma4MoeMultiRequestService::apply_sampled_continuation(
    SampledContinuation sampled) {
  sampled.authority.consume();
  auto &request = *sampled.request;
  if (coordinator_observe_cancellation(request)) {
    finish_cancelled(request);
    return;
  }
  request.scheduler_plan.reset();
  request.plan.reset();
  request.runtime.reset();
  if (request.sampled_direct_scheduler_completion_pending) {
    if (!request.unit)
      process_fatal_invariant("Gemma4Moe direct sampled scheduler state");
    scheduler_->complete_compiled_decode_job(*request.unit,
                                             request.progress_blocked);
    request.unit.reset();
    request.sampled_direct_scheduler_completion_pending = false;
  } else {
    if (!request.unit)
      process_fatal_invariant("Gemma4Moe sampled scheduler state");
    if (request.progress_blocked)
      scheduler_->complete_current_unit_and_pause(*request.unit);
    else
      scheduler_->complete_current_unit(*request.unit);
    request.unit.reset();
  }
  if (sampled.terminal) {
    scheduler_->finish_request(RequestId{request.handle.request_id.raw_id()},
                               request.handle.request_epoch);
    release_kv(request);
    coordinator_retire_active(request);
    request.planned_provisional_floats = 0;
    request.result = {request.handle, request.prompt.size(),
                      std::move(request.generated), sampled.stop_reason, false};
    request.phase = Gemma4MoeMultiRequestPhase::ResultWaiting;
    ++counters_.completed;
    prepare_terminal(request);
  } else {
    request.decode_token = sampled.token;
#ifdef VULFORMER_ENABLE_VULKAN
    // Publish the warmed direct opportunity atomically with the next decode
    // boundary. A companion planner cannot consume this unit between the two
    // state changes because both are coordinator-owned.
    if (vulkan_backend_ && vulkan_backend_->constrained_decode_enabled() &&
        request.paged && !request.generation.logit_observer.observes_step(request.generated.size()) &&
        request.generation.teacher_forcing.tokens.empty() &&
        request.generation.basic_sampling.temperature == 0.0f) {
      direct_compiled_decode_probe_priority_ = true;
    }
#endif
    coordinator_publish_pending(request);
  }
}

// Primary workers see immutable claims only. They perform physical execution,
// sampling, and callbacks outside coordinator ownership, then use the exact
// admitted request reservation to return a typed bounded settlement.
bool Gemma4MoeMultiRequestService::worker_main(bool one_claim) noexcept {
  try {
    std::unique_ptr<CpuPhysicalBatcher> physical_batcher;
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
      // Copy bounded identity before execution moves or retires its claim. Catch
      // with the strict lease still alive so its destructor cannot replace the
      // original admitted fault. The catch never reads a retired work object.
      const std::array<ProcessFatalContextValue, 7> failure_context{{
          {"work_kind", static_cast<std::uint64_t>(work.kind)},
          {"request", work.handle.request_id.is_valid()
                          ? work.handle.request_id.raw_id() : 0},
          {"epoch", work.handle.request_epoch},
          {"request_index", work.request_index},
          {"stage_generation", work.stage_generation},
          {"physical_storage", work.physical ? work.physical->storage_index : 0},
          {"physical_members", work.physical && work.physical->storage
                                   ? work.physical->storage->members.size() : 0},
      }};
      try {
        const bool request_scoped =
            work.kind == MailboxState::PrimaryWork::Kind::Sampling ||
            work.kind == MailboxState::PrimaryWork::Kind::ProgressCallback ||
            work.kind == MailboxState::PrimaryWork::Kind::CompletionCallback;
        const bool terminal_cleanup_scoped =
            work.kind == MailboxState::PrimaryWork::Kind::Sampling ||
            work.kind == MailboxState::PrimaryWork::Kind::ProgressCallback;
        if (terminal_cleanup_scoped)
          mailbox_->begin_terminal_cleanup(work.terminal_cell_index, work.handle);
        switch (work.kind) {
        case MailboxState::PrimaryWork::Kind::Planning:
          if (!work.planning)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          settle_planning(execute_planning(std::move(*work.planning)));
          break;
        case MailboxState::PrimaryWork::Kind::Physical: {
          if (!work.physical)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          if (work.physical->needs_producer && !physical_batcher) {
            auto acquired = runtime_->create_producer(
                mailbox_->cpu_producer_stop.get_token());
            if (!acquired) {
              settle_physical_round(cancel_physical_round_before_execution(
                  std::move(*work.physical)));
              break;
            }
            physical_batcher = std::make_unique<CpuPhysicalBatcher>(
                physical_batcher_config_.value(), std::move(*acquired),
                CpuPhysicalBatcherSnapshotObserver{
                    this, &Gemma4MoeMultiRequestService::
                              publish_physical_batcher_snapshot});
          }
          auto outcome = execute_physical_round_with_resources(
              std::move(*work.physical),
              physical_batcher ? physical_batcher->execution_producer() : nullptr,
              physical_batcher.get());
#ifdef VULFORMER_ENABLE_VULKAN
          if (outcome.storage->metrics.vulkan_attention_deferred)
            retain_deferred_vulkan_round(std::move(outcome));
          else
#endif
            settle_physical_round(std::move(outcome));
          break;
        }
#ifdef VULFORMER_ENABLE_VULKAN
        case MailboxState::PrimaryWork::Kind::DeferredVulkan:
          if (!work.deferred)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          settle_deferred_vulkan_round(
              execute_deferred_vulkan_round(std::move(*work.deferred)));
          break;
        case MailboxState::PrimaryWork::Kind::DirectCompiledDecode:
          if (!work.direct_compiled_decode)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          do {
            auto continuation =
                settle_direct_compiled_decode(execute_direct_compiled_decode(
                    std::move(*work.direct_compiled_decode)));
            work.direct_compiled_decode.reset();
            if (continuation)
              work.direct_compiled_decode.emplace(std::move(*continuation));
          } while (work.direct_compiled_decode);
          break;
#endif
        case MailboxState::PrimaryWork::Kind::Sampling: {
          if (!work.handle.request_id.is_valid() || !work.reservation ||
              !work.logits.is_valid() || !work.eos_token_ids ||
              !work.maximum_new_tokens || !work.observation_generation ||
              !work.sampler ||
              work.request_index >= mailbox_->request_controls.size())
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          const auto *logits = reinterpret_cast<const float *>(
              work.logits.storage()->host_ptr() + work.logits.offset_bytes());
          const auto elements = work.logits.desc().element_count;
          if (work.teacher_token) {
            work.token = *work.teacher_token;
          } else if (work.sampler->policy().temperature > 0.0f) {
            work.token = work.sampler->select_from_row_with_draw(
                std::span(logits, elements)
                    .last(model_->config().vocabulary_size),
                work.sampling_draw.value());
          } else {
            work.token = work.sampler->select_unchecked_greedy(
                logits, elements, model_->config().vocabulary_size);
          }
          work.logit_observer.observe(
              work.token,
              std::span(logits, elements).last(model_->config().vocabulary_size));
          const bool eos =
              !work.teacher_token && work.eos_token_ids->count(work.token) != 0;
          work.terminal =
              eos || work.generated_count + 1 == work.maximum_new_tokens;
          work.stop_reason = eos ? GreedyGenerationStopReason::EndOfSequence
                                 : GreedyGenerationStopReason::MaximumNewTokens;
          struct Apply {
            Gemma4MoeMultiRequestService *service;
            MailboxState::PrimaryWork *work;
          } apply{this, &work};
          MailboxState::CoordinatorCall settlement{
              [](void *opaque) {
                auto &apply = *static_cast<Apply *>(opaque);
                apply.service->coordinator_apply_primary(apply.work);
              },
              &apply};
          mailbox_->run_settlement(*work.reservation, settlement);
          break;
        }
        case MailboxState::PrimaryWork::Kind::ProgressCallback:
          if (!work.handle.request_id.is_valid() || !work.reservation)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          if (work.progress) {
            Gemma4MoeCallbackReentryScope callback_scope(mailbox_.get());
            work.progress_accepted = work.progress->callback(
                work.handle.request_id.raw_id(), work.token);
          } else {
            work.progress_accepted = true;
          }
          {
            struct Apply {
              Gemma4MoeMultiRequestService *service;
              MailboxState::PrimaryWork *work;
            } apply{this, &work};
            MailboxState::CoordinatorCall settlement{
                [](void *opaque) {
                  auto &apply = *static_cast<Apply *>(opaque);
                  apply.service->coordinator_apply_primary(apply.work);
                },
                &apply};
            mailbox_->run_settlement(*work.reservation, settlement);
          }
          break;
        case MailboxState::PrimaryWork::Kind::CompletionCallback:
          if (!work.handle.request_id.is_valid() || !work.reservation)
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          if (work.completion) {
            Gemma4MoeCallbackReentryScope callback_scope(mailbox_.get());
            work.completion->callback(work.handle.request_id.raw_id());
          }
          {
            struct Apply {
              Gemma4MoeMultiRequestService *service;
              MailboxState::PrimaryWork *work;
            } apply{this, &work};
            MailboxState::CoordinatorCall settlement{
                [](void *opaque) {
                  auto &apply = *static_cast<Apply *>(opaque);
                  apply.service->coordinator_apply_primary(apply.work);
                },
                &apply};
            mailbox_->run_settlement(*work.reservation, settlement);
          }
          break;
        }
        if (work.release_cpu_resources && physical_batcher) {
          physical_batcher.reset();
        }
        if (terminal_cleanup_scoped)
          mailbox_->finish_terminal_cleanup(work.terminal_cell_index,
                                            work.handle);
        if (request_scoped)
          test_only_trace_coordinator_event(
              Gemma4MoeCoordinatorTestEvent::PrimarySettlementAcknowledged,
              work.request_index, work.stage_generation);
        const auto retired_request_index = work.request_index;
        const auto retired_stage_generation = work.stage_generation;
        auto retirement = mailbox_->coordinator.begin_outbound_retirement();
        lease->retire();
        if (request_scoped) {
          test_only_trace_coordinator_event(
              Gemma4MoeCoordinatorTestEvent::PrimaryClaimRetired,
              retired_request_index, retired_stage_generation);
          mailbox_->publish_primary_capacity_available(std::move(retirement),
                                                       retired_request_index,
                                                       retired_stage_generation);
        } else {
          // Non-request work still releases primary capacity for scheduler work.
          retirement.publish_local_ready();
        }
        if (one_claim)
          break;
      } catch (...) {
        process_fatal_current_exception("Gemma4Moe admitted primary work",
                                        failure_context);
      }
    }
    physical_batcher.reset();
    return processed;
  } catch (...) {
    process_fatal_invariant("Gemma4Moe primary worker");
  }
}

// Diagnostic materialization has its own bounded executor. Only the
// coordinator publishes this stage after validating the sampling outcome and
// after the preceding settlement envelope has been acknowledged.
void Gemma4MoeMultiRequestService::observation_worker_main() noexcept {
  try {
    for (;;) {
      bool closed = false;
      auto lease = mailbox_->observation_work.wait_take(closed);
      if (!lease) {
        if (closed)
          break;
        continue;
      }
      auto &work = lease->claim();
      if (!work.handle.request_id.is_valid() || !work.reservation ||
          !work.logits.is_valid() || !work.generation ||
          work.request_index >= mailbox_->request_controls.size())
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      {
        std::unique_lock lock(test_mutex_);
        if (std::exchange(test_hold_diagnostic_observation_, false)) {
          test_diagnostic_observation_entered_ = true;
          test_condition_.notify_all();
          test_condition_.wait(
              lock, [&] { return test_diagnostic_observation_released_; });
        }
      }
      const auto *logits = reinterpret_cast<const float *>(
          work.logits.storage()->host_ptr() + work.logits.offset_bytes());
      const auto elements = work.logits.desc().element_count;
      {
        std::lock_guard lock(test_mutex_);
        if (elements > test_last_logits_.capacity())
          ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
        test_last_logits_.assign(logits, logits + elements);
        if (test_conformance_capture_enabled_) {
          auto capture = std::find_if(
              test_logits_capture_.begin(), test_logits_capture_.end(),
              [&](const auto &candidate) {
                return !candidate.request_id.is_valid() ||
                       candidate.request_id == work.handle.request_id;
              });
          if (capture == test_logits_capture_.end() ||
              elements > capture->storage.size())
            ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
          capture->request_id = work.handle.request_id;
          std::copy(logits, logits + elements, capture->storage.begin());
          capture->size = elements;
        }
      }
      struct Apply {
        Gemma4MoeMultiRequestService *service;
        MailboxState::ObservationWork *work;
      } apply{this, &work};
      MailboxState::CoordinatorCall settlement{
          [](void *opaque) {
            auto &apply = *static_cast<Apply *>(opaque);
            apply.service->coordinator_apply_observation(apply.work);
          },
          &apply};
      mailbox_->run_settlement(*work.reservation, settlement);
      test_only_trace_coordinator_event(
          Gemma4MoeCoordinatorTestEvent::ObservationSettlementAcknowledged,
          work.request_index, work.stage_generation);
      const auto retired_request_index = work.request_index;
      const auto retired_stage_generation = work.stage_generation;
      auto retirement = mailbox_->coordinator.begin_outbound_retirement();
      lease->retire();
      test_only_trace_coordinator_event(
          Gemma4MoeCoordinatorTestEvent::ObservationClaimRetired,
          retired_request_index, retired_stage_generation);
      mailbox_->publish_observation_capacity_available(
          std::move(retirement), retired_request_index,
          retired_stage_generation);
    }
  } catch (...) {
    process_fatal_invariant("Gemma4Moe observation worker");
  }
}

// Backend cancellation can block behind an active Vulkan layer.  It therefore
// has a claim owner and executor independent of primary settlement capacity.
// Completion returns through the already reserved request-control cell.
void Gemma4MoeMultiRequestService::cancellation_worker_main() noexcept {
  try {
    for (;;) {
      bool closed = false;
      auto lease = mailbox_->cancellation_work.wait_take(closed);
      if (!lease) {
        if (closed)
          return;
        continue;
      }
      auto &work = lease->claim();
      if (!work.forwarding_generation ||
          work.request_index >= mailbox_->request_controls.size())
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      bool result = false;
#ifdef VULFORMER_ENABLE_VULKAN
      if (!work.backend || !work.submission.is_valid() ||
          work.submission.request != work.handle.request_id ||
          work.submission.request_epoch != work.handle.request_epoch)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      result = work.backend->cancel_layer(work.handle.request_id,
                                          work.handle.request_epoch);
#else
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
#endif
      auto &cell = *mailbox_->request_controls[work.request_index];
      cell.forwarding_result = result;
      const auto request_index = work.request_index;
      const auto generation = work.forwarding_generation;
      auto retirement = mailbox_->coordinator.begin_outbound_retirement();
      lease->retire();
      retirement.publish_request_control(
          request_index, cell.forwarding_completed_generation, generation);
    }
  } catch (...) {
    process_fatal_invariant("Gemma4Moe cancellation worker");
  }
}

void Gemma4MoeMultiRequestService::coordinator_schedule_cancellation(
    Request &request) noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_ || !request.cancellation_requested ||
      !request.vulkan_attention_pending ||
      request.cancellation_forwarding_published)
    return;
  if (!request.vulkan_submission.is_valid() ||
      request.vulkan_submission.request != request.handle.request_id ||
      request.vulkan_submission.request_epoch != request.handle.request_epoch ||
      request.cancellation_forward_generation ==
          std::numeric_limits<std::uint64_t>::max())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  ++request.cancellation_forward_generation;
  ++counters_.cancellation_forwarding_publications;
  request.cancellation_forwarding_published = true;
  request.cancellation_forwarding = true;
  MailboxState::CancellationWork work;
  work.request_index = request.request_control_index;
  work.forwarding_generation = request.cancellation_forward_generation;
  work.handle = request.handle;
  work.submission = request.vulkan_submission;
  work.backend = vulkan_backend_;
  mailbox_->cancellation_work.publish_authorized(std::move(work));
#else
  (void)request;
#endif
}

void Gemma4MoeMultiRequestService::coordinator_apply_primary(
    void *opaque) noexcept {
  auto &work = *static_cast<MailboxState::PrimaryWork *>(opaque);
  auto *request = find_locked(work.handle);
  if (!request || !request->settlement_reservation ||
      work.reservation != &*request->settlement_reservation)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  switch (work.kind) {
  case MailboxState::PrimaryWork::Kind::Planning:
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  case MailboxState::PrimaryWork::Kind::Sampling: {
    if (request->external_stage != Request::ExternalStage::SamplingInFlight ||
        request->observation_generation != work.observation_generation ||
        !work.logits.is_valid())
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    request->sampling_logits = std::move(work.logits);
    request->sampled_token = work.token;
    request->sampled_terminal = work.terminal;
    request->sampled_stop_reason = work.stop_reason;
    const auto cancelled = coordinator_observe_cancellation(*request);
    // The ready stage is consumed by after_event only after the settlement
    // envelope has been acknowledged. Ordinary execution applies it directly;
    // an enabled tester observer first transfers the retained logits.
    request->external_stage = Request::ExternalStage::ObservationReady;
    coordinator_arm_stage(*request);
    work.release_cpu_resources = work.terminal || cancelled;
    return;
  }
  case MailboxState::PrimaryWork::Kind::ProgressCallback: {
    if (request->external_stage != Request::ExternalStage::ProgressInFlight)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    request->external_stage = Request::ExternalStage::None;
    if (coordinator_observe_cancellation(*request)) {
      finish_cancelled(*request);
      work.release_cpu_resources = true;
      return;
    }
    const auto resume =
        mailbox_->request_controls[request->request_control_index]
            ->resume_generation.load(std::memory_order_acquire);
    const auto resume_settlement = settle_bounded_service_progress_resume(
        work.resume_generation_at_claim, resume);
    request->applied_resume_generation = resume_settlement.consumed_generation;
    if (!work.progress_accepted && !request->sampled_terminal &&
        !resume_settlement.resumed_during_callback) {
      request->progress_blocked = true;
      ++blocked_progress_;
    }
    apply_sampled_continuation({*request, request->sampled_token,
                                request->sampled_terminal,
                                request->sampled_stop_reason});
    test_only_trace_coordinator_event(
        request->progress_blocked
            ? Gemma4MoeCoordinatorTestEvent::ProgressCallbackSettledBlocked
            : Gemma4MoeCoordinatorTestEvent::ProgressCallbackSettledContinued,
        work.request_index, work.stage_generation);
    work.release_cpu_resources =
        request->sampled_terminal || request->progress_blocked;
    return;
  }
  case MailboxState::PrimaryWork::Kind::CompletionCallback:
    if (request->external_stage != Request::ExternalStage::CompletionInFlight)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    request->external_stage = Request::ExternalStage::TerminalReady;
    coordinator_arm_stage(*request);
    return;
  case MailboxState::PrimaryWork::Kind::Physical:
#ifdef VULFORMER_ENABLE_VULKAN
  case MailboxState::PrimaryWork::Kind::DirectCompiledDecode:
  case MailboxState::PrimaryWork::Kind::DeferredVulkan:
#endif
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  }
  ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
}

void Gemma4MoeMultiRequestService::coordinator_apply_observation(
    void *opaque) noexcept {
  auto &work = *static_cast<MailboxState::ObservationWork *>(opaque);
  auto *request = find_locked(work.handle);
  if (!request || !request->settlement_reservation ||
      work.reservation != &*request->settlement_reservation ||
      request->request_control_index != work.request_index ||
      request->external_stage != Request::ExternalStage::ObservationInFlight ||
      request->observation_generation != work.generation)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  request->external_stage = Request::ExternalStage::None;
  coordinator_apply_sampled_token(*request);
}

// Complete the sampled-token transition after optional external observation.
void Gemma4MoeMultiRequestService::coordinator_apply_sampled_token(
    Request &request) noexcept {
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
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      request.cancellation_requested = true;
      finish_cancelled(request);
      return;
    }
  }
  if (request.sampled_terminal)
    mailbox_->finish_execution_control(request.request_control_index);
  request.sampler.accept_selection(
      request.generated.size(),
      request.generation.teacher_forcing.token_for_step(
          request.generated.size()).has_value());
  request.generated.push_back(request.sampled_token);
  ++counters_.generated_tokens;
  if (mailbox_->progress_callback.load(std::memory_order_acquire))
    request.external_stage = Request::ExternalStage::ProgressReady;
  else
    apply_sampled_continuation({request, request.sampled_token,
                                request.sampled_terminal,
                                request.sampled_stop_reason});
  if (request.external_stage == Request::ExternalStage::ProgressReady)
    coordinator_arm_stage(request);
}

void Gemma4MoeMultiRequestService::coordinator_apply_request_control(
    std::size_t index) noexcept {
  if (index >= mailbox_->request_controls.size())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  auto &cell = *mailbox_->request_controls[index];
  const auto ingress = cell.ingress.load(std::memory_order_acquire);
  if (ingress == MailboxState::RequestControlCell::IngressState::Free) {
    // Terminal publication may win while an earlier coalesced control wake is
    // still pending. Its consumption is the final condition for detachment.
    const Gemma4MoeMultiRequestHandle handle{
        ModelExecutionRequestId(
            cell.request_id.load(std::memory_order_relaxed)),
        cell.request_epoch.load(std::memory_order_relaxed)};
    auto *request = find_locked(handle);
    if (!request || request->request_control_index != index)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    coordinator_rearm_stage(*request);
    return;
  }
  if (ingress == MailboxState::RequestControlCell::IngressState::Terminal)
    return;
  const Gemma4MoeMultiRequestHandle handle{
      ModelExecutionRequestId(cell.request_id.load(std::memory_order_relaxed)),
      cell.request_epoch.load(std::memory_order_relaxed)};
  auto *request = find_locked(handle);
  if (!request || request->request_control_index != index)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  const auto completed_forwarding =
      cell.forwarding_completed_generation.load(std::memory_order_acquire);
  if (completed_forwarding) {
#ifdef VULFORMER_ENABLE_VULKAN
    if (!request->cancellation_forwarding ||
        completed_forwarding != request->cancellation_forward_generation)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    request->cancellation_forward_result = cell.forwarding_result;
    request->cancellation_forwarding = false;
    cell.forwarding_completed_generation.store(0, std::memory_order_relaxed);
    // An unlocked planner still borrows this request's prompt and KV owner.
    if (request->provider_cancellation_settled &&
        !request->planning_in_flight && !request->compiled_decode_in_flight &&
        !request->result)
      finish_cancelled(*request);
#else
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
#endif
  }
  coordinator_observe_cancellation(*request);
  const auto resume = cell.resume_generation.load(std::memory_order_acquire);
  if (resume != request->applied_resume_generation &&
      request->external_stage != Request::ExternalStage::ProgressInFlight) {
    request->applied_resume_generation = resume;
    if (request->progress_blocked && !request->cancellation_requested) {
      if (request->unit || request->plan || request->runtime)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      scheduler_->resume_paused_request(
          RequestId{request->handle.request_id.raw_id()},
          request->handle.request_epoch);
      request->progress_blocked = false;
      if (!blocked_progress_)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      --blocked_progress_;
    }
  }
  if (!request->cancellation_requested)
    return;
#ifdef VULFORMER_ENABLE_VULKAN
  coordinator_schedule_cancellation(*request);
#endif
  if (request->external_stage == Request::ExternalStage::SamplingReady) {
    request->sampling_logits = {};
    request->external_stage = Request::ExternalStage::None;
  } else if (request->external_stage == Request::ExternalStage::ProgressReady) {
    request->external_stage = Request::ExternalStage::None;
  }
  if (!request->planning_in_flight && !request->compiled_decode_in_flight &&
      !request->operation && !request->vulkan_attention_pending &&
      request->external_stage == Request::ExternalStage::None &&
      !request->result)
    finish_cancelled(*request);
  test_only_trace_coordinator_event(
      Gemma4MoeCoordinatorTestEvent::CancellationControlApplied, index);
}

void Gemma4MoeMultiRequestService::coordinator_apply_readiness(
    std::size_t index, std::uint64_t generation) noexcept {
  if (index == 0)
    return;
#ifdef VULFORMER_ENABLE_VULKAN
  if (index != 1 || !vulkan_backend_)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  observed_vulkan_readiness_ = ProviderReadinessGeneration(generation);
  vulkan_ready_notifications_.fetch_add(1, std::memory_order_release);
  vulkan_ready_notifications_.notify_all();
  if (test_hold_vulkan_ready_notifications_.load(std::memory_order_acquire)) {
    vulkan_readiness_claim_deferred_ = true;
    return;
  }
  collect_vulkan_ready_routes_locked();
  const auto latest = vulkan_backend_->attention_readiness_generation();
  mailbox_->coordinator.rearm_provider_if_advanced(0, latest.value());
#else
  (void)generation;
  ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
#endif
}

// Continue one request selected by the fixed coordinator-local ready ring.
// The caller has already consumed and acknowledged the event that armed this
// index, so the same member reservation can be transferred into another
// external claim or retired without scanning unrelated active requests.
bool Gemma4MoeMultiRequestService::coordinator_process_ready_request(
    std::size_t index) noexcept {
  if (index >= mailbox_->request_controls.size())
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  auto &control = *mailbox_->request_controls[index];
  const Gemma4MoeMultiRequestHandle handle{
      ModelExecutionRequestId(
          control.request_id.load(std::memory_order_relaxed)),
      control.request_epoch.load(std::memory_order_relaxed)};
  auto *request = find_locked(handle);
  if (!request || request->request_control_index != index)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");

  if (request->external_stage == Request::ExternalStage::TerminalReady)
    publish_terminal(*request);

  // Cancellation intent is published directly in the request-local ingress
  // cell. Observe it immediately before authorizing any ready external stage.
  if (!request->detach_ready && !request->result &&
      coordinator_observe_cancellation(*request)) {
#ifdef VULFORMER_ENABLE_VULKAN
    coordinator_schedule_cancellation(*request);
#endif
    if (request->external_stage == Request::ExternalStage::SamplingReady) {
      request->sampling_logits = {};
      request->external_stage = Request::ExternalStage::None;
    } else if (request->external_stage ==
               Request::ExternalStage::ProgressReady) {
      request->external_stage = Request::ExternalStage::None;
    }
    if (!request->planning_in_flight && !request->compiled_decode_in_flight &&
        !request->operation && !request->vulkan_attention_pending &&
        request->external_stage == Request::ExternalStage::None) {
      finish_cancelled(*request);
      // prepare_terminal() re-arms this exact index. Consume that new
      // continuation only after returning from the current transition.
      return true;
    }
  }

  if (request->external_stage == Request::ExternalStage::TerminalReady)
    publish_terminal(*request);

  if (request->detach_ready) {
    if (mailbox_->coordinator.request_control_pending(index)
#ifdef VULFORMER_ENABLE_VULKAN
        || request->cancellation_forwarding
#endif
    ) {
      coordinator_rearm_stage(*request);
      return true;
    }
    if (!request->settlement_reservation)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    request->settlement_reservation->retire();
    request->settlement_reservation.reset();
    {
      std::lock_guard lock(mailbox_->registry_mutex);
      if (control.request_id.load(std::memory_order_relaxed) !=
              handle.request_id.raw_id() ||
          control.request_epoch.load(std::memory_order_relaxed) !=
              handle.request_epoch ||
          control.ingress.load(std::memory_order_acquire) !=
              MailboxState::RequestControlCell::IngressState::Free)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      control.request_id.store(0, std::memory_order_relaxed);
      control.request_epoch.store(0, std::memory_order_relaxed);
      control.resume_generation.store(0, std::memory_order_relaxed);
      control.forwarding_completed_generation.store(0,
                                                    std::memory_order_relaxed);
      control.forwarding_result = false;
      mailbox_->free_request_controls.push_authorized(index);
    }
    if (requests_.erase(handle.request_id.raw_id()) != 1)
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    return true;
  }

  if (mailbox_->lifecycle != Gemma4MoeMultiRequestLifecycle::Running &&
      mailbox_->lifecycle != Gemma4MoeMultiRequestLifecycle::Stopping)
    return true;
  if (request->external_stage == Request::ExternalStage::ObservationReady) {
    if (!test_logits_observation_enabled_.load(std::memory_order_acquire)) {
      // The sampling worker has already consumed this tensor; without an
      // enabled diagnostic observer no later stage retains the logits.
      request->sampling_logits = {};
      request->external_stage = Request::ExternalStage::None;
      coordinator_apply_sampled_token(*request);
      return true;
    }
    if (!request->settlement_reservation ||
        !request->sampling_logits.is_valid() ||
        mailbox_->observation_work.live() ==
            mailbox_->observation_work.capacity())
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    MailboxState::ObservationWork observation{
        request->handle,
        index,
        &*request->settlement_reservation,
        std::move(request->sampling_logits),
        request->observation_generation,
        request->coordinator_stage_generation};
    request->external_stage = Request::ExternalStage::ObservationInFlight;
    mailbox_->observation_work.publish_authorized(std::move(observation));
    return true;
  }
  if (request->external_stage != Request::ExternalStage::SamplingReady &&
      request->external_stage != Request::ExternalStage::ProgressReady &&
      request->external_stage != Request::ExternalStage::CompletionReady)
    return true;
  if (mailbox_->primary_work.live() == mailbox_->primary_work.capacity()) {
    coordinator_rearm_stage(*request);
    return false;
  }
  if (!request->settlement_reservation)
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  MailboxState::PrimaryWork work;
  work.handle = request->handle;
  work.request_index = index;
  work.terminal_cell_index = request->terminal_cell_index;
  work.reservation = &*request->settlement_reservation;
  work.stage_generation = request->coordinator_stage_generation;
  if (request->external_stage == Request::ExternalStage::SamplingReady) {
    if (request->observation_generation ==
        std::numeric_limits<std::uint64_t>::max())
      ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
    ++request->observation_generation;
    work.kind = MailboxState::PrimaryWork::Kind::Sampling;
    work.observation_generation = request->observation_generation;
    work.logits = std::move(request->sampling_logits);
    work.eos_token_ids = &request->generation.eos_token_ids;
    work.sampler = &request->sampler;
    work.logit_observer = request->generation.logit_observer.for_step(
        request->generated.size());
    work.generated_count = request->generated.size();
    work.teacher_token = request->generation.teacher_forcing.token_for_step(
        work.generated_count);
    work.sampling_draw = work.sampler->prepare_selection(
        request->generated.size(), work.teacher_token.has_value());
    work.maximum_new_tokens = request->generation.max_new_tokens;
    request->external_stage = Request::ExternalStage::SamplingInFlight;
  } else if (request->external_stage == Request::ExternalStage::ProgressReady) {
    work.kind = MailboxState::PrimaryWork::Kind::ProgressCallback;
    work.token = request->sampled_token;
    work.progress = mailbox_->progress_callback.load(std::memory_order_acquire);
    work.callback_generation = work.progress ? work.progress->generation : 0;
    work.resume_generation_at_claim =
        mailbox_->request_controls[request->request_control_index]
            ->resume_generation.load(std::memory_order_acquire);
    request->external_stage = Request::ExternalStage::ProgressInFlight;
  } else {
    work.kind = MailboxState::PrimaryWork::Kind::CompletionCallback;
    work.completion =
        mailbox_->completion_callback.load(std::memory_order_acquire);
    work.callback_generation =
        work.completion ? work.completion->generation : 0;
    request->external_stage = Request::ExternalStage::CompletionInFlight;
  }
  mailbox_->publish_primary_work(std::move(work));
  return true;
}

// After each acknowledged event the coordinator consumes only coalesced
// request indices whose state can advance, then schedules lower work. It never
// scans the active registry as a steady-state wake mechanism.
void Gemma4MoeMultiRequestService::coordinator_after_event() noexcept {
  try {
    // Process the cohort that was armed before this hook. A continuation that
    // re-arms itself waits for the already-pending control or worker wake;
    // consuming it recursively here could spin behind that prerequisite.
    const auto ready_count = mailbox_->coordinator_ready.size();
    for (std::size_t count = 0; count < ready_count; ++count) {
      auto ready = mailbox_->take_coordinator_ready();
      if (!ready)
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      const auto [index, generation] = *ready;
      auto &control = *mailbox_->request_controls[index];
      const Gemma4MoeMultiRequestHandle handle{
          ModelExecutionRequestId(
              control.request_id.load(std::memory_order_relaxed)),
          control.request_epoch.load(std::memory_order_relaxed)};
      auto *request = find_locked(handle);
      if (!request || request->request_control_index != index ||
          request->coordinator_stage_generation != generation)
        process_fatal_invariant("Gemma4Moe coordinator target generation");
      test_only_trace_coordinator_event(
          Gemma4MoeCoordinatorTestEvent::CoordinatorTargetConsumed, index,
          generation);
      if (!coordinator_process_ready_request(index))
        break;
    }
    if (mailbox_->lifecycle != Gemma4MoeMultiRequestLifecycle::Running &&
        mailbox_->lifecycle != Gemma4MoeMultiRequestLifecycle::Stopping)
      return;
#ifdef VULFORMER_ENABLE_VULKAN
    // Already-ready providers and saturated fresh cohorts are independent of
    // later plans. Keep each claim on its existing bounded primary executor.
    const auto publish_vulkan_ready =
        [&](PhysicalRoundCompleteness completeness) {
          while (mailbox_->primary_work.live() <
                 mailbox_->primary_work.capacity()) {
            if (auto deferred = claim_deferred_vulkan_round_coordinator()) {
              MailboxState::PrimaryWork work;
              work.kind = MailboxState::PrimaryWork::Kind::DeferredVulkan;
              work.deferred.emplace(std::move(*deferred));
              mailbox_->publish_primary_work(std::move(work));
              continue;
            }
            auto physical = claim_physical_round_coordinator(completeness);
            if (!physical)
              break;
            MailboxState::PrimaryWork work;
            work.kind = MailboxState::PrimaryWork::Kind::Physical;
            work.physical.emplace(std::move(*physical));
            mailbox_->publish_primary_work(std::move(work));
          }
        };
    if (vulkan_backend_)
      publish_vulkan_ready(PhysicalRoundCompleteness::SaturatedOnly);
#endif
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_ &&
        mailbox_->primary_work.live() < mailbox_->primary_work.capacity()) {
      if (auto direct = claim_direct_compiled_decode_coordinator()) {
        MailboxState::PrimaryWork work;
        work.kind = MailboxState::PrimaryWork::Kind::DirectCompiledDecode;
        work.direct_compiled_decode.emplace(std::move(*direct));
        mailbox_->publish_primary_work(std::move(work));
        return;
      }
      if (direct_compiled_decode_probe_waiting_)
        return;
    }
#endif
    while (mailbox_->primary_work.live() < mailbox_->primary_work.capacity()) {
      auto planning = claim_planning_coordinator();
      if (!planning)
        break;
      MailboxState::PrimaryWork work;
      work.kind = MailboxState::PrimaryWork::Kind::Planning;
      work.reservation = planning->reservation;
      work.planning.emplace(std::move(*planning));
      mailbox_->publish_primary_work(std::move(work));
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_backend_) {
      publish_vulkan_ready(mailbox_->planning_requests
                               ? PhysicalRoundCompleteness::SaturatedOnly
                               : PhysicalRoundCompleteness::Any);
      return;
    }
#endif
    if (mailbox_->planning_requests ||
        mailbox_->primary_work.live() == mailbox_->primary_work.capacity())
      return;
    if (auto physical =
            claim_physical_round_coordinator(PhysicalRoundCompleteness::Any)) {
      MailboxState::PrimaryWork work;
      work.kind = MailboxState::PrimaryWork::Kind::Physical;
      work.physical.emplace(std::move(*physical));
      mailbox_->publish_primary_work(std::move(work));
    }
  } catch (...) {
    process_fatal_invariant("Gemma4Moe coordinator transition");
  }
}

// Request-count scalars are changed only by the coordinator. Snapshot commands
// can therefore copy them without traversing the active request registry or
// acquiring a lower-owner lock.
void Gemma4MoeMultiRequestService::coordinator_begin_execution(
    Request &request) noexcept {
  if (request.phase == Gemma4MoeMultiRequestPhase::Executing)
    return;
  if (!mailbox_->pending_requests || request.result)
    process_fatal_invariant("Gemma4Moe begin-execution accounting");
  --mailbox_->pending_requests;
  ++mailbox_->executing_requests;
}

void Gemma4MoeMultiRequestService::coordinator_publish_pending(
    Request &request) noexcept {
  if (request.phase != Gemma4MoeMultiRequestPhase::Executing ||
      !mailbox_->executing_requests || request.result)
    process_fatal_invariant("Gemma4Moe pending-state accounting");
  --mailbox_->executing_requests;
  ++mailbox_->pending_requests;
  request.phase = Gemma4MoeMultiRequestPhase::Pending;
}

void Gemma4MoeMultiRequestService::coordinator_retire_active(
    Request &request) noexcept {
  mailbox_->finish_execution_control(request.request_control_index);
  if (request.result)
    process_fatal_invariant("Gemma4Moe active request retirement");
  if (request.phase == Gemma4MoeMultiRequestPhase::Pending) {
    if (!mailbox_->pending_requests)
      process_fatal_invariant("Gemma4Moe pending request accounting");
    --mailbox_->pending_requests;
    return;
  }
  if (!mailbox_->executing_requests ||
      request.phase == Gemma4MoeMultiRequestPhase::ResultWaiting ||
      request.phase == Gemma4MoeMultiRequestPhase::Cancelled)
    process_fatal_invariant("Gemma4Moe executing request accounting");
  --mailbox_->executing_requests;
}

// Freeze the Close-cutoff POD for Snapshot callers rejected behind Close.
void Gemma4MoeMultiRequestService::publish_snapshot_pod() noexcept {
  MailboxState::SnapshotPod pod;
  pod.lifecycle = mailbox_->lifecycle;
  pod.counters = counters_;
  pod.pending = mailbox_->public_pending();
  pod.executing = mailbox_->public_executing();
  pod.retained_results =
      mailbox_->retained_results.load(std::memory_order_acquire);
  pod.physical_ready = physical_ready_.ready_count();
  pod.physical_outstanding_claims = physical_ready_.outstanding_claims();
  pod.kv_used_pages = kv_used_page_count();
  pod.kv_used_slots = kv_used_slot_count();
  std::lock_guard lock(mailbox_->snapshot_pod_mutex);
  mailbox_->published_pod = pod;
}

bool Gemma4MoeMultiRequestService::coordinator_drained_after_close() noexcept {
  if (!mailbox_->close_applied || !requests_.empty() ||
      active_service_phases_ || mailbox_->primary_work.live() ||
      mailbox_->pending_requests || mailbox_->cancellation_work.live() ||
      mailbox_->executing_requests || mailbox_->planning_requests ||
      mailbox_->pending_admissions || mailbox_->observation_work.live() ||
      !mailbox_->coordinator_ready.empty())
    return false;
#ifdef VULFORMER_ENABLE_VULKAN
  if (!staged_unit_starts_.empty() ||
      (deferred_vulkan_origins_ && !deferred_vulkan_origins_->empty()))
    return false;
#endif
  return true;
}

bool Gemma4MoeMultiRequestService::has_ready_vulkan_round_locked()
    const noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_)
    return false;
  if (has_new_provider_routes(*vulkan_backend_,
                                     observed_vulkan_readiness_))
    return true;
  if (test_hold_vulkan_ready_notifications_.load(std::memory_order_acquire))
    return false;
  if (std::none_of(deferred_vulkan_resume_slots_.begin(),
                   deferred_vulkan_resume_slots_.end(),
                   [](const auto &slot) { return slot.has_value(); }))
    return false;
  populate_deferred_vulkan_candidates_locked(
      deferred_vulkan_predicate_candidates_);
  return select_deferred_vulkan_unit(deferred_vulkan_predicate_candidates_,
                                     limits_.max_batch_members,
                                     limits_.max_packed_rows)
      .has_value();
#else
  return false;
#endif
}

void Gemma4MoeMultiRequestService::
    collect_vulkan_ready_routes_locked() noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
  if (!vulkan_backend_)
    return;
  if (test_hold_vulkan_ready_notifications_.load(std::memory_order_acquire)) {
    vulkan_readiness_claim_deferred_ = true;
    return;
  }
  vulkan_readiness_claim_deferred_ = false;
  while (auto route = vulkan_backend_->claim_attention_ready_route()) {
    auto &request = vulkan_route_targets_->resolve(*route);
    // A helper may observe provider readiness after the backend publishes it
    // but before the originating helper retains its deferred service round.
    // The request/epoch-bound route remains the exact authority for that
    // in-flight operation; retain_deferred_vulkan_round() establishes the
    // pending flag before this stored route can be resumed.
    const bool exact_running_attention =
        request.phase == Gemma4MoeMultiRequestPhase::Executing &&
        request.unit && request.operation &&
        request.operation->yielded_kind ==
            ServingYieldedOperationKind::Gemma4MoeUnit &&
        request.operation->unit_kind == ModelExecutionUnitKind::Layer &&
        request.unit->unit_kind == ModelExecutionUnitKind::Layer &&
        request.operation->unit_identity == request.unit->unit_identity;
    if (!exact_running_attention || request.vulkan_ready)
      process_fatal_invariant("Gemma4Moe Vulkan readiness association");
    request.vulkan_ready = *route;
  }
#endif
}

std::optional<Gemma4MoeMultiRequestResult>
Gemma4MoeMultiRequestService::wait_result(Gemma4MoeMultiRequestHandle handle) {
  return mailbox_->wait_result(handle);
}

std::shared_ptr<const ServiceExecutionActivity>
Gemma4MoeMultiRequestService::execution_activity() const noexcept {
  return mailbox_->execution_activity;
}

void Gemma4MoeMultiRequestService::set_completion_callback(
    std::function<void(std::uint64_t)> completion_callback) {
  std::shared_ptr<MailboxState::CompletionCallbackOwner> prepared;
  if (completion_callback) {
    prepared = std::make_shared<MailboxState::CompletionCallbackOwner>();
    prepared->callback = std::move(completion_callback);
  }
  std::lock_guard lock(mailbox_->callback_registry_mutex);
  if (mailbox_->next_callback_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("Gemma4Moe callback registry generation");
  const auto generation = ++mailbox_->next_callback_generation;
  if (prepared)
    prepared->generation = generation;
  mailbox_->completion_callback.store(std::move(prepared),
                                      std::memory_order_release);
}

void Gemma4MoeMultiRequestService::set_progress_callback(
    std::function<bool(std::uint64_t, std::int64_t)> progress_callback) {
  std::shared_ptr<MailboxState::ProgressCallbackOwner> prepared;
  if (progress_callback) {
    prepared = std::make_shared<MailboxState::ProgressCallbackOwner>();
    prepared->callback = std::move(progress_callback);
  }
  std::lock_guard lock(mailbox_->callback_registry_mutex);
  if (mailbox_->next_callback_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("Gemma4Moe callback registry generation");
  const auto generation = ++mailbox_->next_callback_generation;
  if (prepared)
    prepared->generation = generation;
  mailbox_->progress_callback.store(std::move(prepared),
                                    std::memory_order_release);
}

void Gemma4MoeMultiRequestService::resume_progress(
    Gemma4MoeMultiRequestHandle handle) noexcept {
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
        ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
      cell.resume_generation.store(generation + 1, std::memory_order_release);
      mailbox_->coordinator.publish_request_control(index);
      return;
    }
  } catch (...) {
    ::vulformer::process_fatal_invariant("gemma4 moe multi request service invariant");
  }
}

Gemma4MoeMultiRequestSnapshot Gemma4MoeMultiRequestService::snapshot() const {
  Gemma4MoeMultiRequestSnapshot result;
  struct SnapshotContext {
    const Gemma4MoeMultiRequestService *service = nullptr;
    MailboxState::SnapshotPod pod;
  } context{this};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<SnapshotContext *>(opaque);
        const auto &service = *context.service;
        context.pod.lifecycle = service.mailbox_->lifecycle;
        context.pod.counters = service.counters_;
        context.pod.pending = service.mailbox_->public_pending();
        context.pod.executing = service.mailbox_->public_executing();
        context.pod.physical_ready = service.physical_ready_.ready_count();
        context.pod.physical_outstanding_claims =
            service.physical_ready_.outstanding_claims();
        context.pod.kv_used_pages = service.kv_used_page_count();
        context.pod.kv_used_slots = service.kv_used_slot_count();
      },
      &context};
  auto &mailbox = *const_cast<MailboxState *>(mailbox_.get());
  if (!mailbox.coordinator.stopped() && mailbox.try_run_snapshot(call)) {
    // The coordinator response already populated the caller-owned POD.
  } else if (mailbox.coordinator.stopped()) {
    std::lock_guard lock(mailbox.snapshot_pod_mutex);
    if (!mailbox.final_pod_ready)
      process_fatal_invariant("Gemma4Moe final snapshot publication");
    context.pod = mailbox.final_pod;
  } else {
    // Close won the same inbound-mutex cutoff as the rejected Snapshot. Its
    // persistent response completes after Stopping and the frozen POD have
    // both been published, without waiting for the full service drain.
    mailbox.close_call.wait();
    if (mailbox.coordinator.stopped()) {
      std::lock_guard lock(mailbox.snapshot_pod_mutex);
      if (!mailbox.final_pod_ready)
        process_fatal_invariant("Gemma4Moe final snapshot publication");
      context.pod = mailbox.final_pod;
    } else {
      std::lock_guard lock(mailbox.snapshot_pod_mutex);
      context.pod = mailbox.published_pod;
    }
  }
  result.lifecycle = context.pod.lifecycle;
  result.limits = limits_;
  result.owns_cpu_runtime = owns_runtime_;
  result.counters = context.pod.counters;
  result.counters.collected_results =
      mailbox_->collected_results.load(std::memory_order_acquire);
  result.pending = context.pod.pending;
  result.executing = context.pod.executing;
  result.retained_results =
      mailbox_->retained_results.load(std::memory_order_acquire);
  result.kv_used_pages = context.pod.kv_used_pages;
  result.kv_used_slots = context.pod.kv_used_slots;
#ifdef VULFORMER_ENABLE_VULKAN
  if (gpu_kv_runtime_) {
    result.kv_total_pages = gpu_kv_total_pages_;
    result.kv_total_slots = limits_.max_active_requests;
  } else
#endif
  {
    result.kv_total_pages = page_manager_->total_pages();
    result.kv_total_slots = page_manager_->total_slots();
  }
  result.m17_runtime = runtime_->snapshot();
  result.physical_ready = context.pod.physical_ready;
  result.physical_outstanding_claims = context.pod.physical_outstanding_claims;
  {
    std::lock_guard snapshot_lock(mailbox_->physical_batcher_snapshot_mutex);
    result.physical_batcher = mailbox_->physical_batcher_snapshot.snapshot();
  }
  return result;
}

// Apply the irreversible Close transition on the coordinator thread.
void Gemma4MoeMultiRequestService::apply_close_on_coordinator(void *opaque) {
  auto &service = *static_cast<Gemma4MoeMultiRequestService *>(opaque);
  auto &mailbox = *service.mailbox_;
  mailbox.lifecycle = Gemma4MoeMultiRequestLifecycle::Stopping;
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
      process_fatal_invariant("Gemma4Moe close ingress transition");
    if (expected == MailboxState::RequestControlCell::IngressState::Terminal)
      continue;
    request->cancellation_requested = true;
#ifdef VULFORMER_ENABLE_VULKAN
    if (request->vulkan_attention_pending) {
      service.coordinator_schedule_cancellation(*request);
      continue;
    }
#endif
    if (!request->planning_in_flight && !request->compiled_decode_in_flight &&
        !request->operation &&
        request->external_stage == Request::ExternalStage::None &&
        !request->result)
      service.finish_cancelled(*request);
  }
  mailbox.cpu_producer_stop.request_stop();
  service.publish_snapshot_pod();
}

// Freeze admission under short gates; the returned handoff publishes outside.
std::optional<BoundedServiceCoordinator::ClosePublication>
Gemma4MoeMultiRequestService::arm_close_cutoff_locked() {
  const bool already_stopped = mailbox_->coordinator.stopped();
  if (already_stopped)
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

// Wait for coordinator settlement after the caller has released mailbox gates.
void Gemma4MoeMultiRequestService::await_close_settlement(
    bool already_stopped) {
  if (!already_stopped)
    mailbox_->close_call.wait();
  mailbox_->coordinator.join();
}

// Close and join every outbound executor after coordinator producers stop.
void Gemma4MoeMultiRequestService::join_mailbox_workers() {
  std::vector<std::thread> workers;
  std::thread observation_worker;
  std::thread cancellation_worker;
  // Transfer thread ownership under the lifecycle gate, then perform blocking
  // joins without retaining any service mutex.
  {
    std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
    mailbox_->primary_work.close();
    mailbox_->observation_work.close();
    mailbox_->cancellation_work.close();
    workers.swap(mailbox_->workers);
    observation_worker = std::move(mailbox_->observation_worker);
    cancellation_worker = std::move(mailbox_->cancellation_worker);
  }
  for (auto &worker : workers)
    if (worker.joinable() && worker.get_id() != std::this_thread::get_id())
      worker.join();
  if (mailbox_->primary_source)
    mailbox_->primary_source.release();
  if (observation_worker.joinable())
    observation_worker.join();
  if (cancellation_worker.joinable())
    cancellation_worker.join();
}

// Stop the privately owned CPU runtime after all service executors are joined.
void Gemma4MoeMultiRequestService::shutdown_owned_cpu_runtime() {
#ifdef VULFORMER_ENABLE_VULKAN
  // Request/physical drain precedes shutdown; retained completion sources no
  // longer publish work and must release their producer before runtime close.
  if (vulkan_backend_)
    vulkan_backend_->release_runnable_sources();
#endif
  if (owns_runtime_ && runtime_->shutdown() != CpuShutdownStatus::Complete)
    process_fatal_invariant("Gemma4Moe CPU runtime shutdown");
}

void Gemma4MoeMultiRequestService::shutdown() {
  const bool callback_reentry =
      active_gemma4_moe_callback_owner == mailbox_.get();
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
    // Earlier reserved submitters can now acquire admission and
    // publish/abandon.
    if (close)
      close->publish();
    if (callback_reentry)
      return;
    await_close_settlement(already_stopped);
    join_mailbox_workers();
    shutdown_owned_cpu_runtime();
  } catch (...) {
    process_fatal_invariant("Gemma4Moe shutdown");
  }
}

// Install an unlocked planning interlock without retaining coordinator state.
void Gemma4MoeMultiRequestService::test_only_set_planning_hook(
    void *context, void (*hook)(void *) noexcept) noexcept {
  if ((context == nullptr) != (hook == nullptr))
    process_fatal_invariant("Gemma4Moe planning test hook");
  if (!hook) {
    test_planning_hook_.store(nullptr, std::memory_order_release);
    test_planning_hook_context_.store(nullptr, std::memory_order_relaxed);
    return;
  }
  test_planning_hook_context_.store(context, std::memory_order_relaxed);
  test_planning_hook_.store(hook, std::memory_order_release);
}

void Gemma4MoeMultiRequestService::test_only_set_next_admitted_work_hook(
    std::function<void()> hook) {
  std::lock_guard lock(test_mutex_);
  test_admitted_work_hook_ = std::move(hook);
}

void Gemma4MoeMultiRequestService::test_only_wait_submission_preparation() {
  std::unique_lock lock(test_mutex_);
  if (!std::exchange(test_hold_submission_preparation_, false))
    return;
  test_submission_preparation_entered_ = true;
  test_condition_.notify_all();
  test_condition_.wait(lock,
                       [&] { return test_submission_preparation_released_; });
}

bool Gemma4MoeMultiRequestService::test_only_close_requested() const noexcept {
  return mailbox_->coordinator.close_requested();
}

#ifdef VULFORMER_ENABLE_VULKAN
void Gemma4MoeMultiRequestService::test_only_substitute_running_operation_kind(
    Gemma4MoeMultiRequestHandle handle, ServingYieldedOperationKind kind) {
  struct Context {
    Gemma4MoeMultiRequestService *service;
    Gemma4MoeMultiRequestHandle handle;
    ServingYieldedOperationKind kind;
  } context{this, handle, kind};
  MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto *request = context.service->find_locked(context.handle);
        if (!request || !request->operation)
          process_fatal_invariant("AEXT6 Gemma4Moe running operation");
        if (!request->vulkan_attention_pending)
          process_fatal_invariant("AEXT6 Gemma4Moe origin not retained");
        request->operation->yielded_kind = context.kind;
      },
      &context};
  mailbox_->run_snapshot(call);
}
#endif

void Gemma4MoeMultiRequestService::test_only_cancel_at_unit_index(
    int unit_index) {
  if (unit_index < 0 ||
      unit_index >= static_cast<int>(model_->config().layer_count + 2))
    throw std::invalid_argument("invalid Gemma4Moe cancellation unit index");
  std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
  if (mailbox_->workers_started || !requests_.empty())
    throw std::logic_error(
        "Gemma4Moe unit cancellation must be selected before submission");
  test_cancel_unit_index_ = unit_index;
}

void Gemma4MoeMultiRequestService::test_only_hold_next_admitted_work(
    bool hold) {
  std::lock_guard lock(test_mutex_);
  if (hold) {
    test_hold_work_ = true;
    test_work_entered_ = false;
    test_work_released_ = false;
  } else {
    test_work_released_ = true;
    test_condition_.notify_all();
  }
}

bool Gemma4MoeMultiRequestService::test_only_wait_inside_admitted_work() {
  std::unique_lock lock(test_mutex_);
  test_condition_.wait(lock, [&] { return test_work_entered_; });
  return true;
}

void Gemma4MoeMultiRequestService::test_only_hold_next_before_admission(
    bool hold) {
  std::lock_guard lock(test_mutex_);
  if (hold) {
    test_hold_before_admission_ = true;
    test_before_admission_entered_ = false;
    test_before_admission_released_ = false;
  } else {
    test_before_admission_released_ = true;
    test_condition_.notify_all();
  }
}

bool Gemma4MoeMultiRequestService::test_only_wait_before_admission() {
  std::unique_lock lock(test_mutex_);
  test_condition_.wait(lock, [&] { return test_before_admission_entered_; });
  return true;
}

void Gemma4MoeMultiRequestService::test_only_enable_last_logits_observation() {
  std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
  if (mailbox_->workers_started)
    throw std::logic_error(
        "Gemma4Moe logit observation must be enabled before start");
  std::lock_guard test_lock(test_mutex_);
  const auto capacity = checked_multiply(
      limits_.max_prompt_tokens, model_->config().vocabulary_size,
      "Gemma4Moe logit observation capacity overflows");
  test_last_logits_.reserve(capacity);
  test_logits_observation_enabled_.store(true, std::memory_order_release);
}

void Gemma4MoeMultiRequestService::test_only_hold_next_diagnostic_observation(
    bool hold) {
  if (hold)
    test_only_enable_last_logits_observation();
  std::lock_guard lock(test_mutex_);
  if (hold) {
    test_hold_diagnostic_observation_ = true;
    test_diagnostic_observation_entered_ = false;
    test_diagnostic_observation_released_ = false;
  } else {
    test_diagnostic_observation_released_ = true;
    test_condition_.notify_all();
  }
}

bool Gemma4MoeMultiRequestService::
    test_only_wait_inside_diagnostic_observation() {
  std::unique_lock lock(test_mutex_);
  test_condition_.wait(lock,
                       [&] { return test_diagnostic_observation_entered_; });
  return true;
}

void Gemma4MoeMultiRequestService::test_only_hold_vulkan_ready_notifications(
    bool hold) {
#ifdef VULFORMER_ENABLE_VULKAN
  test_hold_vulkan_ready_notifications_.store(hold, std::memory_order_release);
  if (!hold) {
    const auto generation =
        vulkan_backend_->attention_readiness_generation().value();
    if (generation)
      mailbox_->coordinator.publish_provider_ready(0, generation);
  }
#else
  (void)hold;
#endif
}

bool Gemma4MoeMultiRequestService::test_only_wait_vulkan_ready_notifications(
    std::uint64_t count) {
#ifdef VULFORMER_ENABLE_VULKAN
  auto observed = vulkan_ready_notifications_.load(std::memory_order_acquire);
  while (observed < count) {
    vulkan_ready_notifications_.wait(observed, std::memory_order_acquire);
    observed = vulkan_ready_notifications_.load(std::memory_order_acquire);
  }
  return true;
#else
  (void)count;
  return false;
#endif
}

// Publish the test observer atomically so production execution sees null by
// default.
void Gemma4MoeMultiRequestService::test_only_set_coordinator_event_hook(
    void *context, Gemma4MoeCoordinatorTestHook hook) noexcept {
  if ((context == nullptr) != (hook == nullptr))
    process_fatal_invariant("Gemma4Moe coordinator test hook");
  if (!hook) {
    test_coordinator_hook_.store(nullptr, std::memory_order_release);
    test_coordinator_hook_context_.store(nullptr, std::memory_order_release);
    return;
  }
  test_coordinator_hook_context_.store(context, std::memory_order_relaxed);
  test_coordinator_hook_.store(hook, std::memory_order_release);
}

// Invoke the installed non-owning test observer for one exact ordering point.
void Gemma4MoeMultiRequestService::test_only_trace_coordinator_event(
    Gemma4MoeCoordinatorTestEvent event, std::size_t request_index,
    std::uint64_t stage_generation) const noexcept {
  const auto hook = test_coordinator_hook_.load(std::memory_order_acquire);
  if (!hook)
    return;
  auto *context =
      test_coordinator_hook_context_.load(std::memory_order_relaxed);
  if (!context)
    process_fatal_invariant("Gemma4Moe coordinator test context");
  hook(context, {event, request_index, stage_generation});
}

std::vector<float> Gemma4MoeMultiRequestService::test_only_last_logits() const {
  if (!test_logits_observation_enabled_.load(std::memory_order_acquire))
    throw std::logic_error("Gemma4Moe logit observation was not enabled");
  std::lock_guard lock(test_mutex_);
  return test_last_logits_;
}

void Gemma4MoeMultiRequestService::test_only_enable_conformance_capture() {
  std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
  if (mailbox_->workers_started || !requests_.empty())
    throw std::logic_error(
        "Gemma4Moe conformance capture must be enabled before submission");
  std::lock_guard test_lock(test_mutex_);
  test_expert_claim_member_storage_.resize(limits_.max_active_requests);
  test_expert_claim_capture_.enabled = true;
  test_expert_claim_capture_.members =
      std::span<Gemma4MoeExpertClaimMemberEvidence>(
          test_expert_claim_member_storage_);
  test_logits_capture_.clear();
  test_logits_capture_.reserve(limits_.max_active_requests);
  const auto float_capacity = checked_multiply(
      limits_.max_prompt_tokens, model_->config().vocabulary_size,
      "Gemma4Moe conformance capture capacity overflows");
  test_last_logits_.reserve(float_capacity);
  for (std::size_t index = 0; index < limits_.max_active_requests; ++index)
    test_logits_capture_.push_back(
        {ModelExecutionRequestId(0), std::vector<float>(float_capacity), 0});
  test_conformance_capture_enabled_ = true;
  test_logits_observation_enabled_.store(true, std::memory_order_release);
}

Gemma4MoeTestExpertClaimEvidence
Gemma4MoeMultiRequestService::test_only_expert_claim_evidence() const {
  std::lock_guard lock(test_mutex_);
  if (!test_conformance_capture_enabled_)
    throw std::logic_error("Gemma4Moe conformance capture is not enabled");
  return {test_expert_claim_capture_.expert_id,
          test_expert_claim_capture_.projection,
          test_expert_claim_capture_.semantic,
          {test_expert_claim_member_storage_.begin(),
           test_expert_claim_member_storage_.begin() +
               test_expert_claim_capture_.captured_members}};
}

std::vector<float> Gemma4MoeMultiRequestService::test_only_logits_for_request(
    ModelExecutionRequestId request_id) const {
  std::lock_guard lock(test_mutex_);
  if (!test_conformance_capture_enabled_)
    throw std::logic_error("Gemma4Moe conformance capture is not enabled");
  for (const auto &capture : test_logits_capture_)
    if (capture.request_id == request_id)
      return {capture.storage.begin(), capture.storage.begin() + capture.size};
  return {};
}

} // namespace vulformer
