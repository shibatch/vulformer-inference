#include "core/source_location.hpp"
#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/deepseek/deepseek_cpu_physical_batcher_plan.hpp"
#include "execution/architectures/deepseek/deepseek_service_composition.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "execution/service_runtime/bounded_service_state.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace vulformer {
using deepseek_service_detail::checked_add;
using deepseek_service_detail::checked_multiply;

namespace {
thread_local const void *active_deepseek_callback_owner = nullptr;

// Mark one external callback so a reentrant Close publishes without waiting
// for the same callback settlement on the calling thread.
class DeepSeekCallbackReentryScope {
public:
  explicit DeepSeekCallbackReentryScope(const void *owner) noexcept
      : previous_(std::exchange(active_deepseek_callback_owner, owner)) {}
  ~DeepSeekCallbackReentryScope() {
    active_deepseek_callback_owner = previous_;
  }

private:
  const void *previous_ = nullptr;
};

} // namespace

template <typename Policy>
class DeepSeekServiceComposition<Policy>::CompactReservationAuthority final
    : public ServingTokenReservationAuthority {
private:
  struct Reservation {
    RequestId request;
    int token_capacity = 0;
    bool occupied = false;
  };
  using ReservationIterator = std::vector<Reservation>::iterator;
  using ConstReservationIterator = std::vector<Reservation>::const_iterator;

public:
  CompactReservationAuthority(std::size_t max_requests,
                              std::size_t max_tokens_per_request)
      : max_tokens_per_request_(max_tokens_per_request) {
    reserve_request_slots(max_requests);
  }

  void reserve_request_slots(std::size_t max_requests) {
    const auto total =
        checked_multiply(max_requests, max_tokens_per_request_,
                         Policy::diagnostic(" token reservation"));
    if (total > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument(
          Policy::diagnostic(" token reservation is not representable"));
    std::lock_guard lock(mutex_);
    reservations_.resize(max_requests);
    total_token_capacity_ = static_cast<int>(total);
  }

  int total_token_capacity() const override {
    std::lock_guard lock(mutex_);
    return total_token_capacity_;
  }
  int maximum_request_token_capacity() const override {
    if (max_tokens_per_request_ >
        static_cast<std::size_t>(std::numeric_limits<int>::max()))
      process_fatal_invariant("compact MLA token reservation");
    return static_cast<int>(max_tokens_per_request_);
  }

  ServingTokenReservationStatus
  reserve_initial_tokens(RequestId request, int token_capacity) override {
    std::lock_guard lock(mutex_);
    if (token_capacity <= 0)
      process_fatal_invariant("compact MLA token reservation");
    if (empty_request_capacity_status(token_capacity) ==
        ServingTokenReservationStatus::PermanentCapacityExceeded)
      return ServingTokenReservationStatus::PermanentCapacityExceeded;
    const auto found = find(request);
    if (found != reservations_.end())
      process_fatal_invariant("compact MLA token reservation");
    const auto available =
        std::find_if(reservations_.begin(), reservations_.end(),
                     [](const auto &entry) { return !entry.occupied; });
    if (available == reservations_.end())
      return ServingTokenReservationStatus::TransientCapacityExceeded;
    available->request = request;
    available->token_capacity = token_capacity;
    available->occupied = true;
    ++used_;
    return ServingTokenReservationStatus::Reserved;
  }

  ServingTokenReservationStatus
  ensure_token_capacity(RequestId request, int required_tokens) override {
    std::lock_guard lock(mutex_);
    const auto found = find(request);
    if (found == reservations_.end() || required_tokens <= 0)
      process_fatal_invariant("compact MLA token reservation");
    if (empty_request_capacity_status(required_tokens) ==
        ServingTokenReservationStatus::PermanentCapacityExceeded)
      return ServingTokenReservationStatus::PermanentCapacityExceeded;
    found->token_capacity = std::max(found->token_capacity, required_tokens);
    return ServingTokenReservationStatus::Reserved;
  }

  void release_tokens(RequestId request) override {
    std::lock_guard lock(mutex_);
    const auto found = find(request);
    if (found == reservations_.end() || !used_)
      process_fatal_invariant("compact MLA token reservation");
    *found = {};
    --used_;
  }

  bool has_token_reservation(RequestId request) const override {
    std::lock_guard lock(mutex_);
    return find(request) != reservations_.end();
  }

  int reserved_token_capacity(RequestId request) const override {
    std::lock_guard lock(mutex_);
    const auto found = find(request);
    return found == reservations_.end() ? 0 : found->token_capacity;
  }

  int request_allocation_units(RequestId request) const override {
    std::lock_guard lock(mutex_);
    return find(request) == reservations_.end() ? 0 : 1;
  }

  int used_allocation_units() const override {
    std::lock_guard lock(mutex_);
    if (used_ > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      process_fatal_invariant("compact MLA token reservation");
    return static_cast<int>(used_);
  }

private:
  ReservationIterator find(RequestId request) {
    return std::find_if(reservations_.begin(), reservations_.end(),
                        [&](const auto &entry) {
                          return entry.occupied && entry.request == request;
                        });
  }
  ConstReservationIterator find(RequestId request) const {
    return std::find_if(reservations_.begin(), reservations_.end(),
                        [&](const auto &entry) {
                          return entry.occupied && entry.request == request;
                        });
  }

  std::size_t max_tokens_per_request_ = 0;
  int total_token_capacity_ = 0;
  mutable std::mutex mutex_;
  std::vector<Reservation> reservations_;
  std::size_t used_ = 0;
};

template <typename Policy>
struct DeepSeekServiceComposition<Policy>::PrimaryWork {
  enum class Kind {
    Planning,
    Physical,
    Sampling,
    ProgressCallback,
    CompletionCallback
  } kind = Kind::Physical;
  std::optional<PlanningClaim> planning;
  std::optional<FreshPhysicalRoundClaim> physical;
  Handle handle;
  std::size_t request_index = 0;
  BoundedServiceCoordinator::SettlementReservation *reservation = nullptr;
  TensorHandle logits;
  const std::set<std::int64_t> *eos_token_ids = nullptr;
  RequestSamplerState *sampler = nullptr;
  GenerationTokenConstraint *output_constraint = nullptr;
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
  std::uint64_t resume_generation_at_claim = 0;
  std::int64_t token = 0;
  bool terminal = false;
  bool progress_accepted = true;
  GreedyGenerationStopReason stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
};

template <typename Policy>
struct DeepSeekServiceComposition<Policy>::ObservationWork {};

// Optional materialization uses the common history registry. Compact state
// owns its arrays and physical charge; no generation authority survives here.
template <typename Policy>
struct DeepSeekServiceComposition<Policy>::RetainedMla final
    : RetainedKvMaterialization {
  std::shared_ptr<MlaState> state;
  std::size_t processed_tokens() const noexcept override {
    return state ? state->committed_tokens() : 0;
  }
};

template <typename Policy> struct DeepSeekServiceComposition<Policy>::Request {
  enum class ExternalStage {
    None,
    SamplingReady,
    SamplingInFlight,
    ProgressReady,
    ProgressInFlight,
    CompletionReady,
    CompletionInFlight,
    TerminalReady,
  } external_stage = ExternalStage::None;
  Handle handle;
  std::optional<BoundedServiceCoordinator::SettlementReservation>
      settlement_reservation;
  std::size_t request_control_index = 0;
  std::size_t terminal_cell_index = 0;
  std::uint64_t applied_resume_generation = 0;
  std::uint64_t coordinator_stage_generation = 0;
  bool cancellation_requested = false;
  bool detach_ready = false;
  TensorHandle sampling_logits;
  std::int64_t sampled_token = 0;
  bool sampled_terminal = false;
  GreedyGenerationStopReason sampled_stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  std::vector<std::int64_t> prompt;
  Generation generation;
  RequestSamplerState sampler;
  std::size_t prompt_offset = 0;
  std::optional<std::int64_t> decode_token;
  std::vector<std::int64_t> generated;
  RetainedContinuationStore::Checkout parent_checkout;
  RetainedContinuationStore::Reservation retained_history;
  std::unique_ptr<RetainedMla> retained_payload;
  std::size_t reused_prompt_tokens = 0;
  std::shared_ptr<MlaState> state;
  std::shared_ptr<StepPlan> plan;
  std::unique_ptr<ModelExecutionRequestRuntimeController> runtime;
  std::optional<ServingUnitStart> unit;
  std::optional<ServingOperation> operation;
  bool plan_prefill = false;
  bool planning_in_flight = false;
  bool scheduler_submitted = false;
  std::size_t state_token_capacity = 0;
  std::size_t planned_state_floats = 0;
  ExecutionLimits execution_limits;
  Phase phase = Phase::Pending;
  bool progress_blocked = false;
  std::optional<Result> result;
};

template <typename Policy>
void DeepSeekServiceComposition<
    Policy>::PhysicalRoundStorage::clear() noexcept {
  cpu_scheduler_round.layer_index = 0;
  cpu_scheduler_round.total_packed_rows = 0;
  cpu_scheduler_round.members.clear();
  members.clear();
  reservations.clear();
  results.clear();
  delivery.clear();
  metrics = {};
}

template <typename Policy>
struct DeepSeekServiceComposition<Policy>::MailboxState
    : BoundedServiceStateStorage<Handle, Result, PrimaryWork, ObservationWork,
                                 std::monostate, PhysicalRoundStorage> {
  using Base =
      BoundedServiceStateStorage<Handle, Result, PrimaryWork, ObservationWork,
                                 std::monostate, PhysicalRoundStorage>;
  using typename Base::CompletionCallbackOwner;
  using typename Base::CoordinatorCall;
  using typename Base::ProgressCallbackOwner;
  using typename Base::RequestControlCell;

  struct SnapshotPod {
    typename Policy::Lifecycle lifecycle = Policy::Lifecycle::Created;
    Counters counters;
    std::size_t pending = 0;
    std::size_t executing = 0;
    std::size_t retained_results = 0;
    std::size_t reserved_compact_state_floats = 0;
    std::size_t live_mla_states = 0;
  };

  DeepSeekServiceComposition &owner;
  typename Policy::Lifecycle lifecycle = Policy::Lifecycle::Created;
  bool close_applied = false;
  bool stopped = false;
  std::mutex worker_lifecycle_mutex;
  std::mutex shutdown_mutex;
  std::stop_source cpu_producer_stop;
  CoordinatorCall close_call;
  std::thread worker;
  bool workers_started = false;
  SnapshotPod final_pod;
  SnapshotPod published_pod;
  bool final_pod_ready = false;
  mutable std::mutex snapshot_pod_mutex;
  std::size_t close_capacity_rejections = 0;

  std::size_t public_pending() const noexcept {
    return this->pending_admissions;
  }
  std::size_t public_executing() const noexcept {
    const auto active = this->pending_requests + this->executing_requests;
    if (active < this->pending_admissions)
      process_fatal_invariant(Policy::fatal_owner);
    return active - this->pending_admissions;
  }

  static void prepare_physical_storage(PhysicalRoundStorage &storage,
                                       void *opaque) {
    const auto &owner =
        *static_cast<const DeepSeekServiceComposition *>(opaque);
    storage.cpu_scheduler_round.members.reserve(
        owner.limits_.max_batch_members);
    storage.members.reserve(owner.limits_.max_batch_members);
    storage.reservations.reserve(owner.limits_.max_batch_members);
    storage.results.reserve(owner.limits_.max_batch_members);
    storage.delivery.reserve(owner.limits_.max_batch_members);
  }

  static void clear_physical_storage(PhysicalRoundStorage &storage) noexcept {
    storage.clear();
    storage.checked_out = false;
  }

  MailboxState(DeepSeekServiceComposition &owner, const Limits &limits,
               std::size_t readiness_sources)
      : Base(limits.max_active_requests, limits.max_pending_submissions,
             limits.max_completed_results, readiness_sources,
             prepare_physical_storage, clear_physical_storage, &owner,
             callbacks(this)),
        owner(owner) {}

  ~MailboxState() {
    const bool launched = this->coordinator.launched();
    if ((launched && (!stopped || !this->coordinator.stopped())) ||
        (!launched && (stopped || workers_started)) || worker.joinable())
      process_fatal_invariant(Policy::fatal_owner);
  }

  // Publish a bounded CPU claim to the existing blocking primary worker.
  void publish_primary_work(PrimaryWork work) noexcept {
    this->primary_work.publish_authorized(std::move(work));
  }

  std::optional<std::pair<std::size_t, PhysicalRoundStorage *>>
  try_acquire_physical_storage() noexcept {
    auto acquired = this->physical_storage.try_acquire();
    if (!acquired)
      return std::nullopt;
    auto [index, storage] = *acquired;
    if (storage->checked_out || !storage->cpu_scheduler_round.members.empty() ||
        !storage->members.empty() || !storage->reservations.empty() ||
        !storage->results.empty())
      process_fatal_invariant(Policy::fatal_owner);
    storage->checked_out = true;
    return std::pair{index, storage};
  }

  void release_physical_storage(std::size_t index,
                                PhysicalRoundStorage *storage) noexcept {
    if (!storage || !storage->checked_out)
      process_fatal_invariant(Policy::fatal_owner);
    this->physical_storage.release(index, storage);
  }

  std::uint64_t arm_new_coordinator_stage(std::size_t index) noexcept {
    return this->publish_coordinator_stage(index);
  }
  void rearm_coordinator_stage(std::size_t index,
                               std::uint64_t generation) noexcept {
    this->coordinator_ready.rearm(index, generation);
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
          state.lifecycle = Policy::Lifecycle::Stopped;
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
            state.final_pod.reserved_compact_state_floats =
                state.owner.reserved_state_floats_;
            state.final_pod.live_mla_states = 0;
            for (const auto &[_, request] : state.owner.requests_)
              state.final_pod.live_mla_states += request->state ? 1 : 0;
            state.final_pod_ready = true;
          }
          state.stopped = true;
        }};
  }
};

// Retain every fallible admission authority until coordinator publication;
// destruction releases only ownership that was never publicly admitted.
template <typename Policy>
struct DeepSeekServiceComposition<Policy>::AdmissionPreparation {
  explicit AdmissionPreparation(DeepSeekServiceComposition &owner)
      : owner(&owner) {}
  AdmissionPreparation(const AdmissionPreparation &) = delete;
  AdmissionPreparation &operator=(const AdmissionPreparation &) = delete;
  ~AdmissionPreparation() {
    if (cleanup_required)
      owner->release_unpublished_authority(*this);
  }

  void release_unpublished() noexcept {
    if (!cleanup_required)
      return;
    owner->release_unpublished_authority(*this);
    cleanup_required = false;
  }
  void mark_coordinator_owned() noexcept { cleanup_required = false; }

  DeepSeekServiceComposition *owner = nullptr;
  bool cleanup_required = true;
  std::vector<BoundedServiceCoordinator::PendingReservation>
      pending_reservations;
  std::vector<std::unique_ptr<Request>> staged_requests;
  std::map<std::uint64_t, std::unique_ptr<Request>> requests;
  std::vector<Handle> handles;
  std::vector<ServingRequestSpec> scheduler_specs;
  std::optional<ServingPreparedRequestBatch> scheduler_batch;
  std::size_t batch_state_floats = 0;
};

template <typename Policy>
DeepSeekServiceComposition<Policy>::DeepSeekServiceComposition(
    std::shared_ptr<const ModelPackage> model, Limits limits,
    std::size_t prefill_chunk_tokens,
    std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime,
    DeepSeekTestLogitObserver test_logit_observer)
    : model_(std::move(model)), limits_(limits),
      compact_state_capacity_(limits.max_compact_state_float_elements), retained_continuations_([&] {
        if constexpr (requires { limits.retained_continuations; })
          return limits.retained_continuations;
        else
          return RetainedContinuationLimits{};
      }()),
      compact_storage_budget_(
          [&]() -> std::shared_ptr<DeepSeekMlaStorageBudget> {
            if constexpr (requires { limits.retained_continuations; })
              return std::make_shared<DeepSeekMlaStorageBudget>(
                  limits.max_compact_state_float_elements);
            else
              return {};
          }()),
      prefill_chunk_tokens_(prefill_chunk_tokens),
      runtime_(std::move(shared_cpu_runtime)), owns_runtime_(!runtime_),
      test_logit_observer_(test_logit_observer) {
  limits_.validate();
  if (!model_ || !prefill_chunk_tokens_ ||
      prefill_chunk_tokens_ > limits_.max_prompt_tokens)
    throw std::invalid_argument((std::string("invalid ") +
                                 Policy::diagnostic(" service configuration")));
  if (!runtime_)
    runtime_ = std::make_shared<CpuAsyncExecutionRuntime>(
        CpuAsyncExecutionRuntimeConfig{
            limits_.worker_count, limits_.max_m17_admitted_groups,
            std::max(limits_.max_ready_work, limits_.max_m17_internal_ready),
            limits_.max_m17_internal_ready, limits_.max_m17_completions, 1,
            limits_.max_m17_producers});
  const auto runtime = runtime_->snapshot();
  if (runtime.lifecycle != CpuAsyncRuntimeLifecycle::Running ||
      runtime.external_capacity < limits_.max_m17_internal_ready ||
      runtime.internal_capacity < limits_.max_m17_internal_ready ||
      runtime.completion_capacity < limits_.max_m17_completions ||
      runtime.max_admitted_groups < limits_.max_m17_admitted_groups ||
      runtime.producer_capacity < limits_.max_m17_producers)
    throw std::invalid_argument(
        Policy::diagnostic(" shared runtime capacity is insufficient"));
  reservation_ = std::make_unique<CompactReservationAuthority>(
      limits_.max_active_requests, model_->config().maximum_sequence_length);
  scheduler_ = std::make_unique<ServingSchedulerCore>(
      PrefillChunkPlannerConfig{static_cast<int>(prefill_chunk_tokens_)},
      static_cast<ServingTokenReservationAuthority &>(*reservation_));
  scheduler_->reserve_request_capacity(limits_.max_active_requests);
  if (limits_.max_routed_rows <
      checked_multiply(limits_.max_packed_rows,
                       model_->config().selected_expert_count,
                       Policy::diagnostic(" routed-row capacity")))
    throw std::invalid_argument(
        Policy::diagnostic(" routed-row capacity is insufficient"));
  {
    cpu_physical_batcher_config_ = plan_deepseek_cpu_physical_batcher(
        model_->config(), limits_.max_batch_members, limits_.max_routed_rows,
        limits_.max_m17_internal_ready);
    if (cpu_physical_batcher_config_->workspace_float_elements() >
        limits_.max_workspace_float_elements)
      throw std::invalid_argument(
          Policy::diagnostic(" physical workspace capacity is insufficient"));
  }
  mailbox_ = std::make_unique<MailboxState>(*this, limits_, 0);
  mailbox_->coordinator.launch();
}

template <typename Policy>
DeepSeekServiceComposition<Policy>::~DeepSeekServiceComposition() {
  try {
    shutdown();
  } catch (...) {
    process_fatal_invariant(Policy::fatal_owner);
  }
}

template <typename Policy>
ExecutionSlotCapacity DeepSeekServiceComposition<Policy>::reserve_execution_slots(
    std::size_t capacity) {
  if (active_deepseek_callback_owner == mailbox_.get())
    return ExecutionSlotCapacity::Busy;
  struct Growth {
    DeepSeekServiceComposition &service;
    std::size_t slots;
    ExecutionSlotCapacity result = ExecutionSlotCapacity::Busy;
  } growth{*this, capacity};
  // Serialize with submission preparation. A successful coordinator call
  // grows O(slots) records and reserves O(batch width) member storage per
  // added round, under the registry, inbound and CPU runtime owners' locks.
  // A busy execution boundary leaves the capacity unchanged.
  std::lock_guard lock(mailbox_->admission_mutex);
  typename MailboxState::CoordinatorCall call{[](void *opaque) {
    auto &[service, slots, result] = *static_cast<Growth *>(opaque);
    auto &limits = service.limits_;
    auto &mailbox = *service.mailbox_;
    if (slots <= limits.max_active_requests) {
      result = ExecutionSlotCapacity::Available;
      return;
    }
    if (mailbox.lifecycle == Policy::Lifecycle::Stopping ||
        mailbox.lifecycle == Policy::Lifecycle::Stopped ||
        mailbox.primary_work.live() || mailbox.observation_work.live() ||
        mailbox.cancellation_work.live() || mailbox.planning_requests)
      return;
    const auto per_slot = Policy::plan_state(
        *service.model_, service.model_->config().maximum_sequence_length,
        limits.compact_latent_format);
    const auto floats = checked_add(service.compact_state_capacity_.load(),
        checked_multiply(slots - limits.max_active_requests, per_slot,
                         Policy::diagnostic(" slot MLA capacity")),
        Policy::diagnostic(" MLA storage capacity"));
    const auto pending = std::max(slots, limits.max_pending_submissions);
    const auto results = std::max(slots, limits.max_completed_results);
    // Prepare all storage before publishing the larger admission inventory.
    service.scheduler_->reserve_request_capacity(slots);
    service.reservation_->reserve_request_slots(slots);
    mailbox.reserve_request_slots(slots, results, pending);
    mailbox.primary_work.reserve(slots);
    mailbox.observation_work.reserve(slots);
    mailbox.cancellation_work.reserve(slots);
    mailbox.physical_storage.reserve(slots, MailboxState::prepare_physical_storage, &service);
    service.runtime_->reserve_group_capacity(slots);
    if (service.compact_storage_budget_)
      service.compact_storage_budget_->grow(floats);
    service.compact_state_capacity_.store(floats);
    limits.max_active_requests = slots;
    limits.max_pending_submissions = pending;
    limits.max_completed_results = results;
    result = ExecutionSlotCapacity::Available;
  }, &growth};
  try {
    mailbox_->try_run_snapshot(call);
  } catch (const std::bad_alloc &) {
    return ExecutionSlotCapacity::InsufficientMemory;
  }
  return growth.result;
}

template <typename Policy>
typename DeepSeekServiceComposition<Policy>::Handle
DeepSeekServiceComposition<Policy>::submit(Submission submission) {
  auto handles = submit_batch({std::move(submission)});
  return handles.front();
}

template <typename Policy>
std::vector<typename DeepSeekServiceComposition<Policy>::Handle>
DeepSeekServiceComposition<Policy>::submit_batch(
    std::vector<Submission> submissions) {
  try {
    validate_submission_batch(submissions);
    AdmissionPreparation preparation(*this);
    reserve_pending_admission_rights(preparation, submissions.size());
    const auto runtime_capacity = runtime_->snapshot();
    if (runtime_capacity.lifecycle != CpuAsyncRuntimeLifecycle::Running)
      throw std::runtime_error(Policy::diagnostic(" runtime is not running"));
    for (auto &submission : submissions)
      prepare_submission_request(preparation, submission, runtime_capacity);
    finalize_submission_preparation(preparation);
    std::lock_guard admission_lock(mailbox_->admission_mutex);
    try {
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

// Validate immutable submission data and current coordinator capacity before
// constructing any request-local authority.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::validate_submission_batch(
    const std::vector<Submission> &submissions) {
  struct Context {
    DeepSeekServiceComposition *service = nullptr;
    std::size_t count = 0;
  } context{this, submissions.size()};
  typename MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        auto &mailbox = *service.mailbox_;
        service.counters_.submission_attempts += context.count;
        if (!context.count)
          throw std::invalid_argument(
              std::string("empty ") +
              std::string(Policy::diagnostic(" submission batch")));
        if (mailbox.lifecycle == Policy::Lifecycle::Stopping ||
            mailbox.lifecycle == Policy::Lifecycle::Stopped)
          throw std::runtime_error(Policy::diagnostic(" service is stopped"));
        const bool intrinsic = context.count > service.limits_.max_pending_submissions ||
                               context.count > service.limits_.max_active_requests ||
                               context.count > service.limits_.max_completed_results;
        const bool transient =
            !intrinsic &&
            (mailbox.pending_admissions >
                 service.limits_.max_pending_submissions - context.count ||
             service.requests_.size() >
                 service.limits_.max_active_requests - context.count ||
             service.requests_.size() >
                 service.limits_.max_completed_results - context.count);
        if (intrinsic || transient)
          throw ServiceCapacityRejection(
              intrinsic ? ServiceCapacityCause::Permanent
                                : ServiceCapacityCause::Transient,
              Policy::diagnostic(" service request capacity exhausted"));
      },
      &context};
  mailbox_->run_snapshot(call);

  std::set<std::uint64_t> batch_ids;
  for (const auto &submission : submissions) {
    const auto id = submission.request_id.raw_id();
    if (!submission.request_id.is_valid() || !batch_ids.insert(id).second ||
        submission.prompt.empty() ||
        submission.prompt.size() > limits_.max_prompt_tokens ||
        !submission.generation.max_new_tokens ||
        submission.generation.max_new_tokens > limits_.max_generation_tokens)
      throw std::invalid_argument(
          std::string("invalid ") +
          std::string(Policy::diagnostic(" service submission")));
    const auto capacity = checked_add(submission.prompt.size(),
                                      submission.generation.max_new_tokens - 1,
                                      Policy::diagnostic(" request context"));
    if (capacity > model_->config().maximum_sequence_length)
      throw std::invalid_argument(
          Policy::diagnostic(" request exceeds model context"));
    const auto invalid_token = [&](std::int64_t token) {
      return token < 0 || static_cast<std::size_t>(token) >=
                              model_->config().vocabulary_size;
    };
    if (std::any_of(submission.prompt.begin(), submission.prompt.end(),
                    invalid_token) ||
        std::any_of(submission.generation.eos_token_ids.begin(),
                    submission.generation.eos_token_ids.end(), invalid_token))
      throw std::invalid_argument(
          Policy::diagnostic(" service token is invalid"));
  }
  for (const auto &submission : submissions)
    if (mailbox_->used_request_id(submission.request_id.raw_id()))
      throw std::invalid_argument(
          std::string("invalid ") +
          std::string(Policy::diagnostic(" service submission")));
}

// Preserve a recoverable capacity rejection even when Close wins before its
// off-coordinator preparation reports the result.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::record_capacity_rejection() {
  struct Context {
    DeepSeekServiceComposition *service = nullptr;
  } context{this};
  typename MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        ++context.service->counters_.capacity_rejections;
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

// Reserve every pending ingress right before allocating request payloads.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::reserve_pending_admission_rights(
    AdmissionPreparation &preparation, std::size_t count) {
  preparation.pending_reservations.reserve(count);
  preparation.staged_requests.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    auto reservation = mailbox_->coordinator.try_reserve_pending();
    if (!reservation)
      throw ServiceCapacityRejection(
          ServiceCapacityCause::Transient,
          Policy::diagnostic(" service request capacity exhausted"));
    preparation.pending_reservations.push_back(std::move(*reservation));
  }
  // The test interlock freezes the exact interval after pending authority is
  // reserved but before this submitter can acquire the admission/Close gate.
  std::unique_lock lock(test_mutex_);
  if (std::exchange(test_hold_after_pending_reservation_, false)) {
    test_after_pending_reservation_entered_ = true;
    test_condition_.notify_all();
    test_condition_.wait(
        lock, [&] { return test_after_pending_reservation_released_; });
  }
}

// Resolve the complete per-request workspace and compact-state ownership before
// the request can enter the coordinator.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::prepare_submission_request(
    AdmissionPreparation &preparation, Submission &submission,
    const CpuAsyncExecutionRuntimeSnapshot &runtime_capacity) {
  auto request = std::make_unique<Request>();
  auto cells = mailbox_->try_reserve_public_cells();
  if (!cells)
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Transient,
        Policy::diagnostic(" service request capacity exhausted"));
  request->handle = {submission.request_id, 1};
  request->request_control_index = cells->first;
  request->terminal_cell_index = cells->second;
  request->settlement_reservation =
      mailbox_->coordinator.try_acquire_settlement(
          request->handle.request_id.raw_id(), request->handle.request_epoch);
  if (!request->settlement_reservation)
    process_fatal_invariant(Policy::fatal_owner);
  auto &prepared = *request;
  preparation.staged_requests.push_back(std::move(request));
  prepared.prompt = std::move(submission.prompt);
  prepared.generation = std::move(submission.generation);
  prepared.sampler = RequestSamplerState(prepared.generation.basic_sampling);
  if (prepared.generation.output_constraint)
    prepared.sampler.prepare_constraint_sampling(model_->config().vocabulary_size);
  prepared.generated.reserve(prepared.generation.max_new_tokens);
  prepared.state_token_capacity = checked_add(
      prepared.prompt.size(), prepared.generation.max_new_tokens - 1,
      Policy::diagnostic(" request state capacity"));
  if constexpr (requires { submission.retain_history; }) {
    if (submission.retain_history) {
      if (submission.retain_history->model != model_->identity().model_instance)
        throw std::invalid_argument(
            "continuation model identity differs from service");
      const auto tokens = checked_add(
          prepared.prompt.size(), prepared.generation.max_new_tokens,
          Policy::diagnostic("retained history capacity"));
      auto reserved =
          retained_continuations_.reserve(*submission.retain_history, tokens);
      if (reserved.status != RetainedContinuationStore::Status::Ready)
        throw ServiceCapacityRejection(
            reserved.status == RetainedContinuationStore::Status::CapacityExceeded
                ? ServiceCapacityCause::Permanent
                : ServiceCapacityCause::Transient,
                                       "retained history capacity exhausted");
      prepared.retained_history = std::move(reserved.reservation);
      prepared.retained_payload = std::make_unique<RetainedMla>();
    }
    if (submission.parent_continuation) {
      if (!submission.retain_history)
        throw ContinuationReferenceRejected(
            "continuation requires semantic identity");
      auto parent =
          retained_continuations_.checkout(submission.parent_continuation);
      if (parent.status == RetainedContinuationStore::Status::Busy)
        throw ServiceCapacityRejection(
            ServiceCapacityCause::Transient,
            "continuation already has an active child");
      if (parent.status != RetainedContinuationStore::Status::Ready)
        throw ContinuationReferenceRejected(
            "continuation is missing or released");
      prepared.parent_checkout = std::move(parent.checkout);
      auto cache = prepared.parent_checkout.take_materialization();
      auto *mla = dynamic_cast<RetainedMla *>(cache.get());
      if (mla && mla->state) {
        const auto processed = mla->processed_tokens();
        prepared.reused_prompt_tokens = reusable_continuation_prefix(
            *submission.retain_history, prepared.prompt,
            prepared.parent_checkout.identity(),
            prepared.parent_checkout.tokens(), processed, processed);
        if (prepared.reused_prompt_tokens) {
          prepared.state = std::move(mla->state);
          try {
            prepared.state->reserve_token_capacity(
                prepared.state_token_capacity);
          } catch (const ServiceCapacityRejection &) {
            // Materialization is optional. If old+new growth cannot fit,
            // release the old arrays and plan ordinary full prefill instead.
            prepared.state.reset();
            prepared.reused_prompt_tokens = 0;
          }
          if (prepared.state)
            prepared.state_token_capacity =
                prepared.state->geometry().token_capacity;
          prepared.prompt_offset = prepared.reused_prompt_tokens;
        }
      }
    }
  }
  prepared.planned_state_floats = Policy::plan_state(
      *model_, prepared.state_token_capacity, limits_.compact_latent_format);
  preparation.batch_state_floats =
      checked_add(preparation.batch_state_floats, prepared.planned_state_floats,
                  Policy::diagnostic(" batch state capacity"));
  if (prepared.planned_state_floats > compact_state_capacity_.load())
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Permanent,
        Policy::diagnostic(" compact MLA state capacity exceeded"));

  M17Requirements maximum;
  std::size_t prefix = prepared.prompt_offset;
  while (prefix < prepared.prompt.size()) {
    const auto rows =
        std::min(prefill_chunk_tokens_, prepared.prompt.size() - prefix);
    if (!Policy::prefill_rows_fit(*model_, limits_, rows))
      throw ServiceCapacityRejection(
          ServiceCapacityCause::Permanent,
          Policy::diagnostic(" physical row capacity exceeded"));
    const auto planned =
        Policy::plan_step(*model_, rows, prefix, prepared.state_token_capacity);
    maximum.tensor_arena_float_capacity = std::max(
        maximum.tensor_arena_float_capacity,
        checked_add(
            checked_multiply(
                checked_multiply(rows, model_->config().hidden_width,
                                 Policy::diagnostic(" activation rows")),
                std::size_t{3}, Policy::diagnostic(" activation plan")),
            checked_multiply(rows, model_->config().vocabulary_size,
                             Policy::diagnostic(" logit plan")),
            Policy::diagnostic(" arena plan")));
    maximum.workspace_float_capacity = std::max(
        maximum.workspace_float_capacity, planned.workspace_float_capacity);
    maximum.expert_selection_capacity = std::max(
        maximum.expert_selection_capacity, planned.expert_selection_capacity);
    maximum.logit_float_capacity =
        std::max(maximum.logit_float_capacity, planned.logit_float_capacity);
    prefix += rows;
  }
  for (std::size_t generated = 1;
       generated < prepared.generation.max_new_tokens; ++generated) {
    const auto planned =
        Policy::plan_step(*model_, 1, prefix, prepared.state_token_capacity);
    maximum.tensor_arena_float_capacity =
        std::max(maximum.tensor_arena_float_capacity,
                 checked_add(checked_multiply(
                                 model_->config().hidden_width, std::size_t{3},
                                 Policy::diagnostic(" decode activations")),
                             model_->config().vocabulary_size,
                             Policy::diagnostic(" decode arena plan")));
    maximum.workspace_float_capacity = std::max(
        maximum.workspace_float_capacity, planned.workspace_float_capacity);
    maximum.expert_selection_capacity = std::max(
        maximum.expert_selection_capacity, planned.expert_selection_capacity);
    maximum.logit_float_capacity =
        std::max(maximum.logit_float_capacity, planned.logit_float_capacity);
    ++prefix;
  }
  if (maximum.tensor_arena_float_capacity >
          limits_.max_tensor_arena_float_elements ||
      maximum.workspace_float_capacity > limits_.max_workspace_float_elements ||
      maximum.expert_selection_capacity >
          limits_.max_expert_selection_elements ||
      maximum.logit_float_capacity > limits_.max_logit_float_elements)
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Permanent,
        Policy::diagnostic(" execution workspace capacity exceeded"));
  if (limits_.max_m17_internal_ready > runtime_capacity.internal_capacity ||
      limits_.max_m17_completions > runtime_capacity.completion_capacity ||
      limits_.max_m17_admitted_groups > runtime_capacity.max_admitted_groups ||
      limits_.max_m17_producers > runtime_capacity.producer_capacity)
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Permanent,
        Policy::diagnostic(" static runtime capacity exhausted"));

  prepared.execution_limits = {maximum.tensor_arena_float_capacity,
                               maximum.workspace_float_capacity,
                               maximum.expert_selection_capacity,
                               maximum.logit_float_capacity,
                               1,
                               1,
                               1,
                               1,
                               limits_.max_batch_members,
                               limits_.max_packed_rows,
                               limits_.max_m17_internal_ready};
}

// Freeze handles and detached scheduler nodes after request preparation.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::finalize_submission_preparation(
    AdmissionPreparation &preparation) {
  if (preparation.batch_state_floats > compact_state_capacity_.load())
    throw ServiceCapacityRejection(
        ServiceCapacityCause::Permanent,
        Policy::diagnostic(" aggregate compact MLA capacity exhausted"));
  for (auto &request : preparation.staged_requests) {
    if constexpr (requires { limits_.retained_continuations; }) {
      if (!request->state)
        request->state = Policy::make_state(
            *model_, request->state_token_capacity,
            request->planned_state_floats, compact_storage_budget_,
            limits_.compact_latent_format);
    } else {
      request->state =
          Policy::make_state(*model_, request->state_token_capacity,
                             request->planned_state_floats,
                             limits_.compact_latent_format);
    }
  }
  preparation.handles.reserve(preparation.staged_requests.size());
  for (auto &request : preparation.staged_requests) {
    const auto identity = request->handle.request_id.raw_id();
    preparation.handles.push_back(request->handle);
    preparation.requests.emplace(identity, std::move(request));
  }
  preparation.scheduler_specs.reserve(preparation.handles.size());
  for (const auto &handle : preparation.handles) {
    const auto &request = *preparation.requests.at(handle.request_id.raw_id());
    preparation.scheduler_specs.push_back(
        {RequestId{handle.request_id.raw_id()},
         static_cast<int>(request.prompt.size()),
         static_cast<int>(request.generation.max_new_tokens - 1),
         static_cast<int>(model_->config().layer_count),
         model_->identity().model_instance,
         ServingUnitSequenceKind::CanonicalModel,
         ServingKvReleaseOwner::Scheduler,
         ServingCompletionControl::ExternallyFinalized,
         static_cast<int>(request.reused_prompt_tokens)});
  }
  preparation.scheduler_batch.emplace(
      scheduler_->prepare_submit_batch(preparation.scheduler_specs));
}

// Release every authority that never crossed coordinator publication.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::release_unpublished_authority(
    AdmissionPreparation &preparation) noexcept {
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

// Revalidate mutable state and aggregate MLA capacity before publication.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::validate_prepared_admission(
    AdmissionPreparation &preparation) {
  struct Context {
    DeepSeekServiceComposition *service = nullptr;
    const std::map<std::uint64_t, std::unique_ptr<Request>> *prepared = nullptr;
    std::size_t state_floats = 0;
  } context{this, &preparation.requests, preparation.batch_state_floats};
  typename MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        auto &mailbox = *service.mailbox_;
        const auto &prepared = *context.prepared;
        if (mailbox.lifecycle == Policy::Lifecycle::Stopping ||
            mailbox.lifecycle == Policy::Lifecycle::Stopped)
          throw std::runtime_error(Policy::diagnostic(" service is stopped"));
        if (service.requests_.size() >
                service.limits_.max_active_requests - prepared.size() ||
            mailbox.pending_admissions >
                service.limits_.max_pending_submissions - prepared.size() ||
            context.state_floats >
                service_available_capacity_or_terminate(
                    service.reserved_state_floats_,
                    service.compact_state_capacity_.load()))
          throw ServiceCapacityRejection(
              ServiceCapacityCause::Transient,
              Policy::diagnostic(
                  " service capacity changed during preparation"));
        for (const auto &[identity, _] : prepared)
          if (service.requests_.count(identity))
            throw std::invalid_argument(
                std::string("invalid ") +
                std::string(Policy::diagnostic(" service submission")));
      },
      &context};
  mailbox_->run_snapshot(call);
}

// Publish scheduler and service owners in one allocation-free coordinator turn.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::publish_prepared_admission(
    AdmissionPreparation &preparation) {
  struct Context {
    DeepSeekServiceComposition *service = nullptr;
    std::map<std::uint64_t, std::unique_ptr<Request>> *prepared = nullptr;
    std::optional<ServingPreparedRequestBatch> *scheduler_batch = nullptr;
    std::size_t state_floats = 0;
  } context{this, &preparation.requests, &preparation.scheduler_batch,
            preparation.batch_state_floats};
  typename MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        auto &service = *context.service;
        auto &mailbox = *service.mailbox_;
        auto &prepared = *context.prepared;
        if (mailbox.lifecycle == Policy::Lifecycle::Stopping ||
            mailbox.lifecycle == Policy::Lifecycle::Stopped ||
            service.requests_.size() >
                service.limits_.max_active_requests - prepared.size() ||
            mailbox.pending_admissions >
                service.limits_.max_pending_submissions - prepared.size() ||
            context.state_floats >
                service_available_capacity_or_terminate(
                    service.reserved_state_floats_,
                    service.compact_state_capacity_.load()))
          process_fatal_invariant(Policy::fatal_owner);
        if (!context.scheduler_batch || !*context.scheduler_batch)
          process_fatal_invariant(Policy::fatal_owner);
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
          control.forwarding_completed_generation.store(
              0, std::memory_order_relaxed);
          control.forwarding_result = false;
          {
            std::lock_guard lock(terminal.mutex);
            terminal.handle = request->handle;
          }
          mailbox.begin_execution_control(control);
          control.ingress.store(
              MailboxState::RequestControlCell::IngressState::Live,
              std::memory_order_release);
          service.coordinator_arm_stage(*request);
        }
        const auto count = prepared.size();
        service.requests_.merge(prepared);
        if (!prepared.empty())
          process_fatal_invariant(Policy::fatal_owner);
        service.reserved_state_floats_ += context.state_floats;
        mailbox.pending_admissions += count;
        mailbox.pending_requests += count;
        service.counters_.admissions += count;
        service.counters_.mla_reservation_events += count;
        service.counters_.mla_peak_reserved_floats =
            std::max<std::uint64_t>(service.counters_.mla_peak_reserved_floats,
                                    service.reserved_state_floats_);
      },
      &context};
  std::uint64_t sequence = 0;
  mailbox_->coordinator.publish_pending_batch(
      preparation.pending_reservations,
      {MailboxState::CoordinatorCall::execute, &call}, sequence);
  call.wait();
  preparation.mark_coordinator_owned();
}

// Create the CPU executor while lifecycle publication is excluded. GPU
// execution belongs to the common Transformer service, not this reference
// owner.
template <typename Policy>
void DeepSeekServiceComposition<
    Policy>::ensure_mailbox_workers_started_locked() {
  if (mailbox_->workers_started)
    return;
  try {
    mailbox_->worker = std::thread([this] { worker_main(); });
    mailbox_->workers_started = true;
  } catch (...) {
    mailbox_->primary_work.close();
    mailbox_->observation_work.close();
    mailbox_->cancellation_work.close();
    if (mailbox_->worker.joinable())
      mailbox_->worker.join();
    throw;
  }
}

// Publish Running only after the fixed outbound executors exist.
template <typename Policy> void DeepSeekServiceComposition<Policy>::start() {
  std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
  if (mailbox_->coordinator.close_requested() ||
      mailbox_->coordinator.stopped())
    throw std::runtime_error(Policy::diagnostic(" service cannot start"));
  ensure_mailbox_workers_started_locked();
  struct Context {
    MailboxState *mailbox = nullptr;
  } context{mailbox_.get()};
  typename MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &mailbox = *static_cast<Context *>(opaque)->mailbox;
        if (mailbox.lifecycle == Policy::Lifecycle::Stopping ||
            mailbox.lifecycle == Policy::Lifecycle::Stopped)
          throw std::runtime_error(Policy::diagnostic(" service cannot start"));
        mailbox.lifecycle = Policy::Lifecycle::Running;
        mailbox.publish_local_ready();
      },
      &context};
  mailbox_->run_start(call);
}

template <typename Policy>
typename DeepSeekServiceComposition<Policy>::Request *
DeepSeekServiceComposition<Policy>::find_locked(Handle handle) noexcept {
  const auto found = requests_.find(handle.request_id.raw_id());
  if (found == requests_.end() || !found->second ||
      found->second->handle.request_epoch != handle.request_epoch)
    return nullptr;
  return found->second.get();
}

// Resolve request authority only inside the serialized coordinator domain.
template <typename Policy>
typename DeepSeekServiceComposition<Policy>::Request &
DeepSeekServiceComposition<Policy>::require_coordinator_request(
    std::uint64_t identity, const char *phase,
    vulformer::SourceLocation location) noexcept {
  return const_cast<Request &>(std::as_const(*this).require_coordinator_request(
      identity, phase, location));
}

template <typename Policy>
const typename DeepSeekServiceComposition<Policy>::Request &
DeepSeekServiceComposition<Policy>::require_coordinator_request(
    std::uint64_t identity, const char *phase,
    vulformer::SourceLocation location) const noexcept {
  const auto found = requests_.find(identity);
  if (found == requests_.end() || !found->second)
    process_fatal_invariant(phase, location);
  return *found->second;
}

// Bind a new request-local continuation to the fixed ready ring.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_arm_stage(
    Request &request) noexcept {
  request.coordinator_stage_generation =
      mailbox_->arm_new_coordinator_stage(request.request_control_index);
}

// Requeue an already-bound stage without manufacturing a new generation.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_rearm_stage(
    Request &request) noexcept {
  mailbox_->rearm_coordinator_stage(request.request_control_index,
                                    request.coordinator_stage_generation);
}

// The request-control cell is the public cancellation linearization authority.
template <typename Policy>
bool DeepSeekServiceComposition<Policy>::cancel(Handle handle) {
  std::size_t request_index = 0;
  bool first = false;
  {
    std::lock_guard lock(mailbox_->registry_mutex);
    bool found = false;
    for (std::size_t index = 0; index < mailbox_->request_controls.size();
         ++index) {
      auto &cell = *mailbox_->request_controls[index];
      if (cell.request_id.load(std::memory_order_relaxed) !=
              handle.request_id.raw_id() ||
          cell.request_epoch.load(std::memory_order_relaxed) !=
              handle.request_epoch)
        continue;
      request_index = index;
      auto expected = MailboxState::RequestControlCell::IngressState::Live;
      first = cell.ingress.compare_exchange_strong(
          expected,
          MailboxState::RequestControlCell::IngressState::CancellationRequested,
          std::memory_order_acq_rel, std::memory_order_acquire);
      found = first || expected == MailboxState::RequestControlCell::
                                       IngressState::CancellationRequested;
      break;
    }
    if (!found)
      return false;
    // The accepted ingress transition and its coalesced wake share the cell
    // registry critical section, so terminal detach cannot recycle the index
    // between those two publications.
    if (first) {
      mailbox_->finish_execution_control(request_index);
      mailbox_->coordinator.publish_request_control(request_index);
      std::unique_lock test_lock(test_mutex_);
      if (std::exchange(test_hold_cancel_after_publication_, false)) {
        test_cancel_after_publication_entered_ = true;
        test_condition_.notify_all();
        test_condition_.wait(
            test_lock, [&] { return test_cancel_after_publication_released_; });
      }
    }
  }
  return true;
}

// Resume is a generation change in the request-control cell, not direct
// scheduler mutation from the calling thread.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::resume_progress(
    Handle handle) noexcept {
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
        process_fatal_invariant(Policy::fatal_owner);
      cell.resume_generation.store(generation + 1, std::memory_order_release);
      mailbox_->coordinator.publish_request_control(index);
      return;
    }
  } catch (...) {
    process_fatal_invariant(Policy::fatal_owner);
  }
}

// Request-count scalars are written only by the coordinator.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_begin_execution(
    Request &request) noexcept {
  if (request.phase == Phase::Executing)
    return;
  if (!mailbox_->pending_requests || request.result)
    process_fatal_invariant(Policy::fatal_owner);
  --mailbox_->pending_requests;
  ++mailbox_->executing_requests;
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_publish_pending(
    Request &request) noexcept {
  if (request.phase != Phase::Executing || !mailbox_->executing_requests ||
      request.result)
    process_fatal_invariant(Policy::fatal_owner);
  --mailbox_->executing_requests;
  ++mailbox_->pending_requests;
  request.phase = Phase::Pending;
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_retire_active(
    Request &request) noexcept {
  mailbox_->finish_execution_control(request.request_control_index);
  if (request.result)
    process_fatal_invariant(Policy::fatal_owner);
  if (request.phase == Phase::Pending) {
    if (!mailbox_->pending_requests)
      process_fatal_invariant(Policy::fatal_owner);
    --mailbox_->pending_requests;
    return;
  }
  if (!mailbox_->executing_requests || request.phase == Phase::ResultWaiting ||
      request.phase == Phase::Cancelled)
    process_fatal_invariant(Policy::fatal_owner);
  --mailbox_->executing_requests;
}

// Observe public cancellation immediately before every coordinator-owned
// authorization or state publication.
template <typename Policy>
bool DeepSeekServiceComposition<Policy>::coordinator_observe_cancellation(
    Request &request) noexcept {
  if (request.request_control_index >= mailbox_->request_controls.size())
    process_fatal_invariant(Policy::fatal_owner);
  const auto state =
      mailbox_->request_controls[request.request_control_index]->ingress.load(
          std::memory_order_acquire);
  if (state ==
      MailboxState::RequestControlCell::IngressState::CancellationRequested)
    request.cancellation_requested = true;
  else if (state != MailboxState::RequestControlCell::IngressState::Live &&
           state != MailboxState::RequestControlCell::IngressState::Terminal)
    process_fatal_invariant(Policy::fatal_owner);
  return request.cancellation_requested;
}

// Release compact MLA, semantic, scheduler-adjacent, and backend request
// authority exactly once after its final scheduler transition.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::release_execution_authority(
    Request &request) noexcept {
  try {
    request.operation.reset();
    request.unit.reset();
    request.plan.reset();
    request.runtime.reset();
    request.state.reset();
    request.retained_payload.reset();
    request.retained_history = {};
    request.parent_checkout = {};
    if (request.planned_state_floats > reserved_state_floats_)
      process_fatal_invariant(Policy::fatal_owner);
    reserved_state_floats_ -= request.planned_state_floats;
    request.planned_state_floats = 0;
    ++counters_.mla_release_events;
  } catch (...) {
    process_fatal_invariant(Policy::fatal_owner);
  }
}

// A terminal result first claims the public terminal ingress, then selects the
// optional completion-callback stage.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_publish_terminal_ingress(
    Request &request) noexcept {
  if (!request.result)
    process_fatal_invariant(Policy::fatal_owner);
  auto &cell = *mailbox_->request_controls[request.request_control_index];
  if (request.result->cancelled) {
    auto expected =
        MailboxState::RequestControlCell::IngressState::CancellationRequested;
    if (!cell.ingress.compare_exchange_strong(
            expected, MailboxState::RequestControlCell::IngressState::Terminal,
            std::memory_order_acq_rel, std::memory_order_acquire))
      process_fatal_invariant(Policy::fatal_owner);
    return;
  }
  if (cell.ingress.load(std::memory_order_acquire) !=
      MailboxState::RequestControlCell::IngressState::Terminal)
    process_fatal_invariant(Policy::fatal_owner);
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::prepare_terminal(
    Request &request) noexcept {
  if (!request.result || request.external_stage != Request::ExternalStage::None)
    process_fatal_invariant(Policy::fatal_owner);
  coordinator_publish_terminal_ingress(request);
  request.external_stage =
      mailbox_->completion_callback.load(std::memory_order_acquire)
          ? Request::ExternalStage::CompletionReady
          : Request::ExternalStage::TerminalReady;
  coordinator_arm_stage(request);
}

// Terminal cells outlive coordinator request ownership and retain synchronous
// wait semantics without leaving a retired request in the active registry.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::publish_terminal(
    Request &request) noexcept {
  if (!request.result ||
      request.external_stage != Request::ExternalStage::TerminalReady ||
      request.terminal_cell_index >= mailbox_->terminal_cells.size())
    process_fatal_invariant(Policy::fatal_owner);
  mailbox_->publish_terminal_result(request.terminal_cell_index, request.handle,
                                    request.result);
  {
    std::lock_guard lock(test_mutex_);
    if (test_cancel_after_publication_entered_) {
      test_terminal_detach_entered_ = true;
      test_condition_.notify_all();
    }
  }
  {
    std::lock_guard lock(mailbox_->registry_mutex);
    auto &control = *mailbox_->request_controls[request.request_control_index];
    if (control.ingress.load(std::memory_order_acquire) !=
            MailboxState::RequestControlCell::IngressState::Terminal ||
        control.request_id.load(std::memory_order_relaxed) !=
            request.handle.request_id.raw_id() ||
        control.request_epoch.load(std::memory_order_relaxed) !=
            request.handle.request_epoch)
      process_fatal_invariant(Policy::fatal_owner);
    control.ingress.store(MailboxState::RequestControlCell::IngressState::Free,
                          std::memory_order_release);
  }
  {
    std::lock_guard lock(test_mutex_);
    if (test_terminal_detach_entered_) {
      test_terminal_detach_completed_ = true;
      test_condition_.notify_all();
    }
  }
  request.external_stage = Request::ExternalStage::None;
  request.detach_ready = true;
}

// Cancel only after every worker/provider owner capable of returning an
// outcome has settled; admitted work is never rolled back.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::finish_cancelled(
    Request &request) noexcept {
  try {
    if (request.operation || request.planning_in_flight)
      process_fatal_invariant(Policy::fatal_owner);
    coordinator_retire_active(request);
    if (!request.scheduler_submitted) {
      if (!mailbox_->pending_admissions)
        process_fatal_invariant(Policy::fatal_owner);
      --mailbox_->pending_admissions;
    }
    if (request.progress_blocked) {
      request.progress_blocked = false;
      if (!blocked_progress_)
        process_fatal_invariant(Policy::fatal_owner);
      --blocked_progress_;
    }
    const auto scheduler_id = RequestId{request.handle.request_id.raw_id()};
    if (scheduler_->has_active_request(scheduler_id) &&
        !scheduler_->cancel(scheduler_id))
      process_fatal_invariant(Policy::fatal_owner);
    request.plan.reset();
    request.runtime.reset();
    release_execution_authority(request);
    request.result.emplace(Result{
        request.handle, request.prompt.size(), std::move(request.generated),
        GreedyGenerationStopReason::MaximumNewTokens, true});
    request.phase = Phase::Cancelled;
    ++counters_.cancelled;
    prepare_terminal(request);
  } catch (...) {
    process_fatal_invariant(Policy::fatal_owner);
  }
}

// Validate the complete physical batch before any scheduler, MLA, or request
// transition becomes visible.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::validate_unit_results(
    const std::vector<PhysicalMember> &members,
    const std::vector<UnitResult> &results) const {
  if (members.empty() || members.size() != results.size())
    process_fatal_invariant(Policy::fatal_owner);
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &member = members[index];
    const auto &operation = member.serving_operation;
    const auto &request = require_coordinator_request(operation.request.value,
                                                      Policy::fatal_owner);
    if (request.handle.request_id !=
            ModelExecutionRequestId(operation.request.value) ||
        request.handle.request_epoch != operation.request_epoch ||
        !request.unit ||
        request.unit->unit_identity != operation.unit_identity ||
        !request.operation || *request.operation != operation ||
        !request.plan || !request.runtime || !member.prepared ||
        request.runtime->request_id() != request.handle.request_id ||
        !request.settlement_reservation)
      process_fatal_invariant(Policy::fatal_owner);
    member.prepared->validate_serving_operation(operation);
    const auto pending = request.runtime->get_pending_operation();
    if (pending.unit_identity != operation.unit_identity ||
        pending.sequence != operation.model_operation)
      process_fatal_invariant(Policy::fatal_owner);
    if (!results[index].output.is_valid() && !request.cancellation_requested)
      process_fatal_invariant(Policy::fatal_owner);
  }
}

// Pin the exact E02 runtime/operation for each distinct member only after
// whole-batch compact-state and pending-operation validation has succeeded.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::bind_unit_delivery(
    const std::vector<PhysicalMember> &members,
    const std::vector<UnitResult> &results,
    BoundedServiceValidatedDeliveryBatch &delivery) {
  validate_unit_results(members, results);
  delivery.preflight_unique(std::span<const PhysicalMember>(members),
                            [](const auto &member) {
                              return member.serving_operation.request.value;
                            });
  delivery.clear();
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &operation = members[index].serving_operation;
    auto &request = require_coordinator_request(operation.request.value,
                                                Policy::fatal_owner);
    delivery.bind(*request.runtime, request.handle.request_id,
                  operation.unit_identity, operation.model_operation,
                  !results[index].output.is_valid());
  }
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::record_unit_metrics(
    std::size_t member_count, UnitRoundMetrics metrics) {
  counters_.scheduler_operations += member_count;
  counters_.common_physical_publications += metrics.physical_publications;
  counters_.common_physical_claims += metrics.physical_claims;
  counters_.common_physical_multi_member_claims +=
      metrics.physical_multi_member_claims;
  counters_.common_physical_deliveries += metrics.physical_deliveries;
  counters_.common_physical_rows += metrics.physical_rows;
}

// Commit an already delivered E02 outcome to E03, then return only complete
// semantic-unit authority. Compact-MLA discard/commit remains service-owned.
template <typename Policy>
std::optional<
    typename DeepSeekServiceComposition<Policy>::TerminalUnitAuthority>
DeepSeekServiceComposition<Policy>::resume_unit_runtime(
    const PhysicalMember &member, ModelExecutionUnitDelivery &outcome) {
  auto &request = require_coordinator_request(
      member.serving_operation.request.value, Policy::fatal_owner);
  if (!request.operation || *request.operation != member.serving_operation ||
      request.runtime.get() != outcome.runtime)
    process_fatal_invariant(Policy::fatal_owner);
  if (!outcome.delivered || outcome.skip_cancelled)
    process_fatal_invariant(Policy::fatal_owner);
  if (scheduler_->complete_operation(member.serving_operation) !=
      ServingCompletionDisposition::Applied)
    process_fatal_invariant(Policy::fatal_owner);
  request.operation.reset();
  if (coordinator_observe_cancellation(request)) {
    request.plan->discard();
    finish_cancelled(request);
    return std::nullopt;
  }
  if (request.runtime->has_pending_operation()) {
    const auto current = request.runtime->get_pending_operation();
    request.operation = scheduler_->publish_current_unit_operation(
        *request.unit, current, ServingExecutionDomain::Cpu);
    return std::nullopt;
  }
  if (!outcome.terminal) {
    scheduler_->complete_current_unit(*request.unit);
    request.unit.reset();
    return std::nullopt;
  }
  request.plan->validate_commit_preflight();
  return TerminalUnitAuthority{
      &request, std::move(outcome.logits),
      static_cast<std::size_t>(request.unit->token_count)};
}

// Commit or discard the exact compact-MLA candidate before later phases can
// observe the completed unit.
template <typename Policy>
std::optional<typename DeepSeekServiceComposition<Policy>::CommittedMlaUnit>
DeepSeekServiceComposition<Policy>::settle_unit_mla(
    TerminalUnitAuthority terminal) {
  auto &request = *terminal.request;
  if (coordinator_observe_cancellation(request)) {
    request.plan->discard();
    scheduler_->complete_current_unit(*request.unit);
    request.unit.reset();
    finish_cancelled(request);
    return std::nullopt;
  }
  request.plan->commit_prevalidated();
  ++counters_.mla_commit_events;
  if (request.plan_prefill) {
    request.prompt_offset += terminal.token_count;
    ++counters_.prefill_steps;
    counters_.prefill_tokens += terminal.token_count;
  } else {
    ++counters_.decode_steps;
  }
  return CommittedMlaUnit{&request, std::move(terminal.logits)};
}

// Non-final prefill chunks return immediately to scheduler progression.
template <typename Policy>
std::optional<typename DeepSeekServiceComposition<Policy>::SamplingAuthority>
DeepSeekServiceComposition<Policy>::settle_chunk_continuation(
    CommittedMlaUnit committed) {
  auto &request = *committed.request;
  if (request.plan_prefill && request.prompt_offset < request.prompt.size()) {
    scheduler_->complete_current_unit(*request.unit);
    request.unit.reset();
    request.plan.reset();
    request.runtime.reset();
    coordinator_publish_pending(request);
    return std::nullopt;
  }
  return SamplingAuthority{&request, std::move(committed.logits)};
}

// Apply every member in its independent reservation envelope. Sampling itself
// is transferred to the primary executor and never runs in the coordinator.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::settle_unit_results(
    std::vector<PhysicalMember> &members,
    BoundedServiceValidatedDeliveryBatch &delivery, UnitRoundMetrics metrics) {
  if (delivery.size() != members.size())
    process_fatal_invariant(Policy::fatal_owner);
  record_unit_metrics(members.size(), std::move(metrics));
  for (std::size_t index = 0; index < members.size(); ++index) {
    auto terminal =
        resume_unit_runtime(members[index], delivery.outcome(index));
    if (!terminal)
      continue;
    auto committed = settle_unit_mla(std::move(*terminal));
    if (!committed)
      continue;
    auto sampling = settle_chunk_continuation(std::move(*committed));
    if (!sampling)
      continue;
    auto &request = *sampling->request;
    if (request.external_stage != Request::ExternalStage::None)
      process_fatal_invariant(Policy::fatal_owner);
    request.sampling_logits = std::move(sampling->logits);
    request.external_stage = Request::ExternalStage::SamplingReady;
    coordinator_arm_stage(request);
  }
}

// Keep continuation entry points in the explicit family instantiation owner.
template <typename Policy>
bool DeepSeekServiceComposition<Policy>::release_continuation(
    RetainedContinuationStore::Handle handle) {
  return retained_continuations_.release(handle);
}

template <typename Policy>
RetainedContinuationStore::Snapshot
DeepSeekServiceComposition<Policy>::retained_continuations() const {
  return retained_continuations_.snapshot();
}

// Apply sampling and callback backpressure only after their external worker
// settlements have returned through the exact request reservation.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::publish_sampled_unit(
    SampledContinuation sampled) {
  auto &request = *sampled.request;
  request.plan.reset();
  request.runtime.reset();
  if (request.progress_blocked)
    scheduler_->complete_current_unit_and_pause(*request.unit);
  else
    scheduler_->complete_current_unit(*request.unit);
  request.unit.reset();
  if (sampled.terminal) {
    scheduler_->finish_request(RequestId{request.handle.request_id.raw_id()},
                               request.handle.request_epoch);
    coordinator_retire_active(request);
    RetainedContinuationStore::Handle continuation;
    if (request.retained_history && sampled.stop_reason !=
            GreedyGenerationStopReason::OutputConstraintFailure) {
      request.retained_payload->state = std::move(request.state);
      continuation =
          request.retained_history.publish(request.prompt, request.generated,
                                           std::move(request.retained_payload));
    }
    Result result{request.handle, request.prompt.size(),
                  std::move(request.generated), sampled.stop_reason, false};
    if constexpr (requires { result.continuation; }) {
      result.continuation = continuation;
      result.reused_prompt_tokens = request.reused_prompt_tokens;
    }
    release_execution_authority(request);
    request.result.emplace(std::move(result));
    request.phase = Phase::ResultWaiting;
    ++counters_.completed;
    prepare_terminal(request);
  } else {
    request.decode_token = sampled.token;
    coordinator_publish_pending(request);
  }
}

// Claim one fallible semantic plan without copying prompt ownership.
template <typename Policy>
std::optional<typename DeepSeekServiceComposition<Policy>::PlanningClaim>
DeepSeekServiceComposition<Policy>::claim_planning_coordinator() {
  std::size_t polled_count = 0;
  while (polled_count++ < limits_.max_ready_work) {
    const auto polled = scheduler_->poll_next_unit_start();
    if (polled.status != ServingSchedulerPollStatus::UnitStartReady)
      return std::nullopt;
    auto &request = require_coordinator_request(
        polled.unit_start->request.value, Policy::fatal_owner);
    if (!request.scheduler_submitted) {
      if (!mailbox_->pending_admissions)
        process_fatal_invariant(Policy::fatal_owner);
      --mailbox_->pending_admissions;
      request.scheduler_submitted = true;
    }
    if (request.result || request.planning_in_flight || request.operation ||
        request.unit || (bool(request.plan) != bool(request.runtime)))
      process_fatal_invariant(Policy::fatal_owner);
    if (coordinator_observe_cancellation(request)) {
      finish_cancelled(request);
      continue;
    }
    coordinator_begin_execution(request);
    request.unit = *polled.unit_start;
    if (request.plan) {
      request.plan->semantic_program().start_current_unit(*request.runtime);
      const auto pending = request.runtime->get_pending_operation();
      request.operation = scheduler_->publish_current_unit_operation(
          *request.unit, pending, ServingExecutionDomain::Cpu);
      request.phase = Phase::Executing;
      ++counters_.model_coroutine_units;
      continue;
    }
    request.plan_prefill =
        request.unit->job_kind == ServingJobKind::PrefillChunk;
    request.phase = request.plan_prefill ? Phase::Prefill : Phase::Decode;
    std::span<const std::int64_t> prompt_tokens;
    std::int64_t decode_token = 0;
    if (request.plan_prefill) {
      const auto begin =
          static_cast<std::size_t>(request.unit->logical_token_begin);
      const auto count = static_cast<std::size_t>(request.unit->token_count);
      if (begin > request.prompt.size() ||
          count > request.prompt.size() - begin)
        process_fatal_invariant(Policy::fatal_owner);
      prompt_tokens =
          std::span<const std::int64_t>(request.prompt).subspan(begin, count);
    } else {
      if (!request.decode_token)
        process_fatal_invariant(Policy::fatal_owner);
      decode_token = *request.decode_token;
    }
    if (!request.settlement_reservation)
      process_fatal_invariant(Policy::fatal_owner);
    request.planning_in_flight = true;
    ++mailbox_->planning_requests;
    return PlanningClaim{request.handle,
                         *request.unit,
                         prompt_tokens,
                         decode_token,
                         request.plan_prefill,
                         model_,
                         request.state,
                         request.execution_limits,
                         &*request.settlement_reservation};
  }
  return std::nullopt;
}

// Construct the architecture-specific plan and controller outside E07.
template <typename Policy>
typename DeepSeekServiceComposition<Policy>::PlanningOutcome
DeepSeekServiceComposition<Policy>::execute_planning(PlanningClaim claim) {
  if (!claim.model || !claim.state || !claim.reservation ||
      !claim.handle.request_id.is_valid() ||
      claim.unit.request.value != claim.handle.request_id.raw_id() ||
      claim.unit.request_epoch != claim.handle.request_epoch)
    process_fatal_invariant(Policy::fatal_owner);
  if (const auto hook = test_planning_hook_.load(std::memory_order_acquire))
    hook(test_planning_hook_context_.load(std::memory_order_relaxed));
  std::vector<std::int64_t> tokens;
  if (claim.prefill) {
    if (claim.prompt_tokens.empty() ||
        claim.prompt_tokens.size() !=
            static_cast<std::size_t>(claim.unit.token_count))
      process_fatal_invariant(Policy::fatal_owner);
    tokens.assign(claim.prompt_tokens.begin(), claim.prompt_tokens.end());
  } else {
    if (!claim.prompt_tokens.empty() || claim.unit.token_count != 1)
      process_fatal_invariant(Policy::fatal_owner);
    tokens.push_back(claim.decode_token);
  }
  auto plan = Policy::make_step_plan(
      std::move(claim.model), std::move(claim.state), claim.handle.request_id,
      std::move(tokens), claim.execution_limits);
  auto runtime = plan->take_request_progression();
  plan->begin_step();
  return {claim.handle,    claim.unit,         claim.prefill,
          std::move(plan), std::move(runtime), claim.reservation};
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::settle_planning(
    PlanningOutcome outcome) {
  struct Context {
    DeepSeekServiceComposition *service = nullptr;
    PlanningOutcome outcome;
  } context{this, std::move(outcome)};
  typename MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->settle_planning_coordinator(
            std::move(context.outcome));
      },
      &context};
  if (!context.outcome.reservation)
    process_fatal_invariant(Policy::fatal_owner);
  mailbox_->run_settlement(*context.outcome.reservation, call);
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::settle_planning_coordinator(
    PlanningOutcome outcome) noexcept {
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
    process_fatal_invariant(Policy::fatal_owner);
  request->planning_in_flight = false;
  if (!mailbox_->planning_requests)
    process_fatal_invariant(Policy::fatal_owner);
  --mailbox_->planning_requests;
  if (coordinator_observe_cancellation(*request)) {
    outcome.plan->discard();
    finish_cancelled(*request);
    return;
  }
  request->plan = std::move(outcome.plan);
  request->runtime = std::move(outcome.runtime);
  request->plan->semantic_program().start_current_unit(*request->runtime);
  const auto pending = request->runtime->get_pending_operation();
  request->operation = scheduler_->publish_current_unit_operation(
      *request->unit, pending, ServingExecutionDomain::Cpu);
  request->phase = Phase::Executing;
  ++counters_.model_coroutine_units;
}

// Claim one fixed physical descriptor after every currently polled unit has a
// settled semantic plan.
template <typename Policy>
std::optional<
    typename DeepSeekServiceComposition<Policy>::FreshPhysicalRoundClaim>
DeepSeekServiceComposition<Policy>::claim_fresh_physical_round_coordinator(
    bool saturated_only) {
  auto acquired = mailbox_->try_acquire_physical_storage();
  if (!acquired)
    return std::nullopt;
  auto [storage_index, storage] = *acquired;
  ServingDeviceRoundPollStatus status =
      ServingDeviceRoundPollStatus::NoReadyWork;
  const std::vector<ServingDeviceRoundMember> *scheduled = nullptr;
  {
    status = scheduler_->poll_next_cpu_round_into(
        {static_cast<int>(limits_.max_batch_members),
         static_cast<int>(limits_.max_packed_rows)},
        storage->cpu_scheduler_round);
    scheduled = &storage->cpu_scheduler_round.members;
  }
  if (status == ServingDeviceRoundPollStatus::NoReadyWork) {
    mailbox_->release_physical_storage(storage_index, storage);
    return std::nullopt;
  }
  if (status == ServingDeviceRoundPollStatus::InvalidLimits)
    process_fatal_invariant("DeepSeek scheduler physical-round limits");
  if (status == ServingDeviceRoundPollStatus::HeadJobOversized)
    process_fatal_invariant("DeepSeek scheduler physical head oversized");
  if (status != ServingDeviceRoundPollStatus::RoundReady || !scheduled ||
      scheduled->empty())
    process_fatal_invariant("DeepSeek scheduler physical round absent");
  if (scheduled->size() > storage->members.capacity() ||
      scheduled->size() > storage->reservations.capacity())
    process_fatal_invariant("DeepSeek physical descriptor capacity");
  for (const auto &member : *scheduled) {
    auto &request = require_coordinator_request(member.operation.request.value,
                                                Policy::fatal_owner);
    if (!request.runtime || !request.operation ||
        *request.operation != member.operation ||
        !request.settlement_reservation)
      process_fatal_invariant(Policy::fatal_owner);
    storage->members.push_back(Policy::make_physical_member(
        member.operation, request.runtime->get_pending_operation()));
    storage->reservations.push_back(&*request.settlement_reservation);
  }
  std::function<void()> hook;
  {
    std::lock_guard lock(test_mutex_);
    hook = std::move(test_admitted_work_hook_);
  }
  return FreshPhysicalRoundClaim{storage_index, storage, std::move(hook)};
}

// Execute physical work outside E07 using only the checked-out descriptor and
// worker-owned producer/batcher resources.
template <typename Policy>
typename DeepSeekServiceComposition<Policy>::FreshPhysicalRoundOutcome
DeepSeekServiceComposition<Policy>::execute_fresh_physical_round(
    FreshPhysicalRoundClaim claim, CpuExecutionProducer *producer,
    CpuPhysicalBatcher *physical_batcher) {
  if (!claim.storage || !claim.storage->checked_out ||
      claim.storage->members.empty() ||
      claim.storage->members.size() != claim.storage->reservations.size() ||
      !producer || !physical_batcher)
    process_fatal_invariant(Policy::fatal_owner);
  {
    std::unique_lock lock(test_mutex_);
    if (std::exchange(test_hold_before_admission_, false)) {
      test_before_admission_entered_ = true;
      test_condition_.notify_all();
      test_condition_.wait(lock,
                           [&] { return test_before_admission_released_; });
    }
  }
  if (claim.admitted_work_hook)
    claim.admitted_work_hook();
  auto context = [&] {
    return Policy::make_physical_context(physical_ready_, physical_batcher,
                                         model_.get(), limits_);
  }();
  // Keep disjoint identity ranges for validation and member execution.
  // Reserve the range before concurrent rounds leave this short lock;
  // physical execution then owns only its local counter, never shared state.
  std::uint64_t group_identity = 0;
  {
    std::lock_guard lock(group_identity_mutex_);
    const auto members =
        checked::try_narrow<std::uint64_t>(claim.storage->members.size());
    if (!members ||
        members.value() > std::numeric_limits<std::uint64_t>::max() - 2 ||
        next_group_identity_ >
            std::numeric_limits<std::uint64_t>::max() - (members.value() + 2))
      throw std::overflow_error("DeepSeek group identity exhausted");
    group_identity = next_group_identity_;
    next_group_identity_ += members.value() + 2;
  }
  UnitRoundMetrics metrics;
  auto results = Policy::execute_unit_round(
      producer, group_identity, claim.storage->members, context, metrics);
  claim.storage->metrics = std::move(metrics);
  if (results.size() > claim.storage->results.capacity())
    process_fatal_invariant(Policy::fatal_owner);
  for (auto &result : results)
    claim.storage->results.push_back(std::move(result));
  return CompletedPhysicalRound{claim.storage_index, claim.storage};
}

// Return a complete descriptor through the exact member settlement batch.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::settle_completed_round(
    CompletedPhysicalRound completed) {
  if (!completed.storage)
    process_fatal_invariant(Policy::fatal_owner);
  struct Context {
    DeepSeekServiceComposition *service = nullptr;
    CompletedPhysicalRound completed;
  } context{this, completed};
  typename MailboxState::CoordinatorCall validation{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->validate_completed_round_for_delivery_coordinator(
            context.completed);
      },
      &context};
  auto *const storage = context.completed.storage;
  mailbox_->run_settlement_batch(storage->reservations, validation);
  storage->delivery.deliver(
      std::span(storage->results), &test_delivery_observer_,
      [](void *opaque, std::size_t member) noexcept {
        const auto &observer =
            *static_cast<DeepSeekTestDeliveryObserver *>(opaque);
        if (observer.observe)
          observer.observe(observer.context, member);
      });
  typename MailboxState::CoordinatorCall commit{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        context.service->settle_completed_round_coordinator(context.completed);
      },
      &context};
  mailbox_->run_settlement_batch(storage->reservations, commit);
}

// Reserve every exact compact-MLA member's E02 continuation before an
// unlocked resume; no origin or scheduler state is committed in this phase.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::
    validate_completed_round_for_delivery_coordinator(
        CompletedPhysicalRound completed) {
  auto *storage = completed.storage;
  if (!storage || !storage->checked_out || storage->members.empty() ||
      storage->members.size() != storage->reservations.size())
    process_fatal_invariant(Policy::fatal_owner);
  for (std::size_t index = 0; index < storage->members.size(); ++index) {
    const auto &request = require_coordinator_request(
        storage->members[index].serving_operation.request.value,
        Policy::fatal_owner);
    if (!request.settlement_reservation ||
        storage->reservations[index] != &*request.settlement_reservation)
      process_fatal_invariant(Policy::fatal_owner);
  }
  bind_unit_delivery(storage->members, storage->results, storage->delivery);
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::settle_completed_round_coordinator(
    CompletedPhysicalRound completed) {
  auto *storage = completed.storage;
  if (!storage || !storage->checked_out || storage->members.empty() ||
      storage->members.size() != storage->reservations.size())
    process_fatal_invariant(Policy::fatal_owner);
  settle_unit_results(storage->members, storage->delivery,
                      std::move(storage->metrics));
  mailbox_->release_physical_storage(completed.storage_index, storage);
}

// Primary work owns every fallible plan, physical operation, sample, and
// callback outside E07, returning through exact settlement reservations.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::worker_main() noexcept {
  try {
    std::unique_ptr<CpuPhysicalBatcher> physical_batcher;
    for (;;) {
      bool closed = false;
      auto lease = mailbox_->primary_work.wait_take(closed);
      if (!lease) {
        if (closed)
          break;
        continue;
      }
      auto &work = lease->claim();
      try {
        switch (work.kind) {
        case PrimaryWork::Kind::Planning:
          if (!work.planning)
            process_fatal_invariant(Policy::fatal_owner);
          settle_planning(execute_planning(std::move(*work.planning)));
          break;
        case PrimaryWork::Kind::Physical: {
          if (!work.physical)
            process_fatal_invariant(Policy::fatal_owner);
          if (!physical_batcher) {
            auto acquired = runtime_->create_producer(
                mailbox_->cpu_producer_stop.get_token());
            if (!acquired) {
              auto *storage = work.physical->storage;
              if (!storage ||
                  storage->members.size() > storage->results.capacity())
                process_fatal_invariant(Policy::fatal_owner);
              storage->results.resize(storage->members.size());
              settle_completed_round({work.physical->storage_index, storage});
              break;
            }
            if (!cpu_physical_batcher_config_)
              process_fatal_invariant(Policy::fatal_owner);
            physical_batcher = std::make_unique<CpuPhysicalBatcher>(
                *cpu_physical_batcher_config_, std::move(*acquired));
          }
          auto outcome = execute_fresh_physical_round(
              std::move(*work.physical),
              physical_batcher ? physical_batcher->execution_producer()
                               : nullptr,
              physical_batcher.get());
          settle_completed_round(std::move(outcome));
          break;
        }
      case PrimaryWork::Kind::Sampling: {
        if (!work.handle.request_id.is_valid() || !work.reservation ||
            !work.logits.is_valid() || !work.eos_token_ids ||
            !work.maximum_new_tokens || !work.sampler ||
            work.request_index >= mailbox_->request_controls.size())
          process_fatal_invariant(Policy::fatal_owner);
        const auto *logits = reinterpret_cast<const float *>(
            work.logits.storage()->host_ptr() + work.logits.offset_bytes());
        const auto elements = work.logits.desc().element_count;
        test_logit_observer_.observe(work.handle.request_id,
                                     std::span(logits, elements));
        bool constraint_failed = false;
        if (work.output_constraint) {
          const auto selected = work.sampler->select_constrained_from_row(
              std::span(logits, elements).last(model_->config().vocabulary_size),
              work.sampling_draw.value_or(0), {},
              model_->config().vocabulary_size, *work.output_constraint,
              work.generated_count, work.maximum_new_tokens, *work.eos_token_ids,
                {mailbox_->request_controls[work.request_index].get(),
                 [](const void *opaque) noexcept {
                   const auto &cell = *static_cast<const typename MailboxState::RequestControlCell *>(opaque);
                   return cell.ingress.load(std::memory_order_acquire) ==
                       MailboxState::RequestControlCell::IngressState::CancellationRequested;
                 }});
          constraint_failed = !selected;
          if (selected)
            work.token = *selected;
        } else if (work.teacher_token) {
          work.token = *work.teacher_token;
        } else if (work.sampler->policy().temperature > 0.0f) {
          work.token = work.sampler->select_from_row_with_draw(
              std::span(logits, elements)
                  .last(model_->config().vocabulary_size),
              work.sampling_draw.value());
        } else {
          work.token = work.sampler->select_legacy_tensor_greedy(
              work.logits, model_->config().vocabulary_size);
        }
        if (!constraint_failed)
          work.logit_observer.observe(
            work.token,
            std::span(logits, elements).last(model_->config().vocabulary_size));
        const bool eos =
            !work.teacher_token && work.eos_token_ids->count(work.token) != 0;
        work.terminal =
            constraint_failed || eos ||
            work.generated_count + 1 == work.maximum_new_tokens;
        work.stop_reason = constraint_failed
            ? GreedyGenerationStopReason::OutputConstraintFailure
            : (eos ? GreedyGenerationStopReason::EndOfSequence
                   : GreedyGenerationStopReason::MaximumNewTokens);
        struct Apply {
          DeepSeekServiceComposition *service = nullptr;
          PrimaryWork *work = nullptr;
        } apply{this, &work};
        typename MailboxState::CoordinatorCall call{
            [](void *opaque) {
              auto &apply = *static_cast<Apply *>(opaque);
              apply.service->coordinator_apply_primary(apply.work);
            },
            &apply};
        mailbox_->run_settlement(*work.reservation, call);
        break;
      }
      case PrimaryWork::Kind::ProgressCallback: {
        if (!work.handle.request_id.is_valid() || !work.reservation)
          process_fatal_invariant(Policy::fatal_owner);
        if (work.progress) {
          DeepSeekCallbackReentryScope callback_scope(mailbox_.get());
          work.progress_accepted = work.progress->callback(
              work.handle.request_id.raw_id(), work.token);
        }
        struct Apply {
          DeepSeekServiceComposition *service = nullptr;
          PrimaryWork *work = nullptr;
        } apply{this, &work};
        typename MailboxState::CoordinatorCall call{
            [](void *opaque) {
              auto &apply = *static_cast<Apply *>(opaque);
              apply.service->coordinator_apply_primary(apply.work);
            },
            &apply};
        mailbox_->run_settlement(*work.reservation, call);
        break;
      }
      case PrimaryWork::Kind::CompletionCallback: {
        if (!work.handle.request_id.is_valid() || !work.reservation)
          process_fatal_invariant(Policy::fatal_owner);
        if (work.completion) {
          DeepSeekCallbackReentryScope callback_scope(mailbox_.get());
          work.completion->callback(work.handle.request_id.raw_id());
        }
        struct Apply {
          DeepSeekServiceComposition *service = nullptr;
          PrimaryWork *work = nullptr;
        } apply{this, &work};
        typename MailboxState::CoordinatorCall call{
            [](void *opaque) {
              auto &apply = *static_cast<Apply *>(opaque);
              apply.service->coordinator_apply_primary(apply.work);
            },
            &apply};
        mailbox_->run_settlement(*work.reservation, call);
        break;
      }
      }
      } catch (...) {
        // Diagnose the initiating fault while the claim is still alive; its
        // destructor must not replace this exception with an unsettled-lease
        // invariant. Admitted faults remain process-fatal.
        auto request_id = work.handle.request_id.raw_id();
        if (work.planning)
          request_id = work.planning->handle.request_id.raw_id();
        if (work.physical && work.physical->storage &&
            !work.physical->storage->members.empty())
          request_id = work.physical->storage->members.front()
                           .serving_operation.request.value;
        const ProcessFatalContextValue context[]{
            {"kind", static_cast<std::uint64_t>(work.kind)},
            {"request", request_id}};
        process_fatal_current_exception(Policy::fatal_owner, context);
      }
      auto retirement = mailbox_->coordinator.begin_outbound_retirement();
      lease->retire();
      retirement.publish_local_ready();
    }
    physical_batcher.reset();
    return;
  } catch (...) {
    process_fatal_invariant(Policy::fatal_owner);
  }
}

// Apply an externally produced sample or callback result as the sole request
// registry writer.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_apply_primary(
    void *opaque) noexcept {
  auto &work = *static_cast<PrimaryWork *>(opaque);
  auto *request = find_locked(work.handle);
  if (!request || !request->settlement_reservation ||
      work.reservation != &*request->settlement_reservation)
    process_fatal_invariant(Policy::fatal_owner);
  switch (work.kind) {
  case PrimaryWork::Kind::Sampling: {
    if (request->external_stage != Request::ExternalStage::SamplingInFlight ||
        !work.logits.is_valid())
      process_fatal_invariant(Policy::fatal_owner);
    request->sampling_logits = std::move(work.logits);
    request->sampled_token = work.token;
    request->sampled_terminal = work.terminal;
    request->sampled_stop_reason = work.stop_reason;
    request->external_stage = Request::ExternalStage::None;
    if (coordinator_observe_cancellation(*request)) {
      request->sampling_logits = {};
      finish_cancelled(*request);
      return;
    }
    if (request->sampled_terminal) {
      auto &cell = *mailbox_->request_controls[request->request_control_index];
      auto expected = MailboxState::RequestControlCell::IngressState::Live;
      if (!cell.ingress.compare_exchange_strong(
              expected,
              MailboxState::RequestControlCell::IngressState::Terminal,
              std::memory_order_acq_rel, std::memory_order_acquire)) {
        if (expected != MailboxState::RequestControlCell::IngressState::
                            CancellationRequested)
          process_fatal_invariant(Policy::fatal_owner);
        request->cancellation_requested = true;
        request->sampling_logits = {};
        finish_cancelled(*request);
        return;
      }
    }
    if (request->sampled_terminal)
      mailbox_->finish_execution_control(request->request_control_index);
    if (request->sampled_stop_reason ==
        GreedyGenerationStopReason::OutputConstraintFailure) {
      request->sampling_logits = {};
      publish_sampled_unit({request, 0, true, request->sampled_stop_reason});
      return;
    }
    request->sampler.accept_selection(request->generated.size(),
                                     work.teacher_token.has_value());
    request->generated.push_back(request->sampled_token);
    ++counters_.generated_tokens;
    request->sampling_logits = {};
    if (mailbox_->progress_callback.load(std::memory_order_acquire)) {
      request->external_stage = Request::ExternalStage::ProgressReady;
      coordinator_arm_stage(*request);
    } else {
      publish_sampled_unit({request, request->sampled_token,
                            request->sampled_terminal,
                            request->sampled_stop_reason});
    }
    return;
  }
  case PrimaryWork::Kind::ProgressCallback: {
    if (request->external_stage != Request::ExternalStage::ProgressInFlight)
      process_fatal_invariant(Policy::fatal_owner);
    request->external_stage = Request::ExternalStage::None;
    if (coordinator_observe_cancellation(*request)) {
      finish_cancelled(*request);
      return;
    }
    const auto generation =
        mailbox_->request_controls[request->request_control_index]
            ->resume_generation.load(std::memory_order_acquire);
    const auto resume = settle_bounded_service_progress_resume(
        work.resume_generation_at_claim, generation);
    request->applied_resume_generation = resume.consumed_generation;
    if (!work.progress_accepted && !request->sampled_terminal &&
        !resume.resumed_during_callback) {
      request->progress_blocked = true;
      ++blocked_progress_;
    }
    publish_sampled_unit({request, request->sampled_token,
                          request->sampled_terminal,
                          request->sampled_stop_reason});
    return;
  }
  case PrimaryWork::Kind::CompletionCallback:
    if (request->external_stage != Request::ExternalStage::CompletionInFlight)
      process_fatal_invariant(Policy::fatal_owner);
    request->external_stage = Request::ExternalStage::TerminalReady;
    coordinator_arm_stage(*request);
    return;
  case PrimaryWork::Kind::Planning:
  case PrimaryWork::Kind::Physical:
    process_fatal_invariant(Policy::fatal_owner);
  }
  process_fatal_invariant(Policy::fatal_owner);
}

// Consume cancel and resume intents from one exact preallocated request cell.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_apply_request_control(
    std::size_t index) noexcept {
  if (index >= mailbox_->request_controls.size())
    process_fatal_invariant(Policy::fatal_owner);
  auto &cell = *mailbox_->request_controls[index];
  const auto ingress = cell.ingress.load(std::memory_order_acquire);
  const Handle handle{
      ModelExecutionRequestId(cell.request_id.load(std::memory_order_relaxed)),
      cell.request_epoch.load(std::memory_order_relaxed)};
  auto *request = find_locked(handle);
  if (ingress == MailboxState::RequestControlCell::IngressState::Free) {
    if (!request || request->request_control_index != index)
      process_fatal_invariant(Policy::fatal_owner);
    coordinator_rearm_stage(*request);
    return;
  }
  if (ingress == MailboxState::RequestControlCell::IngressState::Terminal)
    return;
  if (!request || request->request_control_index != index)
    process_fatal_invariant(Policy::fatal_owner);
  coordinator_observe_cancellation(*request);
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
        process_fatal_invariant(Policy::fatal_owner);
      --blocked_progress_;
    }
  }
  if (!request->cancellation_requested)
    return;
  if (request->external_stage == Request::ExternalStage::SamplingReady) {
    request->sampling_logits = {};
    request->external_stage = Request::ExternalStage::None;
  } else if (request->external_stage == Request::ExternalStage::ProgressReady) {
    request->external_stage = Request::ExternalStage::None;
  }
  if (!request->planning_in_flight && !request->operation &&
      request->external_stage == Request::ExternalStage::None &&
      !request->result)
    finish_cancelled(*request);
}

// Provider readiness only updates exact route associations; local readiness is
// represented by source zero.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_apply_readiness(
    std::size_t index, std::uint64_t generation) noexcept {
  if (index == 0)
    return;
  (void)generation;
  process_fatal_invariant(Policy::fatal_owner);
}

// Transfer one ready request-local stage into a bounded external claim, publish
// its terminal cell, or detach its retired active-registry owner.
template <typename Policy>
bool DeepSeekServiceComposition<Policy>::coordinator_process_ready_request(
    std::size_t index) noexcept {
  if (index >= mailbox_->request_controls.size())
    process_fatal_invariant(Policy::fatal_owner);
  auto &control = *mailbox_->request_controls[index];
  const Handle handle{ModelExecutionRequestId(
                          control.request_id.load(std::memory_order_relaxed)),
                      control.request_epoch.load(std::memory_order_relaxed)};
  auto *request = find_locked(handle);
  if (!request || request->request_control_index != index)
    process_fatal_invariant(Policy::fatal_owner);

  if (request->external_stage == Request::ExternalStage::TerminalReady)
    publish_terminal(*request);
  if (!request->detach_ready && !request->result &&
      coordinator_observe_cancellation(*request)) {
    if (request->external_stage == Request::ExternalStage::SamplingReady) {
      request->sampling_logits = {};
      request->external_stage = Request::ExternalStage::None;
    } else if (request->external_stage ==
               Request::ExternalStage::ProgressReady) {
      request->external_stage = Request::ExternalStage::None;
    }
    if (!request->planning_in_flight && !request->operation &&
        request->external_stage == Request::ExternalStage::None) {
      finish_cancelled(*request);
      return true;
    }
  }
  if (request->external_stage == Request::ExternalStage::TerminalReady)
    publish_terminal(*request);

  if (request->detach_ready) {
    if (mailbox_->coordinator.request_control_pending(index)) {
      coordinator_rearm_stage(*request);
      return true;
    }
    if (!request->settlement_reservation)
      process_fatal_invariant(Policy::fatal_owner);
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
        process_fatal_invariant(Policy::fatal_owner);
      control.request_id.store(0, std::memory_order_relaxed);
      control.request_epoch.store(0, std::memory_order_relaxed);
      control.resume_generation.store(0, std::memory_order_relaxed);
      control.forwarding_completed_generation.store(0,
                                                    std::memory_order_relaxed);
      control.forwarding_result = false;
      mailbox_->free_request_controls.push_authorized(index);
    }
    if (requests_.erase(handle.request_id.raw_id()) != 1)
      process_fatal_invariant(Policy::fatal_owner);
    return true;
  }

  if (mailbox_->lifecycle != Policy::Lifecycle::Running &&
      mailbox_->lifecycle != Policy::Lifecycle::Stopping)
    return true;
  if (request->external_stage != Request::ExternalStage::SamplingReady &&
      request->external_stage != Request::ExternalStage::ProgressReady &&
      request->external_stage != Request::ExternalStage::CompletionReady)
    return true;
  if (mailbox_->primary_work.live() == mailbox_->primary_work.capacity()) {
    coordinator_rearm_stage(*request);
    return false;
  }
  if (!request->settlement_reservation)
    process_fatal_invariant(Policy::fatal_owner);
  PrimaryWork work;
  work.handle = request->handle;
  work.request_index = index;
  work.reservation = &*request->settlement_reservation;
  if (request->external_stage == Request::ExternalStage::SamplingReady) {
    work.kind = PrimaryWork::Kind::Sampling;
    work.logits = std::move(request->sampling_logits);
    work.eos_token_ids = &request->generation.eos_token_ids;
    work.sampler = &request->sampler;
    work.output_constraint = request->generation.output_constraint;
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
  mailbox_->publish_primary_work(std::move(work));
  return true;
}

// Consume coalesced ready indices first, then authorize planning/provider/
// physical work without scanning requests as a wake mechanism.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::coordinator_after_event() noexcept {
  try {
    const auto ready_count = mailbox_->coordinator_ready.size();
    for (std::size_t count = 0; count < ready_count; ++count) {
      auto ready = mailbox_->coordinator_ready.try_take();
      if (!ready)
        process_fatal_invariant(Policy::fatal_owner);
      const auto [index, generation] = *ready;
      auto &control = *mailbox_->request_controls[index];
      const Handle handle{
          ModelExecutionRequestId(
              control.request_id.load(std::memory_order_relaxed)),
          control.request_epoch.load(std::memory_order_relaxed)};
      auto *request = find_locked(handle);
      if (!request || request->request_control_index != index ||
          request->coordinator_stage_generation != generation)
        process_fatal_invariant(Policy::fatal_owner);
      if (!coordinator_process_ready_request(index))
        break;
    }
    if (mailbox_->lifecycle != Policy::Lifecycle::Running)
      return;
    while (mailbox_->primary_work.live() < mailbox_->primary_work.capacity()) {
      auto planning = claim_planning_coordinator();
      if (!planning)
        break;
      PrimaryWork work;
      work.kind = PrimaryWork::Kind::Planning;
      work.reservation = planning->reservation;
      work.planning.emplace(std::move(*planning));
      mailbox_->publish_primary_work(std::move(work));
    }
    bool device_execution = false;
    // During planning, only a member-full or row-full device bucket can be
    // detached. Partial buckets remain open to the plan being constructed.
    while (mailbox_->primary_work.live() < mailbox_->primary_work.capacity()) {
      if (mailbox_->planning_requests && !device_execution)
        break;
      auto physical = claim_fresh_physical_round_coordinator(
          mailbox_->planning_requests != 0);
      if (!physical)
        break;
      PrimaryWork work;
      work.kind = PrimaryWork::Kind::Physical;
      work.physical.emplace(std::move(*physical));
      mailbox_->publish_primary_work(std::move(work));
      if (!device_execution)
        break;
    }
  } catch (...) {
    process_fatal_invariant(Policy::fatal_owner);
  }
}

// Public result collection is fully owned by the preallocated terminal cells.
template <typename Policy>
std::optional<typename DeepSeekServiceComposition<Policy>::Result>
DeepSeekServiceComposition<Policy>::wait_result(Handle handle) {
  return mailbox_->wait_result(handle);
}

template <typename Policy>
std::shared_ptr<const ServiceExecutionActivity>
DeepSeekServiceComposition<Policy>::execution_activity() const noexcept {
  return mailbox_->execution_activity;
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::set_completion_callback(
    std::function<void(std::uint64_t)> callback) {
  std::shared_ptr<typename MailboxState::CompletionCallbackOwner> prepared;
  if (callback) {
    prepared =
        std::make_shared<typename MailboxState::CompletionCallbackOwner>();
    prepared->callback = std::move(callback);
  }
  std::lock_guard lock(mailbox_->callback_registry_mutex);
  if (mailbox_->next_callback_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant(Policy::fatal_owner);
  const auto generation = ++mailbox_->next_callback_generation;
  if (prepared)
    prepared->generation = generation;
  mailbox_->completion_callback.store(std::move(prepared),
                                      std::memory_order_release);
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::set_progress_callback(
    std::function<bool(std::uint64_t, std::int64_t)> callback) {
  std::shared_ptr<typename MailboxState::ProgressCallbackOwner> prepared;
  if (callback) {
    prepared = std::make_shared<typename MailboxState::ProgressCallbackOwner>();
    prepared->callback = std::move(callback);
  }
  std::lock_guard lock(mailbox_->callback_registry_mutex);
  if (mailbox_->next_callback_generation ==
      std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant(Policy::fatal_owner);
  const auto generation = ++mailbox_->next_callback_generation;
  if (prepared)
    prepared->generation = generation;
  mailbox_->progress_callback.store(std::move(prepared),
                                    std::memory_order_release);
}

// Capture only coordinator-owned POD state; lower runtime/backend snapshots are
// acquired after the coordinator response.
template <typename Policy>
typename DeepSeekServiceComposition<Policy>::Snapshot
DeepSeekServiceComposition<Policy>::snapshot() const {
  typename MailboxState::SnapshotPod pod;
  struct Context {
    const DeepSeekServiceComposition *service = nullptr;
    typename MailboxState::SnapshotPod *pod = nullptr;
  } context{this, &pod};
  typename MailboxState::CoordinatorCall call{
      [](void *opaque) {
        auto &context = *static_cast<Context *>(opaque);
        const auto &service = *context.service;
        auto &pod = *context.pod;
        pod.lifecycle = service.mailbox_->lifecycle;
        pod.counters = service.counters_;
        pod.pending = service.mailbox_->public_pending();
        pod.executing = service.mailbox_->public_executing();
        pod.retained_results =
            service.mailbox_->retained_results.load(std::memory_order_acquire);
        pod.reserved_compact_state_floats = service.reserved_state_floats_;
        pod.live_mla_states = 0;
        for (const auto &[_, request] : service.requests_)
          pod.live_mla_states += request->state ? 1 : 0;
      },
      &context};
  auto &mailbox = *const_cast<MailboxState *>(mailbox_.get());
  if (!mailbox.coordinator.stopped() && mailbox.try_run_snapshot(call)) {
  } else if (mailbox.coordinator.stopped()) {
    std::lock_guard lock(mailbox.snapshot_pod_mutex);
    if (!mailbox.final_pod_ready)
      process_fatal_invariant(Policy::fatal_owner);
    pod = mailbox.final_pod;
  } else {
    mailbox.close_call.wait();
    std::lock_guard lock(mailbox.snapshot_pod_mutex);
    pod = mailbox.coordinator.stopped() ? mailbox.final_pod
                                        : mailbox.published_pod;
  }
  Snapshot result;
  result.lifecycle = pod.lifecycle;
  result.limits = limits_;
  result.pending = pod.pending;
  result.executing = pod.executing;
  result.retained_results =
      mailbox_->retained_results.load(std::memory_order_acquire);
  result.reserved_compact_state_floats = pod.reserved_compact_state_floats;
  result.live_mla_states = pod.live_mla_states;
  result.owns_cpu_runtime = owns_runtime_;
  result.counters = pod.counters;
  result.counters.collected_results =
      mailbox_->collected_results.load(std::memory_order_acquire);
  if constexpr (requires { limits_.retained_continuations; })
    result.reserved_compact_state_floats =
        compact_storage_budget_->live_floats();
  result.m17_runtime = runtime_->snapshot();
  return result;
}

// Freeze the close-cutoff snapshot before requesting lower-owner stop.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::apply_close_on_coordinator(
    void *opaque) {
  auto &service = *static_cast<DeepSeekServiceComposition *>(opaque);
  auto &mailbox = *service.mailbox_;
  mailbox.lifecycle = Policy::Lifecycle::Stopping;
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
      process_fatal_invariant(Policy::fatal_owner);
    if (expected == MailboxState::RequestControlCell::IngressState::Terminal)
      continue;
    request->cancellation_requested = true;
    if (!request->planning_in_flight && !request->operation &&
        request->external_stage == Request::ExternalStage::None &&
        !request->result)
      service.finish_cancelled(*request);
  }
  mailbox.cpu_producer_stop.request_stop();
  {
    std::lock_guard lock(mailbox.snapshot_pod_mutex);
    mailbox.published_pod.lifecycle = mailbox.lifecycle;
    mailbox.published_pod.counters = service.counters_;
    mailbox.published_pod.pending = mailbox.public_pending();
    mailbox.published_pod.executing = mailbox.public_executing();
    mailbox.published_pod.retained_results =
        mailbox.retained_results.load(std::memory_order_acquire);
    mailbox.published_pod.reserved_compact_state_floats =
        service.reserved_state_floats_;
    mailbox.published_pod.live_mla_states = 0;
    for (const auto &[_, request] : service.requests_)
      mailbox.published_pod.live_mla_states += request->state ? 1 : 0;
  }
}

// Arm Close under the same short admission/lifecycle cutoff used by Start;
// waiting for earlier pending rights belongs outside both caller mutexes.
template <typename Policy>
typename DeepSeekServiceComposition<Policy>::ClosePublication
DeepSeekServiceComposition<Policy>::arm_close_cutoff_locked() {
  if (mailbox_->coordinator.stopped())
    return {.already_stopped = true};
  ensure_mailbox_workers_started_locked();
  auto &call = mailbox_->close_call;
  if (!call.action) {
    call.action = apply_close_on_coordinator;
    call.context = this;
  }
  return {.already_stopped = false,
          .handoff = mailbox_->coordinator.arm_close_cutoff(
              {MailboxState::CoordinatorCall::execute, &call})};
}

// Publish an armed Close only after the admission/lifecycle gate is released.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::publish_armed_close(
    ClosePublication &close) noexcept {
  if (close.already_stopped)
    return;
  {
    std::lock_guard lock(test_mutex_);
    test_close_cutoff_armed_ = true;
    test_condition_.notify_all();
  }
  if (close.handoff)
    close.handoff->publish();
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::await_close_settlement(
    bool already_stopped) {
  if (!already_stopped)
    mailbox_->close_call.wait();
  mailbox_->coordinator.join();
}

// Join without retaining admission, lifecycle, or coordinator synchronization.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::join_mailbox_workers() {
  std::thread worker;
  {
    std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
    mailbox_->primary_work.close();
    mailbox_->observation_work.close();
    mailbox_->cancellation_work.close();
    worker = std::move(mailbox_->worker);
  }
  if (worker.joinable() && worker.get_id() != std::this_thread::get_id())
    worker.join();
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::shutdown_owned_cpu_runtime() {
  if (owns_runtime_ && runtime_->shutdown() != CpuShutdownStatus::Complete)
    process_fatal_invariant(Policy::fatal_owner);
}

template <typename Policy>
bool DeepSeekServiceComposition<
    Policy>::coordinator_drained_after_close() noexcept {
  if (!mailbox_->close_applied || !requests_.empty() ||
      mailbox_->primary_work.live() || mailbox_->cancellation_work.live() ||
      mailbox_->pending_requests || mailbox_->executing_requests ||
      mailbox_->planning_requests || mailbox_->pending_admissions ||
      !mailbox_->coordinator_ready.drained())
    return false;
  return true;
}

template <typename Policy> void DeepSeekServiceComposition<Policy>::shutdown() {
  const bool callback_reentry =
      active_deepseek_callback_owner == mailbox_.get();
  std::unique_lock shutdown_lock(mailbox_->shutdown_mutex, std::defer_lock);
  if (!callback_reentry)
    shutdown_lock.lock();
  try {
    ClosePublication close;
    {
      std::lock_guard admission_lock(mailbox_->admission_mutex);
      std::lock_guard lifecycle_lock(mailbox_->worker_lifecycle_mutex);
      close = arm_close_cutoff_locked();
    }
    publish_armed_close(close);
    if (callback_reentry)
      return;
    await_close_settlement(close.already_stopped);
    join_mailbox_workers();
    retained_continuations_.close();
    shutdown_owned_cpu_runtime();
  } catch (...) {
    process_fatal_invariant(Policy::fatal_owner);
  }
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::test_only_set_next_admitted_work_hook(
    std::function<void()> hook) {
  std::lock_guard lock(test_mutex_);
  test_admitted_work_hook_ = std::move(hook);
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::test_only_hold_next_before_admission(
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

template <typename Policy>
bool DeepSeekServiceComposition<Policy>::test_only_wait_before_admission() {
  std::unique_lock lock(test_mutex_);
  test_condition_.wait(lock, [&] {
    return test_before_admission_entered_ || mailbox_->coordinator.stopped();
  });
  return test_before_admission_entered_;
}

// Expose a non-owning, allocation-free test interlock at the unlocked plan
// boundary; teardown clears it only after the service workers have joined.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::test_only_set_planning_hook(
    void *context, void (*hook)(void *) noexcept) noexcept {
  if (!hook) {
    test_planning_hook_.store(nullptr, std::memory_order_release);
    test_planning_hook_context_.store(nullptr, std::memory_order_relaxed);
    return;
  }
  test_planning_hook_context_.store(context, std::memory_order_relaxed);
  test_planning_hook_.store(hook, std::memory_order_release);
}

// Install only before worker start so unlocked E02 observation needs no mutex
// or allocation in the admitted delivery path.
template <typename Policy>
void DeepSeekServiceComposition<Policy>::test_only_set_delivery_observer(
    DeepSeekTestDeliveryObserver observer) noexcept {
  if (mailbox_->workers_started)
    process_fatal_invariant(Policy::fatal_owner);
  test_delivery_observer_ = observer;
}

template <typename Policy>
void DeepSeekServiceComposition<
    Policy>::test_only_hold_cancel_after_publication(bool hold) {
  std::lock_guard lock(test_mutex_);
  if (hold) {
    test_hold_cancel_after_publication_ = true;
    test_cancel_after_publication_entered_ = false;
    test_cancel_after_publication_released_ = false;
    test_terminal_detach_entered_ = false;
    test_terminal_detach_completed_ = false;
  } else {
    test_cancel_after_publication_released_ = true;
    test_condition_.notify_all();
  }
}

template <typename Policy>
void DeepSeekServiceComposition<
    Policy>::test_only_wait_cancel_after_publication() {
  std::unique_lock lock(test_mutex_);
  test_condition_.wait(lock,
                       [&] { return test_cancel_after_publication_entered_; });
}

// Wait until cancel publication and terminal detach meet on opposite sides of
// the same registry critical section.
template <typename Policy>
void DeepSeekServiceComposition<
    Policy>::test_only_wait_cancel_terminal_detach() {
  std::unique_lock lock(test_mutex_);
  test_condition_.wait(lock, [&] {
    return test_cancel_after_publication_entered_ &&
           test_terminal_detach_entered_;
  });
}

template <typename Policy>
bool DeepSeekServiceComposition<Policy>::test_only_terminal_detach_completed() {
  std::lock_guard lock(test_mutex_);
  return test_terminal_detach_completed_;
}

template <typename Policy>
void DeepSeekServiceComposition<
    Policy>::test_only_hold_next_after_pending_reservation(bool hold) {
  std::lock_guard lock(test_mutex_);
  if (hold) {
    test_hold_after_pending_reservation_ = true;
    test_after_pending_reservation_entered_ = false;
    test_after_pending_reservation_released_ = false;
    test_close_cutoff_armed_ = false;
  } else {
    test_after_pending_reservation_released_ = true;
    test_condition_.notify_all();
  }
}

template <typename Policy>
void DeepSeekServiceComposition<
    Policy>::test_only_wait_after_pending_reservation() {
  std::unique_lock lock(test_mutex_);
  test_condition_.wait(lock,
                       [&] { return test_after_pending_reservation_entered_; });
}

template <typename Policy>
void DeepSeekServiceComposition<Policy>::test_only_wait_close_cutoff_armed() {
  std::unique_lock lock(test_mutex_);
  test_condition_.wait(lock, [&] { return test_close_cutoff_armed_; });
}

template <typename Policy>
ServingTokenReservationAuthority &DeepSeekServiceComposition<
    Policy>::test_only_token_reservation_authority() noexcept {
  if (!reservation_)
    process_fatal_invariant(Policy::fatal_owner);
  return *reservation_;
}

} // namespace vulformer
