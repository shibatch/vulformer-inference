#pragma once

#include "execution/model_instance/model_instance_authority.hpp"
#include "execution/protocol/model_execution_protocol.hpp"
#include "execution/request_progression/model_execution_unit_sequence.hpp"
#include "core/process_fatal.hpp"
#include "request_runtime.hpp"
#include "scheduler/prefill_chunk_planner.hpp"
#include "scheduler/serving_token_reservation.hpp"
#include <algorithm>
#include <compare>
#include <functional>
#include <map>
#include <iosfwd>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

// Scalar attribution checks are usable without constructing scheduler state.
// The scheduler and lower physical owners share their exact diagnostics.
namespace serving_value_detail {
template <class Enum> [[noreturn]] void unknown_enum(const char *name) {
  throw std::runtime_error(std::string(name) +
                           " validation failed: unknown value");
}
} // namespace serving_value_detail

enum class ServingUnitSequenceKind { LayerOnlyCompatibility, CanonicalModel };
// The external request owner releases its selected persistent histories and
// logical reservation together. RequestState does not imply a paged payload.
enum class ServingKvReleaseOwner { Scheduler, RequestState };
enum class ServingCompletionControl { Automatic, ExternallyFinalized };

// Coordinator row arithmetic, before publishing an immutable cohort. Each
// entry includes its mandatory input row. Equal longest drafts are shortened
// in canonical member order. False means even the mandatory rows do not fit;
// in that case no entry is changed. O(N log N) work, O(N) temporary storage.
bool fit_draft_verification_rows(std::span<std::size_t> rows,
                                 std::size_t budget);

struct ServingRequestSpec {
  RequestId request;
  int prompt_tokens = 0;
  int max_new_tokens = 0;
  int layer_count = 1;
  ModelInstanceAuthority model_instance;
  ServingUnitSequenceKind unit_sequence =
      ServingUnitSequenceKind::LayerOnlyCompatibility;
  ServingKvReleaseOwner kv_release_owner = ServingKvReleaseOwner::Scheduler;
  ServingCompletionControl completion_control =
      ServingCompletionControl::Automatic;
  // Already committed in the request-owned retained KV; schedule only suffix
  // prefill, preserving absolute token positions and fresh request authority.
  int retained_prefix_tokens = 0;
  // The service coordinator owns a prefill grant. A deferred request is
  // admitted/cancellable but receives no unit or cohort rows before resume.
  bool defer_initial_prefill = false;
  std::shared_ptr<const PrefillImageLayout> prefill_images = {};
  void validate() const;
  int maximum_kv_tokens() const;
  bool operator==(const ServingRequestSpec &) const = default;
};

enum class ServingRequestPhase { Prefilling, Decoding, Finished, Cancelled };
const char *serving_request_phase_name(ServingRequestPhase phase);
void validate_serving_request_phase(ServingRequestPhase phase);

enum class ServingSuccessfulFinishKind { None, NaturalLimit, External };
void validate_serving_successful_finish_kind(ServingSuccessfulFinishKind kind);

// Physical descriptors validate attribution without borrowing scheduler state.
struct ServingOperationId {
  uint64_t value = 0;
  void validate() const {
    if (!value)
      throw std::runtime_error("invalid operation id");
  }
  bool operator==(const ServingOperationId &other) const {
    return value == other.value;
  }
  bool operator!=(const ServingOperationId &other) const {
    return !(*this == other);
  }
  bool operator<(const ServingOperationId &other) const {
    return value < other.value;
  }
};

struct ServingJobId {
  uint64_t value = 0;
  void validate() const {
    if (!value)
      throw std::runtime_error("invalid job id");
  }
  bool operator==(const ServingJobId &other) const {
    return value == other.value;
  }
  bool operator!=(const ServingJobId &other) const { return !(*this == other); }
  bool operator<(const ServingJobId &other) const {
    return value < other.value;
  }
};

enum class ServingJobKind { PrefillChunk, DecodeStep, DraftVerification };
const char *serving_job_kind_name(ServingJobKind kind);
inline void validate_serving_job_kind(ServingJobKind value) {
  switch (value) {
  case ServingJobKind::PrefillChunk:
  case ServingJobKind::DecodeStep:
  case ServingJobKind::DraftVerification:
    return;
  }
  serving_value_detail::unknown_enum<ServingJobKind>("ServingJobKind");
}

enum class ServingYieldedOperationKind {
  TestModel,
  CpuReference,
  Increment,
  Gemma4Embedding,
  Gemma4PleConditioning,
  Gemma4PagedAttentionEnvelope,
  DenseFfn,
  Gemma4Ple,
  Gemma4Finalization,
  DenseTransformerUnit,
  MixtralUnit,
  Qwen3MoeUnit,
  Gemma4MoeUnit,
  GptOssM17Unit,
  DeepSeekV2Unit,
  DeepSeekV3Unit,
};
const char *
serving_yielded_operation_kind_name(ServingYieldedOperationKind kind);
void validate_serving_yielded_operation_kind(ServingYieldedOperationKind kind);
ServingYieldedOperationKind
to_serving_yielded_operation_kind(OperationKind kind);

enum class ServingExecutionDomain { Cpu, Device };
const char *serving_execution_domain_name(ServingExecutionDomain domain);
inline void validate_serving_execution_domain(ServingExecutionDomain value) {
  switch (value) {
  case ServingExecutionDomain::Cpu:
  case ServingExecutionDomain::Device:
    return;
  }
  serving_value_detail::unknown_enum<ServingExecutionDomain>(
      "ServingExecutionDomain");
}

enum class ServingJobLifecycle {
  AwaitingUnitStart,
  AwaitingController,
  OperationReady,
  OperationRunning,
};
const char *serving_job_lifecycle_name(ServingJobLifecycle lifecycle);
void validate_serving_job_lifecycle(ServingJobLifecycle lifecycle);

struct DeviceRoundCompatibilityKey {
  ModelInstanceAuthority model_instance;
  ServingJobKind job_kind = ServingJobKind::PrefillChunk;
  ServingYieldedOperationKind yielded_kind =
      ServingYieldedOperationKind::TestModel;
  ServingExecutionDomain execution_domain = ServingExecutionDomain::Device;
  void validate() const;
  // Logical role is caller scheduling policy, not a matrix operand. Mixed
  // physical consumers preserve each member's role in its ServingOperation.
  bool same_physical_operation(const DeviceRoundCompatibilityKey &other) const {
    return model_instance == other.model_instance &&
           yielded_kind == other.yielded_kind &&
           execution_domain == other.execution_domain;
  }
  bool operator==(const DeviceRoundCompatibilityKey &other) const {
    return same_physical_operation(other) && job_kind == other.job_kind;
  }
  bool operator!=(const DeviceRoundCompatibilityKey &other) const {
    return !(*this == other);
  }
  bool operator<(const DeviceRoundCompatibilityKey &other) const {
    if (model_instance != other.model_instance)
      return model_instance < other.model_instance;
    if (job_kind != other.job_kind)
      return job_kind < other.job_kind;
    if (yielded_kind != other.yielded_kind)
      return yielded_kind < other.yielded_kind;
    return execution_domain < other.execution_domain;
  }
};

struct ServingGpuEntrance {
  std::uint64_t plan = 0;
  std::size_t cohort = 0;
  explicit operator bool() const noexcept { return plan != 0; }
  bool operator==(const ServingGpuEntrance &) const = default;
};

struct ServingPlannedCohortMember {
  RequestId request;
  std::uint64_t epoch;
  ServingJobKind kind;
  int token_begin;
  int rows;
  // A preceding, already authorized verification can settle at any offset in
  // this interval. The actual job still takes its exact committed frontier.
  std::optional<int> latest_token_begin{};
  bool cpu_kv = false; // Residency of the immutable entrance when the experiment is enabled.
  bool matches_token_begin(int actual) const noexcept {
    return token_begin <= actual && actual <= latest_token_begin.value_or(token_begin);
  }
  bool operator==(const ServingPlannedCohortMember &) const = default;
};

// Layer-zero membership, row counts and position constraints remain stable
// for one generation. Handoff state stays with jobs.
struct ServingGpuCohortPlan {
  std::uint64_t generation = 0;
  std::vector<std::vector<ServingPlannedCohortMember>> groups;
  // A detached plan may show earlier unentered groups before cohort zero of
  // this generation. This index identifies the first newly published group.
  std::size_t head_group = 0;
};

struct ServingJob {
  ServingJobId job;
  RequestId request;
  uint64_t request_epoch = 0;
  ModelInstanceAuthority model_instance;
  ServingJobKind kind = ServingJobKind::PrefillChunk;
  ServingJobLifecycle lifecycle = ServingJobLifecycle::AwaitingUnitStart;
  int current_layer = 0;
  int logical_token_begin = 0;
  int token_count = 0;
  int required_kv_tokens = 0;
  void validate() const;
  int logical_token_end() const;
  ModelExecutionUnitIdentity unit_identity() const {
    if (unit_sequence == ServingUnitSequenceKind::CanonicalModel)
      return ModelExecutionUnitSequence(ModelExecutionRequestId(request.value),
                                        static_cast<uint64_t>(layer_count))
          .unit_at(static_cast<uint64_t>(current_layer))
          .identity();
    return make_layer_unit_identity(ModelExecutionRequestId(request.value),
                                    static_cast<uint64_t>(current_layer));
  }
  ServingUnitSequenceKind unit_sequence =
      ServingUnitSequenceKind::LayerOnlyCompatibility;
  int layer_count = 1;
  // The hot whole-token program finished physically, but output ACK still
  // owns this exact job. It cannot authorize a new entrance during that gap.
  bool compiled_decode_result_pending = false;
  // The row authorization fixes the entrance assignment for the job's
  // lifetime. Later role plans apply to starts without an existing job.
  ServingGpuEntrance gpu_entrance;
  // A semantic preclaim is distinct from handing the formed cohort to the
  // GPU execution queue. This survives retirement of the original row plan.
  bool gpu_entrance_entered = false;
  int unit_count() const;
  bool operator==(const ServingJob &) const = default;
};

struct ServingUnitStart {
  RequestId request;
  uint64_t request_epoch = 0;
  ServingJobId job;
  ServingJobKind job_kind = ServingJobKind::PrefillChunk;
  ModelInstanceAuthority model_instance;
  int logical_token_begin = 0;
  int token_count = 0;
  int required_kv_tokens = 0;
  int layer_index = 0;
  ModelExecutionUnitIdentity unit_identity;
  ModelExecutionUnitKind unit_kind = ModelExecutionUnitKind::Layer;
  std::optional<std::uint64_t> model_layer_index;
  ServingUnitSequenceKind unit_sequence =
      ServingUnitSequenceKind::LayerOnlyCompatibility;
  int model_layer_count = 1;
  void validate() const;
};

struct ServingOperation {
  ServingOperationId operation;
  ServingJobId job;
  RequestId request;
  uint64_t request_epoch = 0;
  ModelInstanceAuthority model_instance;
  ServingJobKind job_kind = ServingJobKind::PrefillChunk;
  ServingYieldedOperationKind yielded_kind =
      ServingYieldedOperationKind::TestModel;
  ServingExecutionDomain execution_domain = ServingExecutionDomain::Cpu;
  int layer_index = 0;
  ModelExecutionUnitIdentity unit_identity;
  ModelOperationIdentity model_operation;
  int logical_token_begin = 0;
  int token_count = 0;
  int required_kv_tokens = 0;
  ModelExecutionUnitKind unit_kind = ModelExecutionUnitKind::Layer;
  std::optional<std::uint64_t> model_layer_index;
  ServingUnitSequenceKind unit_sequence =
      ServingUnitSequenceKind::LayerOnlyCompatibility;
  int model_layer_count = 1;
  void validate() const;
  DeviceRoundCompatibilityKey compatibility_key() const {
    return {model_instance, job_kind, yielded_kind, execution_domain};
  }
  bool operator==(const ServingOperation &) const = default;
  // Deferred plans reserve every scheduler/unit/row identity before the
  // coroutine publishes its model operation. Match that later binding while
  // preserving every already-known field; an exact bound ticket stays exact.
  bool matches_planned_binding(const ServingOperation &bound) const noexcept;
};

struct ServingPrefillSuccessor {
  std::optional<ServingJob> job;
  std::optional<ServingOperation> operation;
  std::optional<ServingOperation> settled_operation;
  bool operator==(const ServingPrefillSuccessor &) const = default;
};

struct ServingRequestState {
  ServingRequestSpec spec;
  PrefillProgress prefill;
  int generated_tokens = 0;
  int committed_kv_tokens = 0;
  ServingRequestPhase phase = ServingRequestPhase::Prefilling;
  ServingSuccessfulFinishKind successful_finish_kind =
      ServingSuccessfulFinishKind::None;
  bool blocked_on_kv_capacity = false;
  bool continuation_paused = false;
  // Exact next entrance chosen after the assistant completes. Zero denotes
  // an ordinary one-row decode; the running job owns the range once claimed.
  int pending_verification_rows = 0;
  uint64_t request_epoch = 1;
  uint64_t ready_sequence = 0;
  std::uint64_t last_decode_entrance = 0;
  std::optional<ServingJob> current_job;
  std::optional<ServingOperation> current_operation;
  std::optional<ServingOperation> settled_operation;
  // Prompt-order successors own exact jobs and operations. They are claimed by
  // job identity without inserting an alias into the request-ID ready queue.
  std::vector<ServingPrefillSuccessor> prefill_successors;
  const ServingPrefillSuccessor *find_successor(ServingJobId id) const noexcept;
  ServingPrefillSuccessor *find_successor(ServingJobId id) noexcept;
  const ServingJob *first_successor_job() const noexcept;
  const ServingJob *tail_job() const noexcept;
  const ServingJob *find_job(ServingJobId id) const noexcept;
  ServingJob *find_job(ServingJobId id) noexcept;
  void validate() const;
  bool operator==(const ServingRequestState &) const = default;
};

// Own every fallible scheduler admission allocation until one coordinator
// commits the complete batch into already-reserved live scheduler storage.
class ServingPreparedRequestBatch {
public:
  ServingPreparedRequestBatch() = default;
  ServingPreparedRequestBatch(const ServingPreparedRequestBatch &) = delete;
  ServingPreparedRequestBatch &
  operator=(const ServingPreparedRequestBatch &) = delete;
  ServingPreparedRequestBatch(ServingPreparedRequestBatch &&other) noexcept
      : active_(std::move(other.active_)),
        terminal_(std::move(other.terminal_)),
        unit_starts_(std::move(other.unit_starts_)),
        live_(std::exchange(other.live_, false)) {}
  ServingPreparedRequestBatch &
  operator=(ServingPreparedRequestBatch &&other) noexcept {
    if (this == &other)
      return *this;
    if (live_)
      process_fatal_invariant("serving scheduler invariant");
    active_ = std::move(other.active_);
    terminal_ = std::move(other.terminal_);
    unit_starts_ = std::move(other.unit_starts_);
    live_ = std::exchange(other.live_, false);
    return *this;
  }

private:
  friend class ServingSchedulerCore;
  std::map<RequestId, ServingRequestState> active_;
  std::map<RequestId, ServingRequestState> terminal_;
  std::vector<RequestId> unit_starts_;
  bool live_ = false;
};

enum class ServingSchedulerPollStatus {
  UnitStartReady,
  OperationReady,
  CapacityBlocked,
  WaitingForController,
  WaitingForCompletion,
  Idle,
};
const char *
serving_scheduler_poll_status_name(ServingSchedulerPollStatus status);
void validate_serving_scheduler_poll_status(ServingSchedulerPollStatus status);

struct ServingUnitStartPollResult {
  ServingSchedulerPollStatus status = ServingSchedulerPollStatus::Idle;
  std::optional<ServingUnitStart> unit_start;
};

struct ServingSchedulerPollResult {
  ServingSchedulerPollStatus status = ServingSchedulerPollStatus::Idle;
  std::optional<ServingOperation> operation;
};

enum class ServingCompletionDisposition { Applied, RejectedStale };
const char *
serving_completion_disposition_name(ServingCompletionDisposition disposition);
void validate_serving_completion_disposition(
    ServingCompletionDisposition disposition);

struct ServingDeviceRoundLimits {
  int max_jobs = 0;
  int max_packed_rows = 0;
  // Desired number of physical groups for independently runnable prefills.
  // Existing member and row constraints can require more groups.
  std::size_t minimum_prefill_cohorts = 1;
  // Sorted coordinator snapshot borrowed only for a physical round poll.
  std::span<const RequestId> cpu_kv_entrances{};
  void validate() const;
};

// Caller-known capacity in the combined planning window, without publishing
// another scheduler start. CPU returns reserve the maximum per-layer request
// count here; actual already-authorized token ranges remain independently fixed.
struct ServingExternalRowReservation {
  std::size_t members = 0;
  std::size_t rows = 0;
};

inline constexpr std::size_t serving_cpu_kv_prefill_chunk_limit = 2;

// One planning-window reservation for published CPU results. Different
// layers reuse the same row budget; a request contributes once per layer.
class ServingCpuReturnRowBudget {
public:
  explicit ServingCpuReturnRowBudget(std::size_t layers = 0)
      : ready_requests_by_layer_(layers) {}
  void clear() noexcept;
  void observe_ready_request(std::span<const std::size_t> layers) noexcept;
  ServingExternalRowReservation reservation() const noexcept {
    return {maximum_, maximum_};
  }
private:
  std::vector<std::size_t> ready_requests_by_layer_;
  std::size_t maximum_ = 0;
};

struct ServingDeviceRoundMember {
  ServingOperation operation;
  int packed_row_begin = 0;
  int packed_row_count = 0;
  int packed_row_end() const;
  void validate() const;
};

struct ServingDeviceRound {
  int layer_index = 0;
  int total_packed_rows = 0;
  DeviceRoundCompatibilityKey compatibility_key;
  std::vector<ServingDeviceRoundMember> members;
  void validate() const;
};

enum class ServingDeviceRoundPollStatus {
  RoundReady,
  NoReadyWork,
  InvalidLimits,
  HeadJobOversized
};
const char *
serving_device_round_poll_status_name(ServingDeviceRoundPollStatus status);
void validate_serving_device_round_poll_status(
    ServingDeviceRoundPollStatus status);

struct ServingDeviceRoundPollResult {
  ServingDeviceRoundPollStatus status =
      ServingDeviceRoundPollStatus::NoReadyWork;
  std::optional<ServingDeviceRound> round;
};

// Foundation callers retain separate-role selection; admitted numerical
// consumers can combine ready token rows without weakening true compatibility.
enum class ServingJobPacking { SeparateRoles, TokenRows };

struct ServingCpuRound {
  int layer_index = 0;
  int total_packed_rows = 0;
  std::vector<ServingDeviceRoundMember> members;
  void validate() const;
};

struct ServingCpuRoundPollResult {
  ServingDeviceRoundPollStatus status =
      ServingDeviceRoundPollStatus::NoReadyWork;
  std::optional<ServingCpuRound> round;
};

class ServingPreparedCpuRequestPlan {
public:
  ServingPreparedCpuRequestPlan() = default;
  ServingPreparedCpuRequestPlan(const ServingPreparedCpuRequestPlan &) = delete;
  ServingPreparedCpuRequestPlan &
  operator=(const ServingPreparedCpuRequestPlan &) = delete;
  ServingPreparedCpuRequestPlan(ServingPreparedCpuRequestPlan &&) noexcept =
      default;
  ServingPreparedCpuRequestPlan &
  operator=(ServingPreparedCpuRequestPlan &&) noexcept = default;

  // Allocates only backing storage; scheduler identity and lifecycle state are
  // still bound later by ServingSchedulerCore on its owning coordinator.
  static ServingPreparedCpuRequestPlan reserve_storage(std::size_t unit_count);

  // Exposes immutable reserved identities before claims so one physical owner
  // can prepare a complete typed evaluation without advancing the scheduler.
  std::span<const ServingUnitStart> planned_units() const noexcept {
    return units;
  }
  std::span<const ServingOperation> planned_operations() const noexcept {
    return operations;
  }

private:
  friend class ServingSchedulerCore;
  RequestId request;
  uint64_t request_epoch = 0;
  ServingJob job;
  std::vector<ServingUnitStart> units;
  std::vector<ServingOperation> operations;
  std::size_t next_unit = 0;
  uint64_t first_operation_id = 0;
  bool operations_deferred = false;
  bool first_unit_already_started = false;
};

struct ServingPreparedCpuUnitClaim {
  const ServingUnitStart *unit = nullptr;
  const ServingOperation *operation = nullptr;
  int packed_rows = 0;
};

namespace serving_scheduler_detail {
class RequestFifo {
public:
  using iterator = std::vector<RequestId>::iterator;
  using const_iterator = std::vector<RequestId>::const_iterator;

  bool empty() const noexcept { return head_ == storage_.size(); }
  std::size_t size() const noexcept { return storage_.size() - head_; }
  std::size_t capacity() const noexcept { return storage_.capacity(); }
  std::size_t max_size() const noexcept { return storage_.max_size(); }
  void reserve(std::size_t required) {
    const auto current = storage_.capacity();
    if (required <= current)
      return;
    const auto maximum = storage_.max_size();
    const auto geometric = current == 0                  ? std::size_t{1}
                           : current > maximum - current ? maximum
                                                         : current * 2;
    storage_.reserve(std::max(required, geometric));
  }
  RequestId front() const noexcept { return storage_[head_]; }
  iterator begin() noexcept { return storage_.begin() + head_; }
  const_iterator begin() const noexcept { return storage_.begin() + head_; }
  iterator end() noexcept { return storage_.end(); }
  const_iterator end() const noexcept { return storage_.end(); }

  void prepare_push_back() {
    if (head_ != 0 && (head_ >= 1024 || head_ >= storage_.size() - head_))
      compact();
    const auto maximum = storage_.max_size();
    if (storage_.size() == maximum) {
      compact();
      if (storage_.size() == maximum)
        throw std::length_error("unit-start queue capacity exhausted");
    }
    if (storage_.size() < storage_.capacity())
      return;
    const auto required = storage_.size() + 1;
    const auto current = storage_.capacity();
    const auto geometric = current == 0                  ? std::size_t{1}
                           : current > maximum - current ? maximum
                                                         : current * 2;
    storage_.reserve(std::max(required, geometric));
  }

  void push_back(RequestId request) noexcept { storage_.push_back(request); }

  void push_back_reserved(RequestId request) noexcept {
    if (storage_.size() == storage_.capacity() && head_ != 0)
      compact();
    if (storage_.size() == storage_.capacity())
      process_fatal_invariant("serving scheduler invariant");
    storage_.push_back(request);
  }

  void pop_front() noexcept {
    ++head_;
    if (head_ == storage_.size()) {
      storage_.clear();
      head_ = 0;
    }
  }

  iterator erase(iterator first, iterator last) noexcept {
    auto result = storage_.erase(first, last);
    if (empty()) {
      storage_.clear();
      head_ = 0;
      return storage_.begin();
    }
    return result;
  }

  std::vector<RequestId> snapshot() const { return {begin(), end()}; }

private:
  void compact() noexcept {
    storage_.erase(storage_.begin(), storage_.begin() + head_);
    head_ = 0;
  }

  std::vector<RequestId> storage_;
  std::size_t head_ = 0;
};
} // namespace serving_scheduler_detail

class ServingSchedulerCore {
public:
  // Process diagnostic policy, set before service workers start. These audits
  // are ordinary runtime code in every build, independent of NDEBUG.
  static void set_cohort_plan_checks_enabled(bool enabled) noexcept;
  static bool cohort_plan_checks_enabled() noexcept;
  // Set before serving starts. The role rule outlives any pending row plan.
  void set_separate_gpu_prefill_entrances(bool enabled) noexcept {
    separate_gpu_prefill_entrances_ = enabled;
  }
  void set_separate_cpu_kv_cohorts(bool enabled) noexcept {
    separate_cpu_kv_cohorts_ = enabled;
  }
  void set_spread_decode_only_cohorts(bool enabled) noexcept {
    spread_decode_only_cohorts_ = enabled;
  }
  void append_cohort_plan_diagnostics(std::ostream &out) const;
  // Borrow the selector's exact immutable window and per-turn exclusions.
  // An empty window means the unrestricted ready set, not an empty choice.
  void check_physical_cohort_plan(const ServingCpuRound &round,
      bool previous_entrance_plan = false,
      std::span<const ServingUnitStart> entrance_window = {},
      std::span<const RequestId> unavailable_members = {}) const;
  // The round selector supplies a candidate already admitted by its bucket
  // and authority filters. A fitting ready range may not be left out.
  void check_prefill_entrance_fill(const ServingCpuRound &round,
                                   const ServingDeviceRoundLimits &limits,
                                   const ServingOperation &candidate) const;
  // Coordinator placement policy; row arithmetic and eligible role inventory
  // remain here. Published CPU returns consume one combined reservation;
  // mixed placement keeps these quotas without a CPU peer-readiness gate.
  // CPU KV identities are supplied in request order from the coordinator.
  // The row preference is a read-only query used when publishing a new plan.
  using DecodeVerificationRows = std::function<int(RequestId)>;
  void prepare_gpu_resident_cohort_rows(const ServingDeviceRoundLimits &limits,
      bool enabled, ServingExternalRowReservation cpu_returns = {},
      bool gpu_only = true, std::size_t gpu_stages = 0,
      std::span<const RequestId> cpu_kv_requests = {},
      std::optional<std::size_t> verification_row_budget = {},
      const DecodeVerificationRows &preferred_verification_rows = {},
      std::span<const RequestId> placement_waiting_requests = {});
  const ServingGpuCohortPlan &gpu_cohort_plan() const noexcept { return gpu_cohort_plan_; }
  std::optional<int> frozen_decode_rows(RequestId request) const noexcept;
  bool next_decode_entrance_is_frozen(RequestId request) const noexcept;
  std::size_t additional_verification_rows() const noexcept;
  std::size_t widest_verification_job() const noexcept;
  ServingGpuCohortPlan observe_gpu_cohort_row_plan() const;
  std::size_t cpu_attention_reserved_rows() const noexcept {
    if (gpu_cohort_plan_.generation)
      return gpu_plan_cpu_returns_.rows;
    return gpu_cohort_rows_enabled_ ? gpu_cohort_cpu_returns_.rows : 0;
  }
  void check_gpu_cohort_plan_publication(const ServingGpuCohortPlan &plan,
      const ServingDeviceRoundLimits &limits, std::size_t gpu_stages,
      std::span<const RequestId> cpu_kv_requests = {},
      const DecodeVerificationRows &preferred_verification_rows = {},
      std::size_t carried_cohorts = 0, int decode_row_budget = 0,
      std::optional<std::size_t> decode_member_budget = {},
      std::span<const RequestId> placement_waiting_requests = {},
      ServingExternalRowReservation cpu_returns = {}) const;
  std::span<const ServingPlannedCohortMember>
  planned_gpu_entrance(const ServingOperation &operation) const noexcept;
  bool draft_peers_authorized(const ServingUnitStart &unit) const noexcept;
  std::optional<ServingOperation> ready_planned_decode_entrance() const;
  bool decode_entrance_must_be_offered(std::size_t gpu_stages) const noexcept;
  void record_decode_entrance_opportunity(
      const ServingCpuRound &round, std::size_t gpu_stages,
      const std::optional<ServingOperation> &ready_decode,
      const std::optional<ServingOperation> &refused_decode);
  bool gpu_resident_mixed_single_cohort_plan() const noexcept;
  bool decode_inputs_pending() const noexcept { return gpu_decode_inputs_pending_; }
  bool ordinary_plan_owns_decode() const noexcept {
    if (decode_inputs_pending())
      return true;
    if (!gpu_cohort_plan_.generation)
      return gpu_resident_mixed_single_cohort_plan();
    // Only complete, one-row singleton frontiers can be handed directly
    // to an already recorded program. Keep every wider group intact.
    return gpu_plan_cpu_returns_.rows || gpu_plan_cpu_returns_.members ||
        std::ranges::any_of(pending_gpu_cohorts_, [](const auto &group) {
          return group.members.size() != 1 ||
                 group.members.front().kind == ServingJobKind::DraftVerification;
        });
  }
  bool active_decodes_fit_one_cohort(
      const ServingDeviceRoundLimits &limits) const noexcept;
  ServingGpuEntrance gpu_resident_planned_cohort(RequestId request) const noexcept;
  ServingGpuEntrance authorized_gpu_entrance(const ServingOperation &operation) const noexcept {
    return authorized_gpu_entrance(operation.request, operation.request_epoch, operation.job);
  }
  ServingGpuEntrance authorized_gpu_entrance(const ServingUnitStart &unit) const noexcept {
    return authorized_gpu_entrance(unit.request, unit.request_epoch, unit.job);
  }
  void record_gpu_cohort_entrance(const ServingCpuRound &round);
  bool was_in_previous_entrance(RequestId request,
                                        std::uint64_t epoch) const noexcept;
  bool gpu_entrance_repeats_prefill(const ServingOperation &operation) const noexcept;
  const ServingOperation *ready_independent_prefill_entrance(
      ServingGpuEntrance excluded = {},
      std::span<const ServingUnitStart> entrance_window = {},
      std::span<const RequestId> unavailable_members = {},
      std::span<const ServingDeviceRoundMember> selected_members = {}) const noexcept;
  bool has_ready_independent_prefill_entrance() const noexcept;
  bool gpu_resident_entrance_ready(const ServingOperation &operation) const;
  bool has_decode_prefix_waiting_for_prefill() const noexcept;

  ServingSchedulerCore(PrefillChunkPlannerConfig prefill_config,
                       ServingTokenReservationAuthority &reservation);
  // Reserve the complete live-request authority before concurrent service use.
  void reserve_request_capacity(std::size_t request_capacity);
  void set_prefill_pipeline_depth(std::size_t depth);
  // Build detached map nodes and FIFO identities without publishing them.
  ServingPreparedRequestBatch
  prepare_submit_batch(std::span<const ServingRequestSpec> specs) const;
  // Atomically publish one detached batch without allocating live storage.
  void commit_prepared_submit_batch(ServingPreparedRequestBatch batch);
  void submit(ServingRequestSpec spec);
  void submit_batch(std::span<const ServingRequestSpec> specs);
  bool cancel(RequestId request);

  ServingUnitStartPollResult poll_next_unit_start();
  // Drain an existing traversal without authorizing a new job or rotating
  // the FIFO entries that are waiting for a fresh authorization.
  std::optional<ServingUnitStart> poll_authorized_unit_start();
  bool has_authorized_work() const noexcept;
  // Minimum unit still owned by an authorized job, including unsubmitted
  // starts and wavefront successors. This does not retire provider readers.
  // A successor already admitted on the new layout is outside the old cut.
  std::optional<std::uint64_t> first_authorized_unit(ServingJobId successor = {}) const;
  bool has_queued_draft_start() const;
  // The coordinator still owns this exact start and has submitted no
  // operation. Requeue its request at the same committed token frontier.
  void requeue_unstarted_unit(const ServingUnitStart &unit) noexcept;
  // Publish the next row limit only at an all-layer authorization boundary.
  // Waiting requests retain their FIFO positions and committed histories.
  bool try_set_prefill_chunk_limit(PrefillChunkPlannerConfig config,
                                   ServingJobId admitted_successor = {});
  using UnitStartPreflight = bool (*)(void *, const ServingUnitStart &);
  // Append a FIFO-selected ready window, bounded by reserved output storage.
  // Per-cohort physical limits determine the window's combined row capacity.
  // New prefills share those rows before KV authorization; existing jobs keep
  // their immutable range. Physical cohorts need not complete together, and
  // unpublished peers are never awaited. Preflight may defer a new job
  // without changing its FIFO position or making a token reservation.
  std::size_t poll_next_unit_starts_into(const ServingDeviceRoundLimits &limits,
                                         std::vector<ServingUnitStart> &starts,
                                         ServingExternalRowReservation external = {},
                                         std::span<const ServingUnitStart> frozen_window = {},
                                         UnitStartPreflight preflight = nullptr,
                                         void *preflight_context = nullptr);
  // Propose an ahead chunk's share before physical KV growth. Queued work and
  // eligible successors share the same allocation owner as ordinary starts;
  // already staged starts and successor jobs retain their immutable rows.
  std::optional<int> plan_prefill_successor_rows(
      RequestId request, const ServingDeviceRoundLimits &limits,
      std::span<const ServingUnitStart> staged_starts = {},
      ServingExternalRowReservation external = {});
  // Reserves and publishes one later prefill start without advancing the
  // externally committed prefix. The service owns its preparation/retirement.
  // A transient capacity shortage returns no start and leaves A unchanged.
  // The caller's preflight sees the exact range after token capacity is
  // secured. A refusal retains that capacity but does not publish a job.
  std::optional<ServingUnitStart>
  try_prepare_prefill_successor(RequestId request, int prefill_row_limit = 0,
                                UnitStartPreflight preflight = nullptr,
                                void *preflight_context = nullptr);
  // Retire an unpublished successor after semantic preparation fails. A's
  // current job remains executable and externally committed progress is intact.
  void abandon_prefill_successor(const ServingUnitStart &unit);
  // Retire the published operation of a prefill whose first model layer has
  // not been handed off. The service has proved no physical owner remains.
  // Keep the job and its authorized rows at the original embedding entrance.
  ServingUnitStart withdraw_unsubmitted_prefill(
      const ServingOperation &operation) noexcept;
  // The caller must first establish the corresponding physical layer's KV
  // dependency with its RequestPagedKvLayerAuthorization. This transition
  // claims the operation directly, without a request-ID ready-queue alias.
  ServingOperation
  start_prefill_successor_operation(const ServingUnitStart &unit,
                                    const PendingModelOperation &operation,
                                    ServingExecutionDomain execution_domain);
  // Advance an early successor only while a later layer remains. Its final
  // unit settles through the ordered current-job commit after A retires.
  ServingUnitStart
  advance_prefill_successor_unit(const ServingUnitStart &completed_unit);
  ServingOperation
  publish_current_unit_operation(const ServingUnitStart &unit,
                                 const PendingModelOperation &operation,
                                 ServingExecutionDomain execution_domain);
  ServingSchedulerPollResult poll_next_cpu_operation();
  // An E07 physical Visit retains the selected activation row across E02.
  // Claim only the successor that E02 actually published; unrelated ready
  // operations keep their FIFO order and remain available to ordinary claims.
  std::optional<ServingOperation>
  try_claim_exact_cpu_operation(const ServingOperation &expected);
  // Return a claimed cyclic successor to the normal ready queue after its
  // previous GPU lane settles. No provider has started this operation.
  void requeue_claimed_exact_cpu_operation(
      const ServingOperation &expected) noexcept;
  // Readiness inspection never claims/requeues an unavailable request.
  std::optional<ServingOperation> next_cpu_ready_operation(
      std::span<const RequestId> unavailable = {}) const;
  bool has_cpu_ready_unit(
      ServingJobKind role,
      std::optional<std::uint64_t> unit_index = std::nullopt) const;
  // Preserve ready authority while the caller acquires a complete physical
  // interval. The same selector serves preview and ordinary atomic detachment.
  ServingDeviceRoundPollStatus preview_cpu_round_into(
      const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
      bool saturated_only, bool require_uniform_rows = false,
      ServingJobPacking packing = ServingJobPacking::SeparateRoles);
  // The coordinator must keep the exact preview unchanged through admission.
  void claim_cpu_round(const ServingCpuRound &round) noexcept;
  // A new physical cohort may include one exact wavefront operation whose
  // scheduler claim already exists. Validate it and every ready peer before
  // detachment; preserve any separate ready head of the preclaimed request.
  void claim_cpu_round(const ServingCpuRound &round,
                       const ServingOperation *preclaimed) noexcept;
  ServingCpuRoundPollResult
  poll_next_cpu_round(const ServingDeviceRoundLimits &limits);
  ServingDeviceRoundPollStatus poll_next_cpu_round_into(
      const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
      bool require_uniform_rows = false,
      ServingJobPacking packing = ServingJobPacking::SeparateRoles);
  // A selected provider may require equal member row counts. Filter before
  // detaching a claim; peers of another shape remain ready for the next claim.
  // Atomically detaches the largest useful compatible CPU-ready cohort while
  // preserving FIFO order within that cohort and caller-owned storage.
  ServingDeviceRoundPollStatus poll_stage_maximal_cpu_round_into(
      const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
      bool require_uniform_rows = false,
      ServingJobPacking packing = ServingJobPacking::SeparateRoles);
  // Inspect the same maximal cohort without detaching ready operations.
  // A resource owner can charge the complete physical group before claim.
  ServingDeviceRoundPollStatus preview_stage_maximal_cpu_round_into(
      const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
      bool require_uniform_rows = false,
      ServingJobPacking packing = ServingJobPacking::SeparateRoles);
  // Claim only the already-authorized members of one physical traversal at
  // its current layer. A ready request outside this set cannot join it.
  // A null unit keeps the request allowlist and searches all ready units.
  ServingDeviceRoundPollStatus poll_stage_maximal_cpu_round_for_members_into(
      const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
      std::span<const RequestId> members, std::optional<std::size_t> unit_index,
      bool require_uniform_rows = false,
      ServingJobPacking packing = ServingJobPacking::SeparateRoles,
      std::span<const ServingUnitStart> exact_starts = {});
  ServingDeviceRoundPollStatus preview_stage_maximal_cpu_round_for_members_into(
      const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
      std::span<const RequestId> members, std::optional<std::size_t> unit_index,
      bool require_uniform_rows = false,
      ServingJobPacking packing = ServingJobPacking::SeparateRoles,
      std::span<const ServingUnitStart> exact_starts = {});
  // Detaches a stage-maximal CPU cohort only after no later compatible member
  // can enlarge it within the caller's member or packed-row limits.
  ServingDeviceRoundPollStatus poll_saturated_stage_maximal_cpu_round_into(
      const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
      bool require_uniform_rows = false,
      ServingJobPacking packing = ServingJobPacking::SeparateRoles);
  ServingPreparedCpuRequestPlan prepare_cpu_request_plan(
      RequestId request,
      std::span<const PendingModelOperation> pending_operations);
  // Reserves a canonical evaluation after its first unit start was polled,
  // without publishing an operation or completing that unit.
  ServingPreparedCpuRequestPlan prepare_started_cpu_request_plan(
      const ServingUnitStart &first_unit,
      std::span<const PendingModelOperation> pending_operations);
  ServingPreparedCpuRequestPlan prepare_started_cpu_request_plan(
      const ServingUnitStart &first_unit,
      std::span<const PendingModelOperation> pending_operations,
      ServingPreparedCpuRequestPlan storage);
  // Reserve every semantic operation identity for an already prepared B
  // chunk while A still owns the current job. This does not publish B into
  // the request-ID ready queues or grant physical KV access.
  ServingPreparedCpuRequestPlan prepare_started_prefill_successor_plan(
      const ServingUnitStart &first_unit,
      std::span<const PendingModelOperation> pending_operations,
      ServingPreparedCpuRequestPlan storage);
  // Directly claim the next reserved B operation after the caller proves its
  // exact layer KV grant is active. No request-ID ready-queue alias is made.
  ServingPreparedCpuUnitClaim
  claim_prepared_prefill_successor_unit(ServingPreparedCpuRequestPlan &plan);
  ServingPreparedCpuRequestPlan prepare_cpu_request_plan(RequestId request);
  ServingPreparedCpuRequestPlan prepare_resumed_cpu_decode_request_plan(
      RequestId request, int committed_kv_tokens,
      std::span<const PendingModelOperation> pending_operations);
  ServingPreparedCpuRequestPlan
  prepare_resumed_cpu_decode_request_plan(RequestId request,
                                          int committed_kv_tokens);
  // Plan a later prompt chunk at its absolute committed-prefix position.
  ServingPreparedCpuRequestPlan prepare_resumed_cpu_prefill_request_plan(
      RequestId request, int committed_kv_tokens,
      std::span<const PendingModelOperation> pending_operations);
  ServingPreparedCpuRequestPlan
  prepare_resumed_cpu_prefill_request_plan(RequestId request,
                                           int committed_kv_tokens);
  ServingPreparedCpuUnitClaim
  claim_prepared_cpu_unit(ServingPreparedCpuRequestPlan &plan);
  ServingPreparedCpuUnitClaim
  claim_prepared_cpu_unit(ServingPreparedCpuRequestPlan &plan,
                          const PendingModelOperation &pending_operation);
  // Publishes the next pre-reserved CPU operation through the ordinary ready
  // queue while preserving the prepared plan's exact sequential unit claim.
  ServingPreparedCpuUnitClaim
  publish_prepared_cpu_unit(ServingPreparedCpuRequestPlan &plan);
  void complete_prepared_cpu_unit(ServingPreparedCpuRequestPlan &plan,
                                  const ServingOperation &operation) noexcept;
  // Advances an already-executed, prevalidated physical span to its inclusive
  // semantic endpoint. The caller completes that endpoint through the
  // ordinary unit and KV boundary; a nonterminal span leaves later units
  // available for their exact scheduler claims. A prepared prefill successor
  // advances its own job and retains its settled endpoint until ordinary
  // successor advancement, without changing a still-running predecessor.
  const ServingUnitStart &
  advance_compiled_evaluation_to_unit(ServingPreparedCpuRequestPlan &plan,
                                      const ServingUnitStart &completed_unit,
                                      std::size_t last_unit_index) noexcept;
  // Whole-model form of the same transition, used by constrained decode.
  const ServingUnitStart &advance_compiled_evaluation_to_final_unit(
      ServingPreparedCpuRequestPlan &plan,
      const ServingUnitStart &completed_unit) noexcept;
  // A whole-token claim bypasses the normal embedding handoff.
  void mark_compiled_decode_entered(const ServingUnitStart &first_unit,
                                  bool first_member = true) noexcept;
  // Record exact full-program completion before sampling/callback dispatch.
  // No token commit or successor publication; cold settled-unit completion
  // already supplies the equivalent continuation-readiness observation.
  void mark_compiled_decode_result_pending(
      const ServingUnitStart &first_unit) noexcept;
  // Completes a one-token decode whose independent compiled program covered
  // the full semantic unit sequence before any per-unit operation was
  // published. This is the O(request) scheduler boundary for the constrained
  // hot route; ordinary and cold compiled evaluation retain their APIs above.
  // Callback backpressure retains the same paused continuation as cold work.
  void complete_compiled_decode_job(const ServingUnitStart &first_unit,
                                    bool pause_continuation = false) noexcept;
  void cancel_prepared_cpu_request_in_place(
      ServingPreparedCpuRequestPlan &plan) noexcept;
  void finish_request_in_place(RequestId request,
                               uint64_t request_epoch) noexcept;
  ServingSchedulerPollResult poll_next_device_operation();
  ServingDeviceRoundPollResult
  poll_next_device_round(const ServingDeviceRoundLimits &limits);
  ServingDeviceRoundPollStatus
  poll_next_device_round_into(const ServingDeviceRoundLimits &limits,
                              ServingDeviceRound &round);
  // Detach only a device cohort that exhausts a member or packed-row limit;
  // an unfinished bucket stays ready while unrelated semantic plans settle.
  ServingDeviceRoundPollStatus poll_saturated_stage_maximal_device_round_into(
      const ServingDeviceRoundLimits &limits, ServingDeviceRound &round);
  ServingCompletionDisposition
  complete_operation(const ServingOperation &operation);
  bool is_exact_unit_awaiting_controller(const ServingUnitStart &unit) const;
  bool is_exact_ready_operation(const ServingOperation &operation) const;
  bool is_exact_running_operation(const ServingOperation &operation) const;
  void complete_current_unit(const ServingUnitStart &unit);
  void complete_current_unit_and_pause(const ServingUnitStart &unit);
  void complete_draft_verification(const ServingUnitStart &unit,
                                   int accepted_inputs,
                                   bool pause_continuation);
  // Withdraw only an unselected next traversal. False preserves a job/start
  // already handed to its controller, including every frozen cohort member.
  // The coordinator owns overlapping pause reasons and the eventual resume.
  bool try_pause_unstarted_request(RequestId request,
                                  uint64_t request_epoch) noexcept;
  void resume_paused_request(RequestId request,
                             uint64_t request_epoch) noexcept;
  void resume_with_draft_verification(RequestId request,
                                      std::uint64_t request_epoch,
                                      int rows) noexcept;
  void finish_request(RequestId request, uint64_t request_epoch);
  void abort_current_job(const ServingUnitStart &unit);
  void abort_current_job(const ServingUnitStart &unit,
                         const ServingOperation &ready_operation);

  bool has_active_request(RequestId request) const;
  bool has_active_decode(RequestId request) const noexcept;
  bool has_terminal_request(RequestId request) const;
  const ServingRequestState &request_state(RequestId request) const;
  std::optional<ServingRequestState> take_terminal_request(RequestId request);
  bool idle() const;
  int active_request_count() const;
  int terminal_request_count() const;
  int unit_start_queue_size() const {
    return static_cast<int>(unit_start_queue_.size());
  }
  int cpu_runnable_queue_size() const {
    return static_cast<int>(cpu_ready_queue_.size());
  }
  int device_ready_queue_size() const;

  void test_only_set_next_job_id(uint64_t value) { next_job_id_ = value; }
  uint64_t test_only_next_job_id() const { return next_job_id_; }
  uint64_t test_only_next_operation_id() const { return next_operation_id_; }
  void test_only_set_next_operation_id(uint64_t value) {
    next_operation_id_ = value;
  }
  uint64_t test_only_next_ready_sequence() const {
    return next_ready_sequence_;
  }
  void test_only_set_next_ready_sequence(uint64_t value) {
    next_ready_sequence_ = value;
  }
  const std::map<
      int, std::map<DeviceRoundCompatibilityKey, std::vector<RequestId>>> &
  test_only_device_ready_queues_nested() const {
    return device_ready_queues_;
  }
  std::vector<RequestId> test_only_unit_start_queue() const {
    return unit_start_queue_.snapshot();
  }
  std::size_t test_only_unit_start_queue_capacity() const {
    return unit_start_queue_.capacity();
  }
  const std::vector<RequestId> &test_only_cpu_ready_queue() const {
    return cpu_ready_queue_;
  }
  const std::map<RequestId, ServingRequestState> &
  test_only_active_requests() const {
    return active_requests_;
  }
  const std::map<RequestId, ServingRequestState> &
  test_only_terminal_requests() const {
    return terminal_requests_;
  }
  ServingRequestState &test_only_mutable_request_state(RequestId request) {
    return active_requests_.at(request);
  }
  void test_only_inject_cpu_ready(RequestId request) {
    cpu_ready_queue_.push_back(request);
  }
  void test_only_inject_device_ready(int layer,
                                     const DeviceRoundCompatibilityKey &key,
                                     RequestId request) {
    device_ready_queues_[layer][key].push_back(request);
  }

  void validate() const;

private:
  enum class CpuRoundSelectionPolicy { FifoHead, LargestUsefulCohort };
  enum class CpuRoundCompleteness { Any, SaturatedOnly };
  ServingDeviceRoundPollStatus poll_cpu_round_into(
      const ServingDeviceRoundLimits &limits, ServingCpuRound &round,
      CpuRoundSelectionPolicy policy, CpuRoundCompleteness completeness,
      bool require_uniform_rows, bool detach = true,
      ServingJobPacking packing = ServingJobPacking::SeparateRoles,
      std::span<const RequestId> authorized_members = {},
      std::optional<std::size_t> authorized_unit = std::nullopt,
      std::span<const ServingUnitStart> exact_starts = {});
  ServingDeviceRoundPollStatus
  poll_device_round_into(const ServingDeviceRoundLimits &limits,
                         ServingDeviceRound &round, bool saturated_only);
  void complete_current_unit_impl(const ServingUnitStart &unit,
                                  bool pause_continuation,
                                  std::optional<int> accepted_inputs = {});
  enum class PreparedCpuRequestKind {
    InitialPrefill,
    ResumedPrefill,
    ResumedDecode
  };
  ServingPreparedCpuRequestPlan prepare_cpu_request_plan_impl(
      RequestId request,
      std::span<const PendingModelOperation> pending_operations,
      PreparedCpuRequestKind kind, int committed_kv_tokens,
      bool defer_operations, const ServingUnitStart *started_unit = nullptr,
      ServingPreparedCpuRequestPlan *storage = nullptr);
  ServingPreparedCpuUnitClaim
  claim_prepared_cpu_unit_impl(ServingPreparedCpuRequestPlan &plan,
                               const PendingModelOperation *pending_operation);
  ServingRequestState &require_compiled_decode_result_owner(
      const ServingUnitStart &first_unit) noexcept;
  ServingSchedulerPollStatus waiting_status() const;
  ServingUnitStart make_unit_start(const ServingJob &job) const;
  ServingUnitStartPollResult try_start_queued_unit(RequestId request,
                                                   int prefill_row_limit,
                                                   UnitStartPreflight preflight = nullptr,
                                                   void *preflight_context = nullptr);
  bool prefill_successor_is_eligible(const ServingRequestState &state) const;
  std::optional<PrefillChunk> prefill_successor_candidate(
      const ServingRequestState &state, int maximum_rows) const;
  // Both collectors reuse the reserved proposal inventory. Distribution owns
  // the one equal-share algorithm; neither collection nor distribution can
  // reserve KV or publish a job.
  std::size_t collect_queued_unit_rows(const ServingDeviceRoundLimits &limits,
                                       std::size_t maximum_proposals,
                                       bool for_successors = false,
                                       std::span<const ServingUnitStart> frozen_window = {});
  void distribute_unit_start_rows(
      const ServingDeviceRoundLimits &limits,
      std::span<const ServingUnitStart> fixed_starts = {},
      ServingExternalRowReservation external = {},
      bool forming_gpu_plan = false);
  // Audit coverage against existing authorized jobs, without allocating or
  // reimplementing row distribution. Frozen/successor windows keep their scope.
  void check_collected_entrance_rows(
      const ServingDeviceRoundLimits &limits,
      std::span<const ServingUnitStart> fixed_starts,
      std::span<const ServingUnitStart> frozen_window,
      bool for_successors) const;
  // Temporary row proposals only: no job, KV grant or lifecycle authority is
  // duplicated here. The canonical transition authorizes each selected range.
  class UnitStartRowAllocation {
  public:
    UnitStartRowAllocation(RequestId request, int rows, int maximum,
                           bool decode = false)
        : request_(request), rows_(rows), maximum_(maximum), decode_(decode) {}
    RequestId request() const noexcept { return request_; }
    bool decode() const noexcept { return decode_; }
    int rows() const noexcept { return rows_; }
    int remaining() const noexcept { return maximum_ - rows_; }
    std::size_t cohort() const noexcept { return cohort_; }
    void assign_cohort(std::size_t cohort) noexcept { cohort_ = cohort; }
    int add_up_to(int count) noexcept {
      const int granted = std::min(count, remaining());
      rows_ += granted;
      return granted;
    }

  private:
    RequestId request_;
    int rows_;
    int maximum_;
    bool decode_;
    std::size_t cohort_ = 0;
  };
  struct UnitStartCohort {
    std::size_t rows = 0;
    std::size_t members = 0;
    std::size_t flexible_prefills = 0;
  };
  struct CohortRowPlanEntry {
    RequestId request;
    ServingRequestPhase phase;
    // Zero remembers an unselected final-controller waiter in the role key.
    // It contributes no member or rows; accepting continuation replans it in.
    int rows;
    int fixed_image_rows = 0;
    std::size_t cohort = 0;
    int exact_decode_rows = 0;
    bool operator==(const CohortRowPlanEntry &) const = default;
  };
  std::vector<CohortRowPlanEntry> gpu_cohort_rows_;
  std::vector<CohortRowPlanEntry> checked_gpu_cohort_rows_;
  struct PrefillEntranceMember {
    std::uint64_t request;
    std::uint64_t epoch;
    auto operator<=>(const PrefillEntranceMember &) const = default;
  };
  std::vector<PrefillEntranceMember> previous_entrance_;
  std::size_t gpu_plan_member_limit_ = 0;
  std::uint64_t gpu_entrance_sequence_ = 0;
  std::size_t prefill_entrances_while_decode_ready_ = 0;
  ServingDeviceRoundLimits gpu_cohort_limits_;
  ServingDeviceRoundLimits checked_gpu_cohort_limits_;
  ServingExternalRowReservation gpu_cohort_cpu_returns_;
  ServingExternalRowReservation checked_gpu_cohort_cpu_returns_;
  std::size_t gpu_cohort_decode_members_ = 0;
  std::uint64_t gpu_cohort_plan_generation_ = 0;
  bool separate_gpu_prefill_entrances_ = false;
  bool separate_cpu_kv_cohorts_ = false;
  bool spread_decode_only_cohorts_ = false;
  bool gpu_cohort_rows_enabled_ = false;
  bool gpu_cohort_plan_has_prefill_ = false;
  bool gpu_cohort_gpu_only_ = true;
  bool gpu_decode_only_ = false;
  bool gpu_decode_inputs_pending_ = false;
  bool gpu_cohort_has_distinct_entrances_ = false;
  struct PlannedGpuStart {
    ServingGpuEntrance entrance;
    const ServingPlannedCohortMember *member;
  };
  struct PendingGpuCohort {
    ServingGpuEntrance entrance;
    std::vector<ServingPlannedCohortMember> members;
    // Decode inputs are fixed, but layer-zero handoff still needs a prefill.
    bool awaiting_prefill = false;
  };
  int confirmed_decode_prefix_spare_rows(
      const PendingGpuCohort &cohort, int row_limit, std::size_t member_limit) const;
  void complete_pending_decode_prefill(
      const ServingDeviceRoundLimits &limits,
      std::span<const RequestId> placement_waiting_requests,
      std::span<const RequestId> cpu_kv_requests,
      ServingExternalRowReservation cpu_returns);
  std::span<const ServingPlannedCohortMember>
  pending_gpu_cohort_members(ServingGpuEntrance entrance) const noexcept;
  bool has_unentered_gpu_decode_cohort() const noexcept;
  std::optional<PlannedGpuStart> planned_gpu_start(RequestId request,
                                                  int token_begin) const noexcept;
  void prepare_gpu_cohort_plan(const ServingDeviceRoundLimits &limits, std::size_t gpu_stages,
      ServingExternalRowReservation cpu_returns, std::span<const RequestId> cpu_kv_requests,
      std::optional<std::size_t> verification_row_budget,
      const DecodeVerificationRows &preferred_verification_rows,
      std::span<const RequestId> placement_waiting_requests);
  void plan_pending_verification_rows(std::size_t budget, std::size_t members);
  void retire_gpu_cohort_plan() noexcept;
  ServingGpuCohortPlan gpu_cohort_plan_;
  std::size_t gpu_plan_rows_ = 0;
  ServingExternalRowReservation gpu_plan_cpu_returns_;
  std::vector<PendingGpuCohort> pending_gpu_cohorts_;
  ServingGpuEntrance authorized_gpu_entrance(RequestId request, std::uint64_t epoch,
                                              ServingJobId job) const noexcept;
  int gpu_cohort_rows_for(RequestId request) const;
  std::size_t gpu_cohort_member_count() const noexcept;
  std::size_t unassigned_gpu_cohort_member_count() const noexcept;
  void clear_gpu_resident_cohort_rows() noexcept;
  void check_gpu_resident_cohort_rows();
  const ServingRequestState &
  validate_device_ready(int layer, const DeviceRoundCompatibilityKey &key,
                        RequestId request) const;
  void
  validate_request_ready_membership(RequestId request,
                                    const ServingRequestState &state) const;
  void remove_ready_membership(RequestId request) noexcept;

  PrefillChunkPlannerConfig prefill_config_;
  std::size_t prefill_pipeline_depth_ = 2;
  ServingTokenReservationAuthority &reservation_;
  uint64_t next_job_id_ = 1;
  uint64_t next_operation_id_ = 1;
  uint64_t next_ready_sequence_ = 1;
  std::map<RequestId, ServingRequestState> active_requests_;
  std::map<RequestId, ServingRequestState> terminal_requests_;
  std::map<ServingOperationId, ServingOperation> retired_cancelled_operations_;
  serving_scheduler_detail::RequestFifo unit_start_queue_;
  std::vector<UnitStartRowAllocation> unit_start_allocation_scratch_;
  std::vector<UnitStartRowAllocation *> unit_start_partition_order_;
  std::vector<UnitStartCohort> unit_start_cohorts_;
  std::vector<RequestId> cpu_ready_queue_;
  std::map<int, std::map<DeviceRoundCompatibilityKey, std::vector<RequestId>>>
      device_ready_queues_;
  // Reuse request-capacity storage to validate global device-ready identity
  // uniqueness without allocating in a caller-reserved round claim.
  std::vector<RequestId> device_ready_validation_scratch_;
};

} // namespace vulformer
