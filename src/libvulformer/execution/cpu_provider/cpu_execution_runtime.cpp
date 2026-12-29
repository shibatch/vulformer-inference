#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace vulformer {

namespace {
thread_local void *current_async_cpu_runtime_worker = nullptr;
thread_local bool current_async_cpu_runtime_shared_worker = false;
thread_local std::size_t current_async_cpu_runtime_blocking_depth = 0;
std::atomic<std::uint64_t> next_async_cpu_runtime_identity{1};
} // namespace

namespace detail {

enum class RunnableState { NotReady, Ready, Queued, Entered, Resolved };

struct ChildSlot {
  bool resolved = false;
};

struct JoinState {
  explicit JoinState(const CpuFixedCountJoinPreparation &preparation)
      : slots(preparation.child_count),
        continuation(preparation.continuation_runnable) {}

  std::vector<ChildSlot> slots;
  std::optional<std::size_t> continuation;
  std::size_t resolved = 0;
};

struct RunnableRecord {
  std::size_t target_join = 0;
  std::size_t target_child = 0;
  CpuRunnableBody body;
  bool initially_ready = false;
  RunnableState state = RunnableState::NotReady;
  // Once admitted, only the owning asynchronous runtime's mutex protects
  // these links. The group keeps the records at stable addresses.
  RunnableRecord *next_queued = nullptr;
  std::size_t queued_group_slot = 0;
};

class CpuExecutionGroupState {
public:
  explicit CpuExecutionGroupState(CpuExecutionGroupPreparation preparation)
      : identity_(preparation.identity), ready_(preparation.ready_capacity) {
    joins_.reserve(preparation.joins.size());
    for (const auto &join : preparation.joins)
      joins_.push_back(std::make_unique<JoinState>(join));
    runnables_.reserve(preparation.runnables.size());
    for (auto &runnable : preparation.runnables) {
      runnables_.push_back({runnable.target_join, runnable.target_child,
                            std::move(runnable.body), runnable.initially_ready,
                            RunnableState::NotReady});
    }
    for (std::size_t index = 0; index < preparation.runnables.size(); ++index) {
      if (preparation.runnables[index].initially_ready)
        publish(index);
    }
  }

  CpuExecutionGroupIdentity identity() const noexcept { return identity_; }
  std::size_t join_count() const noexcept { return joins_.size(); }
  std::size_t child_count(std::size_t join) const noexcept {
    return join < joins_.size() ? joins_[join]->slots.size() : 0;
  }
  std::size_t resolved_count(std::size_t join) const noexcept {
    std::lock_guard lock(mutex_);
    if (join >= joins_.size())
      return 0;
    return joins_[join]->resolved;
  }

  void submit(std::size_t join_index, std::size_t child_index) noexcept {
    std::lock_guard lock(mutex_);
    if (join_index >= joins_.size() ||
        child_index >= joins_[join_index]->slots.size())
      ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
    const auto runnable_index = slot_to_runnable_[join_index][child_index];
    auto &runnable = runnables_[runnable_index];
    if (runnable.state != RunnableState::Entered)
      ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
    runnable.state = RunnableState::Resolved;
    accept(join_index, child_index);
  }

  std::optional<std::size_t> take_next(bool queue_only = false) noexcept {
    std::lock_guard lock(mutex_);
    if (sealed_for_async_ && !queue_only)
      return std::nullopt;
    while (ready_count_ != 0) {
      const auto index = ready_[ready_head_];
      ready_head_ = (ready_head_ + 1) % ready_.size();
      --ready_count_;
      if (runnables_[index].state != RunnableState::Ready)
        ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
      runnables_[index].state =
          queue_only ? RunnableState::Queued : RunnableState::Entered;
      return index;
    }
    return std::nullopt;
  }

  RunnableRecord *take_next_async() noexcept {
    const auto index = take_next(true);
    return index ? &runnables_[*index] : nullptr;
  }

  std::size_t index_of(const RunnableRecord &record) const noexcept {
    return static_cast<std::size_t>(&record - runnables_.data());
  }

  void run(std::size_t index) noexcept {
    CpuRunnableBody *body = nullptr;
    std::size_t join = 0;
    std::size_t child = 0;
    {
      std::lock_guard lock(mutex_);
      if (index >= runnables_.size() ||
          (runnables_[index].state != RunnableState::Entered &&
           runnables_[index].state != RunnableState::Queued))
        ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
      runnables_[index].state = RunnableState::Entered;
      body = &runnables_[index].body;
      join = runnables_[index].target_join;
      child = runnables_[index].target_child;
    }
    (*body)();
    submit(join, child);
  }

  void lose_authority(std::size_t index) noexcept {
    (void)index;
    ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
  }

  std::size_t ready_count() const noexcept {
    std::lock_guard lock(mutex_);
    return ready_count_;
  }
  bool complete() const noexcept {
    std::lock_guard lock(mutex_);
    return complete_;
  }

  void install_slot_map(std::vector<std::vector<std::size_t>> map) noexcept {
    slot_to_runnable_ = std::move(map);
  }

  std::size_t initially_ready_count() const noexcept {
    std::lock_guard lock(mutex_);
    return std::count_if(
        runnables_.begin(), runnables_.end(),
        [](const auto &r) { return r.state == RunnableState::Ready; });
  }
  std::size_t continuation_count() const noexcept {
    std::lock_guard lock(mutex_);
    return std::count_if(joins_.begin(), joins_.end(), [](const auto &join) {
      return join->continuation.has_value();
    });
  }

  bool is_pristine_for_async() const noexcept {
    std::lock_guard lock(mutex_);
    return is_pristine_for_async_locked();
  }

  bool seal_for_async() noexcept {
    std::lock_guard lock(mutex_);
    if (!is_pristine_for_async_locked())
      return false;
    sealed_for_async_ = true;
    return true;
  }

  void release() noexcept {
    std::lock_guard lock(mutex_);
    if (!complete_ && !is_pristine_for_async_locked())
      ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
  }

private:
  bool is_pristine_for_async_locked() const noexcept {
    if (sealed_for_async_ || complete_)
      return false;
    if (ready_count_ != static_cast<std::size_t>(std::count_if(
                            runnables_.begin(), runnables_.end(),
                            [](const auto &r) { return r.initially_ready; })))
      return false;
    if (std::any_of(joins_.begin(), joins_.end(),
                    [](const auto &join) { return join->resolved != 0; }))
      return false;
    return std::all_of(runnables_.begin(), runnables_.end(), [](const auto &r) {
      return r.state == (r.initially_ready ? RunnableState::Ready
                                           : RunnableState::NotReady);
    });
  }

  void accept(std::size_t join_index, std::size_t child_index) noexcept {
    std::optional<std::size_t> continuation;
    bool join_complete = false;
    {
      auto &join = *joins_[join_index];
      auto &slot = join.slots[child_index];
      if (slot.resolved)
        ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
      slot.resolved = true;
      ++join.resolved;
      join_complete = join.resolved == join.slots.size();
      if (join_complete)
        continuation = join.continuation;
    }
    if (join_complete && continuation)
      publish(*continuation);
    update_terminal();
  }

  void publish(std::size_t index) noexcept {
    auto &runnable = runnables_[index];
    if (runnable.state != RunnableState::NotReady)
      ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
    runnable.state = RunnableState::Ready;
    ready_[ready_tail_] = index;
    ready_tail_ = (ready_tail_ + 1) % ready_.size();
    ++ready_count_;
  }

  void update_terminal() noexcept {
    if (complete_)
      return;
    if (!std::all_of(runnables_.begin(), runnables_.end(), [](const auto &r) {
          return r.state == RunnableState::Resolved;
        }))
      return;
    complete_ = true;
  }

  CpuExecutionGroupIdentity identity_;
  mutable std::recursive_mutex mutex_;
  std::vector<std::unique_ptr<JoinState>> joins_;
  std::vector<RunnableRecord> runnables_;
  std::vector<std::vector<std::size_t>> slot_to_runnable_;
  std::vector<std::size_t> ready_;
  std::size_t ready_head_ = 0;
  std::size_t ready_tail_ = 0;
  std::size_t ready_count_ = 0;
  bool complete_ = false;
  bool sealed_for_async_ = false;
};

} // namespace detail

namespace {

void validate_preparation(const CpuExecutionGroupPreparation &preparation) {
  if (preparation.identity.value == 0)
    throw std::invalid_argument("CPU execution group identity must be nonzero");
  if (preparation.joins.empty() || preparation.runnables.empty())
    throw std::invalid_argument("CPU execution group must not be empty");
  if (preparation.ready_capacity == 0 ||
      preparation.ready_capacity < preparation.runnables.size())
    throw std::invalid_argument(
        "CPU execution ready capacity must cover every runnable");

  std::vector<std::vector<bool>> covered;
  covered.reserve(preparation.joins.size());
  for (const auto &join : preparation.joins) {
    if (join.child_count == 0)
      throw std::invalid_argument("CPU fixed-count join must be positive");
    covered.emplace_back(join.child_count, false);
  }
  std::vector<bool> continuation(preparation.runnables.size(), false);
  for (const auto &join : preparation.joins) {
    if (!join.continuation_runnable)
      continue;
    if (*join.continuation_runnable >= preparation.runnables.size() ||
        continuation[*join.continuation_runnable])
      throw std::invalid_argument("CPU continuation identity is invalid");
    continuation[*join.continuation_runnable] = true;
  }
  for (std::size_t index = 0; index < preparation.runnables.size(); ++index) {
    const auto &runnable = preparation.runnables[index];
    if (!runnable.body || runnable.target_join >= preparation.joins.size() ||
        runnable.target_child >=
            preparation.joins[runnable.target_join].child_count)
      throw std::invalid_argument("CPU runnable descriptor is invalid");
    if (covered[runnable.target_join][runnable.target_child])
      throw std::invalid_argument("CPU submit target is duplicated");
    covered[runnable.target_join][runnable.target_child] = true;
    if (runnable.initially_ready == continuation[index])
      throw std::invalid_argument(
          "CPU runnable must be exactly one of root or continuation");
  }
  for (const auto &join : covered) {
    if (!std::all_of(join.begin(), join.end(),
                     [](bool value) { return value; }))
      throw std::invalid_argument("CPU join child slot is unbound");
  }

  std::vector<bool> reachable(preparation.runnables.size(), false);
  for (std::size_t index = 0; index < preparation.runnables.size(); ++index)
    reachable[index] = preparation.runnables[index].initially_ready;
  bool changed = true;
  while (changed) {
    changed = false;
    for (std::size_t join_index = 0; join_index < preparation.joins.size();
         ++join_index) {
      const auto continuation_index =
          preparation.joins[join_index].continuation_runnable;
      if (!continuation_index || reachable[*continuation_index])
        continue;
      bool join_reachable = true;
      for (std::size_t runnable_index = 0;
           runnable_index < preparation.runnables.size(); ++runnable_index) {
        const auto &runnable = preparation.runnables[runnable_index];
        if (runnable.target_join == join_index && !reachable[runnable_index])
          join_reachable = false;
      }
      if (join_reachable) {
        reachable[*continuation_index] = true;
        changed = true;
      }
    }
  }
  if (!std::all_of(reachable.begin(), reachable.end(),
                   [](bool value) { return value; }))
    throw std::invalid_argument("CPU execution group contains a cycle");
}

} // namespace

CpuExecutionGroup
CpuExecutionGroup::prepare(CpuExecutionGroupPreparation preparation) {
  validate_preparation(preparation);
  std::vector<std::vector<std::size_t>> slot_map;
  slot_map.reserve(preparation.joins.size());
  for (const auto &join : preparation.joins)
    slot_map.emplace_back(join.child_count, 0);
  for (std::size_t index = 0; index < preparation.runnables.size(); ++index) {
    const auto &runnable = preparation.runnables[index];
    slot_map[runnable.target_join][runnable.target_child] = index;
  }
  auto state =
      std::make_shared<detail::CpuExecutionGroupState>(std::move(preparation));
  state->install_slot_map(std::move(slot_map));
  return CpuExecutionGroup(std::move(state));
}

FixedCountJoin::FixedCountJoin(
    std::shared_ptr<detail::CpuExecutionGroupState> state,
    std::size_t join_index) noexcept
    : state_(std::move(state)), join_index_(join_index) {}
std::size_t FixedCountJoin::child_count() const noexcept {
  return state_ ? state_->child_count(join_index_) : 0;
}
std::size_t FixedCountJoin::resolved_count() const noexcept {
  return state_ ? state_->resolved_count(join_index_) : 0;
}
Runnable::Runnable(std::shared_ptr<detail::CpuExecutionGroupState> state,
                   std::size_t runnable_index) noexcept
    : state_(std::move(state)), runnable_index_(runnable_index) {}
Runnable::Runnable(void *context, bool (*callback)(void *) noexcept) noexcept
    : source_context_(context), source_callback_(callback) {}
Runnable Runnable::source_callback(
    void *context, bool (*callback)(void *) noexcept) noexcept {
  return Runnable(context, callback);
}
Runnable::Runnable(Runnable &&other) noexcept
    : state_(std::move(other.state_)), runnable_index_(other.runnable_index_),
      source_context_(std::exchange(other.source_context_, nullptr)),
      source_callback_(std::exchange(other.source_callback_, nullptr)) {}
Runnable &Runnable::operator=(Runnable &&other) noexcept {
  if (this != &other) {
    if (state_)
      state_->release();
    state_ = std::move(other.state_);
    runnable_index_ = other.runnable_index_;
    source_context_ = std::exchange(other.source_context_, nullptr);
    source_callback_ = std::exchange(other.source_callback_, nullptr);
  }
  return *this;
}
Runnable::~Runnable() {
  if (state_)
    state_->lose_authority(runnable_index_);
}
Runnable::operator bool() const noexcept {
  return bool(state_) || source_callback_ != nullptr;
}
std::size_t Runnable::index() const noexcept { return runnable_index_; }
void Runnable::run() noexcept {
  // Classify the existing body for both worker and inline dispatch. These
  // scopes nest inside the worker total; inline group calls can also nest.
  if (source_callback_) {
    const auto callback = std::exchange(source_callback_, nullptr);
    auto *context = std::exchange(source_context_, nullptr);
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::CpuRegisteredCallbackExecution);
    (void)callback(context);
    return;
  }
  if (!state_)
    return;
  auto state = std::move(state_);
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CpuNumericalRunnableExecution);
  state->run(runnable_index_);
}
CpuInlineExecutor::CpuInlineExecutor(
    std::shared_ptr<detail::CpuExecutionGroupState> state) noexcept
    : state_(std::move(state)) {}
std::optional<Runnable> CpuInlineExecutor::take_next() noexcept {
  if (!state_)
    return std::nullopt;
  auto next = state_->take_next();
  if (!next)
    return std::nullopt;
  return Runnable(state_, *next);
}
bool CpuInlineExecutor::drive_one() noexcept {
  auto runnable = take_next();
  if (!runnable)
    return false;
  runnable->run();
  return true;
}
std::size_t CpuInlineExecutor::drive() noexcept {
  std::size_t count = 0;
  while (drive_one())
    ++count;
  return count;
}
std::size_t CpuInlineExecutor::ready_count() const noexcept {
  return state_ ? state_->ready_count() : 0;
}

CpuExecutionGroup::CpuExecutionGroup(
    std::shared_ptr<detail::CpuExecutionGroupState> state) noexcept
    : state_(std::move(state)) {}
CpuExecutionGroup::CpuExecutionGroup(CpuExecutionGroup &&other) noexcept
    : state_(std::move(other.state_)) {}
CpuExecutionGroup &
CpuExecutionGroup::operator=(CpuExecutionGroup &&other) noexcept {
  if (this != &other) {
    release();
    state_ = std::move(other.state_);
  }
  return *this;
}
CpuExecutionGroup::~CpuExecutionGroup() { release(); }
CpuExecutionGroupIdentity CpuExecutionGroup::identity() const noexcept {
  return state_ ? state_->identity() : CpuExecutionGroupIdentity{};
}
std::size_t CpuExecutionGroup::join_count() const noexcept {
  return state_ ? state_->join_count() : 0;
}
FixedCountJoin CpuExecutionGroup::join(std::size_t join_index) const {
  if (!state_ || join_index >= state_->join_count())
    throw std::out_of_range("CPU join index is out of range");
  return FixedCountJoin(state_, join_index);
}
CpuInlineExecutor CpuExecutionGroup::executor() const noexcept {
  return CpuInlineExecutor(state_);
}
void CpuExecutionGroup::release() noexcept {
  if (state_)
    state_->release();
}
bool CpuExecutionGroup::complete() const noexcept {
  return state_ && state_->complete();
}
std::size_t CpuExecutionGroup::initially_ready_count() const noexcept {
  return state_ ? state_->initially_ready_count() : 0;
}
std::size_t CpuExecutionGroup::continuation_count() const noexcept {
  return state_ ? state_->continuation_count() : 0;
}
CpuExecutionGroupInstance CpuExecutionGroup::instance() const noexcept {
  return CpuExecutionGroupInstance(state_);
}
bool CpuExecutionGroup::is_pristine_for_async() const noexcept {
  return state_ && state_->is_pristine_for_async();
}
bool CpuExecutionGroup::seal_for_async() noexcept {
  return state_ && state_->seal_for_async();
}
CpuExecutionGroupInstance::CpuExecutionGroupInstance(
    std::shared_ptr<detail::CpuExecutionGroupState> state) noexcept
    : state_(std::move(state)) {}
CpuExecutionGroupInstance::operator bool() const noexcept {
  return static_cast<bool>(state_);
}

CpuCompletionRecord::CpuCompletionRecord(
    CpuExecutionGroupIdentity identity, std::uint64_t sequence,
    std::uint64_t runtime_identity, std::uint64_t producer_identity,
    std::uint64_t ready_host_nanoseconds) noexcept
    : identity_(identity), sequence_(sequence),
      runtime_identity_(runtime_identity),
      producer_identity_(producer_identity),
      ready_host_nanoseconds_(ready_host_nanoseconds) {}
CpuExecutionGroupIdentity CpuCompletionRecord::group_identity() const noexcept {
  return identity_;
}
std::uint64_t CpuCompletionRecord::sequence() const noexcept {
  return sequence_;
}
std::uint64_t
CpuCompletionRecord::diagnostic_ready_host_nanoseconds() const noexcept {
  return ready_host_nanoseconds_;
}
std::uint64_t CpuCompletionRecord::runtime_identity() const noexcept {
  return runtime_identity_;
}
std::uint64_t CpuCompletionRecord::producer_identity() const noexcept {
  return producer_identity_;
}

CpuCompletionSettlementClaim::CpuCompletionSettlementClaim(
    CpuAsyncExecutionRuntime *runtime, std::size_t completion_slot,
    std::size_t group_slot, std::uint64_t group_generation,
    std::uint64_t completion_sequence) noexcept
    : runtime_(runtime), completion_slot_(completion_slot),
      group_slot_(group_slot), group_generation_(group_generation),
      completion_sequence_(completion_sequence) {}
CpuCompletionSettlementClaim::CpuCompletionSettlementClaim(
    CpuCompletionSettlementClaim &&other) noexcept
    : runtime_(std::exchange(other.runtime_, nullptr)),
      completion_slot_(other.completion_slot_), group_slot_(other.group_slot_),
      group_generation_(other.group_generation_),
      completion_sequence_(other.completion_sequence_) {}
CpuCompletionSettlementClaim &CpuCompletionSettlementClaim::operator=(
    CpuCompletionSettlementClaim &&other) noexcept {
  if (this != &other) {
    release();
    runtime_ = std::exchange(other.runtime_, nullptr);
    completion_slot_ = other.completion_slot_;
    group_slot_ = other.group_slot_;
    group_generation_ = other.group_generation_;
    completion_sequence_ = other.completion_sequence_;
  }
  return *this;
}
CpuCompletionSettlementClaim::~CpuCompletionSettlementClaim() { release(); }
CpuCompletionSettlementClaim::operator bool() const noexcept {
  return runtime_ != nullptr;
}
CpuCompletionAckStatus CpuCompletionSettlementClaim::commit() noexcept {
  return runtime_ ? runtime_->commit_settlement(*this)
                  : CpuCompletionAckStatus::DuplicateOrUnknown;
}
void CpuCompletionSettlementClaim::release() noexcept {
  if (runtime_)
    runtime_->release_settlement(*this);
}

CpuExecutionProducer::CpuExecutionProducer(
    CpuAsyncExecutionRuntime *runtime, std::size_t producer_slot,
    std::uint64_t producer_generation, std::uint64_t producer_identity) noexcept
    : runtime_(runtime), producer_slot_(producer_slot),
      producer_generation_(producer_generation),
      producer_identity_(producer_identity) {}
CpuExecutionProducer::CpuExecutionProducer(
    CpuExecutionProducer &&other) noexcept
    : runtime_(std::exchange(other.runtime_, nullptr)),
      producer_slot_(other.producer_slot_),
      producer_generation_(other.producer_generation_),
      producer_identity_(other.producer_identity_) {}
CpuExecutionProducer &
CpuExecutionProducer::operator=(CpuExecutionProducer &&other) noexcept {
  if (this != &other) {
    release();
    runtime_ = std::exchange(other.runtime_, nullptr);
    producer_slot_ = other.producer_slot_;
    producer_generation_ = other.producer_generation_;
    producer_identity_ = other.producer_identity_;
  }
  return *this;
}
CpuExecutionProducer::~CpuExecutionProducer() { release(); }
CpuExecutionProducer::operator bool() const noexcept {
  return runtime_ != nullptr;
}
std::uint64_t CpuExecutionProducer::identity() const noexcept {
  return producer_identity_;
}
CpuAdmissionStatus
CpuExecutionProducer::try_admit(CpuExecutionGroup &group) noexcept {
  return runtime_ ? runtime_->try_admit_producer(*this, group)
                  : CpuAdmissionStatus::Stopped;
}
CpuAdmissionStatus
CpuExecutionProducer::admit(CpuExecutionGroup &group) noexcept {
  return runtime_ ? runtime_->admit_producer(*this, group)
                  : CpuAdmissionStatus::Stopped;
}
CpuCompletionTakeStatus CpuExecutionProducer::try_take_completion(
    CpuCompletionRecord &record) noexcept {
  return runtime_ ? runtime_->try_take_completion_for_producer(*this, record)
                  : CpuCompletionTakeStatus::Stopped;
}
CpuCompletionTakeStatus CpuExecutionProducer::wait_take_completion(
    CpuCompletionRecord &record) noexcept {
  return runtime_ ? runtime_->wait_take_completion_for_producer(*this, record)
                  : CpuCompletionTakeStatus::Stopped;
}
CpuCompletionAckStatus
CpuExecutionProducer::acknowledge(const CpuCompletionRecord &record) noexcept {
  return runtime_ ? runtime_->acknowledge_for_producer(*this, record)
                  : CpuCompletionAckStatus::WrongProducer;
}
CpuCompletionSettlementResult CpuExecutionProducer::claim_completion(
    const CpuCompletionRecord &record,
    const CpuExecutionGroupInstance &group_instance) noexcept {
  return runtime_ ? runtime_->claim_completion_for_producer(*this, record,
                                                            group_instance)
                  : CpuCompletionSettlementResult{
                        CpuCompletionClaimStatus::WrongProducer, {}};
}
CpuAsyncExecutionRuntimeSnapshot
CpuExecutionProducer::snapshot() const noexcept {
  return runtime_ ? runtime_->snapshot() : CpuAsyncExecutionRuntimeSnapshot{};
}
void CpuExecutionProducer::release() noexcept {
  if (runtime_)
    runtime_->release_producer(*this);
}

ExecutionRunnableSourceBinding::ExecutionRunnableSourceBinding(
    CpuAsyncExecutionRuntime *runtime, std::size_t source_slot,
    std::uint64_t source_generation) noexcept
    : runtime_(runtime), source_slot_(source_slot),
      source_generation_(source_generation) {}

ExecutionRunnableSourceBinding::ExecutionRunnableSourceBinding(
    ExecutionRunnableSourceBinding &&other) noexcept
    : runtime_(std::exchange(other.runtime_, nullptr)),
      source_slot_(std::exchange(other.source_slot_, 0)),
      source_generation_(std::exchange(other.source_generation_, 0)) {}

ExecutionRunnableSourceBinding &ExecutionRunnableSourceBinding::operator=(
    ExecutionRunnableSourceBinding &&other) noexcept {
  if (this == &other)
    return *this;
  if (runtime_)
    process_fatal_invariant("live execution Runnable source move assignment");
  runtime_ = std::exchange(other.runtime_, nullptr);
  source_slot_ = std::exchange(other.source_slot_, 0);
  source_generation_ = std::exchange(other.source_generation_, 0);
  return *this;
}

ExecutionRunnableSourceBinding::~ExecutionRunnableSourceBinding() {
  if (runtime_)
    process_fatal_invariant("live execution Runnable source destruction");
}

ExecutionRunnableSourceBinding::operator bool() const noexcept {
  return runtime_ != nullptr;
}

void ExecutionRunnableSourceBinding::notify_ready() noexcept {
  if (!runtime_)
    process_fatal_invariant("unbound execution Runnable source notification");
  runtime_->notify_runnable_source(*this);
}

void ExecutionRunnableSourceBinding::release() noexcept {
  if (runtime_)
    runtime_->release_runnable_source(*this);
}

class CpuAsyncExecutionRuntime::Impl {
public:
  static CpuAsyncExecutionRuntimeConfig
  validate_config_value(CpuAsyncExecutionRuntimeConfig value) {
    const std::size_t values[] = {value.worker_count,
                                  value.max_admitted_groups,
                                  value.external_queue_capacity,
                                  value.internal_queue_capacity,
                                  value.completion_mailbox_capacity,
                                  value.internal_burst_limit,
                                  value.max_producers,
                                  value.max_runnable_sources};
    std::size_t total = 0;
    for (const auto capacity : values) {
      if (capacity == 0)
        throw std::invalid_argument(
            "CPU asynchronous runtime capacities must be positive");
      const auto next = checked::try_add(total, capacity);
      if (!next)
        throw std::overflow_error(
            "CPU asynchronous runtime capacity metadata overflows");
      total = next.value();
    }
    return value;
  }

  // Admission credits bound the queues. Their storage comes from the
  // admitted groups, which already own every runnable through completion.
  class ReadyQueue {
  public:
    void push(detail::RunnableRecord &record, std::size_t group_slot) noexcept {
      record.queued_group_slot = group_slot;
      if (tail_)
        tail_->next_queued = &record;
      else
        head_ = &record;
      tail_ = &record;
      ++count_;
    }

    detail::RunnableRecord &pop() noexcept {
      if (!head_)
        ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
      auto &record = *head_;
      head_ = std::exchange(record.next_queued, nullptr);
      if (!head_)
        tail_ = nullptr;
      --count_;
      return record;
    }

    std::size_t size() const noexcept { return count_; }

  private:
    detail::RunnableRecord *head_ = nullptr;
    detail::RunnableRecord *tail_ = nullptr;
    std::size_t count_ = 0;
  };
  struct GroupSlot {
    CpuExecutionGroup group;
    CpuExecutionGroupIdentity identity;
    std::uint64_t generation = 0;
    std::size_t producer_slot = 0;
    std::uint64_t producer_generation = 0;
    std::uint64_t producer_identity = 0;
    std::size_t internal_remaining = 0;
    std::size_t running = 0;
    bool occupied = false;
    bool completion_published = false;
  };
  struct CompletionSlot {
    CpuCompletionRecord record;
    std::size_t group_slot = 0;
    bool occupied = false;
    bool taken = false;
    bool settling = false;
  };
  struct ProducerSlot {
    std::uint64_t generation = 0;
    std::uint64_t identity = 0;
    std::size_t admitted_groups = 0;
    bool occupied = false;
  };
  struct RunnableSourceSlot {
    ExecutionRunnableSourceCallbacks callbacks;
    std::condition_variable work_changed;
    std::uint64_t generation = 0;
    std::size_t blocking_capacity = 0;
    std::size_t worker_capacity = 0;
    std::size_t active_callbacks = 0;
    std::size_t pending_notifications = 0;
    bool occupied = false;
    bool releasing = false;
    bool shared_pool = false;
  };

  explicit Impl(CpuAsyncExecutionRuntimeConfig value)
      : config(validate_config_value(value)),
        groups(config.max_admitted_groups),
        completions(config.completion_mailbox_capacity),
        producers(config.max_producers),
        runnable_sources(config.max_runnable_sources),
        runtime_identity(next_async_cpu_runtime_identity.fetch_add(
            1, std::memory_order_relaxed)) {
    if (runtime_identity == 0)
      throw std::overflow_error("CPU asynchronous runtime identity exhausted");
    workers.reserve(config.worker_count);
    try {
      for (std::size_t i = 0; i < config.worker_count; ++i)
        workers.emplace_back([this] { cpu_worker_loop(); });
    } catch (...) {
      {
        std::lock_guard lock(mutex);
        lifecycle = CpuAsyncRuntimeLifecycle::Stopping;
      }
      work_changed.notify_all();
      for (auto &worker : workers)
        worker.join();
      throw;
    }
  }

  bool fits_empty(const CpuExecutionGroup &group) const noexcept {
    const auto roots = group.initially_ready_count();
    const auto continuations = group.continuation_count();
    return config.max_admitted_groups >= 1 &&
           roots <= config.external_queue_capacity &&
           continuations <= config.internal_queue_capacity &&
           config.completion_mailbox_capacity >= 1;
  }

  bool has_current_capacity(const CpuExecutionGroup &group) const noexcept {
    return fits_empty(group) && admitted_groups < config.max_admitted_groups &&
           group.initially_ready_count() <=
               config.external_queue_capacity - external.size() &&
           group.continuation_count() <=
               config.internal_queue_capacity - internal_reserved &&
           completion_reserved < config.completion_mailbox_capacity;
  }

  bool duplicate(CpuExecutionGroupIdentity identity,
                 std::size_t producer_slot = 0,
                 std::uint64_t producer_generation = 0,
                 std::uint64_t producer_identity = 0) const noexcept {
    return std::any_of(groups.begin(), groups.end(), [&](const auto &slot) {
      return slot.occupied && slot.identity == identity &&
             slot.producer_slot == producer_slot &&
             slot.producer_generation == producer_generation &&
             slot.producer_identity == producer_identity;
    });
  }

  bool producer_valid(std::size_t producer_slot,
                      std::uint64_t producer_generation,
                      std::uint64_t producer_identity) const noexcept {
    return producer_identity != 0 && producer_slot < producers.size() &&
           producers[producer_slot].occupied &&
           producers[producer_slot].generation == producer_generation &&
           producers[producer_slot].identity == producer_identity;
  }

  CpuAdmissionStatus
  admit_locked(CpuExecutionGroup &group, std::size_t producer_slot = 0,
               std::uint64_t producer_generation = 0,
               std::uint64_t producer_identity = 0) noexcept {
    if (lifecycle != CpuAsyncRuntimeLifecycle::Running)
      return CpuAdmissionStatus::Stopped;
    const auto identity = group.identity();
    if (identity.value == 0) {
      ++rejected;
      return CpuAdmissionStatus::InvalidGroup;
    }
    if (duplicate(identity, producer_slot, producer_generation,
                  producer_identity)) {
      ++rejected;
      return CpuAdmissionStatus::DuplicateIdentity;
    }
    if (!group.is_pristine_for_async()) {
      ++rejected;
      return CpuAdmissionStatus::InvalidGroup;
    }
    if (!fits_empty(group)) {
      ++rejected;
      ++capacity_rejected;
      return CpuAdmissionStatus::CapacityExceeded;
    }
    if (!has_current_capacity(group))
      return CpuAdmissionStatus::Backpressured;
    if (!group.seal_for_async()) {
      ++rejected;
      return CpuAdmissionStatus::InvalidGroup;
    }

    const auto group_index = static_cast<std::size_t>(
        std::find_if(groups.begin(), groups.end(),
                     [](const auto &slot) { return !slot.occupied; }) -
        groups.begin());
    auto &slot = groups[group_index];
    slot.group = std::move(group);
    slot.identity = identity;
    slot.generation = ++next_generation;
    slot.producer_slot = producer_slot;
    slot.producer_generation = producer_generation;
    slot.producer_identity = producer_identity;
    slot.internal_remaining = slot.group.continuation_count();
    slot.running = 0;
    slot.occupied = true;
    slot.completion_published = false;
    ++admitted_groups;
    if (producer_identity != 0)
      ++producers[producer_slot].admitted_groups;
    ++completion_reserved;
    internal_reserved += slot.internal_remaining;

    const auto roots = slot.group.initially_ready_count();
    for (std::size_t i = 0; i < roots; ++i) {
      auto *runnable = slot.group.state_->take_next_async();
      if (!runnable)
        ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
      external.push(*runnable, group_index);
    }
    external_high_water = std::max(external_high_water, external.size());
    ++admitted;
    notify_ready_workers(roots);
    return CpuAdmissionStatus::Admitted;
  }

  std::size_t publish_ready_continuations(std::size_t group_index) noexcept {
    auto &slot = groups[group_index];
    std::size_t published = 0;
    while (auto *runnable = slot.group.state_->take_next_async()) {
      if (internal.size() == config.internal_queue_capacity ||
          slot.internal_remaining == 0)
        ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
      internal.push(*runnable, group_index);
      --slot.internal_remaining;
      ++published;
      internal_high_water = std::max(internal_high_water, internal.size());
    }
    return published;
  }

  void notify_ready_workers(std::size_t published) noexcept {
    if (published)
      advance_work_generation();
    ensure_shared_spare_for_ready_work_locked();
    // A parked helper may consume notify_one without being eligible to run;
    // wake the base workers as well whenever helpers have been created.
    if (published == 1 && shared_worker_capacity == 0)
      work_changed.notify_one();
    else if (published > 0)
      work_changed.notify_all();
  }

  // Create at most one reusable helper when all runnable workers are busy,
  // work is ready, and a declared wait reduced the configured execution width.
  void ensure_shared_spare_for_ready_work_locked() noexcept {
    if (!blocked_shared_workers ||
        shared_worker_capacity >= blocked_shared_workers ||
        (external.size() == 0 && internal.size() == 0 &&
         !ready_shared_source()) ||
        active_workers < config.worker_count + shared_worker_capacity)
      return;
    const auto index = shared_worker_capacity;
    try {
      workers.emplace_back([this, index] { cpu_worker_loop(index); });
      ++shared_worker_capacity;
    } catch (...) {
      process_fatal_invariant("CPU runtime shared spare worker creation");
    }
  }

  // Account for an actual dependency wait while this runtime's state mutex is
  // already owned, including waits performed by its producer interface.
  bool begin_declared_wait_locked() noexcept {
    if (current_async_cpu_runtime_worker != this ||
        !current_async_cpu_runtime_shared_worker)
      return false;
    if (++current_async_cpu_runtime_blocking_depth == 1) {
      const auto newly_eligible_helper = blocked_shared_workers;
      const bool parked_helper_exists =
          newly_eligible_helper < shared_worker_capacity;
      ++blocked_shared_workers;
      ensure_shared_spare_for_ready_work_locked();
      // Base workers were already eligible and new helpers start themselves.
      // Only an existing parked helper needs a wake when this wait enables it
      // to consume work that was published while it was ineligible.
      if (parked_helper_exists &&
          (external.size() != 0 || internal.size() != 0 ||
           ready_shared_source().has_value()))
        work_changed.notify_all();
    }
    return true;
  }

  // End the matching wait before the caller resumes CPU or provider work.
  void end_declared_wait_locked() noexcept {
    if (current_async_cpu_runtime_worker != this ||
        !current_async_cpu_runtime_shared_worker ||
        !current_async_cpu_runtime_blocking_depth)
      process_fatal_invariant("CPU runtime blocking-wait ownership mismatch");
    if (--current_async_cpu_runtime_blocking_depth == 0) {
      if (!blocked_shared_workers)
        process_fatal_invariant("CPU runtime blocking-wait count underflow");
      --blocked_shared_workers;
      // A return only removes helper eligibility; it publishes no ready work.
      // Running helpers park at their next selection, and sleeping ones need
      // no wake to remain parked. Admission/publication/stop own their wakes.
    }
  }

  // Wait on a runtime-owned predicate without reacquiring its already-held
  // mutex merely to declare the shared worker's actual dependency interval.
  template <class Ready>
  void wait_for_dependency_locked(std::condition_variable &condition,
                                  std::unique_lock<std::mutex> &lock,
                                  Ready &&ready) {
    if (ready())
      return;
    const bool declared = begin_declared_wait_locked();
    try {
      condition.wait(lock, ready);
    } catch (...) {
      if (declared)
        end_declared_wait_locked();
      throw;
    }
    if (declared)
      end_declared_wait_locked();
  }

  // Advances the wake predicate without permitting identity wrap to recreate
  // a previously observed generation.
  void advance_work_generation() noexcept {
    ++work_generation;
    if (!work_generation)
      process_fatal_invariant("CPU runtime work generation exhausted");
  }

  void publish_completion_if_ready(std::size_t group_index) noexcept {
    auto &slot = groups[group_index];
    if (!slot.occupied || slot.completion_published || slot.running != 0)
      return;
    if (!slot.group.complete())
      return;
    if (slot.internal_remaining != 0)
      ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
    auto destination =
        std::find_if(completions.begin(), completions.end(),
                     [](const auto &item) { return !item.occupied; });
    if (destination == completions.end())
      ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
    destination->record =
        CpuCompletionRecord(slot.identity, ++next_completion_sequence,
                            runtime_identity, slot.producer_identity,
                            execution_diagnostic_timing_enabled()
                                ? execution_diagnostic_now_nanoseconds()
                                : 0);
    destination->group_slot = group_index;
    destination->occupied = true;
    destination->taken = false;
    destination->settling = false;
    slot.completion_published = true;
    ++completion_count;
    ++terminal_unacknowledged;
    completion_high_water = std::max(completion_high_water, completion_count);
    ++completed;
    completion_changed.notify_all();
  }

  // Select an eligible shared source under the runtime predicate mutex.
  std::optional<std::size_t> ready_shared_source() const noexcept {
    for (std::size_t offset = 0; offset < runnable_sources.size(); ++offset) {
      const auto index =
          (next_shared_source_index + offset) % runnable_sources.size();
      const auto &source = runnable_sources[index];
      if (source.occupied && source.shared_pool && !source.releasing &&
          source.pending_notifications &&
          source.active_callbacks < source.blocking_capacity)
        return index;
    }
    return std::nullopt;
  }

  // Run numerical groups and shared-source callbacks on interchangeable
  // workers; only declared waits with ready work add reusable spare workers.
  void cpu_worker_loop(std::optional<std::size_t> helper_index =
                           std::nullopt) noexcept {
    current_async_cpu_runtime_worker = this;
    current_async_cpu_runtime_shared_worker = true;
    {
      std::lock_guard lock(mutex);
      ++live_workers;
    }
    for (;;) {
      std::uint64_t observed_work_generation = 0;
      {
        std::lock_guard lock(mutex);
        observed_work_generation = work_generation;
      }
      std::optional<Runnable> runnable;
      std::size_t group_index = 0;
      bool selected_internal = false;
      std::optional<std::size_t> selected_source;
      bool hold_selected_group = false;
      {
        std::unique_lock lock(mutex);
        const bool eligible =
            !helper_index || *helper_index < blocked_shared_workers;
        const auto ready_source = ready_shared_source();
        if (!eligible ||
            (external.size() == 0 && internal.size() == 0 && !ready_source)) {
          if (lifecycle != CpuAsyncRuntimeLifecycle::Running)
            break;
          if (work_generation != observed_work_generation)
            continue;
          work_changed.wait(lock, [&] {
            return lifecycle != CpuAsyncRuntimeLifecycle::Running ||
                   ((!helper_index ||
                     *helper_index < blocked_shared_workers) &&
                    (external.size() != 0 || internal.size() != 0 ||
                     ready_shared_source().has_value())) ||
                   (work_generation != observed_work_generation &&
                    (!helper_index ||
                     *helper_index < blocked_shared_workers));
          });
          continue;
        }
        if (ready_source &&
            (prefer_shared_source ||
             (external.size() == 0 && internal.size() == 0))) {
          auto &source = runnable_sources[*ready_source];
          runnable.emplace(Runnable::source_callback(
              source.callbacks.context, source.callbacks.try_run_one));
          --source.pending_notifications;
          ++source.active_callbacks;
          selected_source = ready_source;
          next_shared_source_index =
              (*ready_source + 1) % runnable_sources.size();
          prefer_shared_source = false;
        } else {
          const bool force_external =
            external.size() != 0 && internal.size() != 0 &&
            current_internal_burst >= config.internal_burst_limit;
          selected_internal = internal.size() != 0 && !force_external;
          auto &entry = selected_internal ? internal.pop() : external.pop();
          group_index = entry.queued_group_slot;
          const auto &state = groups[group_index].group.state_;
          runnable.emplace(Runnable(state, state->index_of(entry)));
          if (selected_internal) {
            ++current_internal_burst;
            ++internal_selections;
          } else {
            if (force_external)
              ++forced_external_selections;
            current_internal_burst = 0;
            ++external_selections;
          }
          ++groups[group_index].running;
          prefer_shared_source = true;
          if (test_hold_group == groups[group_index].identity) {
            test_hold_group.reset();
            test_group_blocked = true;
            hold_selected_group = true;
            test_group_condition.notify_all();
          }
        }
        ++running_runnables;
        ++active_workers;
        active_workers_high_water =
            std::max(active_workers_high_water, active_workers);
        ensure_shared_spare_for_ready_work_locked();
        capacity_changed.notify_all();
      }
      if (hold_selected_group) {
        std::unique_lock lock(mutex);
        test_group_condition.wait(lock, [&] { return test_group_released; });
      }
      {
        ExecutionDiagnosticTimingScope timing(
            ExecutionDiagnosticStage::CpuProviderExecution);
        runnable->run();
      }
      runnable.reset();
      {
        std::lock_guard lock(mutex);
        if (selected_source) {
          auto &source = runnable_sources[*selected_source];
          if (!source.active_callbacks)
            process_fatal_invariant(
                "execution shared Runnable callback count underflow");
          --source.active_callbacks;
          runnable_source_changed.notify_all();
          if (source.pending_notifications) {
            if (shared_worker_capacity)
              work_changed.notify_all();
            else
              work_changed.notify_one();
          }
        } else {
          --groups[group_index].running;
          if (selected_internal)
            --internal_reserved;
          const auto published = publish_ready_continuations(group_index);
          publish_completion_if_ready(group_index);
          notify_ready_workers(published);
        }
        --running_runnables;
        --active_workers;
        capacity_changed.notify_all();
      }
    }
    std::lock_guard lock(mutex);
    --live_workers;
    current_async_cpu_runtime_worker = nullptr;
    current_async_cpu_runtime_shared_worker = false;
  }

  // Runs one fixed registered source on its prestarted worker span. Keeping a
  // stable span prevents long-lived source allocations from pinning transient
  // allocator pages across every unrelated worker while preserving the exact
  // blocking capacity that protects CPU dependency progress.
  void runnable_source_worker_loop(std::size_t source_index) noexcept {
    current_async_cpu_runtime_worker = this;
    {
      std::lock_guard lock(mutex);
      ++live_workers;
    }
    for (;;) {
      ExecutionRunnableSourceCallbacks callbacks;
      {
        std::unique_lock lock(mutex);
        auto &source = runnable_sources[source_index];
        source.work_changed.wait(lock, [&] {
          return lifecycle != CpuAsyncRuntimeLifecycle::Running ||
                 (source.occupied && !source.shared_pool && !source.releasing &&
                  source.pending_notifications != 0 &&
                  source.active_callbacks < source.blocking_capacity);
        });
        if (lifecycle != CpuAsyncRuntimeLifecycle::Running)
          break;
        callbacks = source.callbacks;
        --source.pending_notifications;
        ++source.active_callbacks;
      }
      (void)callbacks.try_run_one(callbacks.context);
      {
        std::lock_guard lock(mutex);
        auto &source = runnable_sources[source_index];
        if (!source.active_callbacks)
          process_fatal_invariant(
              "execution Runnable source callback count underflow");
        --source.active_callbacks;
        runnable_source_changed.notify_all();
        if (source.pending_notifications != 0)
          source.work_changed.notify_one();
      }
    }
    std::lock_guard lock(mutex);
    --live_workers;
    current_async_cpu_runtime_worker = nullptr;
  }

  CpuAsyncExecutionRuntimeConfig config;
  mutable std::mutex mutex;
  std::condition_variable work_changed;
  std::condition_variable capacity_changed;
  std::condition_variable completion_changed;
  std::condition_variable runnable_source_changed;
  std::mutex test_snapshot_mutex;
  std::condition_variable test_snapshot_condition;
  std::atomic<bool> test_hold_snapshot{false};
  bool test_snapshot_entered = false;
  bool test_snapshot_released = true;
  std::condition_variable test_group_condition;
  std::optional<CpuExecutionGroupIdentity> test_hold_group;
  bool test_group_blocked = false;
  bool test_group_released = true;
  CpuAsyncRuntimeLifecycle lifecycle = CpuAsyncRuntimeLifecycle::Running;
  ReadyQueue external;
  ReadyQueue internal;
  std::vector<GroupSlot> groups;
  std::vector<CompletionSlot> completions;
  std::vector<ProducerSlot> producers;
  std::vector<RunnableSourceSlot> runnable_sources;
  std::vector<std::thread> workers;
  std::mutex shutdown_mutex;
  std::uint64_t next_generation = 0;
  std::uint64_t next_completion_sequence = 0;
  std::uint64_t next_producer_generation = 0;
  std::uint64_t next_producer_identity = 0;
  std::uint64_t next_runnable_source_generation = 0;
  std::uint64_t work_generation = 0;
  std::uint64_t runtime_identity = 0;
  std::size_t admitted_groups = 0;
  std::size_t external_high_water = 0;
  std::size_t internal_reserved = 0;
  std::size_t internal_high_water = 0;
  std::size_t completion_reserved = 0;
  std::size_t completion_count = 0;
  std::size_t completion_high_water = 0;
  std::size_t terminal_unacknowledged = 0;
  std::size_t running_runnables = 0;
  std::size_t live_workers = 0;
  std::size_t active_workers = 0;
  std::size_t active_workers_high_water = 0;
  std::size_t blocked_producers = 0;
  std::size_t producer_count = 0;
  std::size_t producer_high_water = 0;
  std::size_t runnable_source_count = 0;
  std::size_t blocking_runnable_capacity = 0;
  std::size_t shared_runnable_capacity = 0;
  std::size_t shared_worker_capacity = 0;
  std::size_t blocked_shared_workers = 0;
  std::size_t next_shared_source_index = 0;
  bool prefer_shared_source = false;
  std::size_t current_internal_burst = 0;
  std::uint64_t external_selections = 0;
  std::uint64_t internal_selections = 0;
  std::uint64_t forced_external_selections = 0;
  std::uint64_t admitted = 0;
  std::uint64_t rejected = 0;
  std::uint64_t backpressured = 0;
  std::uint64_t capacity_rejected = 0;
  std::uint64_t admission_waits = 0;
  std::uint64_t completed = 0;
  std::uint64_t acknowledged = 0;
  std::uint64_t wrong_producer_attempts = 0;
};

CpuAsyncExecutionRuntime::CpuAsyncExecutionRuntime(
    CpuAsyncExecutionRuntimeConfig config)
    : impl_(std::make_unique<Impl>(config)) {}

CpuAsyncExecutionRuntime::~CpuAsyncExecutionRuntime() {
  if (!impl_)
    return;
  if (shutdown() != CpuShutdownStatus::Complete)
    ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
}

void CpuAsyncExecutionRuntime::reserve_group_capacity(std::size_t capacity) {
  reserve_group_capacity(capacity, capacity);
}

void CpuAsyncExecutionRuntime::reserve_group_capacity(
    std::size_t capacity, std::size_t producer_capacity) {
  // O(G + P) for G group/completion records and P producer records on
  // reallocation. Authorities retain indices and generations across growth.
  std::lock_guard lock(impl_->mutex);
  const auto groups = std::max(capacity, impl_->groups.size());
  const auto completions = std::max(capacity, impl_->completions.size());
  const auto producers = std::max(producer_capacity, impl_->producers.size());
  impl_->producers.reserve(producers);
  impl_->groups.reserve(groups);
  impl_->completions.reserve(completions);
  impl_->groups.resize(groups);
  impl_->completions.resize(completions);
  impl_->producers.resize(producers);
  impl_->config.max_producers = producers;
  impl_->config.max_admitted_groups = groups;
  impl_->config.completion_mailbox_capacity = completions;
  impl_->capacity_changed.notify_all();
}

CpuAdmissionStatus
CpuAsyncExecutionRuntime::try_admit(CpuExecutionGroup &group) noexcept {
  std::lock_guard lock(impl_->mutex);
  const auto status = impl_->admit_locked(group);
  if (status == CpuAdmissionStatus::Backpressured) {
    ++impl_->backpressured;
    ++impl_->rejected;
  }
  return status;
}

CpuAdmissionStatus
CpuAsyncExecutionRuntime::admit(CpuExecutionGroup &group) noexcept {
  std::unique_lock lock(impl_->mutex);
  const auto initial = impl_->admit_locked(group);
  if (initial != CpuAdmissionStatus::Backpressured)
    return initial;
  {
    ++impl_->blocked_producers;
    ++impl_->admission_waits;
    impl_->wait_for_dependency_locked(impl_->capacity_changed, lock, [&] {
      return impl_->lifecycle != CpuAsyncRuntimeLifecycle::Running ||
             impl_->has_current_capacity(group) ||
             impl_->duplicate(group.identity()) ||
             !group.is_pristine_for_async();
    });
    --impl_->blocked_producers;
  }
  return impl_->admit_locked(group);
}

CpuCompletionTakeStatus CpuAsyncExecutionRuntime::try_take_completion(
    CpuCompletionRecord &record) noexcept {
  std::lock_guard lock(impl_->mutex);
  auto selected = impl_->completions.end();
  for (auto it = impl_->completions.begin(); it != impl_->completions.end();
       ++it) {
    if (!it->occupied || it->taken || it->record.producer_identity() != 0)
      continue;
    if (selected == impl_->completions.end() ||
        it->record.sequence() < selected->record.sequence())
      selected = it;
  }
  if (selected == impl_->completions.end())
    return impl_->lifecycle == CpuAsyncRuntimeLifecycle::Stopped
               ? CpuCompletionTakeStatus::Stopped
               : CpuCompletionTakeStatus::Empty;
  selected->taken = true;
  record = selected->record;
  return CpuCompletionTakeStatus::Taken;
}

CpuCompletionTakeStatus CpuAsyncExecutionRuntime::wait_take_completion(
    CpuCompletionRecord &record) noexcept {
  std::unique_lock lock(impl_->mutex);
  impl_->wait_for_dependency_locked(impl_->completion_changed, lock, [&] {
    return std::any_of(impl_->completions.begin(), impl_->completions.end(),
                       [](const auto &slot) {
                         return slot.occupied && !slot.taken &&
                                slot.record.producer_identity() == 0;
                       }) ||
           impl_->lifecycle == CpuAsyncRuntimeLifecycle::Stopped;
  });
  lock.unlock();
  return try_take_completion(record);
}

CpuCompletionAckStatus CpuAsyncExecutionRuntime::acknowledge(
    const CpuCompletionRecord &record) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (record.runtime_identity() != impl_->runtime_identity ||
      record.producer_identity() != 0)
    return CpuCompletionAckStatus::WrongProducer;
  auto sequence_match = std::find_if(
      impl_->completions.begin(), impl_->completions.end(),
      [&](const auto &slot) {
        return slot.occupied && slot.record.sequence() == record.sequence();
      });
  if (sequence_match == impl_->completions.end())
    return CpuCompletionAckStatus::DuplicateOrUnknown;
  if (!sequence_match->taken)
    return CpuCompletionAckStatus::DuplicateOrUnknown;
  if (sequence_match->settling)
    return CpuCompletionAckStatus::SettlementClaimed;
  auto &group = impl_->groups[sequence_match->group_slot];
  if (group.producer_identity != 0) {
    ++impl_->wrong_producer_attempts;
    return CpuCompletionAckStatus::WrongProducer;
  }
  group.group = CpuExecutionGroup{};
  group.producer_identity = 0;
  group.producer_generation = 0;
  group.producer_slot = 0;
  group.occupied = false;
  group.identity = {};
  sequence_match->occupied = false;
  sequence_match->taken = false;
  sequence_match->settling = false;
  --impl_->completion_count;
  --impl_->completion_reserved;
  --impl_->terminal_unacknowledged;
  --impl_->admitted_groups;
  ++impl_->acknowledged;
  impl_->capacity_changed.notify_all();
  return CpuCompletionAckStatus::Acknowledged;
}

CpuCompletionSettlementResult CpuAsyncExecutionRuntime::claim_completion(
    const CpuCompletionRecord &record,
    const CpuExecutionGroupInstance &group_instance) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (record.runtime_identity() != impl_->runtime_identity ||
      record.producer_identity() != 0)
    return {CpuCompletionClaimStatus::WrongProducer, {}};
  auto sequence_match = std::find_if(
      impl_->completions.begin(), impl_->completions.end(),
      [&](const auto &slot) {
        return slot.occupied && slot.record.sequence() == record.sequence();
      });
  if (sequence_match == impl_->completions.end())
    return {CpuCompletionClaimStatus::DuplicateOrUnknown, {}};
  if (!sequence_match->taken)
    return {CpuCompletionClaimStatus::DuplicateOrUnknown, {}};
  if (sequence_match->settling)
    return {CpuCompletionClaimStatus::AlreadyClaimed, {}};
  const auto &group = impl_->groups[sequence_match->group_slot];
  if (group.producer_identity != 0) {
    ++impl_->wrong_producer_attempts;
    return {CpuCompletionClaimStatus::WrongProducer, {}};
  }
  if (!group_instance.state_ || group.group.state_ != group_instance.state_)
    return {CpuCompletionClaimStatus::DuplicateOrUnknown, {}};
  sequence_match->settling = true;
  const auto completion_index =
      static_cast<std::size_t>(sequence_match - impl_->completions.begin());
  return {CpuCompletionClaimStatus::Claimed,
          CpuCompletionSettlementClaim(
              this, completion_index, sequence_match->group_slot,
              group.generation, sequence_match->record.sequence())};
}

CpuCompletionAckStatus CpuAsyncExecutionRuntime::commit_settlement(
    CpuCompletionSettlementClaim &claim) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (claim.runtime_ != this ||
      claim.completion_slot_ >= impl_->completions.size() ||
      claim.group_slot_ >= impl_->groups.size())
    return CpuCompletionAckStatus::DuplicateOrUnknown;
  auto &completion = impl_->completions[claim.completion_slot_];
  auto &group = impl_->groups[claim.group_slot_];
  if (!completion.occupied || !completion.taken || !completion.settling ||
      completion.group_slot != claim.group_slot_ ||
      completion.record.sequence() != claim.completion_sequence_ ||
      !group.occupied || group.generation != claim.group_generation_) {
    return CpuCompletionAckStatus::DuplicateOrUnknown;
  }
  group.group = CpuExecutionGroup{};
  if (group.producer_identity != 0)
    --impl_->producers[group.producer_slot].admitted_groups;
  group.producer_identity = 0;
  group.producer_generation = 0;
  group.producer_slot = 0;
  group.occupied = false;
  group.identity = {};
  completion.occupied = false;
  completion.taken = false;
  completion.settling = false;
  --impl_->completion_count;
  --impl_->completion_reserved;
  --impl_->terminal_unacknowledged;
  --impl_->admitted_groups;
  ++impl_->acknowledged;
  claim.runtime_ = nullptr;
  impl_->capacity_changed.notify_all();
  return CpuCompletionAckStatus::Acknowledged;
}

void CpuAsyncExecutionRuntime::release_settlement(
    CpuCompletionSettlementClaim &claim) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (claim.runtime_ == this &&
      claim.completion_slot_ < impl_->completions.size()) {
    auto &completion = impl_->completions[claim.completion_slot_];
    if (completion.occupied && completion.taken && completion.settling &&
        completion.group_slot == claim.group_slot_ &&
        completion.record.sequence() == claim.completion_sequence_)
      completion.settling = false;
  }
  claim.runtime_ = nullptr;
}

CpuExecutionProducer CpuAsyncExecutionRuntime::create_producer() {
  auto producer = create_producer({});
  if (!producer)
    throw std::logic_error("unstoppable CPU producer creation was cancelled");
  return std::move(*producer);
}

std::optional<CpuExecutionProducer>
CpuAsyncExecutionRuntime::create_producer(std::stop_token stop_token) {
  std::unique_lock lock(impl_->mutex);
  if (impl_->lifecycle != CpuAsyncRuntimeLifecycle::Running)
    throw std::runtime_error("CPU execution producer needs a running runtime");
  if (stop_token.stop_requested())
    return std::nullopt;
  auto find_free_slot = [&] {
    return std::find_if(impl_->producers.begin(), impl_->producers.end(),
                        [](const auto &value) { return !value.occupied; });
  };
  auto slot = find_free_slot();
  if (slot == impl_->producers.end()) {
    ++impl_->blocked_producers;
    std::stop_callback stop_callback(
        stop_token, [this] { impl_->capacity_changed.notify_all(); });
    impl_->wait_for_dependency_locked(impl_->capacity_changed, lock, [&] {
      return impl_->lifecycle != CpuAsyncRuntimeLifecycle::Running ||
             stop_token.stop_requested() ||
             find_free_slot() != impl_->producers.end();
    });
    --impl_->blocked_producers;
    if (stop_token.stop_requested())
      return std::nullopt;
    if (impl_->lifecycle != CpuAsyncRuntimeLifecycle::Running)
      throw std::runtime_error("CPU execution runtime stopped while waiting "
                               "for producer capacity");
    slot = find_free_slot();
  }
  const auto index = static_cast<std::size_t>(slot - impl_->producers.begin());
  slot->generation = ++impl_->next_producer_generation;
  slot->identity = ++impl_->next_producer_identity;
  if (slot->generation == 0 || slot->identity == 0)
    throw std::overflow_error("CPU execution producer identity exhausted");
  slot->admitted_groups = 0;
  slot->occupied = true;
  ++impl_->producer_count;
  impl_->producer_high_water =
      std::max(impl_->producer_high_water, impl_->producer_count);
  return CpuExecutionProducer(this, index, slot->generation, slot->identity);
}

ExecutionRunnableSourceBinding
CpuAsyncExecutionRuntime::register_runnable_source(
    std::size_t blocking_capacity, ExecutionRunnableSourceCallbacks callbacks) {
  return register_runnable_source_impl(blocking_capacity, callbacks, false);
}

ExecutionRunnableSourceBinding
CpuAsyncExecutionRuntime::register_shared_runnable_source(
    std::size_t blocking_capacity, ExecutionRunnableSourceCallbacks callbacks) {
  return register_runnable_source_impl(blocking_capacity, callbacks, true);
}

// Bind one fixed source either to its legacy stable span or to the
// interchangeable Runnable pool with spare numerical progress capacity.
ExecutionRunnableSourceBinding
CpuAsyncExecutionRuntime::register_runnable_source_impl(
    std::size_t blocking_capacity, ExecutionRunnableSourceCallbacks callbacks,
    bool shared_pool) {
  if (!blocking_capacity || !callbacks.context || !callbacks.try_run_one)
    throw std::invalid_argument(
        "execution Runnable source configuration is invalid");

  std::lock_guard shutdown_lock(impl_->shutdown_mutex);
  std::unique_lock lock(impl_->mutex);
  if (impl_->lifecycle != CpuAsyncRuntimeLifecycle::Running)
    throw std::runtime_error(
        "execution Runnable source needs a running runtime");
  auto source = std::find_if(
      impl_->runnable_sources.begin(), impl_->runnable_sources.end(),
      [](const auto &candidate) { return !candidate.occupied; });
  if (source == impl_->runnable_sources.end())
    throw std::length_error("execution Runnable source capacity is occupied");
  const auto total_capacity =
      checked::try_add(impl_->blocking_runnable_capacity, blocking_capacity);
  if (!total_capacity)
    throw std::overflow_error("execution Runnable capacity overflows");
  const auto required_threads =
      checked::try_add(impl_->config.worker_count, total_capacity.value());
  if (!required_threads)
    throw std::overflow_error("execution Runnable worker capacity overflows");
  const auto total_shared_capacity = checked::try_add(
      impl_->shared_runnable_capacity,
      shared_pool ? blocking_capacity : std::size_t{0});
  if (!total_shared_capacity)
    throw std::overflow_error("execution shared Runnable capacity overflows");
  const auto index =
      static_cast<std::size_t>(source - impl_->runnable_sources.begin());
  const auto generation = ++impl_->next_runnable_source_generation;
  if (!generation)
    throw std::overflow_error("execution Runnable source identity exhausted");

  source->callbacks = callbacks;
  source->generation = generation;
  source->blocking_capacity = blocking_capacity;
  source->active_callbacks = 0;
  source->pending_notifications = 0;
  source->occupied = true;
  source->releasing = false;
  source->shared_pool = shared_pool;
  ++impl_->runnable_source_count;
  impl_->blocking_runnable_capacity = total_capacity.value();
  impl_->shared_runnable_capacity = total_shared_capacity.value();

  try {
    impl_->workers.reserve(required_threads.value());
    if (!shared_pool) {
      while (source->worker_capacity < blocking_capacity) {
        impl_->workers.emplace_back([state = impl_.get(), index] {
          state->runnable_source_worker_loop(index);
        });
        ++source->worker_capacity;
      }
    }
  } catch (...) {
    source->callbacks = {};
    source->blocking_capacity = 0;
    source->pending_notifications = 0;
    source->occupied = false;
    source->releasing = false;
    source->shared_pool = false;
    --impl_->runnable_source_count;
    impl_->blocking_runnable_capacity -= blocking_capacity;
    if (shared_pool)
      impl_->shared_runnable_capacity -= blocking_capacity;
    impl_->advance_work_generation();
    impl_->work_changed.notify_all();
    source->work_changed.notify_all();
    throw;
  }
  lock.unlock();
  return ExecutionRunnableSourceBinding(this, index, generation);
}

void CpuAsyncExecutionRuntime::reserve_shared_source_capacity(
    const ExecutionRunnableSourceBinding &binding, std::size_t capacity) {
  // O(worker capacity) if vector storage grows. Workers themselves are
  // created lazily by the existing dependency-wait owner.
  std::lock_guard lock(impl_->mutex);
  if (binding.runtime_ != this || binding.source_slot_ >= impl_->runnable_sources.size())
    throw std::logic_error("invalid shared Runnable source");
  auto &source = impl_->runnable_sources[binding.source_slot_];
  if (!source.occupied || source.releasing || !source.shared_pool ||
      source.generation != binding.source_generation_)
    throw std::logic_error("invalid shared Runnable source generation");
  if (capacity <= source.blocking_capacity)
    return;
  const auto extra = capacity - source.blocking_capacity;
  const auto total = checked::try_add(impl_->blocking_runnable_capacity, extra);
  if (!total)
    throw std::overflow_error("execution Runnable capacity overflows");
  const auto workers = checked::try_add(impl_->config.worker_count, total.value());
  if (!workers)
    throw std::overflow_error("execution Runnable worker capacity overflows");
  impl_->workers.reserve(workers.value());
  source.blocking_capacity = capacity;
  impl_->blocking_runnable_capacity = total.value();
  impl_->shared_runnable_capacity += extra;
  impl_->advance_work_generation();
  impl_->ensure_shared_spare_for_ready_work_locked();
  impl_->work_changed.notify_all();
}

void CpuAsyncExecutionRuntime::notify_runnable_source(
    ExecutionRunnableSourceBinding &source) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (source.runtime_ != this ||
      source.source_slot_ >= impl_->runnable_sources.size())
    process_fatal_invariant("execution Runnable source binding mismatch");
  auto &slot = impl_->runnable_sources[source.source_slot_];
  if (!slot.occupied || slot.releasing ||
      slot.generation != source.source_generation_)
    process_fatal_invariant("execution Runnable source generation mismatch");
  if (slot.pending_notifications == std::numeric_limits<std::size_t>::max())
    process_fatal_invariant(
        "execution Runnable notification capacity exhausted");
  ++slot.pending_notifications;
  impl_->advance_work_generation();
  if (slot.shared_pool)
    {
      impl_->ensure_shared_spare_for_ready_work_locked();
      // A parked spare must never be the sole recipient of a ready signal.
      if (impl_->shared_worker_capacity)
        impl_->work_changed.notify_all();
      else
        impl_->work_changed.notify_one();
    }
  else
    slot.work_changed.notify_one();
}

// The current shared worker is the only authority for declaring a lower-owner
// wait; no service or Vulkan owner needs to borrow the runtime itself.
bool CpuAsyncExecutionRuntime::begin_current_blocking_wait() noexcept {
  if (!current_async_cpu_runtime_worker ||
      !current_async_cpu_runtime_shared_worker)
    return false;
  auto &runtime = *static_cast<Impl *>(current_async_cpu_runtime_worker);
  std::lock_guard lock(runtime.mutex);
  return runtime.begin_declared_wait_locked();
}

// Returning workers finish their current callback; only future selection
// parks an excess spare after the last declared dependency has settled.
void CpuAsyncExecutionRuntime::end_current_blocking_wait() noexcept {
  if (!current_async_cpu_runtime_worker ||
      !current_async_cpu_runtime_shared_worker ||
      !current_async_cpu_runtime_blocking_depth)
    process_fatal_invariant("CPU runtime blocking-wait ownership mismatch");
  auto &runtime = *static_cast<Impl *>(current_async_cpu_runtime_worker);
  std::lock_guard lock(runtime.mutex);
  runtime.end_declared_wait_locked();
}

void CpuAsyncExecutionRuntime::release_runnable_source(
    ExecutionRunnableSourceBinding &source) noexcept {
  if (current_async_cpu_runtime_worker == impl_.get())
    process_fatal_invariant("execution Runnable source released by its worker");
  std::lock_guard shutdown_lock(impl_->shutdown_mutex);
  std::unique_lock lock(impl_->mutex);
  if (source.runtime_ != this ||
      source.source_slot_ >= impl_->runnable_sources.size())
    process_fatal_invariant("execution Runnable source release mismatch");
  auto &slot = impl_->runnable_sources[source.source_slot_];
  if (!slot.occupied || slot.releasing ||
      slot.generation != source.source_generation_)
    process_fatal_invariant(
        "execution Runnable source release generation mismatch");
  slot.releasing = true;
  impl_->advance_work_generation();
  if (slot.shared_pool)
    impl_->work_changed.notify_all();
  else
    slot.work_changed.notify_all();
  impl_->runnable_source_changed.wait(
      lock, [&] { return slot.active_callbacks == 0; });
  impl_->blocking_runnable_capacity -= slot.blocking_capacity;
  if (slot.shared_pool)
    impl_->shared_runnable_capacity -= slot.blocking_capacity;
  --impl_->runnable_source_count;
  slot.callbacks = {};
  slot.blocking_capacity = 0;
  slot.pending_notifications = 0;
  slot.occupied = false;
  slot.releasing = false;
  slot.shared_pool = false;
  slot.work_changed.notify_all();
  source.runtime_ = nullptr;
  source.source_slot_ = 0;
  source.source_generation_ = 0;
}

CpuAdmissionStatus CpuAsyncExecutionRuntime::try_admit_producer(
    CpuExecutionProducer &producer, CpuExecutionGroup &group) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->producer_valid(producer.producer_slot_,
                             producer.producer_generation_,
                             producer.producer_identity_))
    return CpuAdmissionStatus::Stopped;
  const auto status = impl_->admit_locked(group, producer.producer_slot_,
                                          producer.producer_generation_,
                                          producer.producer_identity_);
  if (status == CpuAdmissionStatus::Backpressured) {
    ++impl_->backpressured;
    ++impl_->rejected;
  }
  return status;
}

CpuAdmissionStatus
CpuAsyncExecutionRuntime::admit_producer(CpuExecutionProducer &producer,
                                         CpuExecutionGroup &group) noexcept {
  std::unique_lock lock(impl_->mutex);
  if (!impl_->producer_valid(producer.producer_slot_,
                             producer.producer_generation_,
                             producer.producer_identity_) ||
      impl_->lifecycle != CpuAsyncRuntimeLifecycle::Running)
    return CpuAdmissionStatus::Stopped;
  const auto initial = impl_->admit_locked(group, producer.producer_slot_,
                                           producer.producer_generation_,
                                           producer.producer_identity_);
  if (initial != CpuAdmissionStatus::Backpressured)
    return initial;
  {
    ++impl_->blocked_producers;
    ++impl_->admission_waits;
    impl_->wait_for_dependency_locked(impl_->capacity_changed, lock, [&] {
      return impl_->lifecycle != CpuAsyncRuntimeLifecycle::Running ||
             !impl_->producer_valid(producer.producer_slot_,
                                    producer.producer_generation_,
                                    producer.producer_identity_) ||
             impl_->has_current_capacity(group) ||
             impl_->duplicate(group.identity(), producer.producer_slot_,
                              producer.producer_generation_,
                              producer.producer_identity_) ||
             !group.is_pristine_for_async();
    });
    --impl_->blocked_producers;
  }
  if (!impl_->producer_valid(producer.producer_slot_,
                             producer.producer_generation_,
                             producer.producer_identity_))
    return CpuAdmissionStatus::Stopped;
  return impl_->admit_locked(group, producer.producer_slot_,
                             producer.producer_generation_,
                             producer.producer_identity_);
}

CpuCompletionTakeStatus
CpuAsyncExecutionRuntime::try_take_completion_for_producer(
    const CpuExecutionProducer &producer,
    CpuCompletionRecord &record) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->producer_valid(producer.producer_slot_,
                             producer.producer_generation_,
                             producer.producer_identity_))
    return CpuCompletionTakeStatus::Stopped;
  auto selected = impl_->completions.end();
  for (auto it = impl_->completions.begin(); it != impl_->completions.end();
       ++it) {
    if (!it->occupied || it->taken ||
        it->record.producer_identity() != producer.producer_identity_)
      continue;
    if (selected == impl_->completions.end() ||
        it->record.sequence() < selected->record.sequence())
      selected = it;
  }
  if (selected == impl_->completions.end())
    return impl_->lifecycle == CpuAsyncRuntimeLifecycle::Stopped
               ? CpuCompletionTakeStatus::Stopped
               : CpuCompletionTakeStatus::Empty;
  selected->taken = true;
  record = selected->record;
  return CpuCompletionTakeStatus::Taken;
}

CpuCompletionTakeStatus
CpuAsyncExecutionRuntime::wait_take_completion_for_producer(
    const CpuExecutionProducer &producer,
    CpuCompletionRecord &record) noexcept {
  std::unique_lock lock(impl_->mutex);
  if (!impl_->producer_valid(producer.producer_slot_,
                             producer.producer_generation_,
                             producer.producer_identity_))
    return CpuCompletionTakeStatus::Stopped;
  impl_->wait_for_dependency_locked(impl_->completion_changed, lock, [&] {
    return std::any_of(impl_->completions.begin(), impl_->completions.end(),
                       [&](const auto &slot) {
                         return slot.occupied && !slot.taken &&
                                slot.record.producer_identity() ==
                                    producer.producer_identity_;
                       }) ||
           impl_->lifecycle == CpuAsyncRuntimeLifecycle::Stopped ||
           !impl_->producer_valid(producer.producer_slot_,
                                  producer.producer_generation_,
                                  producer.producer_identity_);
  });
  lock.unlock();
  return try_take_completion_for_producer(producer, record);
}

CpuCompletionAckStatus CpuAsyncExecutionRuntime::acknowledge_for_producer(
    const CpuExecutionProducer &producer,
    const CpuCompletionRecord &record) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->producer_valid(producer.producer_slot_,
                             producer.producer_generation_,
                             producer.producer_identity_) ||
      record.runtime_identity() != impl_->runtime_identity ||
      record.producer_identity() != producer.producer_identity_) {
    ++impl_->wrong_producer_attempts;
    return CpuCompletionAckStatus::WrongProducer;
  }
  auto completion = std::find_if(
      impl_->completions.begin(), impl_->completions.end(),
      [&](const auto &slot) {
        return slot.occupied && slot.record.sequence() == record.sequence();
      });
  if (completion == impl_->completions.end())
    return CpuCompletionAckStatus::DuplicateOrUnknown;
  if (!completion->taken)
    return CpuCompletionAckStatus::DuplicateOrUnknown;
  if (completion->settling)
    return CpuCompletionAckStatus::SettlementClaimed;
  auto &group = impl_->groups[completion->group_slot];
  if (group.producer_slot != producer.producer_slot_ ||
      group.producer_generation != producer.producer_generation_ ||
      group.producer_identity != producer.producer_identity_) {
    ++impl_->wrong_producer_attempts;
    return CpuCompletionAckStatus::WrongProducer;
  }
  group.group = CpuExecutionGroup{};
  --impl_->producers[group.producer_slot].admitted_groups;
  group.occupied = false;
  group.identity = {};
  group.producer_slot = 0;
  group.producer_generation = 0;
  group.producer_identity = 0;
  completion->occupied = false;
  completion->taken = false;
  completion->settling = false;
  --impl_->completion_count;
  --impl_->completion_reserved;
  --impl_->terminal_unacknowledged;
  --impl_->admitted_groups;
  ++impl_->acknowledged;
  impl_->capacity_changed.notify_all();
  return CpuCompletionAckStatus::Acknowledged;
}

CpuCompletionSettlementResult
CpuAsyncExecutionRuntime::claim_completion_for_producer(
    const CpuExecutionProducer &producer, const CpuCompletionRecord &record,
    const CpuExecutionGroupInstance &group_instance) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->producer_valid(producer.producer_slot_,
                             producer.producer_generation_,
                             producer.producer_identity_) ||
      record.runtime_identity() != impl_->runtime_identity ||
      record.producer_identity() != producer.producer_identity_) {
    ++impl_->wrong_producer_attempts;
    return {CpuCompletionClaimStatus::WrongProducer, {}};
  }
  auto completion = std::find_if(
      impl_->completions.begin(), impl_->completions.end(),
      [&](const auto &slot) {
        return slot.occupied && slot.record.sequence() == record.sequence();
      });
  if (completion == impl_->completions.end())
    return {CpuCompletionClaimStatus::DuplicateOrUnknown, {}};
  if (!completion->taken)
    return {CpuCompletionClaimStatus::DuplicateOrUnknown, {}};
  if (completion->settling)
    return {CpuCompletionClaimStatus::AlreadyClaimed, {}};
  const auto &group = impl_->groups[completion->group_slot];
  if (group.producer_slot != producer.producer_slot_ ||
      group.producer_generation != producer.producer_generation_ ||
      group.producer_identity != producer.producer_identity_) {
    ++impl_->wrong_producer_attempts;
    return {CpuCompletionClaimStatus::WrongProducer, {}};
  }
  if (!group_instance.state_ || group.group.state_ != group_instance.state_)
    return {CpuCompletionClaimStatus::DuplicateOrUnknown, {}};
  completion->settling = true;
  const auto completion_index =
      static_cast<std::size_t>(completion - impl_->completions.begin());
  return {CpuCompletionClaimStatus::Claimed,
          CpuCompletionSettlementClaim(this, completion_index,
                                       completion->group_slot, group.generation,
                                       completion->record.sequence())};
}

void CpuAsyncExecutionRuntime::release_producer(
    CpuExecutionProducer &producer) noexcept {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->producer_valid(producer.producer_slot_,
                             producer.producer_generation_,
                             producer.producer_identity_)) {
    producer.runtime_ = nullptr;
    return;
  }
  auto &slot = impl_->producers[producer.producer_slot_];
  if (slot.admitted_groups != 0)
    ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
  slot.occupied = false;
  slot.identity = 0;
  --impl_->producer_count;
  producer.runtime_ = nullptr;
  impl_->capacity_changed.notify_all();
}

CpuShutdownStatus CpuAsyncExecutionRuntime::shutdown() noexcept {
  if (current_async_cpu_runtime_worker == impl_.get())
    return CpuShutdownStatus::WorkerThreadCallRejected;

  std::lock_guard shutdown_lock(impl_->shutdown_mutex);
  {
    std::lock_guard lock(impl_->mutex);
    if (impl_->lifecycle == CpuAsyncRuntimeLifecycle::Stopped)
      return CpuShutdownStatus::Complete;
    // Registered sources own callbacks that may still require this runtime.
    // Require their enclosing services to drain and unregister before the
    // common worker pool is stopped.
    if (impl_->runnable_source_count != 0)
      return CpuShutdownStatus::ProducerReleaseRequired;
    if (impl_->lifecycle == CpuAsyncRuntimeLifecycle::Running) {
      impl_->lifecycle = CpuAsyncRuntimeLifecycle::Stopping;
    }
    impl_->work_changed.notify_all();
    for (auto &source : impl_->runnable_sources)
      source.work_changed.notify_all();
    impl_->capacity_changed.notify_all();
  }
  for (auto &worker : impl_->workers) {
    if (worker.joinable())
      worker.join();
  }
  std::lock_guard lock(impl_->mutex);
  for (std::size_t i = 0; i < impl_->groups.size(); ++i)
    impl_->publish_completion_if_ready(i);
  if (impl_->admitted_groups != 0)
    return CpuShutdownStatus::CompletionAcknowledgementRequired;
  if (impl_->producer_count != 0)
    return CpuShutdownStatus::ProducerReleaseRequired;
  impl_->lifecycle = CpuAsyncRuntimeLifecycle::Stopped;
  impl_->completion_changed.notify_all();
  return CpuShutdownStatus::Complete;
}

CpuAsyncExecutionRuntimeSnapshot
CpuAsyncExecutionRuntime::snapshot() const noexcept {
  // O(C) completion inventory plus scalar metadata while the runtime lock is
  // held, with C fixed by mailbox capacity. Only the controlled test gate can
  // wait inside the lock.
  std::unique_lock lock(impl_->mutex);
  if (impl_->test_hold_snapshot.exchange(false, std::memory_order_acquire)) {
    std::unique_lock test_lock(impl_->test_snapshot_mutex);
    impl_->test_snapshot_entered = true;
    impl_->test_snapshot_condition.notify_all();
    impl_->test_snapshot_condition.wait(
        test_lock, [&] { return impl_->test_snapshot_released; });
  }
  return snapshot_locked();
}

std::optional<CpuAsyncExecutionRuntimeSnapshot>
CpuAsyncExecutionRuntime::try_snapshot() const noexcept {
  // The O(C) snapshot work is shared with the ordinary read. This path skips
  // the test gate and never waits to acquire the runtime mutex.
  std::unique_lock lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock())
    return std::nullopt;
  return snapshot_locked();
}

CpuAsyncExecutionRuntimeSnapshot
CpuAsyncExecutionRuntime::snapshot_locked() const noexcept {
  CpuAsyncExecutionRuntimeSnapshot result;
  result.runtime_identity = impl_->runtime_identity;
  result.lifecycle = impl_->lifecycle;
  result.worker_count = impl_->config.worker_count;
  result.live_workers = impl_->live_workers;
  result.active_workers = impl_->active_workers;
  result.active_workers_high_water = impl_->active_workers_high_water;
  result.executor_threads = impl_->workers.size();
  result.runnable_sources = impl_->runnable_source_count;
  result.runnable_source_capacity = impl_->runnable_sources.size();
  result.blocking_runnable_capacity = impl_->blocking_runnable_capacity;
  result.max_admitted_groups = impl_->config.max_admitted_groups;
  result.admitted_groups = impl_->admitted_groups;
  result.external_current = impl_->external.size();
  result.external_capacity = impl_->config.external_queue_capacity;
  result.external_high_water = impl_->external_high_water;
  result.internal_reserved = impl_->internal_reserved;
  result.internal_current = impl_->internal.size();
  result.internal_capacity = impl_->config.internal_queue_capacity;
  result.internal_high_water = impl_->internal_high_water;
  result.completion_reserved = impl_->completion_reserved;
  result.completion_current = impl_->completion_count;
  result.completion_capacity = impl_->config.completion_mailbox_capacity;
  result.completion_high_water = impl_->completion_high_water;
  for (const auto &completion : impl_->completions) {
    if (completion.occupied && completion.taken)
      ++result.completion_taken;
    if (completion.occupied && completion.settling)
      ++result.completion_settlement_claimed;
  }
  result.running_runnables = impl_->running_runnables;
  result.terminal_unacknowledged_groups = impl_->terminal_unacknowledged;
  result.blocked_producers = impl_->blocked_producers;
  result.producer_capacity = impl_->config.max_producers;
  result.producer_current = impl_->producer_count;
  result.producer_high_water = impl_->producer_high_water;
  result.current_internal_burst = impl_->current_internal_burst;
  result.internal_burst_limit = impl_->config.internal_burst_limit;
  result.external_selections = impl_->external_selections;
  result.internal_selections = impl_->internal_selections;
  result.forced_external_selections = impl_->forced_external_selections;
  result.admitted = impl_->admitted;
  result.rejected = impl_->rejected;
  result.backpressured = impl_->backpressured;
  result.capacity_rejected = impl_->capacity_rejected;
  result.admission_waits = impl_->admission_waits;
  result.completed = impl_->completed;
  result.acknowledged = impl_->acknowledged;
  result.wrong_producer_attempts = impl_->wrong_producer_attempts;
  return result;
}

void CpuAsyncExecutionRuntime::test_only_hold_next_snapshot(
    bool hold) noexcept {
  std::lock_guard lock(impl_->test_snapshot_mutex);
  if (hold) {
    impl_->test_snapshot_entered = false;
    impl_->test_snapshot_released = false;
    impl_->test_hold_snapshot.store(true, std::memory_order_release);
  } else {
    impl_->test_hold_snapshot.store(false, std::memory_order_release);
    impl_->test_snapshot_released = true;
    impl_->test_snapshot_condition.notify_all();
  }
}

bool CpuAsyncExecutionRuntime::test_only_wait_inside_snapshot() noexcept {
  std::unique_lock lock(impl_->test_snapshot_mutex);
  impl_->test_snapshot_condition.wait(
      lock, [&] { return impl_->test_snapshot_entered; });
  return true;
}

void CpuAsyncExecutionRuntime::test_only_hold_group_runnable(
    CpuExecutionGroupIdentity group) noexcept {
  if (!group.value)
    ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
  std::lock_guard lock(impl_->mutex);
  if (impl_->test_hold_group || impl_->test_group_blocked)
    ::vulformer::process_fatal_invariant("cpu execution runtime invariant");
  impl_->test_hold_group = group;
  impl_->test_group_released = false;
}

bool CpuAsyncExecutionRuntime::test_only_wait_group_runnable_blocked() noexcept {
  std::unique_lock lock(impl_->mutex);
  impl_->test_group_condition.wait(
      lock, [&] { return impl_->test_group_blocked; });
  return true;
}

void CpuAsyncExecutionRuntime::test_only_release_group_runnable() noexcept {
  std::lock_guard lock(impl_->mutex);
  impl_->test_hold_group.reset();
  impl_->test_group_blocked = false;
  impl_->test_group_released = true;
  impl_->test_group_condition.notify_all();
}

} // namespace vulformer
