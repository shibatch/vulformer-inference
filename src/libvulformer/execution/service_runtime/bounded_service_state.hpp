#pragma once

#include "core/process_fatal.hpp"
#include "execution/observability/service_execution_activity.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "execution/service_runtime/bounded_service_coordinator.hpp"
#include "execution/service_runtime/bounded_service_mailbox.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include "core/source_location.hpp"
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

// Test hooks borrow the fixture's context. Installation closes the old
// publication and waits for pinned callbacks before returning the context
// to the test. The disabled production path is one relaxed load.
template <class... Arguments> class BoundedServiceTestObserver {
public:
  using Hook = void (*)(void *, Arguments...) noexcept;

  bool enabled() const noexcept {
    return (readers_.load(std::memory_order_relaxed) & closed) == 0;
  }

  void set(void *context, Hook hook) noexcept {
    if (bool(context) != bool(hook))
      process_fatal_invariant("service test observer hook requires its context");
    // Fixture controllers may replace an observer while it is executing.
    // Serialize replacements only. Readers never acquire this writer flag.
    while (updating_.test_and_set(std::memory_order_acquire))
      updating_.wait(true, std::memory_order_relaxed);
    auto state = readers_.fetch_or(closed, std::memory_order_acq_rel) | closed;
    while (state != closed) {
      readers_.wait(state, std::memory_order_acquire);
      state = readers_.load(std::memory_order_acquire);
    }
    context_ = context;
    hook_ = hook;
    if (hook)
      readers_.store(0, std::memory_order_release);
    updating_.clear(std::memory_order_release);
    updating_.notify_one();
  }

  void notify(Arguments... arguments) const noexcept {
    auto state = readers_.load(std::memory_order_relaxed);
    while (!(state & closed)) {
      if (state == closed - 1)
        process_fatal_invariant("service test observer reader count overflow");
      if (!readers_.compare_exchange_weak(
              state, state + 1, std::memory_order_acquire,
              std::memory_order_relaxed))
        continue;
      hook_(context_, arguments...);
      if (readers_.fetch_sub(1, std::memory_order_acq_rel) == closed + 1)
        readers_.notify_all();
      return;
    }
  }

private:
  static constexpr std::uint32_t closed = std::uint32_t{1} << 31;
  mutable std::atomic<std::uint32_t> readers_{closed};
  std::atomic_flag updating_;
  void *context_ = nullptr;
  Hook hook_ = nullptr;
};

using BoundedServiceTerminalPublicationTestHook = void (*)(void *) noexcept;

// E07 owns the bounded whole-batch validation/delivery handoff. Its entries
// retain E02 targets across coordinator acknowledgements; only the final
// service commit may publish scheduler, KV, sampling or terminal state.
class BoundedServiceValidatedDeliveryBatch {
public:
  using TestMemberDeliveryObserver = void (*)(void *, std::size_t) noexcept;

  void reserve(std::size_t capacity) { outcomes_.reserve(capacity); }
  // Reject an oversized or duplicate-target batch before any coordinator
  // ingress state is observed or E02 runtime is resumed.
  template <class Member, class Target>
  void preflight_unique(std::span<const Member> members,
                        Target target) const noexcept {
    if (members.empty() || members.size() > outcomes_.capacity())
      process_fatal_invariant("E07 delivery preflight capacity");
    for (std::size_t index = 0; index < members.size(); ++index)
      for (std::size_t prior = 0; prior < index; ++prior)
        if (target(members[index]) == target(members[prior]))
          process_fatal_invariant("E07 duplicate delivery target");
  }
  void clear() noexcept {
    outcomes_.clear();
    phase_ = Phase::Empty;
  }
  void bind(ModelExecutionRequestRuntimeController &runtime,
            ModelExecutionRequestId request, ModelExecutionUnitIdentity unit,
            ModelOperationIdentity operation, bool skip_cancelled) noexcept {
    if (phase_ == Phase::Delivered ||
        outcomes_.size() == outcomes_.capacity())
      process_fatal_invariant("E07 delivery binding capacity");
    for (const auto &existing : outcomes_)
      if (existing.runtime == &runtime)
        process_fatal_invariant("E07 duplicate delivery runtime");
    outcomes_.push_back(ModelExecutionUnitDelivery::bind(
        runtime, request, unit, operation, skip_cancelled));
    phase_ = Phase::Bound;
  }
  template <SupportedModelOperationResult Result>
  void deliver(std::span<Result> results, void *test_context = nullptr,
               TestMemberDeliveryObserver test_observer = nullptr) noexcept {
    if (phase_ != Phase::Bound || outcomes_.empty() ||
        results.size() != outcomes_.size())
      process_fatal_invariant("E07 delivery batch cardinality");
    for (std::size_t index = 0; index < outcomes_.size(); ++index) {
      outcomes_[index].deliver(std::move(results[index]));
      // This test-only observation follows the actual E02 continuation and
      // stays in the same shared handoff for immediate and deferred batches.
      if (test_observer)
        test_observer(test_context, index);
    }
    phase_ = Phase::Delivered;
  }
  ModelExecutionUnitDelivery &outcome(std::size_t index) noexcept {
    if (phase_ != Phase::Delivered || index >= outcomes_.size())
      process_fatal_invariant("E07 delivery outcome authority");
    return outcomes_[index];
  }
  std::size_t size() const noexcept { return outcomes_.size(); }

private:
  enum class Phase { Empty, Bound, Delivered };
  std::vector<ModelExecutionUnitDelivery> outcomes_;
  Phase phase_ = Phase::Empty;
};

// Select whether deferred work must first satisfy the cohort fast-path policy
// or may use the independently ready retained-tail progress path.
enum class BoundedServiceDeferredEligibility {
  CohortFastPathOnly,
  IndependentlyReadyTail,
};

// Resolve one callback's resume lifetime. Only a generation published after
// the callback claim can suppress that callback's prospective pause, while
// every settled callback consumes the latest generation for the next claim.
struct BoundedServiceProgressResumeSettlement {
  std::uint64_t consumed_generation = 0;
  bool resumed_during_callback = false;
};

inline BoundedServiceProgressResumeSettlement
settle_bounded_service_progress_resume(
    std::uint64_t generation_at_claim,
    std::uint64_t generation_at_settlement) noexcept {
  if (generation_at_settlement < generation_at_claim)
    process_fatal_invariant("bounded service progress resume generation");
  return {generation_at_settlement,
          generation_at_settlement != generation_at_claim};
}

// Retain a caller-owned synchronous response until the coordinator completes
// the supplied no-throw trampoline; the coordinator never waits on the caller.
struct BoundedServiceSynchronousCall {
  using Action = void (*)(void *);

  Action action = nullptr;
  void *context = nullptr;
  std::mutex mutex;
  std::condition_variable condition;
  std::exception_ptr failure;
  bool completed = false;

  static void execute(void *opaque) noexcept {
    auto &call = *static_cast<BoundedServiceSynchronousCall *>(opaque);
    try {
      call.action(call.context);
    } catch (...) {
      call.failure = std::current_exception();
    }
    {
      std::lock_guard lock(call.mutex);
      call.completed = true;
      // Notify while retaining the caller-owned mutex. A waiter cannot destroy
      // this stack object until execute() has completed its final access to the
      // condition variable and released the same mutex.
      call.condition.notify_all();
    }
  }

  void wait() {
    std::unique_lock lock(mutex);
    const auto ready = [&] { return completed; };
    CpuAsyncExecutionRuntime::blocking_wait_current(
        ready, [&] { condition.wait(lock, ready); });
    if (failure)
      std::rethrow_exception(failure);
  }
};

// One atomic state is the public cancel/terminal linearization authority for
// a preallocated request slot. Coordinator-only fields remain non-atomic.
struct BoundedServiceRequestControlCell {
  enum class IngressState : std::uint8_t {
    Free,
    Live,
    CancellationRequested,
    Terminal,
  };

  std::atomic<std::uint64_t> request_id{0};
  std::atomic<std::uint64_t> request_epoch{0};
  std::atomic<std::uint64_t> resume_generation{0};
  std::atomic<IngressState> ingress{IngressState::Free};
  std::atomic<std::uint64_t> forwarding_completed_generation{0};
  bool forwarding_result = false;
  std::atomic_bool execution_finished{true};

  // Inspect the ingress linearization point without changing coordinator
  // state, so whole-batch preflight cannot partially observe a cancellation.
  bool cancellation_visible() const noexcept {
    const auto state = ingress.load(std::memory_order_acquire);
    if (state == IngressState::CancellationRequested)
      return true;
    if (state != IngressState::Live && state != IngressState::Terminal)
      process_fatal_invariant("E07 invalid request ingress during preflight");
    return false;
  }
};

// A typed terminal cell is allocated before request publication and remains
// valid independently of the coordinator and service object lifetime. Multiple
// settled worker scopes may still be retiring resources for one generation;
// the result remains private until every such scope has finished.
template <class Handle, class Result> struct BoundedServiceTerminalCell {
  std::mutex mutex;
  std::condition_variable condition;
  Handle handle;
  std::optional<Result> result;
  bool reserved = false;
  bool ready = false;
  std::size_t pending_cleanups = 0;
};

// Retain one immutable callback together with its registry generation.
template <class Signature> struct BoundedServiceCallbackOwner;

template <class Return, class... Arguments>
struct BoundedServiceCallbackOwner<Return(Arguments...)> {
  std::function<Return(Arguments...)> callback;
  std::uint64_t generation = 0;
};

// Publish immutable callback generations without requiring libstdc++12.
// Keep the native C++20 type where available; older standard libraries use
// shared_ptr's atomic operations with the same acquire/release ownership.
#if defined(__cpp_lib_atomic_shared_ptr) && __cpp_lib_atomic_shared_ptr >= 201711L
template <class Owner>
using BoundedServiceCallbackPublication =
    std::atomic<std::shared_ptr<const Owner>>;
#else
template <class Owner> class BoundedServiceCallbackPublication {
public:
  BoundedServiceCallbackPublication() noexcept = default;
  BoundedServiceCallbackPublication(const BoundedServiceCallbackPublication &) =
      delete;
  BoundedServiceCallbackPublication &
  operator=(const BoundedServiceCallbackPublication &) = delete;

  // A snapshot pins its exact callback even after the registry is replaced.
  std::shared_ptr<const Owner> load(std::memory_order order) const noexcept {
    return std::atomic_load_explicit(&owner_, order);
  }

  void store(std::shared_ptr<const Owner> owner,
             std::memory_order order) noexcept {
    std::atomic_store_explicit(&owner_, std::move(owner), order);
  }

private:
  // Every live access is atomic; destruction follows the existing drain.
  std::shared_ptr<const Owner> owner_;
};
#endif

// Choose one compatible provider-continuation unit from preallocated
// candidates. A partial origin is resumed only when a complete round, exact
// capacity fill, or cross-round tail guarantees bounded forward progress.
template <class Candidate>
std::optional<std::size_t> select_bounded_service_deferred_unit(
    std::span<const Candidate> candidates, std::size_t max_members,
    std::size_t max_rows,
    BoundedServiceDeferredEligibility eligibility =
        BoundedServiceDeferredEligibility::CohortFastPathOnly) noexcept {
  if (!max_members || !max_rows)
    return std::nullopt;
  for (std::size_t seed = 0; seed < candidates.size(); ++seed) {
    const auto unit = candidates[seed].unit;
    if (std::any_of(candidates.begin(), candidates.begin() + seed,
                    [&](const auto &prior) { return prior.unit == unit; }))
      continue;
    std::size_t ready_members = 0;
    std::size_t ready_rows = 0;
    std::size_t compatible_rounds = 0;
    std::size_t ready_rounds = 0;
    bool complete_round = false;
    for (std::size_t round_seed = 0; round_seed < candidates.size();
         ++round_seed) {
      const auto round = candidates[round_seed].round;
      if (candidates[round_seed].unit != unit ||
          std::any_of(candidates.begin(), candidates.begin() + round_seed,
                      [&](const auto &prior) {
                        return prior.unit == unit && prior.round == round;
                      }))
        continue;
      bool has_ready = false;
      bool all_ready = true;
      for (const auto &candidate : candidates) {
        if (candidate.unit != unit || candidate.round != round)
          continue;
        if (!candidate.rows || candidate.rows > max_rows)
          return std::nullopt;
        if (!candidate.ready) {
          all_ready = false;
          continue;
        }
        has_ready = true;
        if (ready_members < max_members &&
            candidate.rows <= max_rows - ready_rows) {
          ++ready_members;
          ready_rows += candidate.rows;
        }
      }
      ++compatible_rounds;
      if (has_ready)
        ++ready_rounds;
      complete_round |= all_ready;
    }
    const bool capacity_full =
        ready_members == max_members || ready_rows == max_rows;
    const bool cross_round_tail =
        compatible_rounds > 1 && ready_rounds == compatible_rounds;
    if (ready_members && (complete_round || capacity_full || cross_round_tail))
      return unit;
  }
  if (eligibility ==
      BoundedServiceDeferredEligibility::IndependentlyReadyTail) {
    const auto ready = std::find_if(
        candidates.begin(), candidates.end(), [&](const auto &candidate) {
          return candidate.ready && candidate.rows &&
                 candidate.rows <= max_rows;
        });
    if (ready != candidates.end())
      return ready->unit;
  }
  return std::nullopt;
}

// Mark the ordered prefix of one retained origin that fits the remaining
// numerical claim. The caller must detach exactly the marked members.
template <class Candidate, class Available>
bool select_ready_bounded_service_deferred_prefix(
    std::span<Candidate> candidates, std::uint64_t round, std::size_t unit,
    std::size_t max_members, std::size_t max_rows,
    std::size_t &selected_members, std::size_t &selected_rows,
    Available available) noexcept {
  if (!round || !max_members || !max_rows || selected_members > max_members ||
      selected_rows > max_rows)
    return false;
  const auto initial_members = selected_members;
  for (auto &candidate : candidates) {
    if (candidate.round != round || candidate.unit != unit)
      continue;
    candidate.selected = false;
    if (!candidate.rows || candidate.rows > max_rows)
      return false;
    if (!candidate.ready || !available(candidate))
      continue;
    if (selected_members == max_members ||
        candidate.rows > max_rows - selected_rows)
      break;
    candidate.selected = true;
    ++selected_members;
    selected_rows += candidate.rows;
  }
  return selected_members != initial_members;
}

template <class Candidate>
bool select_ready_bounded_service_deferred_prefix(
    std::span<Candidate> candidates, std::uint64_t round, std::size_t unit,
    std::size_t max_members, std::size_t max_rows,
    std::size_t &selected_members, std::size_t &selected_rows) noexcept {
  return select_ready_bounded_service_deferred_prefix(
      candidates, round, unit, max_members, max_rows, selected_members,
      selected_rows, [](const Candidate &) noexcept { return true; });
}

template <class Candidate>
bool is_bounded_service_deferred_member_selected(
    std::span<const Candidate> candidates, std::uint64_t round,
    std::size_t member) noexcept {
  const auto candidate = std::find_if(
      candidates.begin(), candidates.end(), [&](const auto &value) {
        return value.round == round && value.member == member;
      });
  return candidate != candidates.end() && candidate->selected;
}

// Reserves the ready subset of one provider-origin round after the canonical
// selector has established saturated, complete-round, or bounded-tail progress.
template <class Candidate, class Available>
bool reserve_ready_bounded_service_deferred_round(
    std::span<const Candidate> candidates, std::uint64_t round,
    std::size_t unit, std::size_t max_members, std::size_t max_rows,
    std::size_t &selected_members, std::size_t &selected_rows,
    Available available) noexcept {
  if (!round || !max_members || !max_rows || selected_members > max_members ||
      selected_rows > max_rows)
    return false;
  std::size_t members = 0;
  std::size_t rows = 0;
  for (const auto &candidate : candidates) {
    if (candidate.round != round || candidate.unit != unit)
      continue;
    if (!candidate.rows || candidate.rows > max_rows)
      return false;
    if (!candidate.ready || !available(candidate))
      continue;
    if (candidate.rows > max_rows - rows)
      return false;
    ++members;
    rows += candidate.rows;
  }
  if (!members || members > max_members - selected_members ||
      rows > max_rows - selected_rows)
    return false;
  selected_members += members;
  selected_rows += rows;
  return true;
}

// Owns fixed retained-origin banks and issues exact move-only member leases.
// The caller serializes metadata mutations; the coordinator remains the
// decision authority. Acquisition/settlement never allocate, and the origin
// remains present until its last lease settles.
template <class Origin> class BoundedServiceRetainedMemberOwner {
private:
  enum class MemberState : std::uint8_t { Available, Leased, Settled };
  struct Slot {
    std::optional<Origin> origin;
    std::vector<MemberState> members;
    std::uint64_t identity = 0;
    std::size_t unsettled = 0;
  };

public:
  class MemberLease {
  public:
    MemberLease() = default;
    MemberLease(const MemberLease &) = delete;
    MemberLease &operator=(const MemberLease &) = delete;
    MemberLease(MemberLease &&other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          slot_(std::exchange(other.slot_, invalid_index())),
          member_(std::exchange(other.member_, invalid_index())),
          identity_(std::exchange(other.identity_, 0)) {}
    MemberLease &operator=(MemberLease &&other) noexcept {
      if (this == &other)
        return *this;
      if (owner_)
        invariant_fault();
      owner_ = std::exchange(other.owner_, nullptr);
      slot_ = std::exchange(other.slot_, invalid_index());
      member_ = std::exchange(other.member_, invalid_index());
      identity_ = std::exchange(other.identity_, 0);
      return *this;
    }
    ~MemberLease() {
      if (owner_)
        invariant_fault();
    }

    std::uint64_t origin_identity() const noexcept { return identity_; }
    std::size_t member_index() const noexcept { return member_; }
    explicit operator bool() const noexcept { return owner_ != nullptr; }

  private:
    friend class BoundedServiceRetainedMemberOwner;
    MemberLease(BoundedServiceRetainedMemberOwner &owner, std::size_t slot,
                std::size_t member, std::uint64_t identity) noexcept
        : owner_(&owner), slot_(slot), member_(member), identity_(identity) {}
    static constexpr std::size_t invalid_index() noexcept {
      return static_cast<std::size_t>(-1);
    }
    [[noreturn]] static void
    invariant_fault(const vulformer::SourceLocation location =
                        vulformer::SourceLocation::current()) noexcept {
      process_fatal_invariant("bounded retained-member lease", location);
    }
    BoundedServiceRetainedMemberOwner *owner_ = nullptr;
    std::size_t slot_ = invalid_index();
    std::size_t member_ = invalid_index();
    std::uint64_t identity_ = 0;
  };

  BoundedServiceRetainedMemberOwner(std::size_t origin_capacity,
                                    std::size_t member_capacity)
      : slots_(origin_capacity), free_(origin_capacity) {
    if (!origin_capacity || !member_capacity)
      throw std::invalid_argument(
          "bounded retained-member owner capacity is zero");
    for (std::size_t index = 0; index < origin_capacity; ++index) {
      slots_[index].members.resize(member_capacity, MemberState::Settled);
      free_.push_authorized(index);
    }
  }
  ~BoundedServiceRetainedMemberOwner() noexcept {
    if (live_ || free_.size() != slots_.size())
      invariant_fault();
  }
  BoundedServiceRetainedMemberOwner(const BoundedServiceRetainedMemberOwner &) =
      delete;
  BoundedServiceRetainedMemberOwner &
  operator=(const BoundedServiceRetainedMemberOwner &) = delete;

  std::size_t capacity() const noexcept { return slots_.size(); }
  std::size_t size() const noexcept { return live_; }
  bool empty() const noexcept { return live_ == 0; }

  // Coordinator-only growth preserves flat lease indices/identities. Prepare
  // all new member storage before publishing any free origin. O(C + A*M)
  // metadata for C total slots, A added origins and M members; no GPU wait.
  // Borrowed Origin references must not span this coordinator operation.
  void reserve(std::size_t capacity) {
    if (capacity <= slots_.size())
      return;
    std::vector<Slot> added(capacity - slots_.size());
    const auto members = slots_.front().members.size();
    for (auto &slot : added)
      slot.members.resize(members, MemberState::Settled);
    free_.reserve(capacity);
    slots_.reserve(capacity);
    for (auto &slot : added) {
      const auto index = slots_.size();
      slots_.push_back(std::move(slot));
      free_.push_authorized(index);
    }
  }

  // Retain a fully validated origin in preallocated storage.
  void retain(std::uint64_t identity, std::size_t member_count,
              Origin origin) noexcept {
    if (!identity || !member_count || contains(identity))
      invariant_fault();
    install(identity, member_count, std::move(origin), MemberState::Available);
    last_identity_ = std::max(last_identity_, identity);
  }

  // A prepared physical group already selects all its members. Install their
  // leases together, without an identity search per member or allocation.
  // The opaque invocation generation is independent of logical cohort serials.
  // O(M + R) metadata for M selected members and R reserved member cells
  // under the caller's serialized boundary; no allocation, nested lock or wait.
  void retain_leased(Origin origin, std::span<MemberLease> members) noexcept {
    if (members.empty() ||
        last_identity_ == std::numeric_limits<std::uint64_t>::max() ||
        std::any_of(members.begin(), members.end(),
                    [](const auto &member) { return bool(member); }))
      invariant_fault();
    const auto identity = ++last_identity_;
    const auto slot = install(identity, members.size(), std::move(origin),
                              MemberState::Leased);
    for (std::size_t member = 0; member < members.size(); ++member)
      members[member] = MemberLease(*this, slot, member, identity);
  }

  template <class Function> void for_each(Function &&function) noexcept {
    for (auto &slot : slots_)
      if (slot.origin)
        function(slot.identity, *slot.origin);
  }
  template <class Function> void for_each(Function &&function) const noexcept {
    for (const auto &slot : slots_)
      if (slot.origin)
        function(slot.identity, *slot.origin);
  }
  // Visit origin state without a second identity lookup while caller policy
  // validates or selects retained members under its logical-writer boundary.
  template <class Function>
  void for_each_with_unsettled(Function &&function) noexcept {
    for (auto &slot : slots_)
      if (slot.origin)
        function(slot.identity, *slot.origin, slot.unsettled);
  }
  template <class Function>
  void for_each_with_unsettled(Function &&function) const noexcept {
    for (const auto &slot : slots_)
      if (slot.origin)
        function(slot.identity, *slot.origin, slot.unsettled);
  }

  std::optional<MemberLease> try_acquire(std::uint64_t identity,
                                         std::size_t member) noexcept {
    const auto slot_index = find(identity);
    if (!slot_index)
      return std::nullopt;
    auto &slot = slots_[*slot_index];
    if (member >= slot.members.size() ||
        slot.members[member] != MemberState::Available)
      return std::nullopt;
    slot.members[member] = MemberState::Leased;
    return MemberLease(*this, *slot_index, member, identity);
  }

  Origin &origin(const MemberLease &lease) noexcept {
    return checked_slot(lease).origin.value();
  }
  const Origin &origin(const MemberLease &lease) const noexcept {
    return checked_slot(lease).origin.value();
  }

  // The caller restored this member's original route and submission. The
  // lease has not run and must remain available in the same origin generation.
  void return_unsubmitted(MemberLease lease) noexcept {
    auto &slot = checked_slot(lease);
    if (slot.members[lease.member_] != MemberState::Leased || !slot.unsettled)
      invariant_fault();
    slot.members[lease.member_] = MemberState::Available;
    lease.owner_ = nullptr;
  }

  // Settle one exact member. The final settlement returns the retained origin
  // so its caller can publish observation and release the physical bank.
  std::optional<Origin> settle(MemberLease lease) noexcept {
    auto &slot = checked_slot(lease);
    if (slot.members[lease.member_] != MemberState::Leased || !slot.unsettled)
      invariant_fault();
    slot.members[lease.member_] = MemberState::Settled;
    --slot.unsettled;
    lease.owner_ = nullptr;
    if (slot.unsettled)
      return std::nullopt;
    auto origin = std::move(slot.origin);
    slot.origin.reset();
    slot.identity = 0;
    const auto slot_index = lease.slot_;
    lease.slot_ = MemberLease::invalid_index();
    lease.member_ = MemberLease::invalid_index();
    lease.identity_ = 0;
    --live_;
    free_.push_authorized(slot_index);
    return origin;
  }

private:
  std::size_t install(std::uint64_t identity, std::size_t member_count,
                      Origin origin, MemberState state) noexcept {
    const auto slot_index = free_.try_pop();
    if (!slot_index)
      invariant_fault();
    auto &slot = slots_[*slot_index];
    if (slot.origin || member_count > slot.members.size())
      invariant_fault();
    slot.origin.emplace(std::move(origin));
    slot.identity = identity;
    slot.unsettled = member_count;
    std::fill(slot.members.begin(), slot.members.end(), MemberState::Settled);
    std::fill_n(slot.members.begin(), member_count, state);
    ++live_;
    return *slot_index;
  }

  bool contains(std::uint64_t identity) const noexcept {
    return find(identity).has_value();
  }
  std::optional<std::size_t> find(std::uint64_t identity) const noexcept {
    for (std::size_t index = 0; index < slots_.size(); ++index)
      if (slots_[index].origin && slots_[index].identity == identity)
        return index;
    return std::nullopt;
  }
  Slot &checked_slot(const MemberLease &lease) noexcept {
    if (lease.owner_ != this || lease.slot_ >= slots_.size())
      invariant_fault();
    auto &slot = slots_[lease.slot_];
    if (!slot.origin || slot.identity != lease.identity_ ||
        lease.member_ >= slot.members.size())
      invariant_fault();
    return slot;
  }
  const Slot &checked_slot(const MemberLease &lease) const noexcept {
    if (lease.owner_ != this || lease.slot_ >= slots_.size())
      invariant_fault();
    const auto &slot = slots_[lease.slot_];
    if (!slot.origin || slot.identity != lease.identity_ ||
        lease.member_ >= slot.members.size())
      invariant_fault();
    return slot;
  }
  [[noreturn]] static void
  invariant_fault(const vulformer::SourceLocation location =
                      vulformer::SourceLocation::current()) noexcept {
    process_fatal_invariant("bounded retained-member owner", location);
  }

  std::vector<Slot> slots_;
  BoundedServiceIndexRing free_;
  std::size_t live_ = 0;
  std::uint64_t last_identity_ = 0;
};

// Reserves every ready candidate when the caller has no separately armed
// subset to exclude from the current capacity claim.
template <class Candidate>
bool reserve_ready_bounded_service_deferred_round(
    std::span<const Candidate> candidates, std::uint64_t round,
    std::size_t unit, std::size_t max_members, std::size_t max_rows,
    std::size_t &selected_members, std::size_t &selected_rows) noexcept {
  return reserve_ready_bounded_service_deferred_round(
      candidates, round, unit, max_members, max_rows, selected_members,
      selected_rows, [](const Candidate &) noexcept { return true; });
}

// A request-indexed ready set coalesces repeated wakes without scanning the
// active request map. Only the coordinator may access this object.
class BoundedServiceCoordinatorReadySet {
public:
  explicit BoundedServiceCoordinatorReadySet(std::size_t capacity)
      : ready_(capacity), armed_(capacity), generations_(capacity) {
    if (!capacity)
      throw std::invalid_argument(
          "bounded service coordinator-ready capacity is zero");
  }

  void reserve(std::size_t capacity) {
    if (capacity <= armed_.size())
      return;
    // Coordinator-only growth preserves pending wake order and generations.
    // Reserve both arrays before publishing any additional indices.
    armed_.reserve(capacity);
    generations_.reserve(capacity);
    ready_.reserve(capacity);
    armed_.resize(capacity);
    generations_.resize(capacity);
  }

  std::size_t capacity() const noexcept { return armed_.size(); }
  std::size_t size() const noexcept { return ready_.size(); }
  bool empty() const noexcept { return ready_.empty(); }

  std::uint64_t arm_new(std::size_t index) noexcept {
    validate_index(index);
    auto &generation = generations_[index];
    if (generation == std::numeric_limits<std::uint64_t>::max())
      invariant_fault();
    ++generation;
    if (!armed_[index]) {
      armed_[index] = 1;
      ready_.push_authorized(index);
    }
    return generation;
  }

  void rearm(std::size_t index, std::uint64_t generation) noexcept {
    validate_index(index);
    if (!generation || generations_[index] != generation)
      invariant_fault();
    if (armed_[index])
      return;
    armed_[index] = 1;
    ready_.push_authorized(index);
  }

  std::optional<std::pair<std::size_t, std::uint64_t>> try_take() noexcept {
    return try_take_selected([](std::size_t) noexcept { return std::size_t{0}; });
  }

  template <class Select>
  std::optional<std::pair<std::size_t, std::uint64_t>>
  try_take_selected(Select &&select) noexcept {
    if (ready_.empty())
      return std::nullopt;
    auto index = ready_.try_pop_at(select(ready_.size()));
    if (!index)
      return std::nullopt;
    validate_index(*index);
    if (!armed_[*index])
      invariant_fault();
    armed_[*index] = 0;
    const auto generation = generations_[*index];
    if (!generation)
      invariant_fault();
    return std::pair{*index, generation};
  }

  bool drained() const noexcept {
    if (!ready_.empty())
      return false;
    for (const auto armed : armed_)
      if (armed)
        return false;
    return true;
  }

private:
  void validate_index(std::size_t index) const noexcept {
    if (index >= armed_.size())
      invariant_fault();
  }
  [[noreturn]] static void
  invariant_fault(const vulformer::SourceLocation location =
                      vulformer::SourceLocation::current()) noexcept {
    process_fatal_invariant("bounded service coordinator-ready set", location);
  }

  BoundedServiceIndexRing ready_;
  std::vector<std::uint8_t> armed_;
  std::vector<std::uint64_t> generations_;
};

// The descriptor pool retains payload capacity while moving exclusive
// descriptor ownership across coordinator and worker phases. New groups add
// owned descriptors without invalidating an existing worker's pointer.
template <class Descriptor> class BoundedServiceDescriptorPool {
public:
  using Prepare = void (*)(Descriptor &, void *);
  using Clear = void (*)(Descriptor &) noexcept;

  BoundedServiceDescriptorPool(std::mutex &mutex, std::size_t capacity,
                               Prepare prepare, Clear clear,
                               void *prepare_context = nullptr)
      : mutex_(mutex), descriptors_(capacity), free_(capacity), clear_(clear) {
    if (!capacity || !prepare || !clear)
      throw std::invalid_argument("invalid bounded descriptor pool");
    for (std::size_t index = 0; index < capacity; ++index) {
      descriptors_[index] = std::make_unique<Descriptor>();
      prepare(*descriptors_[index], prepare_context);
      free_.push_authorized(index);
    }
  }
  ~BoundedServiceDescriptorPool() noexcept {
    std::lock_guard lock(mutex_);
    if (free_.size() != descriptors_.size())
      invariant_fault();
  }
  BoundedServiceDescriptorPool(const BoundedServiceDescriptorPool &) = delete;
  BoundedServiceDescriptorPool &
  operator=(const BoundedServiceDescriptorPool &) = delete;

  void reserve(std::size_t capacity, Prepare prepare, void *context) {
    // The coordinator is the sole writer of the descriptor inventory. Other
    // callers acquire or release individual descriptors under mutex_.
    const auto previous = descriptors_.size();
    if (capacity <= previous)
      return;
    if (!prepare)
      throw std::invalid_argument("missing bounded descriptor preparation");
    std::vector<std::unique_ptr<Descriptor>> staged;
    staged.reserve(capacity - previous);
    for (std::size_t index = previous; index < capacity; ++index) {
      auto descriptor = std::make_unique<Descriptor>();
      prepare(*descriptor, context);
      staged.push_back(std::move(descriptor));
    }
    // O(capacity) metadata allocation and publication. Preparing payloads
    // can allocate or validate and is complete before taking this lock.
    std::lock_guard lock(mutex_);
    descriptors_.reserve(capacity);
    free_.reserve(capacity);
    for (auto &descriptor : staged) {
      const auto index = descriptors_.size();
      descriptors_.push_back(std::move(descriptor));
      free_.push_authorized(index);
    }
  }

  std::size_t capacity() const noexcept { return descriptors_.size(); }

  // Visit stable storage under the caller's ownership. The pool lock does not
  // protect descriptor payloads. An observer must share the acquire/release
  // owner and inspect only metadata immutable while a worker owns the payload.
  template <class Visit> void visit_owner_storage(Visit &&visit) const {
    for (std::size_t index = 0; index < descriptors_.size(); ++index)
      visit(index, std::as_const(*descriptors_[index]));
  }

  std::size_t available_count() const noexcept {
    std::lock_guard lock(mutex_);
    return free_.size();
  }

  // Claim a free descriptor without turning ordinary bounded occupancy into
  // an invariant failure; callers may wait for an exact outstanding owner.
  std::optional<std::pair<std::size_t, Descriptor *>> try_acquire() noexcept {
    std::lock_guard lock(mutex_);
    const auto index = free_.try_pop();
    if (!index)
      return std::nullopt;
    auto *descriptor = descriptors_[*index].get();
    if (!descriptor)
      invariant_fault();
    return std::pair{*index, descriptor};
  }

  std::pair<std::size_t, Descriptor *> acquire() noexcept {
    auto descriptor = try_acquire();
    if (!descriptor)
      invariant_fault();
    return *descriptor;
  }

  void release(std::size_t index, Descriptor *descriptor) noexcept {
    if (!descriptor || index >= descriptors_.size() ||
        descriptors_[index].get() != descriptor)
      invariant_fault();
    // The descriptor remains checked out and cannot be reacquired while its
    // non-trivial payload retires. Keep that destruction outside the shared
    // outbound mutex, whose scope is bounded ring bookkeeping only.
    clear_(*descriptor);
    std::lock_guard lock(mutex_);
    if (index >= descriptors_.size() || descriptors_[index].get() != descriptor)
      invariant_fault();
    free_.push_authorized(index);
  }

private:
  [[noreturn]] static void
  invariant_fault(const vulformer::SourceLocation location =
                      vulformer::SourceLocation::current()) noexcept {
    process_fatal_invariant("bounded service descriptor pool", location);
  }

  std::mutex &mutex_;
  std::vector<std::unique_ptr<Descriptor>> descriptors_;
  BoundedServiceIndexRing free_;
  Clear clear_ = nullptr;
};

// Own the family-neutral fixed storage and synchronization shared by every
// bounded service adapter. Family code supplies typed claim payloads and the
// coordinator callbacks, but cannot create a second mailbox or outbound lane.
template <class Handle, class Result, class PrimaryWork, class ObservationWork,
          class CancellationWork, class PhysicalDescriptor>
class BoundedServiceStateStorage {
public:
  using CoordinatorCall = BoundedServiceSynchronousCall;
  using RequestControlCell = BoundedServiceRequestControlCell;
  using TerminalCell = BoundedServiceTerminalCell<Handle, Result>;
  using ProgressCallbackOwner =
      BoundedServiceCallbackOwner<bool(std::uint64_t, std::int64_t)>;
  using CompletionCallbackOwner =
      BoundedServiceCallbackOwner<void(std::uint64_t)>;
  using PreparePhysical =
      typename BoundedServiceDescriptorPool<PhysicalDescriptor>::Prepare;
  using ClearPhysical =
      typename BoundedServiceDescriptorPool<PhysicalDescriptor>::Clear;
  using TerminalWaitLookupHook = void (*)(void *) noexcept;

  BoundedServiceStateStorage(
      std::size_t active_capacity, std::size_t pending_capacity,
      std::size_t retained_capacity, std::size_t readiness_sources,
      PreparePhysical prepare_physical, ClearPhysical clear_physical,
      void *physical_context, BoundedServiceCoordinatorCallbacks callbacks,
      std::size_t admitted_capacity = 0)
      : requirements(derive_bounded_service_mailbox_requirements(
            active_capacity, pending_capacity, readiness_sources,
            admitted_capacity)),
        request_controls(admitted_capacity ? admitted_capacity
                                           : active_capacity),
        terminal_cells(retained_capacity),
        free_request_controls(admitted_capacity ? admitted_capacity
                                                : active_capacity),
        free_terminal_cells(retained_capacity),
        coordinator_ready(admitted_capacity ? admitted_capacity
                                            : active_capacity),
        primary_work(outbound_mutex, primary_condition,
                     requirements.primary_claim_slots),
        observation_work(outbound_mutex, observation_condition,
                         requirements.primary_claim_slots),
        cancellation_work(outbound_mutex, cancellation_condition,
                          requirements.cancellation_claim_slots),
        physical_storage(outbound_mutex, active_capacity, prepare_physical,
                         clear_physical, physical_context),
        coordinator(requirements, callbacks) {
    if (!retained_capacity)
      throw std::invalid_argument(
          "bounded service retained-result capacity is zero");
    for (std::size_t index = 0; index < request_controls.size(); ++index) {
      request_controls[index] = std::make_unique<RequestControlCell>();
      free_request_controls.push_authorized(index);
    }
    for (std::size_t index = 0; index < terminal_cells.size(); ++index) {
      terminal_cells[index] = std::make_unique<TerminalCell>();
      free_terminal_cells.push_authorized(index);
    }
  }

  // Called by the coordinator at a worker-quiescent publication boundary.
  // Existing public waiters can keep a terminal cell while the registry grows.
  void reserve_request_slots(std::size_t requests, std::size_t terminals,
                             std::size_t pending = 0) {
    const auto previous_requests = request_controls.size();
    const auto previous_terminals = terminal_cells.size();
    std::vector<std::unique_ptr<RequestControlCell>> staged_requests;
    std::vector<std::unique_ptr<TerminalCell>> staged_terminals;
    for (auto index = previous_requests; index < requests; ++index)
      staged_requests.push_back(std::make_unique<RequestControlCell>());
    for (auto index = previous_terminals; index < terminals; ++index)
      staged_terminals.push_back(std::make_unique<TerminalCell>());
    coordinator_ready.reserve(requests);
    // O(request capacity + terminal capacity) host metadata growth. The
    // registry-to-inbound lock order matches control/cancellation publication.
    std::lock_guard lock(registry_mutex);
    request_controls.reserve(requests);
    terminal_cells.reserve(terminals);
    free_request_controls.reserve(requests);
    free_terminal_cells.reserve(terminals);
    coordinator.reserve_request_slots(requests, pending);
    for (auto &cell : staged_requests) {
      free_request_controls.push_authorized(request_controls.size());
      request_controls.push_back(std::move(cell));
    }
    for (auto &cell : staged_terminals) {
      free_terminal_cells.push_authorized(terminal_cells.size());
      terminal_cells.push_back(std::move(cell));
    }
  }

  ~BoundedServiceStateStorage() noexcept {
    if ((coordinator.launched() && !coordinator.stopped()) ||
        primary_work.live() || observation_work.live() ||
        cancellation_work.live() || !coordinator_ready.drained())
      invariant_fault("bounded service state storage drain");
  }

  BoundedServiceStateStorage(const BoundedServiceStateStorage &) = delete;
  BoundedServiceStateStorage &
  operator=(const BoundedServiceStateStorage &) = delete;

  bool try_run_snapshot(CoordinatorCall &call) {
    if (!coordinator.publish_snapshot({CoordinatorCall::execute, &call}))
      return false;
    call.wait();
    return true;
  }

  bool try_run_continuation(CoordinatorCall &call) {
    if (!coordinator.publish_continuation({CoordinatorCall::execute, &call}))
      return false;
    call.wait();
    return true;
  }

  void run_snapshot(CoordinatorCall &call) {
    if (!try_run_snapshot(call))
      throw std::runtime_error("bounded service coordinator is stopped");
  }

  void run_start(CoordinatorCall &call) {
    coordinator.publish_start({CoordinatorCall::execute, &call});
    call.wait();
  }

  // Revalidate fallible preparation without opening ordinary post-cutoff
  // ingress. The caller must retain this exact pending right until admission.
  void run_pending_precommit(
      const BoundedServiceCoordinator::PendingReservation &reservation,
      CoordinatorCall &call) {
    coordinator.publish_pending_precommit(reservation,
                                          {CoordinatorCall::execute, &call});
    call.wait();
  }

  void
  run_settlement(BoundedServiceCoordinator::SettlementReservation &reservation,
                 CoordinatorCall &call) {
    const auto acknowledgement = coordinator.publish_settlement(
        reservation, {CoordinatorCall::execute, &call});
    coordinator.wait_settlement_acknowledged(acknowledgement);
    call.wait();
  }

  void run_serialized_settlement(
      BoundedServiceCoordinator::SettlementReservation &reservation,
      CoordinatorCall &call) {
    const auto acknowledgement = coordinator.publish_serialized_settlement(
        reservation, {CoordinatorCall::execute, &call});
    coordinator.wait_settlement_acknowledged(acknowledgement);
    call.wait();
  }

  void run_settlement_batch(
      std::span<BoundedServiceCoordinator::SettlementReservation *const>
          reservations,
      CoordinatorCall &call) {
    const auto acknowledgement = coordinator.publish_settlement_batch(
        reservations, {CoordinatorCall::execute, &call});
    coordinator.wait_settlement_acknowledged(acknowledgement);
    call.wait();
  }

  // Creating a generation is new runnable work, including an inline successor
  // created while after_event consumes the previous ready frontier. O(1)
  // coalesced publication makes its progress independent of a later worker or
  // snapshot wake. Rearming a capacity-blocked existing generation is distinct:
  // it must await that real dependency rather than manufacture a retry loop.
  std::uint64_t publish_coordinator_stage(std::size_t index) noexcept {
    const auto generation = coordinator_ready.arm_new(index);
    coordinator.notify_local_if_running();
    return generation;
  }

  void publish_local_ready() noexcept { coordinator.publish_local_ready(); }

  void publish_outbound_capacity_available(
      BoundedServiceCoordinator::OutboundRetirementHandoff
          retirement) noexcept {
    retirement.publish_local_ready();
  }

  // Begin at Running admission or activation of an already published Pending
  // control. Credit precedes the finishable bit: public cancellation may race
  // with Start and must never return a not-yet-published count credit.
  void begin_execution_control(RequestControlCell &cell) noexcept {
    execution_activity->begin();
    if (!cell.execution_finished.exchange(false, std::memory_order_acq_rel))
      process_fatal_invariant("logical execution control admitted twice");
  }

  // Coordinator Start activates an existing generation without changing its
  // admission/physical owners. Cancellation can win before or during begin;
  // its ingress publication plus this recheck closes both interleavings.
  void begin_live_execution_control(std::size_t index) noexcept {
    auto &cell = *request_controls[index];
    if (cell.ingress.load(std::memory_order_acquire) !=
        RequestControlCell::IngressState::Live)
      return;
    begin_execution_control(cell);
    if (cell.ingress.load(std::memory_order_acquire) !=
        RequestControlCell::IngressState::Live)
      finish_execution_control(index);
  }

  // Success and cancellation may meet again during physical retirement.
  // Exchange makes their one logical completion independent of that cleanup.
  void finish_execution_control(std::size_t index) noexcept {
    if (!request_controls[index]->execution_finished.exchange(
            true, std::memory_order_acq_rel))
      execution_activity->finish();
  }

  // Linearize the public cancellation state and its coordinator wake before
  // the registry can expose the same control cell to terminal retirement.
  bool publish_cancellation(Handle handle) noexcept {
    std::lock_guard lock(registry_mutex);
    for (std::size_t index = 0; index < request_controls.size(); ++index) {
      auto &cell = *request_controls[index];
      if (cell.request_id.load(std::memory_order_relaxed) !=
              handle.request_id.raw_id() ||
          cell.request_epoch.load(std::memory_order_relaxed) !=
              handle.request_epoch)
        continue;
      auto expected = RequestControlCell::IngressState::Live;
      const bool first = cell.ingress.compare_exchange_strong(
          expected, RequestControlCell::IngressState::CancellationRequested,
          std::memory_order_acq_rel, std::memory_order_acquire);
      if (first) {
        finish_execution_control(index);
        coordinator.publish_request_control(index);
      }
      return first ||
             expected ==
                 RequestControlCell::IngressState::CancellationRequested;
    }
    return false;
  }

  void close_outbound() noexcept {
    std::lock_guard lock(outbound_mutex);
    primary_work.close_locked();
    observation_work.close_locked();
    cancellation_work.close_locked();
  }

  std::optional<std::pair<std::size_t, std::size_t>>
  try_reserve_public_cells() noexcept {
    std::lock_guard lock(registry_mutex);
    auto request = free_request_controls.try_pop();
    if (!request)
      return std::nullopt;
    auto terminal = free_terminal_cells.try_pop();
    if (!terminal) {
      free_request_controls.push_authorized(*request);
      return std::nullopt;
    }
    auto &cell = *terminal_cells[*terminal];
    std::lock_guard terminal_lock(cell.mutex);
    if (cell.reserved || cell.ready || cell.pending_cleanups || cell.result)
      invariant_fault("bounded service terminal cell reuse");
    cell.reserved = true;
    return std::pair{*request, *terminal};
  }

  bool used_request_id(std::uint64_t identity) const noexcept {
    std::lock_guard lock(registry_mutex);
    for (const auto &cell : request_controls)
      if (cell->ingress.load(std::memory_order_acquire) !=
              RequestControlCell::IngressState::Free &&
          cell->request_id.load(std::memory_order_relaxed) == identity)
        return true;
    for (const auto &cell : terminal_cells) {
      std::lock_guard terminal_lock(cell->mutex);
      if (cell->reserved && cell->handle.request_id.raw_id() == identity)
        return true;
    }
    return false;
  }

  void abandon_public_cells(std::size_t request_index,
                            std::size_t terminal_index) noexcept {
    std::lock_guard lock(registry_mutex);
    if (request_index >= request_controls.size() ||
        terminal_index >= terminal_cells.size())
      invariant_fault("bounded service public-cell release index");
    auto &control = *request_controls[request_index];
    auto &terminal = *terminal_cells[terminal_index];
    std::lock_guard terminal_lock(terminal.mutex);
    if (control.ingress.load(std::memory_order_acquire) !=
            RequestControlCell::IngressState::Free ||
        !terminal.reserved || terminal.ready || terminal.pending_cleanups ||
        terminal.result)
      invariant_fault("bounded service public-cell release ownership");
    terminal.reserved = false;
    free_terminal_cells.push_authorized(terminal_index);
    free_request_controls.push_authorized(request_index);
  }

  static bool matches(const TerminalCell &cell, Handle handle) noexcept {
    return cell.reserved && cell.handle.request_id == handle.request_id &&
           cell.handle.request_epoch == handle.request_epoch;
  }

  // Retain one worker cleanup scope so a later stage may overlap retirement
  // without exposing or recycling the request's terminal cell prematurely.
  void begin_terminal_cleanup(std::size_t index, Handle handle) noexcept {
    if (index >= terminal_cells.size())
      invariant_fault("bounded service terminal cleanup index");
    // Slot growth also increases the number of overlapping primary stages.
    // Read the current, grow-only bound in O(1) before taking the cell lock.
    const auto cleanup_capacity = primary_work.capacity();
    auto &cell = *terminal_cells[index];
    std::lock_guard lock(cell.mutex);
    if (!matches(cell, handle) || cell.pending_cleanups >= cleanup_capacity) {
      const ProcessFatalContextValue context[]{
          {"index", index},
          {"request", handle.request_id.raw_id()},
          {"epoch", handle.request_epoch},
          {"cell_reserved", cell.reserved},
          {"cell_request", cell.handle.request_id.raw_id()},
          {"cell_epoch", cell.handle.request_epoch},
          {"pending_cleanups", cell.pending_cleanups},
          {"cleanup_capacity", cleanup_capacity}};
      process_fatal_invariant_with_context(
          "bounded service terminal cleanup begin", context);
    }
    ++cell.pending_cleanups;
  }

  // Retire one exact cleanup scope and wake terminal waiters only when the
  // final overlapping worker no longer owns request-scoped resources.
  void finish_terminal_cleanup(std::size_t index, Handle handle) noexcept {
    if (index >= terminal_cells.size())
      invariant_fault("bounded service terminal cleanup index");
    auto &cell = *terminal_cells[index];
    bool terminal_collectible = false;
    {
      std::lock_guard lock(cell.mutex);
      if (!matches(cell, handle) || !cell.pending_cleanups)
        invariant_fault("bounded service terminal cleanup finish");
      terminal_collectible = --cell.pending_cleanups == 0;
    }
    if (terminal_collectible)
      cell.condition.notify_all();
  }

  // Publish the retained-result authority before the terminal cell becomes
  // observable. The cell mutex makes the result, count, and ready flag one
  // ordered publication even when a waiter arrives before notification.
  void publish_terminal_result(
      std::size_t index, Handle handle, std::optional<Result> &result,
      void *test_context = nullptr,
      BoundedServiceTerminalPublicationTestHook test_hook = nullptr) noexcept {
    if (index >= terminal_cells.size() || !result ||
        ((test_context == nullptr) != (test_hook == nullptr)))
      invariant_fault("bounded service terminal publication input");
    auto &cell = *terminal_cells[index];
    {
      std::lock_guard lock(cell.mutex);
      if (!matches(cell, handle) || cell.ready || cell.result)
        invariant_fault("bounded service terminal publication authority");
      cell.result = std::move(result);
      const auto previous =
          retained_results.fetch_add(1, std::memory_order_acq_rel);
      if (previous >= terminal_cells.size())
        invariant_fault("bounded service retained-result publication");
      cell.ready = true;
    }
    if (test_hook)
      test_hook(test_context);
    cell.condition.notify_all();
  }

  // Consume only the exact terminal-cell generation located for this handle;
  // a cell reused while the waiter is between registry and cell locks is stale.
  std::optional<Result> wait_result(Handle handle) {
    const auto located = find_terminal_cell(handle);
    if (!located)
      return std::nullopt;
    if (const auto hook =
            terminal_wait_lookup_hook.load(std::memory_order_acquire))
      hook(terminal_wait_lookup_context.load(std::memory_order_relaxed));
    return take_terminal_result(located->first, *located->second, handle, true);
  }

  // Wait for exact-generation terminal publication without transferring it.
  // This preserves synchronous pending-cancel visibility while leaving the
  // public result owned by its later take operation.
  bool wait_until_result_ready(Handle handle) {
    const auto located = find_terminal_cell(handle);
    if (!located)
      return false;
    auto &cell = *located->second;
    std::unique_lock lock(cell.mutex);
    const auto ready = [&] {
      return !matches(cell, handle) || (cell.ready && !cell.pending_cleanups);
    };
    CpuAsyncExecutionRuntime::blocking_wait_current(
        ready, [&] { cell.condition.wait(lock, ready); });
    return matches(cell, handle) && cell.ready && !cell.pending_cleanups &&
           cell.result.has_value();
  }

  // Transfer a ready exact-generation result without waiting. A stale lookup
  // or cleanup still in flight is reported as unavailable.
  std::optional<Result> try_take_result(Handle handle) {
    const auto located = find_terminal_cell(handle);
    if (!located)
      return std::nullopt;
    return take_terminal_result(located->first, *located->second, handle, false);
  }

  // Install a test interlock after handle lookup but before the terminal-cell
  // lock so deterministic tests can force an otherwise narrow reuse race.
  void test_only_set_terminal_wait_lookup_hook(
      void *context, TerminalWaitLookupHook hook) noexcept {
    terminal_wait_lookup_context.store(context, std::memory_order_relaxed);
    terminal_wait_lookup_hook.store(hook, std::memory_order_release);
  }

  const std::shared_ptr<ServiceExecutionActivity> execution_activity =
      std::make_shared<ServiceExecutionActivity>();
  BoundedServiceMailboxRequirements requirements;
  std::vector<std::unique_ptr<RequestControlCell>> request_controls;
  std::vector<std::unique_ptr<TerminalCell>> terminal_cells;
  BoundedServiceIndexRing free_request_controls;
  BoundedServiceIndexRing free_terminal_cells;
  BoundedServiceCoordinatorReadySet coordinator_ready;
  mutable std::mutex registry_mutex;
  std::atomic<void *> terminal_wait_lookup_context{nullptr};
  std::atomic<TerminalWaitLookupHook> terminal_wait_lookup_hook{nullptr};
  std::mutex admission_mutex;
  BoundedServiceCallbackPublication<CompletionCallbackOwner> completion_callback;
  BoundedServiceCallbackPublication<ProgressCallbackOwner> progress_callback;
  std::mutex callback_registry_mutex;
  std::uint64_t next_callback_generation = 0;
  std::atomic<std::uint64_t> collected_results{0};
  std::atomic<std::size_t> retained_results{0};
  std::size_t pending_admissions = 0;
  std::size_t pending_requests = 0;
  std::size_t executing_requests = 0;
  std::size_t planning_requests = 0;
  std::mutex outbound_mutex;
  std::condition_variable primary_condition;
  std::condition_variable observation_condition;
  std::condition_variable cancellation_condition;
  BoundedServiceClaimOwner<PrimaryWork> primary_work;
  BoundedServiceClaimOwner<ObservationWork> observation_work;
  BoundedServiceClaimOwner<CancellationWork> cancellation_work;
  BoundedServiceDescriptorPool<PhysicalDescriptor> physical_storage;
  BoundedServiceCoordinator coordinator;

private:
  // Locate one reserved exact generation while the registry excludes recycling;
  // the later cell lock still revalidates against intervening reuse.
  std::optional<std::pair<std::size_t, TerminalCell *>>
  find_terminal_cell(Handle handle) {
    std::lock_guard registry_lock(registry_mutex);
    for (std::size_t candidate = 0; candidate < terminal_cells.size();
         ++candidate) {
      auto &cell = *terminal_cells[candidate];
      std::lock_guard cell_lock(cell.mutex);
      if (matches(cell, handle))
        return std::pair{candidate, &cell};
    }
    return std::nullopt;
  }

  // Transfer one exact ready result and return its fixed cell to the registry.
  std::optional<Result> take_terminal_result(std::size_t index,
                                             TerminalCell &cell, Handle handle,
                                             bool wait) {
    std::unique_lock lock(cell.mutex);
    if (wait) {
      const auto ready = [&] {
        return !matches(cell, handle) || (cell.ready && !cell.pending_cleanups);
      };
      CpuAsyncExecutionRuntime::blocking_wait_current(
          ready, [&] { cell.condition.wait(lock, ready); });
    }
    if (!matches(cell, handle) || !cell.ready || cell.pending_cleanups ||
        !cell.result)
      return std::nullopt;
    auto result = std::move(cell.result);
    cell.result.reset();
    cell.ready = false;
    cell.pending_cleanups = 0;
    cell.reserved = false;
    cell.handle = {};
    lock.unlock();
    {
      std::lock_guard registry_lock(registry_mutex);
      free_terminal_cells.push_authorized(index);
    }
    const auto previous =
        retained_results.fetch_sub(1, std::memory_order_acq_rel);
    if (!previous)
      invariant_fault("bounded service retained-result collection");
    collected_results.fetch_add(1, std::memory_order_acq_rel);
    return result;
  }
  [[noreturn]] static void
  invariant_fault(const char *message,
                  const vulformer::SourceLocation location =
                      vulformer::SourceLocation::current()) noexcept {
    process_fatal_invariant(message, location);
  }
};

} // namespace vulformer
