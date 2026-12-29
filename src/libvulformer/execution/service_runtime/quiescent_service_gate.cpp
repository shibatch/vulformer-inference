#include "core/diagnostic_record.hpp"
#include "quiescent_service_gate.hpp"
#include "core/process_fatal.hpp"

#include <chrono>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {

QuiescentServiceGate::~QuiescentServiceGate() {
  if (active_ || parked_ || paused_ || exclusive_ || notifications_)
    process_fatal_invariant("quiescent service gate destruction");
}

QuiescentServiceGate::Work::Work(Work &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      parked_(std::exchange(other.parked_, false)) {}
QuiescentServiceGate::Work &
QuiescentServiceGate::Work::operator=(Work &&other) noexcept {
  if (this != &other) {
    release();
    owner_ = std::exchange(other.owner_, nullptr);
    parked_ = std::exchange(other.parked_, false);
  }
  return *this;
}
QuiescentServiceGate::Work::~Work() { release(); }
// The last covering right wakes maintenance; it does not retire cached readers.
void QuiescentServiceGate::Work::release() noexcept {
  if (!owner_)
    return;
  auto &owner = *std::exchange(owner_, nullptr);
  std::lock_guard lock(owner.mutex_);
  if (parked_ || !owner.active_)
    process_fatal_invariant("quiescent service work retirement");
  --owner.active_;
  if (!owner.active_) {
    const bool idle_observed = std::exchange(owner.notify_at_next_drain_, false);
    if (owner.paused_ || idle_observed)
      owner.notify_locked(true);
    else
      owner.condition_.notify_all();
  }
}
QuiescentServiceGate::Work QuiescentServiceGate::Work::fork() const noexcept {
  if (!owner_ || parked_)
    process_fatal_invariant("quiescent service covering work is absent");
  std::lock_guard lock(owner_->mutex_);
  if (owner_->active_ == std::numeric_limits<std::size_t>::max())
    process_fatal_invariant("quiescent service work count overflow");
  ++owner_->active_;
  return Work(*owner_);
}

// Admission and pause linearize under the same mutex. Existing work may fork
// its covering right so a cohort can distribute ownership after that cutoff.
std::optional<QuiescentServiceGate::Work> QuiescentServiceGate::try_enter() {
  std::lock_guard lock(mutex_);
  if (paused_)
    return std::nullopt;
  if (active_ == std::numeric_limits<std::size_t>::max())
    process_fatal_invariant("quiescent service work count overflow");
  ++active_;
  return Work(*this);
}
std::optional<QuiescentServiceGate::Work>
QuiescentServiceGate::try_enter_retirement() {
  std::lock_guard lock(mutex_);
  if (exclusive_)
    return std::nullopt;
  if (active_ == std::numeric_limits<std::size_t>::max())
    process_fatal_invariant("quiescent service retirement count overflow");
  ++active_;
  return Work(*this);
}
std::optional<QuiescentServiceGate::Work>
QuiescentServiceGate::wait_enter(const std::function<bool()> &cancelled) {
  std::unique_lock lock(mutex_);
  condition_.wait(lock, [&] { return !paused_ || cancelled(); });
  if (cancelled())
    return std::nullopt;
  if (active_ == std::numeric_limits<std::size_t>::max())
    process_fatal_invariant("quiescent service work count overflow");
  ++active_;
  return Work(*this);
}
std::optional<QuiescentServiceGate::Pause> QuiescentServiceGate::try_pause() {
  std::lock_guard lock(mutex_);
  if (paused_)
    return std::nullopt;
  begin_pause_locked();
  return Pause(*this);
}
std::optional<QuiescentServiceGate::Pause>
QuiescentServiceGate::wait_pause(const std::function<bool()> &cancelled) {
  std::unique_lock lock(mutex_);
  condition_.wait(lock, [&] { return !paused_ || cancelled(); });
  if (cancelled())
    return std::nullopt;
  begin_pause_locked();
  return Pause(*this);
}
std::optional<QuiescentServiceGate::Pause>
QuiescentServiceGate::try_drained_pause(bool notify_when_drained) {
  std::lock_guard lock(mutex_);
  if (paused_)
    return std::nullopt;
  if (active_) {
    notify_at_next_drain_ |= notify_when_drained;
    return std::nullopt;
  }
  begin_pause_locked();
  return Pause(*this);
}

void QuiescentServiceGate::begin_pause_locked() noexcept {
  if (generation_ == std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("quiescent service generation overflow");
  ++generation_;
  counted_exclusive_ = false;
  deferred_generation_ = 0;
  notify_at_next_drain_ = false;
  paused_.store(true, std::memory_order_release);
  if (execution_diagnostic_timing_enabled())
    pause_timing_.emplace(ExecutionDiagnosticStage::KvMaintenancePause);
  // O(participants) notifications as before, plus O(1) fixed timing metadata.
  // Timer publication never takes the diagnostic observation mutex.
  notify_locked();
}

void QuiescentServiceGate::begin_exclusive_locked() noexcept {
  if (!counted_exclusive_) {
    stop_the_world_count_.fetch_add(1, std::memory_order_relaxed);
    counted_exclusive_ = true;
  }
  exclusive_.store(true, std::memory_order_release);
  if (execution_diagnostic_timing_enabled())
    exclusive_timing_.emplace(ExecutionDiagnosticStage::KvMaintenanceExclusive);
}
QuiescentServiceGate::Pause::Pause(Pause &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)) {}
QuiescentServiceGate::Pause::~Pause() {
  if (!owner_)
    return;
  std::lock_guard lock(owner_->mutex_);
  if (owner_->exclusive_ || owner_->parked_)
    process_fatal_invariant(
        "quiescent pause released with exclusive or parked work");
  owner_->paused_.store(false, std::memory_order_release);
  owner_->pause_timing_.reset();
  owner_->notify_locked();
}
void QuiescentServiceGate::Pause::wait_drained() const {
  if (!owner_)
    throw std::logic_error("quiescent service pause is absent");
  std::unique_lock lock(owner_->mutex_);
  owner_->condition_.wait(lock, [&] { return !owner_->active_; });
}
bool QuiescentServiceGate::Pause::drained() const noexcept {
  if (!owner_)
    return false;
  std::lock_guard lock(owner_->mutex_);
  return !owner_->active_;
}
bool QuiescentServiceGate::Pause::deferred() const noexcept {
  if (!owner_)
    return false;
  std::lock_guard lock(owner_->mutex_);
  return owner_->paused_ &&
         owner_->deferred_generation_ == owner_->generation_;
}
// The coordinator has proved that the parked owner has no outstanding device
// access and cannot submit again before restoration. O(1) counters under the
// monitor, plus participant notification when the last active work drains.
void QuiescentServiceGate::Pause::park_non_submitting_work(Work &work) const noexcept {
  if (!owner_ || work.owner_ != owner_ || work.parked_)
    process_fatal_invariant("quiescent pause cannot park this work");
  std::lock_guard lock(owner_->mutex_);
  if (!owner_->paused_ || owner_->exclusive_ || !owner_->active_ ||
      owner_->parked_ == std::numeric_limits<std::size_t>::max())
    process_fatal_invariant("quiescent pause cannot park work now");
  work.parked_ = true;
  ++owner_->parked_;
  if (!--owner_->active_)
    owner_->notify_locked();
}

void QuiescentServiceGate::Pause::restore_parked_work(Work &work) const noexcept {
  if (!owner_ || work.owner_ != owner_ || !work.parked_)
    process_fatal_invariant("quiescent pause cannot restore this work");
  std::lock_guard lock(owner_->mutex_);
  if (!owner_->paused_ || owner_->exclusive_ || !owner_->parked_ ||
      owner_->active_ == std::numeric_limits<std::size_t>::max())
    process_fatal_invariant("quiescent pause cannot restore work now");
  --owner_->parked_;
  ++owner_->active_;
  work.parked_ = false;
}

// Acknowledgements belong to one pause, and remain valid only while fresh
// work is gated. Teardown borrowers can destroy readers but cannot create any.
bool QuiescentServiceGate::readers_retired_locked() const noexcept {
  for (auto *entry = notifications_; entry; entry = entry->next_)
    if (entry->retired_generation_ != generation_)
      return false;
  return true;
}
std::uint64_t QuiescentServiceGate::drained_generation() const noexcept {
  std::lock_guard lock(mutex_);
  return paused_ && !active_ ? generation_ : 0;
}
QuiescentServiceGate::DrainObservation
QuiescentServiceGate::observe_drain() const noexcept {
  // Two counters under the gate monitor, with no participant callback or wait.
  std::lock_guard lock(mutex_);
  return {paused_ ? generation_ : 0, active_};
}

bool QuiescentServiceGate::idle_or_notify_when_drained() noexcept {
  // The active count and one-shot drain flag share this monitor. The
  // observation itself does constant work without calling a participant.
  std::lock_guard lock(mutex_);
  if (!active_)
    return true;
  notify_at_next_drain_ = true;
  return false;
}

std::optional<QuiescentServiceGate::Exclusive>
QuiescentServiceGate::Pause::try_enter_exclusive() const {
  if (!owner_)
    throw std::logic_error("quiescent service pause is absent");
  std::lock_guard lock(owner_->mutex_);
  if (owner_->exclusive_ || owner_->active_ ||
      !owner_->readers_retired_locked())
    return std::nullopt;
  owner_->begin_exclusive_locked();
  return Exclusive(*owner_);
}
QuiescentServiceGate::Exclusive
QuiescentServiceGate::Pause::wait_exclusive() const {
  if (!owner_)
    throw std::logic_error("quiescent service pause is absent");
  std::unique_lock lock(owner_->mutex_);
  if (owner_->exclusive_)
    throw std::logic_error("quiescent service exclusive right already held");
  owner_->condition_.wait(lock, [&] {
    return !owner_->exclusive_ && !owner_->active_ &&
           owner_->readers_retired_locked();
  });
  owner_->begin_exclusive_locked();
  return Exclusive(*owner_);
}
std::optional<QuiescentServiceGate::Exclusive>
QuiescentServiceGate::Pause::wait_exclusive_or_deferred() const {
  if (!owner_)
    throw std::logic_error("quiescent service pause is absent");
  std::unique_lock lock(owner_->mutex_);
  if (owner_->exclusive_)
    throw std::logic_error("quiescent service exclusive right already held");
  const auto ready = [&] {
    return owner_->deferred_generation_ == owner_->generation_ ||
           (!owner_->exclusive_ && !owner_->active_ &&
            owner_->readers_retired_locked());
  };
  if (!owner_->condition_.wait_for(lock, std::chrono::seconds(5), ready)) {
    std::size_t pending_readers = 0;
    for (auto *entry = owner_->notifications_; entry; entry = entry->next_)
      pending_readers +=
          entry->retired_generation_ != owner_->generation_;
    vulformer::emit_diagnostic_printf(
            "KVDF gate exclusive wait: generation=%llu active=%zu "
                 "pending_readers=%zu paused=%d\n",
                 static_cast<unsigned long long>(owner_->generation_),
                 owner_->active_, pending_readers,
                 static_cast<int>(owner_->paused_.load(std::memory_order_relaxed)));
    owner_->condition_.wait(lock, ready);
  }
  if (owner_->deferred_generation_ == owner_->generation_)
    return std::nullopt;
  owner_->begin_exclusive_locked();
  return Exclusive(*owner_);
}
QuiescentServiceGate::Exclusive::Exclusive(Exclusive &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)) {}
QuiescentServiceGate::Exclusive::~Exclusive() {
  if (!owner_)
    return;
  std::lock_guard lock(owner_->mutex_);
  // Maintenance may have rebuilt bindings before releasing its right. A
  // second entry under the same pause must retire those readers afresh.
  if (owner_->generation_ == std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("quiescent service generation overflow");
  ++owner_->generation_;
  owner_->deferred_generation_ = 0;
  for (auto *entry = owner_->notifications_; entry; entry = entry->next_)
    entry->retired_generation_ = 0;
  owner_->exclusive_.store(false, std::memory_order_release);
  owner_->exclusive_timing_.reset();
  owner_->notify_locked();
}
void QuiescentServiceGate::notify_waiters() noexcept {
  std::lock_guard lock(mutex_);
  condition_.notify_all();
}
void QuiescentServiceGate::notify_participants() noexcept {
  std::lock_guard lock(mutex_);
  notify_locked(true);
}
// Intrusive registrations remain pinned by this mutex until callbacks return.
// A participant must retire its wake destination safely before unregistering.
void QuiescentServiceGate::notify_locked(bool resource_event) noexcept {
  for (auto *entry = notifications_; entry; entry = entry->next_) {
    if (resource_event)
      entry->record_resource_event();
    entry->notify_(entry->context_);
  }
  condition_.notify_all();
}
void QuiescentServiceGate::Notification::bind(QuiescentServiceGate &owner,
                                              void *context,
                                              void (*notify)(void *) noexcept) {
  if (owner_ || !notify)
    throw std::invalid_argument("invalid quiescent service notification");
  std::unique_lock lock(owner.mutex_);
  owner.condition_.wait(lock, [&] { return !owner.exclusive_; });
  context_ = context;
  notify_ = notify;
  retired_generation_ = 0;
  resource_event_pending_.store(false, std::memory_order_relaxed);
  next_ = owner.notifications_;
  owner.notifications_ = this;
  owner_ = &owner;
  if (owner.paused_)
    notify_(context_);
}
QuiescentServiceGate::Notification::~Notification() { unbind(); }
void QuiescentServiceGate::Notification::unbind() noexcept {
  if (!owner_)
    return;
  std::lock_guard lock(owner_->mutex_);
  auto **entry = &owner_->notifications_;
  while (*entry && *entry != this)
    entry = &(*entry)->next_;
  if (!*entry)
    process_fatal_invariant("quiescent service notification retirement");
  *entry = next_;
  owner_->condition_.notify_all();
  owner_ = nullptr;
  next_ = nullptr;
}

bool QuiescentServiceGate::Notification::readers_retired(
    std::uint64_t generation) const noexcept {
  if (!owner_)
    return false;
  std::lock_guard lock(owner_->mutex_);
  return generation && retired_generation_ == generation;
}
void QuiescentServiceGate::Notification::acknowledge_readers_retired(
    std::uint64_t generation) noexcept {
  if (!owner_)
    process_fatal_invariant("unregistered quiescent reader acknowledgement");
  std::lock_guard lock(owner_->mutex_);
  if (owner_->paused_ && generation && owner_->generation_ == generation) {
    retired_generation_ = generation;
    // A coordinator may own the Pause and wait for a different service's
    // final reader acknowledgement without blocking its own event loop.
    owner_->notify_locked();
  }
}
void QuiescentServiceGate::Notification::defer_readers_retirement(
    std::uint64_t generation) noexcept {
  if (!owner_)
    process_fatal_invariant("unregistered quiescent reader deferral");
  std::lock_guard lock(owner_->mutex_);
  if (owner_->paused_ && generation && owner_->generation_ == generation) {
    owner_->deferred_generation_ = generation;
    owner_->condition_.notify_all();
  }
}

} // namespace vulformer
