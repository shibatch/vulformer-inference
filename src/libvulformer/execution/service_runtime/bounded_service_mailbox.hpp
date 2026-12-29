#pragma once

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include "core/source_location.hpp"
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

// One synchronization owner orders every inbound mailbox lane and the
// coordinator wake generation without making fixed storage share capacity.
struct BoundedServiceMailboxSynchronization {
  // Publish one state change to the coordinator's single wait predicate.
  void notify_locked(const vulformer::SourceLocation location =
                         vulformer::SourceLocation::current()) noexcept {
    if (generation == std::numeric_limits<std::uint64_t>::max())
      process_fatal_invariant("bounded service mailbox generation", location);
    ++generation;
    condition.notify_all();
  }

  mutable std::mutex mutex;
  std::condition_variable condition;
  std::uint64_t generation = 0;
};

// The mailbox capacity is derived exclusively from public service capacities
// and the construction-time provider inventory.  It contains no model-family
// discriminator and therefore remains reusable by every later MBX migration.
struct BoundedServiceMailboxRequirements {
  std::size_t active_requests = 0;
  std::size_t pending_submissions = 0;
  std::size_t provider_readiness_sources = 0;

  std::size_t settlement_reservations = 0;
  std::size_t settlement_envelopes = 0;
  std::size_t execution_ready_entries = 0;
  std::size_t control_authorities = 0;
  std::size_t primary_claim_slots = 0;
  std::size_t primary_ready_indices = 0;
  std::size_t primary_batch_descriptors = 0;
  std::size_t cancellation_claim_slots = 0;
  std::size_t cancellation_ready_indices = 0;
};

BoundedServiceMailboxRequirements derive_bounded_service_mailbox_requirements(
    std::size_t active_requests, std::size_t pending_submissions,
    std::size_t provider_readiness_sources, std::size_t admitted_requests = 0);

// The ring never allocates during publication or acknowledgement. Its owner
// can reserve additional storage explicitly, under the same serialization
// that protects FIFO indices and contents.
class BoundedServiceIndexRing {
public:
  explicit BoundedServiceIndexRing(std::size_t capacity);
  BoundedServiceIndexRing(const BoundedServiceIndexRing &) = delete;
  BoundedServiceIndexRing &operator=(const BoundedServiceIndexRing &) = delete;

  void reserve(std::size_t capacity);
  std::size_t capacity() const noexcept;
  std::size_t size() const noexcept;
  bool empty() const noexcept;
  bool try_push(std::size_t index) noexcept;
  void push_authorized(std::size_t index) noexcept;
  std::optional<std::size_t> try_pop() noexcept;
  // Remove one selected entry and preserve the order of every other entry.
  std::optional<std::size_t> try_pop_at(std::size_t offset) noexcept;

private:
  std::vector<std::size_t> storage_;
  std::size_t head_ = 0;
  std::size_t tail_ = 0;
  std::size_t count_ = 0;
};

// One coalesced cell exists for every possible wake source.  The cell and its
// ready index are changed under one predicate mutex, closing the
// predicate-check-to-sleep lost-wake window without polling.
class BoundedServicePredicateSet {
public:
  // Publishes source state and reports whether the source became available.
  using Publication = bool (*)(void *) noexcept;
  using ReadGeneration = std::uint64_t (*)(void *) noexcept;
  BoundedServicePredicateSet(BoundedServiceMailboxSynchronization &sync,
                             std::size_t entry_count);
  BoundedServicePredicateSet(const BoundedServicePredicateSet &) = delete;
  BoundedServicePredicateSet &
  operator=(const BoundedServicePredicateSet &) = delete;

  std::size_t capacity() const noexcept;
  std::size_t pending() const noexcept;
  // Inspect ready predicates while the shared inbound mutex is held.
  std::size_t pending_locked() const noexcept;
  void publish(std::size_t index, std::uint64_t generation) noexcept;
  // Allocate and publish the next generation under the predicate mutex.
  std::uint64_t publish_next(std::size_t index) noexcept;
  void synchronize_publication(std::size_t index, Publication publication,
                               void *publication_context,
                               ReadGeneration read_generation,
                               void *generation_context) noexcept;
  // Reports actual wake-producing availability edges for one source.
  std::uint64_t notification_count(std::size_t index) const noexcept;
  std::optional<std::pair<std::size_t, std::uint64_t>> try_claim() noexcept;
  template <class Select>
  std::optional<std::pair<std::size_t, std::uint64_t>>
  try_claim_selected(Select &&select) noexcept {
    std::lock_guard lock(synchronization_.mutex);
    if (!count_)
      return std::nullopt;
    return try_claim_locked(select(count_));
  }
  void rearm_if_advanced(std::size_t index,
                         std::uint64_t observed_generation) noexcept;
  bool wait_claim(std::pair<std::size_t, std::uint64_t> &result,
                  bool &closed) noexcept;
  void close() noexcept;
  bool closed() const noexcept;

private:
  friend class BoundedServiceCoordinator;

  struct Entry {
    std::uint64_t generation = 0;
    std::uint64_t notifications = 0;
    bool armed = false;
  };

  void publish_locked(std::size_t index, std::uint64_t generation,
                      bool notify = true) noexcept;
  std::uint64_t publish_next_locked(std::size_t index) noexcept;
  std::optional<std::pair<std::size_t, std::uint64_t>>
  try_claim_locked(std::size_t offset = 0) noexcept;

  BoundedServiceMailboxSynchronization &synchronization_;
  std::vector<Entry> entries_;
  std::vector<std::size_t> ready_;
  std::size_t head_ = 0;
  std::size_t tail_ = 0;
  std::size_t count_ = 0;
  bool closed_ = false;
};

// Settlement reservations are acquired once per admitted request and remain
// live across every external stage.  A compact outcome may bind several
// reservations to one envelope; acknowledgement clears only the pending
// envelope association and does not return any member reservation.
template <class Outcome> class BoundedServiceSettlementPool {
public:
  class Reservation;
  class Lease;
  class Acknowledgement {
  public:
    Acknowledgement(const Acknowledgement &) = default;
    Acknowledgement &operator=(const Acknowledgement &) = default;

  private:
    friend class BoundedServiceSettlementPool;
    Acknowledgement(BoundedServiceSettlementPool &owner,
                    std::size_t envelope_index,
                    std::uint64_t generation) noexcept
        : owner_(&owner), envelope_index_(envelope_index),
          generation_(generation) {}
    BoundedServiceSettlementPool *owner_ = nullptr;
    std::size_t envelope_index_ = static_cast<std::size_t>(-1);
    std::uint64_t generation_ = 0;
  };

  BoundedServiceSettlementPool(BoundedServiceMailboxSynchronization &sync,
                               std::size_t capacity)
      : synchronization_(sync), reservation_states_(capacity),
        envelopes_(capacity), free_reservations_(capacity),
        free_envelopes_(capacity), ready_envelopes_(capacity) {
    if (!capacity)
      throw std::invalid_argument("bounded settlement capacity is zero");
    for (std::size_t index = 0; index < capacity; ++index) {
      free_reservations_.push_authorized(index);
      free_envelopes_.push_authorized(index);
    }
  }
  ~BoundedServiceSettlementPool() noexcept {
    std::lock_guard lock(synchronization_.mutex);
    if (live_reservations_ || pending_envelopes_ ||
        free_reservations_.size() != reservation_states_.size() ||
        free_envelopes_.size() != envelopes_.size() ||
        !ready_envelopes_.empty())
      invariant_fault();
  }
  BoundedServiceSettlementPool(const BoundedServiceSettlementPool &) = delete;
  BoundedServiceSettlementPool &
  operator=(const BoundedServiceSettlementPool &) = delete;

  std::size_t capacity() const noexcept { return reservation_states_.size(); }
  std::size_t live_reservations() const noexcept {
    std::lock_guard lock(synchronization_.mutex);
    return live_reservations_;
  }
  std::size_t free_reservations() const noexcept {
    std::lock_guard lock(synchronization_.mutex);
    return free_reservations_.size();
  }
  std::size_t pending_envelopes() const noexcept {
    std::lock_guard lock(synchronization_.mutex);
    return pending_envelopes_;
  }
  // Inspect pending settlement work while the shared inbound mutex is held.
  std::size_t pending_envelopes_locked() const noexcept {
    return pending_envelopes_;
  }

  std::optional<Reservation> try_acquire(std::uint64_t identity,
                                         std::uint64_t epoch) noexcept {
    std::lock_guard lock(synchronization_.mutex);
    if (!identity || !epoch)
      invariant_fault();
    const auto index = free_reservations_.try_pop();
    if (!index)
      return std::nullopt;
    auto &state = reservation_states_[*index];
    if (state.live || state.pending)
      invariant_fault();
    state = {identity, epoch, true, false};
    ++live_reservations_;
    return Reservation(*this, *index, identity, epoch);
  }

  Acknowledgement publish(Reservation &reservation, Outcome outcome) noexcept {
    Reservation *member = &reservation;
    return publish_batch(std::span<Reservation *const>(&member, 1),
                         std::move(outcome));
  }

  Acknowledgement publish_batch(std::span<Reservation *const> reservations,
                                Outcome outcome) noexcept {
    std::lock_guard lock(synchronization_.mutex);
    return publish_batch_locked(reservations, std::move(outcome));
  }

  // Independent device workers share one request right. Serialize only its
  // metadata envelopes, retaining the right until all workers have joined.
  // O(1) predicate/publication for this single member; the CV releases the
  // inbound mutex and declares the exact lower wait to shared CPU workers.
  Acknowledgement publish_serialized(Reservation &reservation,
                                     Outcome outcome) noexcept {
    std::unique_lock lock(synchronization_.mutex);
    const auto available = [&] {
      return closed_ || !reservation_state(reservation).pending;
    };
    CpuAsyncExecutionRuntime::blocking_wait_current(
        available, [&] { synchronization_.condition.wait(lock, available); });
    Reservation *member = &reservation;
    return publish_batch_locked(std::span<Reservation *const>(&member, 1),
                                std::move(outcome));
  }

  std::optional<Lease> try_take() noexcept {
    std::lock_guard lock(synchronization_.mutex);
    return take_locked();
  }

  // Select under the existing inbound mutex. The callback must be pure,
  // nonblocking and allocation-free; removal moves O(selected offset) indices
  // and retains the complete envelope. No callback payload or I/O runs here.
  template <class Select>
  std::optional<Lease> try_take_selected(Select &&select) noexcept {
    std::lock_guard lock(synchronization_.mutex);
    if (ready_envelopes_.empty())
      return std::nullopt;
    return take_locked(select(ready_envelopes_.size()));
  }

  std::optional<Lease> wait_take(bool &closed) noexcept {
    std::unique_lock lock(synchronization_.mutex);
    synchronization_.condition.wait(
        lock, [&] { return closed_ || !ready_envelopes_.empty(); });
    closed = closed_;
    return take_locked();
  }

  void close() noexcept {
    std::lock_guard lock(synchronization_.mutex);
    closed_ = true;
    synchronization_.notify_locked();
  }

  class Reservation {
  public:
    Reservation() = default;
    Reservation(const Reservation &) = delete;
    Reservation &operator=(const Reservation &) = delete;
    Reservation(Reservation &&other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          index_(std::exchange(other.index_, invalid_index())),
          identity_(std::exchange(other.identity_, 0)),
          epoch_(std::exchange(other.epoch_, 0)) {}
    Reservation &operator=(Reservation &&other) noexcept {
      if (this == &other)
        return *this;
      if (owner_)
        invariant_fault();
      owner_ = std::exchange(other.owner_, nullptr);
      index_ = std::exchange(other.index_, invalid_index());
      identity_ = std::exchange(other.identity_, 0);
      epoch_ = std::exchange(other.epoch_, 0);
      return *this;
    }
    ~Reservation() {
      if (owner_)
        invariant_fault();
    }

    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t epoch() const noexcept { return epoch_; }
    std::size_t index() const noexcept { return index_; }
    explicit operator bool() const noexcept { return owner_ != nullptr; }

    void retire() noexcept {
      if (!owner_)
        invariant_fault();
      auto *owner = std::exchange(owner_, nullptr);
      const auto index = std::exchange(index_, invalid_index());
      identity_ = 0;
      epoch_ = 0;
      owner->retire_reservation(index);
    }

  private:
    friend class BoundedServiceSettlementPool;
    Reservation(BoundedServiceSettlementPool &owner, std::size_t index,
                std::uint64_t identity, std::uint64_t epoch) noexcept
        : owner_(&owner), index_(index), identity_(identity), epoch_(epoch) {}
    static constexpr std::size_t invalid_index() noexcept {
      return static_cast<std::size_t>(-1);
    }
    BoundedServiceSettlementPool *owner_ = nullptr;
    std::size_t index_ = invalid_index();
    std::uint64_t identity_ = 0;
    std::uint64_t epoch_ = 0;
  };

  // Wait for one exact envelope generation without retaining request-owned
  // reservation objects that settlement may retire.
  void wait_acknowledged(const Acknowledgement &acknowledgement) noexcept {
    std::unique_lock lock(synchronization_.mutex);
    if (acknowledgement.owner_ != this ||
        acknowledgement.envelope_index_ >= envelopes_.size() ||
        !acknowledgement.generation_)
      invariant_fault();
    const auto acknowledged = [&] {
      return envelopes_[acknowledgement.envelope_index_]
                 .acknowledged_generation >= acknowledgement.generation_;
    };
    // Only this exact generation's blocked ACK declares a shared-worker wait.
    // The same predicate mutex is released by the CV, never by pool accounting.
    CpuAsyncExecutionRuntime::blocking_wait_current(acknowledged, [&] {
      synchronization_.condition.wait(lock, acknowledged);
    });
  }

  class Lease {
  public:
    Lease() = default;
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    Lease(Lease &&other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          envelope_index_(
              std::exchange(other.envelope_index_, invalid_index())),
          outcome_(std::move(other.outcome_)), first_identity_(other.first_identity_) {}
    Lease &operator=(Lease &&other) noexcept {
      if (this == &other)
        return *this;
      if (owner_)
        invariant_fault();
      owner_ = std::exchange(other.owner_, nullptr);
      envelope_index_ = std::exchange(other.envelope_index_, invalid_index());
      outcome_ = std::move(other.outcome_);
      first_identity_ = other.first_identity_;
      return *this;
    }
    ~Lease() {
      if (owner_)
        invariant_fault();
    }

    Outcome &outcome() noexcept {
      if (!owner_ || !outcome_)
        invariant_fault();
      return *outcome_;
    }
    std::size_t reservation_count() const noexcept {
      if (!owner_)
        invariant_fault();
      return owner_->reservation_count(envelope_index_);
    }
    std::size_t reservation_index_at(std::size_t member) const noexcept {
      if (!owner_)
        invariant_fault();
      return owner_->reservation_index_at(envelope_index_, member);
    }
    std::pair<std::uint64_t, std::uint64_t>
    first_reservation_identity() const noexcept {
      if (!owner_)
        invariant_fault();
      // Captured with the envelope under its existing inbound mutex. No
      // independently sampled reservation container is read after handoff.
      return first_identity_;
    }

    void acknowledge() noexcept {
      if (!owner_ || !outcome_)
        invariant_fault();
      outcome_.reset();
      auto *owner = std::exchange(owner_, nullptr);
      const auto index = std::exchange(envelope_index_, invalid_index());
      owner->acknowledge(index);
    }

  private:
    friend class BoundedServiceSettlementPool;
    Lease(BoundedServiceSettlementPool &owner, std::size_t envelope_index,
          Outcome outcome, std::pair<std::uint64_t, std::uint64_t> identity) noexcept
        : owner_(&owner), envelope_index_(envelope_index),
          outcome_(std::move(outcome)), first_identity_(identity) {}
    static constexpr std::size_t invalid_index() noexcept {
      return static_cast<std::size_t>(-1);
    }
    BoundedServiceSettlementPool *owner_ = nullptr;
    std::size_t envelope_index_ = invalid_index();
    std::optional<Outcome> outcome_;
    std::pair<std::uint64_t, std::uint64_t> first_identity_{};
  };

private:
  friend class BoundedServiceCoordinator;

  struct ReservationState {
    std::uint64_t identity = 0;
    std::uint64_t epoch = 0;
    bool live = false;
    bool pending = false;
    std::size_t next_in_envelope = invalid_index();
  };
  struct Envelope {
    std::optional<Outcome> outcome;
    std::size_t first_reservation = invalid_index();
    std::size_t member_count = 0;
    std::uint64_t publication_generation = 0;
    std::uint64_t acknowledged_generation = 0;
  };

  // Only the coordinator expands this inventory, holding the inbound mutex.
  // Preparation may allocate but leaves all published indices unchanged.
  void prepare_reserve_locked(std::size_t capacity) {
    reservation_states_.reserve(capacity);
    envelopes_.reserve(capacity);
    free_reservations_.reserve(capacity);
    free_envelopes_.reserve(capacity);
    ready_envelopes_.reserve(capacity);
  }

  void publish_reserve_locked(std::size_t capacity) noexcept {
    const auto previous = reservation_states_.size();
    if (capacity <= previous)
      return;
    reservation_states_.resize(capacity);
    envelopes_.resize(capacity);
    for (std::size_t index = previous; index < capacity; ++index) {
      free_reservations_.push_authorized(index);
      free_envelopes_.push_authorized(index);
    }
  }

  static constexpr std::size_t invalid_index() noexcept {
    return static_cast<std::size_t>(-1);
  }

  // Called with the inbound mutex. O(number of members + Outcome move);
  // no allocation, provider work, resource disposal or completion wait.
  Acknowledgement
  publish_batch_locked(std::span<Reservation *const> reservations,
                       Outcome outcome) noexcept {
    if (closed_ || reservations.empty() ||
        reservations.size() > reservation_states_.size())
      invariant_fault();
    const auto envelope_index = free_envelopes_.try_pop();
    if (!envelope_index)
      invariant_fault();
    auto &envelope = envelopes_[*envelope_index];
    if (envelope.outcome || envelope.member_count ||
        envelope.first_reservation != invalid_index())
      invariant_fault();
    if (envelope.publication_generation ==
        std::numeric_limits<std::uint64_t>::max())
      invariant_fault();
    const auto generation = ++envelope.publication_generation;
    envelope.outcome.emplace(std::move(outcome));
    std::size_t previous = invalid_index();
    for (auto *reservation : reservations) {
      // Validate immediately before marking so a duplicate member is fatal.
      validate_available_reservation(*reservation);
      auto &state = reservation_states_[reservation->index_];
      state.pending = true;
      state.next_in_envelope = invalid_index();
      if (previous == invalid_index())
        envelope.first_reservation = reservation->index_;
      else
        reservation_states_[previous].next_in_envelope = reservation->index_;
      previous = reservation->index_;
      ++envelope.member_count;
    }
    ++pending_envelopes_;
    ready_envelopes_.push_authorized(*envelope_index);
    synchronization_.notify_locked();
    return Acknowledgement(*this, *envelope_index, generation);
  }

  const ReservationState &
  reservation_state(const Reservation &reservation) const noexcept {
    if (reservation.owner_ != this ||
        reservation.index_ >= reservation_states_.size())
      invariant_fault();
    const auto &state = reservation_states_[reservation.index_];
    if (!state.live || state.identity != reservation.identity_ ||
        state.epoch != reservation.epoch_)
      invariant_fault();
    return state;
  }
  void validate_available_reservation(
      const Reservation &reservation) const noexcept {
    if (reservation_state(reservation).pending)
      invariant_fault();
  }
  std::optional<Lease> take_locked(std::size_t offset = 0) noexcept {
    const auto index = ready_envelopes_.try_pop_at(offset);
    if (!index)
      return std::nullopt;
    auto &envelope = envelopes_[*index];
    if (!envelope.outcome || !envelope.member_count ||
        envelope.first_reservation == invalid_index())
      invariant_fault();
    Outcome outcome = std::move(*envelope.outcome);
    envelope.outcome.reset();
    const auto &first = reservation_states_[envelope.first_reservation];
    return Lease(*this, *index, std::move(outcome), {first.identity, first.epoch});
  }
  std::size_t reservation_count(std::size_t envelope_index) const noexcept {
    if (envelope_index >= envelopes_.size() ||
        !envelopes_[envelope_index].member_count)
      invariant_fault();
    return envelopes_[envelope_index].member_count;
  }
  std::size_t reservation_index_at(std::size_t envelope_index,
                                   std::size_t member) const noexcept {
    if (envelope_index >= envelopes_.size())
      invariant_fault();
    const auto &envelope = envelopes_[envelope_index];
    if (member >= envelope.member_count)
      invariant_fault();
    auto index = envelope.first_reservation;
    for (std::size_t offset = 0; offset < member; ++offset) {
      if (index >= reservation_states_.size())
        invariant_fault();
      index = reservation_states_[index].next_in_envelope;
    }
    if (index >= reservation_states_.size())
      invariant_fault();
    return index;
  }
  void acknowledge(std::size_t envelope_index) noexcept {
    std::lock_guard lock(synchronization_.mutex);
    if (envelope_index >= envelopes_.size() ||
        !envelopes_[envelope_index].member_count || !pending_envelopes_)
      invariant_fault();
    auto &envelope = envelopes_[envelope_index];
    auto reservation_index = envelope.first_reservation;
    for (std::size_t member = 0; member < envelope.member_count; ++member) {
      if (reservation_index >= reservation_states_.size() ||
          !reservation_states_[reservation_index].live ||
          !reservation_states_[reservation_index].pending)
        invariant_fault();
      auto &state = reservation_states_[reservation_index];
      const auto next = state.next_in_envelope;
      state.pending = false;
      state.next_in_envelope = invalid_index();
      reservation_index = next;
    }
    if (reservation_index != invalid_index())
      invariant_fault();
    envelope.first_reservation = invalid_index();
    envelope.member_count = 0;
    envelope.acknowledged_generation = envelope.publication_generation;
    --pending_envelopes_;
    free_envelopes_.push_authorized(envelope_index);
    synchronization_.notify_locked();
  }
  void retire_reservation(std::size_t index) noexcept {
    std::lock_guard lock(synchronization_.mutex);
    if (index >= reservation_states_.size())
      invariant_fault();
    auto &state = reservation_states_[index];
    if (!state.live || state.pending || !live_reservations_)
      invariant_fault();
    state = {};
    --live_reservations_;
    free_reservations_.push_authorized(index);
    synchronization_.notify_locked();
  }
  [[noreturn]] static void
  invariant_fault(const vulformer::SourceLocation location =
                      vulformer::SourceLocation::current()) noexcept {
    process_fatal_invariant("bounded service settlement", location);
  }

  BoundedServiceMailboxSynchronization &synchronization_;
  std::vector<ReservationState> reservation_states_;
  std::vector<Envelope> envelopes_;
  BoundedServiceIndexRing free_reservations_;
  BoundedServiceIndexRing free_envelopes_;
  BoundedServiceIndexRing ready_envelopes_;
  std::size_t live_reservations_ = 0;
  std::size_t pending_envelopes_ = 0;
  bool closed_ = false;
};

// A fixed claim owner is the canonical coordinator-to-worker handoff.  Slots
// and both index rings are prepared at construction.  Publishing and taking a
// valid claim move only already-prepared storage and cannot allocate.
template <class Claim> class BoundedServiceClaimOwner {
public:
  // Reserve one fixed outbound slot before a coordinator performs a claim
  // search that may itself publish other work into the same bounded owner.
  class PublicationReservation {
  public:
    PublicationReservation() = default;
    PublicationReservation(const PublicationReservation &) = delete;
    PublicationReservation &operator=(const PublicationReservation &) = delete;
    PublicationReservation(PublicationReservation &&other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          index_(std::exchange(other.index_, invalid_index())) {}
    PublicationReservation &operator=(PublicationReservation &&other) noexcept {
      if (this == &other)
        return *this;
      if (owner_)
        invariant_fault();
      owner_ = std::exchange(other.owner_, nullptr);
      index_ = std::exchange(other.index_, invalid_index());
      return *this;
    }
    ~PublicationReservation() {
      if (owner_)
        invariant_fault();
    }

    void publish(Claim claim) noexcept {
      if (!owner_)
        invariant_fault();
      auto *owner = std::exchange(owner_, nullptr);
      const auto index = std::exchange(index_, invalid_index());
      owner->publish_reserved(index, std::move(claim));
    }

    // Return authority that was reserved but never published.
    void release_unpublished() noexcept {
      if (!owner_)
        invariant_fault();
      auto *owner = std::exchange(owner_, nullptr);
      const auto index = std::exchange(index_, invalid_index());
      owner->release_reserved(index);
    }

  private:
    friend class BoundedServiceClaimOwner;
    PublicationReservation(BoundedServiceClaimOwner &owner,
                           std::size_t index) noexcept
        : owner_(&owner), index_(index) {}
    static constexpr std::size_t invalid_index() noexcept {
      return static_cast<std::size_t>(-1);
    }
    [[noreturn]] static void
    invariant_fault(const vulformer::SourceLocation location =
                        vulformer::SourceLocation::current()) noexcept {
      process_fatal_invariant("bounded service publication reservation",
                              location);
    }
    BoundedServiceClaimOwner *owner_ = nullptr;
    std::size_t index_ = invalid_index();
  };

  class Lease {
  public:
    Lease() = default;
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    Lease(Lease &&other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          index_(std::exchange(other.index_, invalid_index())),
          claim_(std::move(other.claim_)) {}
    Lease &operator=(Lease &&other) noexcept {
      if (this == &other)
        return *this;
      if (owner_)
        invariant_fault();
      owner_ = std::exchange(other.owner_, nullptr);
      index_ = std::exchange(other.index_, invalid_index());
      claim_ = std::move(other.claim_);
      return *this;
    }
    ~Lease() {
      if (owner_)
        invariant_fault();
    }

    Claim &claim() noexcept {
      if (!owner_ || !claim_)
        invariant_fault();
      return *claim_;
    }
    const Claim &claim() const noexcept {
      if (!owner_ || !claim_)
        invariant_fault();
      return *claim_;
    }
    explicit operator bool() const noexcept { return owner_ != nullptr; }
    void retire() noexcept {
      if (!owner_ || !claim_)
        invariant_fault();
      claim_.reset();
      auto *owner = std::exchange(owner_, nullptr);
      const auto index = std::exchange(index_, invalid_index());
      owner->retire(index);
    }

  private:
    friend class BoundedServiceClaimOwner;
    Lease(BoundedServiceClaimOwner &owner, std::size_t index,
          Claim claim) noexcept
        : owner_(&owner), index_(index), claim_(std::move(claim)) {}
    static constexpr std::size_t invalid_index() noexcept {
      return static_cast<std::size_t>(-1);
    }
    [[noreturn]] static void
    invariant_fault(const vulformer::SourceLocation location =
                        vulformer::SourceLocation::current()) noexcept {
      process_fatal_invariant("bounded service claim lease", location);
    }
    BoundedServiceClaimOwner *owner_ = nullptr;
    std::size_t index_ = invalid_index();
    std::optional<Claim> claim_;
  };

  BoundedServiceClaimOwner(std::mutex &mutex,
                           std::condition_variable &condition,
                           std::size_t capacity)
      : mutex_(mutex), condition_(condition), slots_(capacity), free_(capacity),
        ready_(capacity) {
    if (!capacity)
      throw std::invalid_argument("bounded service claim capacity is zero");
    for (std::size_t index = 0; index < capacity; ++index)
      free_.push_authorized(index);
  }
  ~BoundedServiceClaimOwner() noexcept {
    std::lock_guard lock(mutex_);
    if (live_ || ready_.size() || free_.size() != slots_.size())
      invariant_fault();
  }
  BoundedServiceClaimOwner(const BoundedServiceClaimOwner &) = delete;
  BoundedServiceClaimOwner &
  operator=(const BoundedServiceClaimOwner &) = delete;

  void reserve(std::size_t capacity) {
    // O(capacity) metadata growth, preserving live indices and FIFO order.
    std::lock_guard lock(mutex_);
    if (capacity > slots_.size()) {
      prepare_reserve_locked(capacity);
      publish_reserve_locked(capacity);
    }
  }

  std::size_t capacity() const noexcept {
    std::lock_guard lock(mutex_);
    return slots_.size();
  }
  std::size_t live() const noexcept {
    std::lock_guard lock(mutex_);
    return live_;
  }
  // Inspect live claims while the enclosing owner already holds the mutex.
  std::size_t live_locked() const noexcept { return live_; }

  // Exclude one slot from concurrent publications until the coordinator has
  // either formed its outbound claim or proved that no claim is available.
  std::optional<PublicationReservation> try_reserve_publication() noexcept {
    std::lock_guard lock(mutex_);
    if (closed_)
      invariant_fault();
    const auto index = free_.try_pop();
    if (!index)
      return std::nullopt;
    if (slots_[*index])
      invariant_fault();
    ++live_;
    return PublicationReservation(*this, *index);
  }

  bool try_publish(Claim claim) noexcept {
    std::lock_guard lock(mutex_);
    return try_publish_locked(std::move(claim));
  }

  // Publish through storage whose enclosing owner already holds the mutex.
  bool try_publish_locked(Claim claim) noexcept {
    if (closed_)
      invariant_fault();
    const auto index = free_.try_pop();
    if (!index)
      return false;
    if (slots_[*index])
      invariant_fault();
    slots_[*index].emplace(std::move(claim));
    ++live_;
    ready_.push_authorized(*index);
    condition_.notify_one();
    return true;
  }

  void publish_authorized(Claim claim) noexcept {
    if (!try_publish(std::move(claim)))
      invariant_fault();
  }

  std::optional<Lease> try_take() noexcept {
    std::lock_guard lock(mutex_);
    return take_locked();
  }

  std::optional<Lease> wait_take(bool &closed) noexcept {
    std::unique_lock lock(mutex_);
    condition_.wait(lock, [&] { return closed_ || !ready_.empty(); });
    closed = closed_;
    return take_locked();
  }

  void close() noexcept {
    std::lock_guard lock(mutex_);
    close_locked();
  }

  // Waits until every published, reserved, or executing claim has returned to
  // fixed storage after admission has been closed.
  void wait_drained() noexcept {
    std::unique_lock lock(mutex_);
    if (!closed_)
      invariant_fault();
    condition_.wait(lock, [&] { return live_ == 0; });
  }

  // Close this lane while its shared enclosing mutex is already held.
  void close_locked() noexcept {
    closed_ = true;
    condition_.notify_all();
  }

private:
  friend class BoundedServiceCoordinator;

  void prepare_reserve_locked(std::size_t capacity) {
    slots_.reserve(capacity);
    free_.reserve(capacity);
    ready_.reserve(capacity);
  }

  void publish_reserve_locked(std::size_t capacity) noexcept {
    const auto previous = slots_.size();
    if (capacity <= previous)
      return;
    slots_.resize(capacity);
    for (std::size_t index = previous; index < capacity; ++index)
      free_.push_authorized(index);
  }

  void publish_reserved(std::size_t index, Claim claim) noexcept {
    std::lock_guard lock(mutex_);
    if (closed_ || index >= slots_.size() || slots_[index] || !live_)
      invariant_fault();
    slots_[index].emplace(std::move(claim));
    ready_.push_authorized(index);
    condition_.notify_one();
  }

  void release_reserved(std::size_t index) noexcept {
    std::lock_guard lock(mutex_);
    if (index >= slots_.size() || slots_[index] || !live_)
      invariant_fault();
    --live_;
    free_.push_authorized(index);
    condition_.notify_all();
  }

  std::optional<Lease> take_locked() noexcept {
    const auto index = ready_.try_pop();
    if (!index)
      return std::nullopt;
    if (*index >= slots_.size() || !slots_[*index])
      invariant_fault();
    Claim claim = std::move(*slots_[*index]);
    slots_[*index].reset();
    return Lease(*this, *index, std::move(claim));
  }
  void retire(std::size_t index) noexcept {
    std::lock_guard lock(mutex_);
    if (index >= slots_.size() || slots_[index] || !live_)
      invariant_fault();
    --live_;
    free_.push_authorized(index);
    condition_.notify_all();
  }
  [[noreturn]] static void
  invariant_fault(const vulformer::SourceLocation location =
                      vulformer::SourceLocation::current()) noexcept {
    process_fatal_invariant("bounded service claim owner", location);
  }

  std::mutex &mutex_;
  std::condition_variable &condition_;
  std::vector<std::optional<Claim>> slots_;
  BoundedServiceIndexRing free_;
  BoundedServiceIndexRing ready_;
  std::size_t live_ = 0;
  bool closed_ = false;
};

} // namespace vulformer
