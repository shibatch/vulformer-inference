#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
#include VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
#endif
#include "core/source_location.hpp"
#include "execution/service_runtime/bounded_service_coordinator.hpp"

#include "execution/cpu_provider/cpu_execution_runtime.hpp"

#include <algorithm>
#include <limits>

namespace vulformer {

// Transfer the unique cutoff without copying or abandoning publication duty.
BoundedServiceCoordinator::ClosePublication::ClosePublication(
    ClosePublication &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), command_(other.command_) {}

BoundedServiceCoordinator::ClosePublication &
BoundedServiceCoordinator::ClosePublication::operator=(
    ClosePublication &&other) noexcept {
  // An occupied destination cannot silently lose an armed Close command.
  if (this == &other)
    return *this;
  if (owner_)
    BoundedServiceCoordinator::invariant_fault();
  owner_ = std::exchange(other.owner_, nullptr);
  command_ = other.command_;
  return *this;
}

BoundedServiceCoordinator::ClosePublication::~ClosePublication() {
  // Unlike a recoverable pending candidate, cutoff is irreversible: dropping
  // its sole publisher would leave the coordinator permanently undrainable.
  if (owner_)
    BoundedServiceCoordinator::invariant_fault();
}

// Transfer publication ownership to the existing dedicated Close record.
void BoundedServiceCoordinator::ClosePublication::publish() noexcept {
  if (!owner_)
    BoundedServiceCoordinator::invariant_fault();
  auto *owner = std::exchange(owner_, nullptr);
  owner->publish_armed_close(command_);
}

BoundedServiceCoordinator::PendingReservation::PendingReservation(
    PendingReservation &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)) {}

BoundedServiceCoordinator::PendingReservation &
BoundedServiceCoordinator::PendingReservation::operator=(
    PendingReservation &&other) noexcept {
  if (this == &other)
    return *this;
  if (owner_)
    BoundedServiceCoordinator::invariant_fault();
  owner_ = std::exchange(other.owner_, nullptr);
  return *this;
}

BoundedServiceCoordinator::PendingReservation::~PendingReservation() {
  if (owner_)
    BoundedServiceCoordinator::invariant_fault();
}

void BoundedServiceCoordinator::PendingReservation::abandon() noexcept {
  if (!owner_)
    BoundedServiceCoordinator::invariant_fault();
  auto *owner = std::exchange(owner_, nullptr);
  owner->abandon_pending_reservation();
}

BoundedServiceCoordinator::OutboundRetirementHandoff::OutboundRetirementHandoff(
    OutboundRetirementHandoff &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)) {}

BoundedServiceCoordinator::OutboundRetirementHandoff &
BoundedServiceCoordinator::OutboundRetirementHandoff::operator=(
    OutboundRetirementHandoff &&other) noexcept {
  if (this == &other)
    return *this;
  if (owner_)
    BoundedServiceCoordinator::invariant_fault();
  owner_ = std::exchange(other.owner_, nullptr);
  return *this;
}

BoundedServiceCoordinator::OutboundRetirementHandoff::
    ~OutboundRetirementHandoff() {
  if (owner_)
    BoundedServiceCoordinator::invariant_fault();
}

// Complete a returned-slot handoff with the untargeted local-work wake.
void BoundedServiceCoordinator::OutboundRetirementHandoff::
    publish_local_ready() noexcept {
  if (!owner_)
    BoundedServiceCoordinator::invariant_fault();
  auto *owner = std::exchange(owner_, nullptr);
  owner->finish_outbound_retirement(false, 0);
}

// Complete a returned-slot handoff with one coalesced request-control wake.
void BoundedServiceCoordinator::OutboundRetirementHandoff::
    publish_request_control(std::size_t request_index) noexcept {
  if (!owner_)
    BoundedServiceCoordinator::invariant_fault();
  auto *owner = std::exchange(owner_, nullptr);
  owner->finish_outbound_retirement(true, request_index);
}

// Publish the completed generation and its wake as one inbound transaction.
void BoundedServiceCoordinator::OutboundRetirementHandoff::
    publish_request_control(
        std::size_t request_index,
        std::atomic<std::uint64_t> &completed_generation,
        std::uint64_t generation) noexcept {
  if (!owner_ || !generation)
    BoundedServiceCoordinator::invariant_fault();
  auto *owner = std::exchange(owner_, nullptr);
  owner->finish_outbound_retirement(true, request_index, &completed_generation,
                                    generation);
}

BoundedServiceCoordinator::BoundedServiceCoordinator(
    BoundedServiceMailboxRequirements requirements,
    BoundedServiceCoordinatorCallbacks callbacks)
    : requirements_(requirements), callbacks_(callbacks),
      settlements_(inbound_, requirements.settlement_reservations),
      controls_(inbound_.mutex, inbound_.condition,
                requirements.control_authorities),
      readiness_(inbound_, requirements.execution_ready_entries),
      provider_notifiers_(requirements.provider_readiness_sources),
      request_control_armed_(requirements.settlement_reservations) {
  const auto derived = derive_bounded_service_mailbox_requirements(
      requirements.active_requests, requirements.pending_submissions,
      requirements.provider_readiness_sources,
      requirements.settlement_reservations);
  if (requirements_.settlement_reservations !=
          derived.settlement_reservations ||
      requirements_.settlement_envelopes != derived.settlement_envelopes ||
      requirements_.execution_ready_entries !=
          derived.execution_ready_entries ||
      requirements_.control_authorities != derived.control_authorities ||
      requirements_.primary_claim_slots != derived.primary_claim_slots ||
      requirements_.primary_ready_indices != derived.primary_ready_indices ||
      requirements_.primary_batch_descriptors !=
          derived.primary_batch_descriptors ||
      requirements_.cancellation_claim_slots !=
          derived.cancellation_claim_slots ||
      requirements_.cancellation_ready_indices !=
          derived.cancellation_ready_indices ||
      !callbacks_.context || !callbacks_.request_control ||
      !callbacks_.execution_ready || !callbacks_.after_event ||
      !callbacks_.drained_after_close || !callbacks_.stopped)
    throw std::invalid_argument("bounded service coordinator is invalid");
  for (std::size_t index = 0; index < provider_notifiers_.size(); ++index) {
    provider_notifiers_[index].owner = this;
    provider_notifiers_[index].provider_index = index;
  }
}

BoundedServiceCoordinator::~BoundedServiceCoordinator() noexcept {
  join();
  if (coordinator_launched_ && !coordinator_stopped_)
    invariant_fault();
}

// Publish the fully constructed callback owner before its thread can invoke
// any callback.
void BoundedServiceCoordinator::launch() {
  if (coordinator_launched_ || coordinator_.joinable())
    throw std::logic_error("bounded service coordinator is already launched");
  coordinator_ = std::thread([this] { run(); });
  coordinator_launched_ = true;
}

bool BoundedServiceCoordinator::launched() const noexcept {
  return coordinator_launched_;
}

BoundedServiceMailboxRequirements
BoundedServiceCoordinator::requirements() const noexcept {
  std::lock_guard lock(inbound_.mutex);
  return requirements_;
}

void BoundedServiceCoordinator::reserve_request_slots(
    std::size_t capacity, std::size_t pending, std::size_t settlements) {
  // O(A+D+P) metadata growth under the inbound mutex: A execution slots,
  // D admitted settlement/control roots, P pending ingress rights. Vector and
  // ring growth can allocate/copy; lower *_locked operations share this mutex.
  // No worker callback, external lock or completion wait runs in this scope.
  // Keep the execution width independent of already funded admission roots.
  std::lock_guard lock(inbound_.mutex);
  if (capacity <= requirements_.active_requests &&
      capacity <= requirements_.settlement_reservations &&
      pending <= requirements_.pending_submissions &&
      settlements <= requirements_.settlement_reservations)
    return;
  capacity = std::max(capacity, requirements_.active_requests);
  settlements = std::max({capacity, settlements,
                           requirements_.settlement_reservations});
  const auto planned = derive_bounded_service_mailbox_requirements(
      std::max(requirements_.active_requests, capacity),
      std::max(requirements_.pending_submissions, pending),
      requirements_.provider_readiness_sources, settlements);
  request_control_armed_.reserve(settlements);
  settlements_.prepare_reserve_locked(settlements);
  controls_.prepare_reserve_locked(planned.control_authorities);
  settlements_.publish_reserve_locked(settlements);
  controls_.publish_reserve_locked(planned.control_authorities);
  request_control_armed_.resize(settlements);
  requirements_ = planned;
}

std::optional<BoundedServiceCoordinator::SettlementReservation>
BoundedServiceCoordinator::try_acquire_settlement(
    std::uint64_t identity, std::uint64_t epoch) noexcept {
  return settlements_.try_acquire(identity, epoch);
}

BoundedServiceCoordinator::SettlementAcknowledgement
BoundedServiceCoordinator::publish_settlement(
    SettlementReservation &reservation,
    BoundedServiceCoordinatorCommand command) noexcept {
  if (!command.execute || !command.context)
    invariant_fault();
  return settlements_.publish(reservation, command);
}

BoundedServiceCoordinator::SettlementAcknowledgement
BoundedServiceCoordinator::publish_serialized_settlement(
    SettlementReservation &reservation,
    BoundedServiceCoordinatorCommand command) noexcept {
  if (!command.execute || !command.context)
    invariant_fault();
  return settlements_.publish_serialized(reservation, command);
}

BoundedServiceCoordinator::SettlementAcknowledgement
BoundedServiceCoordinator::publish_settlement_batch(
    std::span<SettlementReservation *const> reservations,
    BoundedServiceCoordinatorCommand command) noexcept {
  if (!command.execute || !command.context)
    invariant_fault();
  return settlements_.publish_batch(reservations, command);
}

void BoundedServiceCoordinator::wait_settlement_acknowledged(
    const SettlementAcknowledgement &acknowledgement) noexcept {
  settlements_.wait_acknowledged(acknowledgement);
}

std::optional<BoundedServiceCoordinator::PendingReservation>
BoundedServiceCoordinator::try_reserve_pending() noexcept {
  std::lock_guard lock(inbound_.mutex);
  if (close_armed_ || close_consumed_ ||
      pending_submission_count_ == requirements_.pending_submissions)
    return std::nullopt;
  ++pending_submission_count_;
  ++unpublished_pending_count_;
  return PendingReservation(*this);
}

void BoundedServiceCoordinator::publish_pending(
    PendingReservation reservation, BoundedServiceCoordinatorCommand command,
    std::uint64_t &sequence) noexcept {
  std::span reservations(&reservation, 1);
  publish_pending_batch(reservations, command, sequence);
}

void BoundedServiceCoordinator::publish_pending_batch(
    std::span<PendingReservation> reservations,
    BoundedServiceCoordinatorCommand command,
    std::uint64_t &sequence) noexcept {
  if (!command.execute || !command.context || reservations.empty())
    invariant_fault();
  for (const auto &reservation : reservations)
    if (reservation.owner_ != this)
      invariant_fault();
  // O(B) consumption of B fixed rights plus O(1) deferred Close handoff;
  // payload execution remains outside this inbound monitor.
  std::lock_guard lock(inbound_.mutex);
  if (close_consumed_ || pending_submission_count_ < reservations.size() ||
      unpublished_pending_count_ < reservations.size())
    invariant_fault();
  if (next_ingress_sequence_ == std::numeric_limits<std::uint64_t>::max())
    invariant_fault();
  sequence = next_ingress_sequence_++;
  if (!publish_control_locked({BoundedServiceControlKind::PendingSubmission, 0,
                               reservations.size(), sequence, command}))
    invariant_fault();
  unpublished_pending_count_ -= reservations.size();
  publish_close_if_ready_locked();
  inbound_.notify_locked();
  for (auto &reservation : reservations)
    reservation.owner_ = nullptr;
}

bool BoundedServiceCoordinator::try_publish_pending(
    BoundedServiceCoordinatorCommand command,
    std::uint64_t &sequence) noexcept {
  auto reservation = try_reserve_pending();
  if (!reservation)
    return false;
  publish_pending(std::move(*reservation), command, sequence);
  return true;
}

void BoundedServiceCoordinator::abandon_pending_reservation() noexcept {
  // O(1) counter return and possible dedicated Close publication, no callbacks.
  std::lock_guard lock(inbound_.mutex);
  if (!pending_submission_count_ || !unpublished_pending_count_)
    invariant_fault();
  --pending_submission_count_;
  --unpublished_pending_count_;
  publish_close_if_ready_locked();
  inbound_.notify_locked();
}

void BoundedServiceCoordinator::publish_request_control(
    std::size_t request_index) noexcept {
  std::lock_guard lock(inbound_.mutex);
  publish_request_control_locked(request_index);
}

// Coalesce one request-control index while the shared inbound mutex is held.
void BoundedServiceCoordinator::publish_request_control_locked(
    std::size_t request_index) noexcept {
  if (request_index >= request_control_armed_.size())
    invariant_fault();
  if (request_control_armed_[request_index])
    return;
  if (next_ingress_sequence_ == std::numeric_limits<std::uint64_t>::max())
    invariant_fault();
  request_control_armed_[request_index] = true;
  if (!publish_control_locked({BoundedServiceControlKind::Request,
                               request_index,
                               0,
                               next_ingress_sequence_++,
                               {}}))
    invariant_fault();
}

void BoundedServiceCoordinator::publish_gate(
    BoundedServiceControlKind kind, BoundedServiceCoordinatorCommand command) {
  if (!command.execute || !command.context)
    throw std::invalid_argument("bounded service control command is invalid");
  std::unique_lock lock(inbound_.mutex);
  if (kind == BoundedServiceControlKind::Start) {
    inbound_.condition.wait(lock, [&] { return !start_armed_; });
    start_armed_ = true;
  } else if (kind == BoundedServiceControlKind::Snapshot) {
    inbound_.condition.wait(lock, [&] { return !snapshot_armed_; });
    snapshot_armed_ = true;
  } else {
    invariant_fault();
  }
  if (next_ingress_sequence_ == std::numeric_limits<std::uint64_t>::max())
    invariant_fault();
  if (!publish_control_locked({kind, 0, 0, next_ingress_sequence_++, command}))
    invariant_fault();
  inbound_.condition.wait(lock, [&] {
    return kind == BoundedServiceControlKind::Start ? !start_armed_
                                                    : !snapshot_armed_;
  });
}

void BoundedServiceCoordinator::publish_start(
    BoundedServiceCoordinatorCommand command) {
  publish_gate(BoundedServiceControlKind::Start, command);
}

// Publish one ordinary snapshot before cutoff and wait for its exact command;
// shared callbacks declare each actual predicate, not the surrounding command.
bool BoundedServiceCoordinator::publish_snapshot(
    BoundedServiceCoordinatorCommand command) {
  if (!command.execute || !command.context)
    throw std::invalid_argument("bounded service control command is invalid");
  std::unique_lock lock(inbound_.mutex);
  const auto publication_available = [&] {
    return !snapshot_armed_ || close_armed_ || close_consumed_ ||
           coordinator_stopped_;
  };
  CpuAsyncExecutionRuntime::blocking_wait_current(publication_available, [&] {
    inbound_.condition.wait(lock, publication_available);
  });
  if (close_armed_ || close_consumed_ || coordinator_stopped_)
    return false;
  snapshot_armed_ = true;
  if (next_ingress_sequence_ == std::numeric_limits<std::uint64_t>::max())
    invariant_fault();
  if (!publish_control_locked({BoundedServiceControlKind::Snapshot, 0, 0,
                               next_ingress_sequence_++, command}))
    invariant_fault();
  const auto acknowledged = [&] { return !snapshot_armed_; };
  CpuAsyncExecutionRuntime::blocking_wait_current(
      acknowledged, [&] { inbound_.condition.wait(lock, acknowledged); });
  return true;
}

void BoundedServiceCoordinator::request_observation() noexcept {
  if (!callbacks_.observe)
    return;
  // O(1) observation bit and mailbox generation. Close shares this ingress
  // lock. No callback or completion wait runs while the lock is held.
  std::lock_guard lock(inbound_.mutex);
  if (!close_armed_ && !close_consumed_ && !coordinator_stopped_ &&
      !observation_requested_.exchange(true, std::memory_order_relaxed))
    inbound_.notify_locked();
}

bool BoundedServiceCoordinator::publish_continuation(
    BoundedServiceCoordinatorCommand command) {
  if (!command.execute || !command.context)
    throw std::invalid_argument("bounded service control command is invalid");
  std::unique_lock lock(inbound_.mutex);
  const auto publication_available = [&] {
    return !snapshot_armed_ || coordinator_stopped_;
  };
  // A continuation may be published by an M17 shared worker. Declare only
  // the actual coordinator predicate wait so unrelated Runnable work can use
  // an on-demand spare while this worker owns no executable service work.
  CpuAsyncExecutionRuntime::blocking_wait_current(publication_available, [&] {
    inbound_.condition.wait(lock, publication_available);
  });
  if (coordinator_stopped_)
    return false;
  snapshot_armed_ = true;
  if (next_ingress_sequence_ == std::numeric_limits<std::uint64_t>::max())
    invariant_fault();
  if (!publish_control_locked({BoundedServiceControlKind::Snapshot, 0, 0,
                               next_ingress_sequence_++, command}))
    invariant_fault();
  const auto acknowledged = [&] { return !snapshot_armed_; };
  CpuAsyncExecutionRuntime::blocking_wait_current(
      acknowledged, [&] { inbound_.condition.wait(lock, acknowledged); });
  return true;
}

std::optional<BoundedServiceCoordinator::ClosePublication>
BoundedServiceCoordinator::arm_close_cutoff(
    BoundedServiceCoordinatorCommand command) noexcept {
  if (!command.execute || !command.context)
    invariant_fault();
  std::lock_guard lock(inbound_.mutex);
  if (close_armed_ || close_consumed_)
    return std::nullopt;
  close_armed_ = true;
  inbound_.notify_locked();
  return ClosePublication(*this, command);
}

// Preserve ordinary precommit publication; only cutoff needs a continuation.
// The private right is caller-owned throughout both gates, so its ownership
// field needs no mailbox lock and Close cannot drain before it is consumed.
void BoundedServiceCoordinator::publish_pending_precommit(
    const PendingReservation &reservation,
    BoundedServiceCoordinatorCommand command) {
  if (reservation.owner_ != this)
    invariant_fault();
  if (publish_snapshot(command))
    return;
  {
    std::lock_guard lock(inbound_.mutex);
    if (!unpublished_pending_count_ || close_consumed_ || coordinator_stopped_)
      invariant_fault();
  }
  if (!publish_continuation(command))
    invariant_fault();
}

void BoundedServiceCoordinator::publish_armed_close(
    BoundedServiceCoordinatorCommand command) noexcept {
  if (!command.execute || !command.context)
    invariant_fault();
  // O(1) fixed-command handoff. Earlier private rights may require a caller's
  // admission lock to retire, so publication must not wait while owning it.
  std::lock_guard lock(inbound_.mutex);
  if (!close_armed_ || close_consumed_ || deferred_close_)
    invariant_fault();
  deferred_close_ = command;
  publish_close_if_ready_locked();
}

// Called only under the inbound monitor; one fixed control and sequence, O(1).
// Pending publication queues its command before releasing its final right.
void BoundedServiceCoordinator::publish_close_if_ready_locked() noexcept {
  if (!deferred_close_ || unpublished_pending_count_)
    return;
  const auto command = *deferred_close_;
  deferred_close_.reset();
  if (next_ingress_sequence_ == std::numeric_limits<std::uint64_t>::max())
    invariant_fault();
  if (!publish_control_locked({BoundedServiceControlKind::Close, 0, 0,
                               next_ingress_sequence_++, command}))
    invariant_fault();
}

void BoundedServiceCoordinator::publish_close(
    BoundedServiceCoordinatorCommand command) noexcept {
  if (auto close = arm_close_cutoff(command))
    close->publish();
}

bool BoundedServiceCoordinator::publish_control_locked(
    ControlMessage message) noexcept {
  const bool published = controls_.try_publish_locked(std::move(message));
  if (published)
    inbound_.notify_locked();
  return published;
}

// Keep local generation assignment and publication in one predicate critical
// section.
void BoundedServiceCoordinator::publish_local_ready() noexcept {
  readiness_.publish_next(0);
}

void BoundedServiceCoordinator::notify_local_if_running() noexcept {
  std::lock_guard lock(inbound_.mutex);
  // Readiness closes before the final stopped snapshot is published. Use the
  // actual destination cutoff, not that later observation flag.
  if (!readiness_.closed_)
    readiness_.publish_next_locked(0);
}

// Register the mandatory wake before an outbound slot or host result becomes
// invisible to the coordinator's drain predicate.
BoundedServiceCoordinator::OutboundRetirementHandoff
BoundedServiceCoordinator::begin_outbound_retirement() noexcept {
  std::lock_guard lock(inbound_.mutex);
  if (pending_outbound_retirements_ == std::numeric_limits<std::size_t>::max())
    invariant_fault();
  ++pending_outbound_retirements_;
  return OutboundRetirementHandoff(*this);
}

// Publish the post-retirement wake and retire its shutdown-visible authority
// in the same inbound transaction.
void BoundedServiceCoordinator::finish_outbound_retirement(
    bool request_control, std::size_t request_index,
    std::atomic<std::uint64_t> *completed_generation,
    std::uint64_t generation) noexcept {
  std::lock_guard lock(inbound_.mutex);
  if (request_control)
    publish_request_control_locked(request_index);
  else
    readiness_.publish_next_locked(0);
  // An earlier/coalesced control may read the generation without this mutex.
  // If it sees completion, the wake must already prevent request detachment.
  if (completed_generation)
    completed_generation->store(generation, std::memory_order_release);
  if (!pending_outbound_retirements_)
    invariant_fault();
  --pending_outbound_retirements_;
}

void BoundedServiceCoordinator::publish_provider_ready(
    std::size_t provider_index, std::uint64_t generation) noexcept {
  if (provider_index >= provider_notifiers_.size())
    invariant_fault();
  readiness_.publish(1 + provider_index, generation);
}

ProviderProgressNotifier BoundedServiceCoordinator::provider_progress_notifier(
    std::size_t provider_index, void *generation_context,
    BoundedServicePredicateSet::ReadGeneration read_generation) {
  if (provider_index >= provider_notifiers_.size() || !generation_context ||
      !read_generation)
    throw std::invalid_argument(
        "bounded service provider readiness binding is invalid");
  std::lock_guard lock(inbound_.mutex);
  auto &context = provider_notifiers_[provider_index];
  if (context.generation_context || context.read_generation)
    throw std::invalid_argument(
        "bounded service provider readiness source is already bound");
  context.generation_context = generation_context;
  context.read_generation = read_generation;
  return make_provider_progress_notifier(&context,
                                         &synchronize_provider_progress);
}

void BoundedServiceCoordinator::synchronize_provider_progress(
    void *owner_context, ProviderProgressNotifier::Publication publication,
    void *publication_context) noexcept {
  auto &context = *static_cast<ProviderNotifierContext *>(owner_context);
  if (!context.owner || !context.generation_context || !context.read_generation)
    invariant_fault();
  context.owner->readiness_.synchronize_publication(
      1 + context.provider_index, publication, publication_context,
      context.read_generation, context.generation_context);
}

void BoundedServiceCoordinator::rearm_provider_if_advanced(
    std::size_t provider_index, std::uint64_t observed_generation) noexcept {
  if (provider_index >= provider_notifiers_.size())
    invariant_fault();
  readiness_.rearm_if_advanced(1 + provider_index, observed_generation);
}

bool BoundedServiceCoordinator::close_requested() const noexcept {
  std::lock_guard lock(inbound_.mutex);
  return close_armed_ || close_consumed_;
}

bool BoundedServiceCoordinator::has_uncommitted_admissions() const noexcept {
  return uncommitted_admission_count() != 0;
}

std::size_t BoundedServiceCoordinator::uncommitted_admission_count() const noexcept {
  // O(1) under the inbound monitor. A queued PendingSubmission still needs
  // its role's capacity until invoke() has applied it to the request table.
  // The private-only count separately orders Close behind producer publication.
  std::lock_guard lock(inbound_.mutex);
  return pending_submission_count_;
}

bool BoundedServiceCoordinator::stopped() const noexcept {
  std::lock_guard lock(inbound_.mutex);
  return coordinator_stopped_;
}

void BoundedServiceCoordinator::join() noexcept {
  if (coordinator_.joinable()) {
    if (coordinator_.get_id() == std::this_thread::get_id())
      invariant_fault();
    coordinator_.join();
  }
}

std::size_t
BoundedServiceCoordinator::live_settlement_reservations() const noexcept {
  return settlements_.live_reservations();
}

std::size_t
BoundedServiceCoordinator::pending_settlement_envelopes() const noexcept {
  return settlements_.pending_envelopes();
}

std::size_t BoundedServiceCoordinator::pending_controls() const noexcept {
  return controls_.live();
}

bool BoundedServiceCoordinator::request_control_pending(
    std::size_t request_index) const noexcept {
  std::lock_guard lock(inbound_.mutex);
  if (request_index >= request_control_armed_.size())
    invariant_fault();
  return request_control_armed_[request_index];
}

void BoundedServiceCoordinator::invoke(
    BoundedServiceCoordinatorCommand command) noexcept {
  if (!command.execute || !command.context)
    invariant_fault();
  command.execute(command.context);
}

bool BoundedServiceCoordinator::consume_settlements() noexcept {
  bool consumed = false;
  const auto active = requirements().active_requests;
  auto limit = active;
#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
  if (development::coordinator_event_order_enabled() && pending_settlement_envelopes()) {
    limit = development::select_coordinator_event(
        development::CoordinatorEventKind::SettlementBatch, active) + 1;
    development::flush_coordinator_event();
  }
#endif
  for (std::size_t count = 0; count < limit; ++count) {
#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
    auto settlement = settlements_.try_take_selected([](std::size_t ready) noexcept {
      return development::select_coordinator_event(
          development::CoordinatorEventKind::Settlement, ready);
    });
    if (settlement) {
      const auto [identity, epoch] = settlement->first_reservation_identity();
      development::annotate_coordinator_event(identity, epoch);
    }
    // The selection retained one immutable lease. Record outside the inbound
    // mutex, before invoking its command, including a command that terminates.
    development::flush_coordinator_event();
#else
    auto settlement = settlements_.try_take();
#endif
    if (!settlement)
      break;
    invoke(settlement->outcome());
    settlement->acknowledge();
    consumed = true;
  }
  return consumed;
}

bool BoundedServiceCoordinator::consume_one_control() noexcept {
  auto lease = controls_.try_take();
  if (!lease)
    return false;
  const auto message = lease->claim();
  switch (message.kind) {
  case BoundedServiceControlKind::PendingSubmission:
    invoke(message.command);
    {
      std::lock_guard lock(inbound_.mutex);
      if (!message.pending_rights ||
          pending_submission_count_ < message.pending_rights)
        invariant_fault();
      pending_submission_count_ -= message.pending_rights;
      inbound_.notify_locked();
    }
    break;
  case BoundedServiceControlKind::Request: {
    std::lock_guard lock(inbound_.mutex);
    if (message.request_index >= request_control_armed_.size() ||
        !request_control_armed_[message.request_index])
      invariant_fault();
    request_control_armed_[message.request_index] = false;
    inbound_.notify_locked();
  }
    callbacks_.request_control(callbacks_.context, message.request_index);
    break;
  case BoundedServiceControlKind::Start:
    invoke(message.command);
    {
      std::lock_guard lock(inbound_.mutex);
      if (!start_armed_)
        invariant_fault();
      start_armed_ = false;
      inbound_.notify_locked();
    }
    break;
  case BoundedServiceControlKind::Snapshot:
    invoke(message.command);
    {
      std::lock_guard lock(inbound_.mutex);
      if (!snapshot_armed_)
        invariant_fault();
      snapshot_armed_ = false;
      inbound_.notify_locked();
    }
    break;
  case BoundedServiceControlKind::Close:
    invoke(message.command);
    {
      std::lock_guard lock(inbound_.mutex);
      if (!close_armed_ || close_consumed_)
        invariant_fault();
      close_armed_ = false;
      close_consumed_ = true;
      inbound_.notify_locked();
    }
    break;
  }
  lease->retire();
  return true;
}

bool BoundedServiceCoordinator::consume_one_ready() noexcept {
#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
  auto ready = readiness_.try_claim_selected([](std::size_t count) noexcept {
    return development::select_coordinator_event(
        development::CoordinatorEventKind::ProviderReady, count);
  });
  if (ready)
    development::annotate_coordinator_event(ready->first, ready->second);
  development::flush_coordinator_event();
#else
  auto ready = readiness_.try_claim();
#endif
  if (!ready)
    return false;
  callbacks_.execution_ready(callbacks_.context, ready->first, ready->second);
  return true;
}

void BoundedServiceCoordinator::after_event() noexcept {
  callbacks_.after_event(callbacks_.context);
}

bool BoundedServiceCoordinator::consume_observation() noexcept {
  if (!observation_requested_.load(std::memory_order_relaxed))
    return false;
  observation_requested_.store(false, std::memory_order_relaxed);
  callbacks_.observe(callbacks_.context);
  return true;
}

bool BoundedServiceCoordinator::may_stop() noexcept {
  // Family-owned outbound state can only drain after Close. Check it before
  // the shared inbound transaction so a diagnostic drain callback may publish
  // a controlled wake without recursively acquiring the predicate mutex.
  if (!callbacks_.drained_after_close(callbacks_.context))
    return false;
  std::lock_guard lock(inbound_.mutex);
  // A worker registers its handoff before retiring the outbound claim. The
  // shared mutex then makes the returned slot, its wake, and all other inbound
  // lanes one indivisible shutdown predicate.
  return close_consumed_ && controls_.live_locked() == 0 &&
         settlements_.pending_envelopes_locked() == 0 &&
         readiness_.pending_locked() == 0 && pending_outbound_retirements_ == 0;
}

void BoundedServiceCoordinator::run() noexcept {
  try {
#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
    development::prepare_coordinator_event_order();
#endif
    std::uint64_t observed_wake = 0;
    for (;;) {
      bool progressed = consume_settlements();
#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
      if (progressed)
        development::turn_observer(development::TurnBoundary::Settled);
#endif
      // Capture O(1) queue metadata under the existing inbound monitor;
      // apply its C queued controls in FIFO order outside that monitor.
      // In particular, queued cancellation precedes new family maintenance.
      // Later arrivals cannot extend this frontier and starve readiness.
      const auto controls_ready = pending_controls();
#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
      if (controls_ready)
        development::turn_observer(development::TurnBoundary::Captured);
#endif
      for (std::size_t count = 0;
           count < controls_ready && consume_one_control(); ++count) {
        progressed = true;
#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
        development::turn_observer(development::TurnBoundary::ControlApplied);
#endif
      }
      if (consume_one_ready()) {
        progressed = true;
#ifdef VULFORMER_DEVELOPMENT_RUNTIME_HOOKS_HEADER
        development::turn_observer(development::TurnBoundary::ReadyApplied);
#endif
      }
      // Retire delivered outcomes and observe controls before choosing work.
      // One callback per turn avoids starting maintenance between those lanes;
      // neither input drain waits for an absent producer or completion.
      if (progressed)
        after_event();
      progressed = consume_observation() || progressed;
      if (may_stop())
        break;
      if (progressed)
        continue;
      std::unique_lock lock(inbound_.mutex);
      inbound_.condition.wait(
          lock, [&] { return inbound_.generation != observed_wake; });
      observed_wake = inbound_.generation;
    }
    settlements_.close();
    readiness_.close();
    controls_.close();
    callbacks_.stopped(callbacks_.context);
    {
      std::lock_guard lock(inbound_.mutex);
      coordinator_stopped_ = true;
      inbound_.notify_locked();
    }
  } catch (...) {
    invariant_fault();
  }
}

[[noreturn]] void BoundedServiceCoordinator::invariant_fault(
    const vulformer::SourceLocation location) noexcept {
  process_fatal_invariant("bounded service coordinator", location);
}

} // namespace vulformer
