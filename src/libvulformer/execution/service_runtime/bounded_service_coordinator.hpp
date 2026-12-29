#pragma once
#include "core/source_location.hpp"

#include "execution/protocol/provider_progress_notifier.hpp"
#include "execution/service_runtime/bounded_service_mailbox.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace vulformer {

// Commands retain caller-owned storage until the coordinator acknowledges
// execution.  The mailbox stores only this fixed-size typed trampoline; the
// concrete family payload remains in its owning preallocated cell.
struct BoundedServiceCoordinatorCommand {
  using Execute = void (*)(void *) noexcept;
  Execute execute = nullptr;
  void *context = nullptr;
};

enum class BoundedServiceControlKind : std::uint8_t {
  PendingSubmission,
  Request,
  Start,
  Snapshot,
  Close,
};

struct BoundedServiceCoordinatorCallbacks {
  void *context = nullptr;
  void (*request_control)(void *, std::size_t) noexcept = nullptr;
  void (*execution_ready)(void *, std::size_t,
                          std::uint64_t) noexcept = nullptr;
  // One scheduling callback per turn observes the bounded settlement batch,
  // captured queued FIFO control frontier and one provider-ready event.
  // Outcomes are applied and acknowledged before controls and scheduling.
  void (*after_event)(void *) noexcept = nullptr;
  bool (*drained_after_close)(void *) noexcept = nullptr;
  void (*stopped)(void *) noexcept = nullptr;
  // Optional, detached metadata capture. This callback does not schedule
  // work or run the execution after-event hook.
  void (*observe)(void *) noexcept = nullptr;
};

// E07 owns one coordinator thread and three capacity-independent bounded input
// classes sharing one short mailbox mutex and one wake predicate. Control
// publication is sequenced under that mutex; therefore the
// dedicated Close record cannot overtake any earlier accepted submission or
// control.  External work is represented only by commands and never runs on
// the coordinator unless it is the family mutation that the command names.
class BoundedServiceCoordinator : private ProviderProgressNotifierOwner {
public:
  using SettlementPool =
      BoundedServiceSettlementPool<BoundedServiceCoordinatorCommand>;
  using SettlementReservation = SettlementPool::Reservation;
  using SettlementAcknowledgement = SettlementPool::Acknowledgement;

  // Own one irreversible cutoff and its persistent Close command. Publication
  // transfers that command without waiting for earlier pending rights; the
  // final publish/abandon queues it in order through the same inbound owner.
  class ClosePublication {
  public:
    ClosePublication(const ClosePublication &) = delete;
    ClosePublication &operator=(const ClosePublication &) = delete;
    ClosePublication(ClosePublication &&other) noexcept;
    ClosePublication &operator=(ClosePublication &&other) noexcept;
    ~ClosePublication();
    void publish() noexcept;

  private:
    friend class BoundedServiceCoordinator;
    ClosePublication(BoundedServiceCoordinator &owner,
                     BoundedServiceCoordinatorCommand command) noexcept
        : owner_(&owner), command_(command) {}
    BoundedServiceCoordinator *owner_;
    BoundedServiceCoordinatorCommand command_;
  };

  // A pending right is acquired before any backend or architecture candidate
  // work.  Publication then consumes that exact right, so an accepted
  // admission cannot discover a generic queue-capacity failure afterward.
  class PendingReservation {
  public:
    PendingReservation() = default;
    PendingReservation(const PendingReservation &) = delete;
    PendingReservation &operator=(const PendingReservation &) = delete;
    PendingReservation(PendingReservation &&other) noexcept;
    PendingReservation &operator=(PendingReservation &&other) noexcept;
    ~PendingReservation();

    explicit operator bool() const noexcept { return owner_ != nullptr; }
    void abandon() noexcept;

  private:
    friend class BoundedServiceCoordinator;
    explicit PendingReservation(BoundedServiceCoordinator &owner) noexcept
        : owner_(&owner) {}
    BoundedServiceCoordinator *owner_ = nullptr;
  };

  // Retain shutdown visibility across the short gap between returning one
  // outbound slot or host result and publishing the resulting coordinator wake.
  class OutboundRetirementHandoff {
  public:
    OutboundRetirementHandoff() = default;
    OutboundRetirementHandoff(const OutboundRetirementHandoff &) = delete;
    OutboundRetirementHandoff &
    operator=(const OutboundRetirementHandoff &) = delete;
    OutboundRetirementHandoff(OutboundRetirementHandoff &&other) noexcept;
    OutboundRetirementHandoff &
    operator=(OutboundRetirementHandoff &&other) noexcept;
    ~OutboundRetirementHandoff();

    void publish_local_ready() noexcept;
    void publish_request_control(std::size_t request_index) noexcept;
    // Arm the wake before making its completion visible to a prior control.
    void publish_request_control(
        std::size_t request_index,
        std::atomic<std::uint64_t> &completed_generation,
        std::uint64_t generation) noexcept;

  private:
    friend class BoundedServiceCoordinator;
    explicit OutboundRetirementHandoff(
        BoundedServiceCoordinator &owner) noexcept
        : owner_(&owner) {}
    BoundedServiceCoordinator *owner_ = nullptr;
  };

  BoundedServiceCoordinator(BoundedServiceMailboxRequirements requirements,
                            BoundedServiceCoordinatorCallbacks callbacks);
  ~BoundedServiceCoordinator() noexcept;
  BoundedServiceCoordinator(const BoundedServiceCoordinator &) = delete;
  BoundedServiceCoordinator &
  operator=(const BoundedServiceCoordinator &) = delete;

  BoundedServiceMailboxRequirements requirements() const noexcept;
  // Start the coordinator only after its enclosing callback owner is complete.
  void launch();
  // Report whether launch transferred live-thread ownership to this object.
  bool launched() const noexcept;

  // The coordinator extends its request-indexed lanes at a publication
  // boundary. Existing settlements, controls and provider generations stay
  // valid. These host mailbox counts do not change execution worker threads.
  // A separately resolved settlement inventory may grow at this same boundary;
  // omitting it preserves already funded settlements, including explicit roots.
  void reserve_request_slots(std::size_t capacity, std::size_t pending = 0,
                             std::size_t settlements = 0);

  std::optional<SettlementReservation>
  try_acquire_settlement(std::uint64_t identity, std::uint64_t epoch) noexcept;
  SettlementAcknowledgement
  publish_settlement(SettlementReservation &reservation,
                     BoundedServiceCoordinatorCommand command) noexcept;
  // Worker-only publication for independent devices sharing one live request.
  SettlementAcknowledgement publish_serialized_settlement(
      SettlementReservation &reservation,
      BoundedServiceCoordinatorCommand command) noexcept;
  SettlementAcknowledgement
  publish_settlement_batch(std::span<SettlementReservation *const> reservations,
                           BoundedServiceCoordinatorCommand command) noexcept;
  // Wait for exact settlement-envelope acknowledgement before slot reuse.
  void wait_settlement_acknowledged(
      const SettlementAcknowledgement &acknowledgement) noexcept;

  // Pending reservation is the only recoverable generic ingress-capacity
  // result. Every other control class owns dedicated or request-indexed
  // storage and therefore cannot acquire a new capacity failure.
  std::optional<PendingReservation> try_reserve_pending() noexcept;
  void publish_pending(PendingReservation reservation,
                       BoundedServiceCoordinatorCommand command,
                       std::uint64_t &sequence) noexcept;
  void publish_pending_batch(std::span<PendingReservation> reservations,
                             BoundedServiceCoordinatorCommand command,
                             std::uint64_t &sequence) noexcept;
  bool try_publish_pending(BoundedServiceCoordinatorCommand command,
                           std::uint64_t &sequence) noexcept;
  void publish_request_control(std::size_t request_index) noexcept;
  void publish_start(BoundedServiceCoordinatorCommand command);
  // Publish before Close, or report that the caller must use frozen evidence.
  bool publish_snapshot(BoundedServiceCoordinatorCommand command);
  // Coalesce observation requests without waiting for the snapshot or
  // turning a poll into execution readiness. Accepted before Close only.
  void request_observation() noexcept;
  // Settle an already-published outbound claim while Close drains the service.
  bool publish_continuation(BoundedServiceCoordinatorCommand command);
  // Keep normal Snapshot publication before cutoff; the caller's retained
  // right authorizes the existing continuation gate if cutoff rejects it.
  void publish_pending_precommit(const PendingReservation &reservation,
                                BoundedServiceCoordinatorCommand command);
  // Arm the irreversible admission cutoff without waiting for earlier rights.
  [[nodiscard]] std::optional<ClosePublication>
  arm_close_cutoff(BoundedServiceCoordinatorCommand command) noexcept;
  void publish_close(BoundedServiceCoordinatorCommand command) noexcept;

  // Publish one local predicate generation without cross-producer reordering.
  void publish_local_ready() noexcept;
  // An external maintenance observer can outlive Close publication. Test and
  // publish under the same inbound lock; a sealed coordinator needs no wake.
  void notify_local_if_running() noexcept;
  OutboundRetirementHandoff begin_outbound_retirement() noexcept;
  void publish_provider_ready(std::size_t provider_index,
                              std::uint64_t generation) noexcept;
  ProviderProgressNotifier provider_progress_notifier(
      std::size_t provider_index, void *generation_context,
      BoundedServicePredicateSet::ReadGeneration read_generation);
  void rearm_provider_if_advanced(std::size_t provider_index,
                                  std::uint64_t observed_generation) noexcept;

  bool close_requested() const noexcept;
  bool has_uncommitted_admissions() const noexcept;
  // Reserved and queued ingress rights until their command has been applied.
  std::size_t uncommitted_admission_count() const noexcept;
  bool stopped() const noexcept;
  void join() noexcept;

  std::size_t live_settlement_reservations() const noexcept;
  std::size_t pending_settlement_envelopes() const noexcept;
  std::size_t pending_controls() const noexcept;
  bool request_control_pending(std::size_t request_index) const noexcept;

private:
  // Only the exact move-only cutoff owner can install the dedicated command.
  void publish_armed_close(BoundedServiceCoordinatorCommand command) noexcept;
  void publish_close_if_ready_locked() noexcept;
  struct ControlMessage {
    BoundedServiceControlKind kind =
        BoundedServiceControlKind::PendingSubmission;
    std::size_t request_index = 0;
    std::size_t pending_rights = 0;
    std::uint64_t sequence = 0;
    BoundedServiceCoordinatorCommand command;
  };
  struct ProviderNotifierContext {
    BoundedServiceCoordinator *owner = nullptr;
    std::size_t provider_index = 0;
    void *generation_context = nullptr;
    BoundedServicePredicateSet::ReadGeneration read_generation = nullptr;
  };

  bool publish_control_locked(ControlMessage message) noexcept;
  void publish_request_control_locked(std::size_t request_index) noexcept;
  void finish_outbound_retirement(bool request_control,
      std::size_t request_index,
      std::atomic<std::uint64_t> *completed_generation = nullptr,
      std::uint64_t generation = 0) noexcept;
  void abandon_pending_reservation() noexcept;
  void publish_gate(BoundedServiceControlKind kind,
                    BoundedServiceCoordinatorCommand command);
  static void synchronize_provider_progress(
      void *owner_context, ProviderProgressNotifier::Publication publication,
      void *publication_context) noexcept;
  void run() noexcept;
  bool consume_settlements() noexcept;
  bool consume_one_control() noexcept;
  bool consume_one_ready() noexcept;
  bool consume_observation() noexcept;
  void invoke(BoundedServiceCoordinatorCommand command) noexcept;
  void after_event() noexcept;
  bool may_stop() noexcept;
  [[noreturn]] static void
  invariant_fault(const vulformer::SourceLocation location =
                      vulformer::SourceLocation::current()) noexcept;

  BoundedServiceMailboxRequirements requirements_;
  const BoundedServiceCoordinatorCallbacks callbacks_;
  BoundedServiceMailboxSynchronization inbound_;
  std::atomic<bool> observation_requested_{false};
  SettlementPool settlements_;
  BoundedServiceClaimOwner<ControlMessage> controls_;
  BoundedServicePredicateSet readiness_;
  std::vector<ProviderNotifierContext> provider_notifiers_;
  std::vector<bool> request_control_armed_;

  std::uint64_t next_ingress_sequence_ = 1;
  std::size_t pending_submission_count_ = 0;
  std::size_t unpublished_pending_count_ = 0;
  std::size_t pending_outbound_retirements_ = 0;
  bool start_armed_ = false;
  bool snapshot_armed_ = false;
  bool close_armed_ = false;
  std::optional<BoundedServiceCoordinatorCommand> deferred_close_;
  bool close_consumed_ = false;
  bool coordinator_stopped_ = false;
  bool coordinator_launched_ = false;
  std::thread coordinator_;
};

} // namespace vulformer
