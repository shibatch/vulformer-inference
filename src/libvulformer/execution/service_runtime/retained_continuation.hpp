#pragma once

#include "execution/model_instance/model_instance_authority.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vulformer {

// A reference can be missing/released even though ordinary input is valid.
// Facades translate this expected pre-admission failure without faulting work.
class ContinuationReferenceRejected final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// Exact semantic binding supplied by the model/rendering owners. Display text
// and hashes alone do not authorize reuse of processed token state.
struct ContinuationIdentity {
  ModelInstanceAuthority model;
  std::string rendering;
  std::string positions;
  bool operator==(const ContinuationIdentity &) const = default;
};

// Plan against canonical tokens from the existing renderer/tokenizer. The
// physical owner supplies the available prefix from position zero; visibility
// gaps (including an evicted sliding prefix) cannot authorize reuse. Returns
// the suffix start, or zero for conservative full prefill. A remaining suffix
// is required because retained KV alone does not retain final-token logits.
std::size_t
reusable_continuation_prefix(const ContinuationIdentity &current_identity,
                             std::span<const std::int64_t> current_tokens,
                             const ContinuationIdentity &retained_identity,
                             std::span<const std::int64_t> retained_tokens,
                             std::size_t processed_tokens,
                             std::size_t available_prefix_tokens) noexcept;

// Longest physical and semantic prefix that can be reused when the new
// canonical prompt diverges before the parent's committed end. The caller
// must retire the unmatched committed suffix before publishing the child.
std::size_t
matching_continuation_prefix(const ContinuationIdentity &current_identity,
                             std::span<const std::int64_t> current_tokens,
                             const ContinuationIdentity &retained_identity,
                             std::span<const std::int64_t> retained_tokens,
                             std::size_t processed_tokens,
                             std::size_t available_prefix_tokens) noexcept;

// Exclusive physical cache lifetime, independent of immutable logical history.
// Concrete paged/MLA owners retain and account their own physical resources.
class RetainedKvMaterialization {
public:
  virtual ~RetainedKvMaterialization() = default;
  virtual std::size_t processed_tokens() const noexcept = 0;
  // A provider may publish an immutable prefix for independent readers. The
  // caller still owns layout compatibility and the destination reservation.
  virtual std::size_t shareable_prefix_tokens() const noexcept { return 0; }
};

// Caller-declared retention budgets, separate from runnable/request capacity.
// Token slots charge reserved vector capacity, including unused generation
// room.
struct RetainedContinuationLimits {
  std::size_t entries = 0;
  std::size_t token_slots = 0;
  std::size_t identity_bytes = 0;
};

// One service's bounded successful-history registry. Move-only reservations
// establish capacity before admission; checkout serializes children without
// waiting. Leases keep their core alive across explicit release and Close.
class RetainedContinuationStore final {
  struct Core;
  struct Entry;
  struct MaintenanceSignal;

public:
  class Reservation;
  class Handle {
  public:
    Handle() = default;
    explicit operator bool() const noexcept { return id_ != 0; }
    // Entry IDs are store-local. Weak owner identity remains meaningful even
    // after release and never prolongs a retained history's lifetime.
    bool operator==(const Handle &other) const noexcept {
      return id_ == other.id_ && !owner_.owner_before(other.owner_) &&
             !other.owner_.owner_before(owner_);
    }

  private:
    friend class RetainedContinuationStore;
    friend class Reservation;
    std::weak_ptr<Core> owner_;
    std::uint64_t id_ = 0;
  };

  // Pending successful-history capacity. Destruction rolls back an unpublished
  // reservation. Publication copies into storage allocated before execution.
  class Reservation {
  public:
    Reservation() = default;
    Reservation(Reservation &&) noexcept;
    Reservation &operator=(Reservation &&) noexcept;
    ~Reservation();
    Reservation(const Reservation &) = delete;
    Reservation &operator=(const Reservation &) = delete;
    explicit operator bool() const noexcept { return bool(entry_); }
    Handle
    publish(std::span<const std::int64_t> canonical_tokens,
            std::unique_ptr<RetainedKvMaterialization> materialization = {});

    Handle publish(std::span<const std::int64_t> prefix,
                   std::span<const std::int64_t> suffix,
                   std::unique_ptr<RetainedKvMaterialization> materialization);

  private:
    friend class RetainedContinuationStore;
    Reservation(std::shared_ptr<Core>, std::shared_ptr<Entry>);
    void reset() noexcept;
    std::shared_ptr<Core> core_;
    std::shared_ptr<Entry> entry_;
  };

  // One active child claim. Cache checkout consumes optional materialization;
  // disposal never overwrites parent history. Callers settle all cache readers
  // and writers before releasing this claim or publishing a successful child.
  class Checkout {
  public:
    Checkout() = default;
    Checkout(Checkout &&) noexcept;
    Checkout &operator=(Checkout &&) noexcept;
    ~Checkout();
    Checkout(const Checkout &) = delete;
    Checkout &operator=(const Checkout &) = delete;
    explicit operator bool() const noexcept { return bool(entry_); }
    const ContinuationIdentity &identity() const;
    std::span<const std::int64_t> tokens() const;
    std::unique_ptr<RetainedKvMaterialization> take_materialization() noexcept;
    void return_materialization(
        std::unique_ptr<RetainedKvMaterialization> materialization) noexcept;

  private:
    friend class RetainedContinuationStore;
    Checkout(std::shared_ptr<Core>, std::shared_ptr<Entry>);
    void reset() noexcept;
    std::shared_ptr<Core> core_;
    std::shared_ptr<Entry> entry_;
    std::unique_ptr<RetainedKvMaterialization> materialization_;
    bool return_cache_ = false;
  };

  // Pins published physical history without transferring it. The store may
  // withdraw discovery while readers keep the original generation alive.
  class PrefixReader {
  public:
    PrefixReader() = default;
    PrefixReader(PrefixReader &&) noexcept;
    PrefixReader &operator=(PrefixReader &&) noexcept;
    ~PrefixReader();
    PrefixReader(const PrefixReader &) = delete;
    PrefixReader &operator=(const PrefixReader &) = delete;
    explicit operator bool() const noexcept { return bool(entry_); }
    const RetainedKvMaterialization &materialization() const noexcept;
    std::size_t tokens() const noexcept { return tokens_; }

  private:
    friend class RetainedContinuationStore;
    PrefixReader(std::shared_ptr<Core>, std::shared_ptr<Entry>, std::size_t);
    void reset() noexcept;
    std::shared_ptr<Core> core_;
    std::shared_ptr<Entry> entry_;
    std::size_t tokens_ = 0;
  };

  // A non-consuming claim over an idle materialization. The claim pins its
  // physical owner until settlement even if release/Close withdraws history.
  class MaintenanceClaim {
  public:
    MaintenanceClaim() = default;
    MaintenanceClaim(MaintenanceClaim &&) noexcept;
    MaintenanceClaim &operator=(MaintenanceClaim &&) noexcept;
    ~MaintenanceClaim();
    MaintenanceClaim(const MaintenanceClaim &) = delete;
    MaintenanceClaim &operator=(const MaintenanceClaim &) = delete;
    explicit operator bool() const noexcept { return bool(entry_); }
    RetainedKvMaterialization *materialization() const noexcept;
    bool withdrawn() const noexcept;

  private:
    friend class RetainedContinuationStore;
    MaintenanceClaim(std::shared_ptr<Core>, std::shared_ptr<Entry>);
    void reset() noexcept;
    std::shared_ptr<Core> core_;
    std::shared_ptr<Entry> entry_;
  };

  // A dequeued maintenance task may hold physical KV before it can acquire a
  // claim. Close drains this lease after the task releases those owners.
  class MaintenanceTaskLease {
  public:
    MaintenanceTaskLease() = default;
    MaintenanceTaskLease(MaintenanceTaskLease &&) noexcept;
    MaintenanceTaskLease &operator=(MaintenanceTaskLease &&) noexcept;
    ~MaintenanceTaskLease();
    MaintenanceTaskLease(const MaintenanceTaskLease &) = delete;
    MaintenanceTaskLease &operator=(const MaintenanceTaskLease &) = delete;
    explicit operator bool() const noexcept { return bool(core_); }

  private:
    friend class RetainedContinuationStore;
    explicit MaintenanceTaskLease(std::shared_ptr<Core> core)
        : core_(std::move(core)) {}
    void reset() noexcept;
    std::shared_ptr<Core> core_;
  };

  enum class MaintenanceOutcome { Pending, Settled, Withdrawn };
  // Exact notification for the claim observed during checkout. It retains no
  // history/cache and never requires a registry lock while waiting.
  class MaintenanceWait {
  public:
    MaintenanceWait() = default;
    explicit operator bool() const noexcept { return bool(signal_); }
    MaintenanceOutcome outcome() const noexcept;
    MaintenanceOutcome wait() const noexcept;

  private:
    friend class RetainedContinuationStore;
    explicit MaintenanceWait(std::shared_ptr<MaintenanceSignal> signal)
        : signal_(std::move(signal)) {}
    std::shared_ptr<MaintenanceSignal> signal_;
  };

  // CapacityExceeded is intrinsic to this request and the configured limits;
  // TemporarilyFull can become Ready after another history is released.
  enum class Status {
    Ready,
    Missing,
    Busy,
    MaintenanceBusy,
    Closed,
    CapacityExceeded,
    TemporarilyFull
  };
  struct ReservationResult {
    Status status;
    Reservation reservation;
  };
  struct CheckoutResult {
    Status status;
    Checkout checkout;
    MaintenanceWait maintenance_wait;
  };
  struct MaintenanceResult {
    Status status;
    MaintenanceClaim claim;
    MaintenanceWait maintenance_wait;
  };
  struct Snapshot {
    std::size_t entries = 0, token_slots = 0, identity_bytes = 0;
    std::size_t published = 0, active_children = 0, active_maintenance = 0;
    bool closed = false;
  };

  explicit RetainedContinuationStore(RetainedContinuationLimits limits);
  ~RetainedContinuationStore();
  RetainedContinuationStore(const RetainedContinuationStore &) = delete;
  RetainedContinuationStore &
  operator=(const RetainedContinuationStore &) = delete;
  ReservationResult reserve(ContinuationIdentity identity,
                            std::size_t token_capacity,
                            bool index_for_prefix_reuse = false);
  CheckoutResult checkout(const Handle &parent);
  // Observe settled materialization under the registry lock. An outstanding
  // child or maintenance claim makes that backing unavailable to observe.
  enum class IdleMaterialization { NoMatch, Match, Claimed };
  IdleMaterialization observe_idle_materialization(
      const Handle &parent,
      bool (*matches)(const RetainedKvMaterialization &) noexcept) const;
  PrefixReader read_longest_prefix(
      const ContinuationIdentity &identity,
      std::span<const std::int64_t> prompt);
  // The coordinator requests pressure relief after a provider's capacity
  // refusal. Logical history remains available for an explicit continuation.
  std::unique_ptr<RetainedKvMaterialization> take_oldest_idle_backing(bool include_unindexed = false);
  // Observe an already-running maintenance claim without consuming history.
  // The returned signal is independent of the registry lock.
  MaintenanceWait maintenance_wait(const Handle &parent) const;
  MaintenanceResult try_maintenance(const Handle &parent);
  // Snapshot weak handles for published, unclaimed physical histories. The
  // caller must still acquire each exact maintenance claim before using it;
  // this inventory neither pins a cache nor prevents checkout or release.
  std::vector<Handle> idle_materialization_handles() const;
  // A queued maintenance task carries only a weak handle; it can attempt the
  // same claim after the service owner has begun Close without pinning it.
  static MaintenanceResult try_maintenance_handle(const Handle &parent);
  // Acquire before locking weak physical owners from a dequeued task. A
  // closed or released history cannot start new physical maintenance work.
  static MaintenanceTaskLease try_maintenance_task_handle(const Handle &parent);
  bool release(const Handle &parent);
  void close() noexcept;
  void wait_maintenance_drained() const;
  Snapshot snapshot() const;

private:
  std::shared_ptr<Core> core_;
};
} // namespace vulformer
