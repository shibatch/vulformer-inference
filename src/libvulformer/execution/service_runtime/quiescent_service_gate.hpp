#pragma once

#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>

namespace vulformer {

// Shared by every service using one physical KV registry. Draining work and
// retiring cached readers are separate prerequisites of exclusive ownership.
class QuiescentServiceGate final {
public:
  class Pause;
  // Exact permission to mutate this registry after every participant retired
  // its readers. The enclosing Pause must outlive this right.
  class Exclusive {
  public:
    Exclusive(Exclusive &&other) noexcept;
    Exclusive &operator=(Exclusive &&other) = delete;
    Exclusive(const Exclusive &) = delete;
    Exclusive &operator=(const Exclusive &) = delete;
    ~Exclusive();
    bool binds(const QuiescentServiceGate &gate) const noexcept {
      return owner_ == &gate;
    }

  private:
    friend class QuiescentServiceGate;
    friend class Pause;
    explicit Exclusive(QuiescentServiceGate &owner) noexcept : owner_(&owner) {}
    QuiescentServiceGate *owner_ = nullptr;
  };

  class Work {
  public:
    Work(Work &&other) noexcept;
    Work &operator=(Work &&other) noexcept;
    Work(const Work &) = delete;
    Work &operator=(const Work &) = delete;
    ~Work();
    // A previously admitted cohort may distribute its covering right even
    // after pause starts. This is not permission to admit another cohort.
    Work fork() const noexcept;
    bool binds(const QuiescentServiceGate &gate) const noexcept {
      return owner_ == &gate && !parked_;
    }
    bool parked_for_pause() const noexcept { return parked_; }

  private:
    friend class QuiescentServiceGate;
    friend class Pause;
    explicit Work(QuiescentServiceGate &owner) noexcept : owner_(&owner) {}
    void release() noexcept;
    QuiescentServiceGate *owner_ = nullptr;
    bool parked_ = false;
  };

  class Pause {
  public:
    Pause(Pause &&other) noexcept;
    Pause &operator=(Pause &&other) = delete;
    Pause(const Pause &) = delete;
    Pause &operator=(const Pause &) = delete;
    ~Pause();
    void wait_drained() const;
    bool drained() const noexcept;
    bool deferred() const noexcept;
    // The pause owner has proved that this work has no outstanding device
    // access and cannot submit until restored. Keep its logical owner alive
    // and restore the same Work before reopening admission.
    void park_non_submitting_work(Work &work) const noexcept;
    void restore_parked_work(Work &work) const noexcept;
    std::optional<Exclusive> try_enter_exclusive() const;
    Exclusive wait_exclusive() const;
    // A participant may still own a carried activation after Work drains.
    // Return no right when it reports that this pause must be retried later.
    std::optional<Exclusive> wait_exclusive_or_deferred() const;

  private:
    friend class QuiescentServiceGate;
    explicit Pause(QuiescentServiceGate &owner) noexcept : owner_(&owner) {}
    QuiescentServiceGate *owner_ = nullptr;
  };

  // Stable, allocation-free registration. Unbinding synchronizes with any
  // notification in flight. Callbacks only signal their existing owners;
  // they must not reenter this gate or wait for coordinator work.
  class Notification {
  public:
    Notification() = default;
    Notification(const Notification &) = delete;
    Notification &operator=(const Notification &) = delete;
    ~Notification();
    void bind(QuiescentServiceGate &owner, void *context,
              void (*notify)(void *) noexcept);
    void unbind() noexcept;
    // Only the participant's coordinator may acknowledge its retired readers.
    // A changed/withdrawn pause makes a late acknowledgement harmless.
    // Join that coordinator before unbinding this stable registration.
    bool readers_retired(std::uint64_t generation) const noexcept;
    void acknowledge_readers_retired(std::uint64_t generation) noexcept;
    void defer_readers_retirement(std::uint64_t generation) noexcept;
    // Resource and placement events coalesce independently of pause/open callbacks.
    // Consume before inspecting the next candidate, so a later release stays
    // pending. This is a wake observation, never a capacity grant.
    void record_resource_event() noexcept {
      resource_event_pending_.store(true, std::memory_order_release);
    }
    bool resource_event_pending() const noexcept {
      return resource_event_pending_.load(std::memory_order_acquire);
    }
    bool take_resource_event() noexcept {
      return resource_event_pending_.exchange(false, std::memory_order_acq_rel);
    }

  private:
    friend class QuiescentServiceGate;
    QuiescentServiceGate *owner_ = nullptr;
    Notification *next_ = nullptr;
    void *context_ = nullptr;
    void (*notify_)(void *) noexcept = nullptr;
    std::uint64_t retired_generation_ = 0;
    std::atomic<bool> resource_event_pending_{false};
  };

  QuiescentServiceGate() = default;
  ~QuiescentServiceGate();
  QuiescentServiceGate(const QuiescentServiceGate &) = delete;
  QuiescentServiceGate &operator=(const QuiescentServiceGate &) = delete;
  std::optional<Work> try_enter();
  // Cancellation may retire idle KV during drain, but not during destructive
  // maintenance. This right never authorizes preparation of new readers.
  std::optional<Work> try_enter_retirement();
  std::optional<Work> wait_enter(const std::function<bool()> &cancelled);
  std::optional<Pause> try_pause();
  // Maintenance worker waits for another pause to end without spinning.
  // Shutdown notifies the gate so its cancellation predicate can retire it.
  std::optional<Pause> wait_pause(const std::function<bool()> &cancelled);
  // Close the gate only after work has already drained. The caller can arm
  // one participant wake on the last currently active Work release without
  // closing admission or relying on an unrelated later coordinator event.
  std::optional<Pause> try_drained_pause(bool notify_when_drained = false);
  bool pause_requested() const noexcept {
    return paused_.load(std::memory_order_acquire);
  }
  bool exclusive() const noexcept {
    return exclusive_.load(std::memory_order_acquire);
  }
  // One per global pause that actually reached exclusive execution.
  std::uint64_t stop_the_world_count() const noexcept {
    return stop_the_world_count_.load(std::memory_order_relaxed);
  }
  std::uint64_t drained_generation() const noexcept;
  struct DrainObservation {
    // A zero generation denotes an open gate. The count includes active Work
    // on either side of the admission cutoff.
    std::uint64_t generation = 0;
    std::size_t active_work = 0;
    bool operator==(const DrainObservation &) const = default;
  };
  DrainObservation observe_drain() const noexcept;
  // Atomically observe no active Work or notify the registered participants
  // on the next last-Work retirement. This does not close the gate.
  bool idle_or_notify_when_drained() noexcept;
  // Close/cancellation changes a caller predicate, not the registry pause.
  void notify_waiters() noexcept;
  // A settled registry placement plan wakes serving coordinators that parked
  // a request for that plan; it does not start another pause.
  void notify_participants() noexcept;

private:
  void begin_pause_locked() noexcept;
  void begin_exclusive_locked() noexcept;
  void notify_locked(bool resource_event = false) noexcept;
  bool readers_retired_locked() const noexcept;
  mutable std::mutex mutex_;
  std::condition_variable condition_;
  std::atomic<bool> paused_{false};
  std::atomic<bool> exclusive_{false};
  std::uint64_t generation_ = 0;
  std::uint64_t deferred_generation_ = 0;
  bool counted_exclusive_ = false;
  std::atomic<std::uint64_t> stop_the_world_count_{0};
  // Under mutex_. Consumed by the last Work release or any successful pause.
  bool notify_at_next_drain_ = false;
  std::size_t active_ = 0;
  std::size_t parked_ = 0;
  Notification *notifications_ = nullptr;
  // Async lifetimes can cross worker threads. These stages measure wall time
  // only, and their fixed-counter publication acquires no observation lock.
  std::optional<ExecutionDiagnosticTimingScope> pause_timing_;
  std::optional<ExecutionDiagnosticTimingScope> exclusive_timing_;
};

} // namespace vulformer
