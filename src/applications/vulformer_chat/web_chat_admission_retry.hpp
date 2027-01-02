#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <mutex>

namespace vulformer::web_chat {

// Recheck the socket and native maintenance even without stream progress.
inline constexpr auto admission_retry_poll_interval = std::chrono::milliseconds(500);

// Experimental FIFO before native admission. Only its head can submit; a
// sleeping handler holds no execution slot. Enqueue and unlink are O(1).
class GpuAdmissionQueue {
public:
  // Serialize withdrawal with entry into the wait. O(1) queue work,
  // with no scan or callback. Scheduling woken handlers is unmeasured.
  void wake() noexcept {
    const std::lock_guard lock(mutex_);
    changed_.notify_all();
  }

  class Entry {
  public:
    explicit Entry(GpuAdmissionQueue *queue) : queue_(queue) {
      if (queue_) {
        const std::lock_guard lock(queue_->mutex_);
        position_ = queue_->waiting_.insert(queue_->waiting_.end(), this);
      }
    }
    Entry(const Entry &) = delete;
    Entry &operator=(const Entry &) = delete;
    ~Entry() {
      if (queue_) {
        const std::lock_guard lock(queue_->mutex_);
        const bool was_head = position_ == queue_->waiting_.begin();
        queue_->waiting_.erase(position_);
        if (was_head)
          queue_->changed_.notify_all();
      }
    }

    template <class Cancelled, class StillWaiting = void (*)()>
    bool wait_until_head(Cancelled cancelled, StillWaiting still_waiting = [] {}) const {
      if (!queue_)
        return !cancelled();
      std::unique_lock lock(queue_->mutex_);
      while (position_ != queue_->waiting_.begin()) {
        if (cancelled())
          return false;
        queue_->changed_.wait_for(lock, admission_retry_poll_interval);
        if (position_ != queue_->waiting_.begin()) {
          lock.unlock();
          still_waiting();
          lock.lock();
        }
      }
      return !cancelled();
    }

  private:
    GpuAdmissionQueue *queue_;
    std::list<const Entry *>::iterator position_;
  };

private:
  std::mutex mutex_;
  std::condition_variable changed_;
  std::list<const Entry *> waiting_;
};

// Snapshot before submission so a release racing the refusal is observable.
enum class AdmissionWake { Progress, Poll, Shutdown };

class AdmissionProgress {
public:
  std::uint64_t epoch(bool capacity_only) const noexcept {
    const std::lock_guard lock(mutex_);
    return capacity_only ? capacity_epoch_ : progress_epoch_;
  }

  AdmissionWake wait(std::uint64_t observed, bool capacity_only) noexcept {
    std::unique_lock lock(mutex_);
    const bool changed = changed_.wait_for(lock, admission_retry_poll_interval, [&] {
      return (capacity_only ? capacity_epoch_ : progress_epoch_) != observed ||
             shutdown_;
    });
    if (shutdown_)
      return AdmissionWake::Shutdown;
    return changed ? AdmissionWake::Progress : AdmissionWake::Poll;
  }

  void notify(bool capacity_released) noexcept {
    const std::lock_guard lock(mutex_);
    ++progress_epoch_;
    if (capacity_released)
      ++capacity_epoch_;
    changed_.notify_all();
  }

  void shutdown() noexcept {
    const std::lock_guard lock(mutex_);
    shutdown_ = true;
    changed_.notify_all();
  }

private:
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::uint64_t progress_epoch_ = 0, capacity_epoch_ = 0;
  bool shutdown_ = false;
};

template<class Poll, class Cancelled, class StillWaiting>
bool wait_for_admission_retry(bool release_required, Poll poll, Cancelled cancelled,
                              StillWaiting still_waiting) {
  while (!cancelled()) {
    const auto wake = poll();
    if (wake == AdmissionWake::Shutdown)
      return false;
    still_waiting();
    if (wake == AdmissionWake::Progress || !release_required)
      return !cancelled();
  }
  return false;
}

// The wait owns no native execution slot. Retrying ends on a terminal result,
// socket closure, Stop, or shutdown. A quiet maintenance pause has no deadline.
template <class Snapshot, class Submit, class Retryable, class WaitForProgress,
          class Cancelled, class OnRetry>
void submit_with_progress_retry(Snapshot snapshot, Submit submit,
                                Retryable retryable,
                                WaitForProgress wait_for_progress,
                                Cancelled cancelled, OnRetry on_retry) {
  for (bool retry = false; !cancelled(); retry = true) {
    if (retry)
      on_retry();
    const auto observed = snapshot();
    submit();
    if (!retryable() || cancelled() || !wait_for_progress(observed))
      return;
  }
}

} // namespace vulformer::web_chat
