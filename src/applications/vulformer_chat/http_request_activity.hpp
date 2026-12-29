#pragma once

#include <cstddef>
#include <mutex>

namespace vulformer::chat {

// Tracks HTTP work from handler entry through native cleanup. The native
// generation service owns execution admission.
class HttpRequestActivity {
public:
  bool begin() {
    // O(1) count change. No native calls or handler work under the mutex.
    std::lock_guard lock(mutex_);
    if (stopped_)
      return false;
    ++count_;
    return true;
  }

  void end() noexcept {
    std::lock_guard lock(mutex_);
    --count_;
  }

  void shutdown() noexcept {
    std::lock_guard lock(mutex_);
    stopped_ = true;
  }

  bool has_requests() {
    std::lock_guard lock(mutex_);
    return count_ != 0;
  }

private:
  std::mutex mutex_;
  std::size_t count_ = 0;
  bool stopped_ = false;
};

class HttpRequestLease {
public:
  explicit HttpRequestLease(HttpRequestActivity &activity)
      : activity_(activity.begin() ? &activity : nullptr) {}
  HttpRequestLease(const HttpRequestLease &) = delete;
  HttpRequestLease &operator=(const HttpRequestLease &) = delete;
  ~HttpRequestLease() {
    if (activity_)
      activity_->end();
  }
  explicit operator bool() const noexcept { return activity_ != nullptr; }

private:
  HttpRequestActivity *activity_;
};

} // namespace vulformer::chat
