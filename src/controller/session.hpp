#pragma once

#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vulformer/vulformer_controller.h>

namespace vulformer::controller {

using Identity = vulformer_controller_identity;
using Info = vulformer_controller_info;
using Status = vulformer_status_t;

// One local engine. The Worker thread owns creation and retirement. Callers
// borrow the published instance through Route, including delayed HTTP output.
struct Instance {
  virtual ~Instance() = default;
  virtual vulformer_service *service() const noexcept = 0;
  // Notify non-native waiters at drain. Only shutdown interrupts admitted work.
  // O(1) withdrawal at the same cutoff for a non-native generation mode.
  virtual void close_non_native_admission() noexcept {}
  virtual void draining() noexcept {}
  virtual void interrupt() noexcept = 0;
  virtual Status close() noexcept = 0;
  std::string package_id;
};

// Verification may retain file references for create. It completes before the
// old model loses admission. The factory runs after all old leases are retired.
struct Assignment {
  std::string selection;
  std::function<void()> verify;
  std::function<std::unique_ptr<Instance>(const Identity &)> create;
};

struct LoadError {
  Status status;
};

struct Snapshot {
  Info info{};
  std::shared_ptr<const std::string> selection, target;
};

// One in-process Worker registration and one bounded control slot. The mutex
// protects publication, reader count and operation order. Control reads copy
// O(1) fields. Cutoff nests short admission gates (see cutoff_locked).
// All condition waits release the monitor. No package I/O or user callbacks
// run under it.
class Session final {
public:
  Session();
  ~Session();
  Session(const Session &) = delete;
  Session &operator=(const Session &) = delete;

  // One original routing decision. Its borrowed engine cannot be rebound.
  class Route final {
  public:
    ~Route();
    Route(Route &&other) noexcept;
    Route(const Route &) = delete;
    Route &operator=(const Route &) = delete;
    Instance &instance() const noexcept { return *instance_; }
    const Identity &identity() const noexcept { return id_; }

  private:
    friend class Session;
    explicit Route(Session &owner);
    Session *owner_;
    Instance *instance_;
    Identity id_;
  };

  // Pair a status snapshot with a lease on that exact serving instance.
  // Management reads taken after cutoff never prolong the drain.
  struct Observation {
    Snapshot state;
    std::optional<Route> serving;
  };
  Observation inspect();
  Snapshot snapshot() const;
  Status load(Assignment assignment, uint64_t &operation);
  Status unload(uint64_t &operation);
  Status wait(uint64_t operation, uint64_t timeout_ms);
  // Throws LoadError on stale identity or closed admission. Existing
  // clients may request cancellation while an old reader still holds drain.
  Route route(const Identity &expected, bool cancellation = false);
  std::stop_token stop_token() const noexcept { return shutdown_.get_token(); }
  void request_stop() noexcept;
  Status close() noexcept;

private:
  Status submit(Assignment assignment, uint64_t &operation);
  void cutoff_locked();
  Status release(std::unique_lock<std::mutex> &);
  void perform(std::unique_lock<std::mutex> &);
  void run();
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  Snapshot state_;
  Assignment pending_;
  std::unique_ptr<Instance> active_;
  bool stopping_ = false;
  Status close_status_{};
  std::stop_source shutdown_;
  std::jthread worker_;
};

} // namespace vulformer::controller
