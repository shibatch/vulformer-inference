#include "session.hpp"

#include "core/native_status.hpp"
#include "core/process_fatal.hpp"
#include "execution/model_instance/model_instance_authority.hpp"
#include "native_model_service_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <utility>

namespace vulformer::controller {
namespace {

// Keep the failure domain of a rejected local load separate from native
// process invariants. No partially prepared instance is ever published.
Status load_error() noexcept {
  try {
    throw;
  } catch (const LoadError &failure) {
    return failure.status;
  } catch (const std::bad_alloc &) {
    return make_native_status(VULFORMER_STATUS_OUT_OF_MEMORY,
                              "model initialization ran out of memory");
  } catch (const std::invalid_argument &failure) {
    return make_native_status(VULFORMER_STATUS_INVALID_ARGUMENT,
                              failure.what());
  } catch (const std::exception &failure) {
    return make_native_status(VULFORMER_STATUS_BACKEND_ERROR, failure.what());
  } catch (...) {
    process_fatal_invariant("unclassified local Worker failure");
  }
}

Status stopped() {
  return make_native_status(VULFORMER_STATUS_CANCELLED,
                            "Controller is shutting down");
}

} // namespace

// A Controller starts with a connected but unloaded local Worker. Use the
// existing process nonce and unique authority allocator for session identity.
Session::Session() {
  auto &info = state_.info;
  info.struct_size = sizeof(info);
  info.api_version = VULFORMER_API_VERSION;
  info.current.worker_id = 1;
  const auto name = model_instance_opaque_key(issue_model_instance_authority());
  if (name.size() >= sizeof(info.current.session))
    process_fatal_invariant("local Worker session representation");
  std::memcpy(info.current.session, name.c_str(), name.size() + 1);
  worker_ = std::jthread([this] { run(); });
}

Session::~Session() { close(); }

Snapshot Session::snapshot() const {
  std::lock_guard lock(mutex_);
  return state_;
}

Session::Observation Session::inspect() {
  std::lock_guard lock(mutex_);
  // Report readers before this observation. Capture only the lease here,
  // leaving all model description and serialization outside the monitor.
  if (!stopping_ && state_.info.state == VULFORMER_CONTROLLER_SERVING)
    return {state_, Route(*this)};
  return {state_, std::nullopt};
}

Session::Route::Route(Session &owner)
    : owner_(&owner), instance_(owner.active_.get()),
      id_(owner.state_.info.current) {
  ++owner.state_.info.readers;
}

Session::Route::Route(Route &&other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), instance_(other.instance_),
      id_(other.id_) {}

// Retire the reader under the same monitor the Worker uses to claim teardown.
Session::Route::~Route() {
  if (!owner_)
    return;
  std::lock_guard lock(owner_->mutex_);
  auto &info = owner_->state_.info;
  if (!info.readers || id_.instance != info.current.instance)
    process_fatal_invariant("local Worker route outlived its instance");
  if (!--info.readers)
    owner_->changed_.notify_all();
}

// A delayed submit can refer only to its original assignment. Only cancellation
// can borrow an instance while its last accepted request is still draining.
Session::Route Session::route(const Identity &expected, bool cancellation) {
  std::lock_guard lock(mutex_);
  const auto &info = state_.info;
  if (stopping_ || !active_ ||
      (info.state != VULFORMER_CONTROLLER_SERVING &&
       !(cancellation && info.phase == VULFORMER_CONTROLLER_DRAINING &&
         info.readers)))
    throw LoadError{
        make_native_status(VULFORMER_STATUS_NOT_READY, "model is not serving")};
  if (expected.worker_id != info.current.worker_id ||
      std::strncmp(expected.session, info.current.session,
                   sizeof(expected.session)) ||
      expected.instance != info.current.instance)
    throw LoadError{make_native_status(VULFORMER_STATUS_INVALID_STATE,
                                       "model instance has changed")};
  return Route(*this);
}

Status Session::load(Assignment assignment, uint64_t &operation) {
  if (!assignment.create)
    return make_native_status(VULFORMER_STATUS_INVALID_ARGUMENT,
                              "missing model factory");
  return submit(std::move(assignment), operation);
}

Status Session::unload(uint64_t &operation) { return submit({}, operation); }

// Reserve the only operation slot. Unload returns after withdrawing native
// claims. Replacement must first allow package verification to fail harmlessly.
Status Session::submit(Assignment assignment, uint64_t &operation) {
  operation = 0;
  auto target =
      assignment.create
          ? std::make_shared<const std::string>(std::move(assignment.selection))
          : nullptr;
  std::lock_guard lock(mutex_);
  auto &info = state_.info;
  if (stopping_)
    return stopped();
  if (info.phase != VULFORMER_CONTROLLER_IDLE)
    return make_native_status(VULFORMER_STATUS_WOULD_BLOCK,
                              "model transition already in progress");
  if (!assignment.create && !active_)
    return make_native_status(VULFORMER_STATUS_NOT_READY, "no loaded model");
  if (info.operation_id == UINT64_MAX)
    return make_native_status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                              "operation identity exhausted");
  operation = ++info.operation_id;
  pending_ = std::move(assignment);
  state_.target = std::move(target);
  if (pending_.create) {
    info.phase = VULFORMER_CONTROLLER_VERIFYING;
    if (!active_)
      info.state = VULFORMER_CONTROLLER_LOADING;
  } else {
    cutoff_locked();
  }
  changed_.notify_all();
  return {};
}

// With the route monitor held, the Worker claims mutex orders native cutoff
// against all submissions, including calls made via already issued routes.
// Looking up one of S live services is O(1) on average, O(S) worst case.
// The handle registry, service claim and non-native gate take their own
// locks in separate steps. Each gate only changes O(1) state. Contention
// is unmeasured. Draining and provider work run after unlocking.
void Session::cutoff_locked() {
  auto &info = state_.info;
  if (auto *service = active_->service())
    native_model_service_close_admission(service);
  active_->close_non_native_admission();
  info.state = VULFORMER_CONTROLLER_UNLOADING;
  info.phase = VULFORMER_CONTROLLER_DRAINING;
}

// Only the Worker thread moves active_. Interrupt on shutdown even if normal
// unload is waiting for a stalled consumer. Never run callbacks under mutex_.
Status Session::release(std::unique_lock<std::mutex> &lock) {
  auto &info = state_.info;
  if (info.phase != VULFORMER_CONTROLLER_DRAINING)
    cutoff_locked();
  lock.unlock();
  active_->draining();
  lock.lock();
  changed_.wait(lock, [&] { return !info.readers || stopping_; });
  if (stopping_) {
    lock.unlock();
    active_->interrupt();
    lock.lock();
    changed_.wait(lock, [&] { return !info.readers; });
  }
  info.phase = VULFORMER_CONTROLLER_RELEASING;
  auto retired = std::move(active_);
  lock.unlock();
  const auto result = retired->close();
  retired.reset();
  lock.lock();
  state_.selection.reset();
  info.current.instance = 0;
  std::fill_n(info.package_id, sizeof(info.package_id), '\0');
  if (result.code)
    close_status_ = result;
  return result;
}

// A replacement has two irreversible boundaries, withdrawal and publication.
// Drop provisional resources and borrowed factory inputs before completion.
void Session::perform(std::unique_lock<std::mutex> &lock) {
  auto &info = state_.info;
  auto assignment = std::move(pending_);
  const bool loading = bool(assignment.create);
  Status result{};
  std::unique_ptr<Instance> candidate;
  lock.unlock();
  try {
    if (assignment.verify)
      assignment.verify();
  } catch (...) {
    result = load_error();
  }
  lock.lock();
  if (!result.code && active_)
    result = release(lock);
  if (!result.code && loading && !stopping_) {
    info.phase = VULFORMER_CONTROLLER_INITIALIZING;
    info.state = VULFORMER_CONTROLLER_LOADING;
    auto identity = info.current;
    identity.instance = info.operation_id;
    lock.unlock();
    try {
      candidate = assignment.create(identity);
      if (!candidate || candidate->package_id.size() >= sizeof(info.package_id))
        process_fatal_invariant("local Worker returned invalid readiness");
    } catch (...) {
      result = load_error();
    }
    lock.lock();
  }
  lock.unlock();
  assignment = {};
  lock.lock();
  if (stopping_ && !result.code) {
    result = stopped();
    if (candidate) {
      lock.unlock();
      const auto closed = candidate->close();
      candidate.reset();
      lock.lock();
      if (closed.code)
        close_status_ = closed;
    }
  }
  if (candidate) {
    active_ = std::move(candidate);
    state_.selection = state_.target;
    info.current.instance = info.operation_id;
    std::memcpy(info.package_id, active_->package_id.c_str(),
                active_->package_id.size() + 1);
  }
  state_.target.reset();
  info.state = active_       ? VULFORMER_CONTROLLER_SERVING
               : result.code ? VULFORMER_CONTROLLER_LOAD_FAILED
                             : VULFORMER_CONTROLLER_UNLOADED;
  info.phase = VULFORMER_CONTROLLER_IDLE;
  info.outcome = result;
  info.completed_operation_id = info.operation_id;
  changed_.notify_all();
}

// Serialize transitions without holding the publication monitor across I/O.
// Stop settles a pending operation before the final Worker acknowledgement.
void Session::run() {
  std::unique_lock lock(mutex_);
  auto &info = state_.info;
  for (;;) {
    changed_.wait(lock, [&] {
      return stopping_ || info.operation_id != info.completed_operation_id;
    });
    if (info.operation_id != info.completed_operation_id)
      perform(lock);
    if (stopping_)
      break;
  }
  if (active_)
    release(lock);
  info.state = VULFORMER_CONTROLLER_CLOSED;
  info.phase = VULFORMER_CONTROLLER_IDLE;
  changed_.notify_all();
}

// A bounded outcome slot cannot return another operation's result.
Status Session::wait(uint64_t operation, uint64_t timeout_ms) {
  std::unique_lock lock(mutex_);
  const auto &info = state_.info;
  if (!operation || operation > info.operation_id)
    return make_native_status(VULFORMER_STATUS_NOT_FOUND, "unknown operation");
  const auto completed = [&] {
    return info.completed_operation_id >= operation;
  };
  using namespace std::chrono;
  if (timeout_ms == UINT64_MAX) {
    changed_.wait(lock, completed);
  } else {
    const auto safe =
        duration_cast<milliseconds>(steady_clock::duration::max() / 2).count();
    if (!changed_.wait_for(lock,
                           milliseconds(std::min<uint64_t>(safe, timeout_ms)),
                           completed))
      return make_native_status(VULFORMER_STATUS_TIMEOUT,
                                "model operation pending");
  }
  return operation == info.completed_operation_id
             ? info.outcome
             : make_native_status(VULFORMER_STATUS_NOT_FOUND,
                                  "model operation outcome superseded");
}

void Session::request_stop() noexcept {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
    changed_.notify_all();
  }
  shutdown_.request_stop();
}

// Concurrent close callers observe one settlement. The jthread member joins
// on destruction, after all users have released the public Controller handle.
Status Session::close() noexcept {
  request_stop();
  std::unique_lock lock(mutex_);
  changed_.wait(
      lock, [&] { return state_.info.state == VULFORMER_CONTROLLER_CLOSED; });
  return close_status_;
}

} // namespace vulformer::controller
