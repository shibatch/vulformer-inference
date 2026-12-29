#include "execution/restricted_coroutine/model_execution_task.hpp"
#include "core/process_fatal.hpp"
#include <stdexcept>

namespace vulformer {

// --- ModelExecutionTask Implementation ---

ModelExecutionTask::~ModelExecutionTask() noexcept { destroy(); }

ModelExecutionTask::ModelExecutionTask(ModelExecutionTask &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = nullptr;
}

ModelExecutionTask &
ModelExecutionTask::operator=(ModelExecutionTask &&other) noexcept {
  if (this != &other) {
    destroy();
    handle_ = other.handle_;
    other.handle_ = nullptr;
  }
  return *this;
}

void ModelExecutionTask::resume_with_kind(ResumeKind kind) noexcept {
  auto &promise = handle_.promise();

  // The calling function has already entered the correct internal resuming
  // state under the promise mutex, and released the mutex. So we resume the
  // coroutine without holding internal synchronization.
  handle_.resume();

  std::unique_lock<std::mutex> lock(promise.mutex_);
  // After resume returns, finalize the state under the mutex.
  if (handle_.done()) {
    if (kind == ResumeKind::Cancellation) {
      promise.state_ =
          ModelExecutionTask::promise_type::InternalState::Cancelled;
    } else {
      promise.state_ = ModelExecutionTask::promise_type::InternalState::Success;
    }
  } else {
    if (kind != ResumeKind::Cancellation) {
      // If it is suspended but not done, and not in Waiting, we set it back to
      // InitialSuspended.
      if (promise.state_ !=
          ModelExecutionTask::promise_type::InternalState::Waiting) {
        promise.state_ =
            ModelExecutionTask::promise_type::InternalState::InitialSuspended;
      }
    } else {
      promise.state_ =
          ModelExecutionTask::promise_type::InternalState::Cancelled;
    }
  }
}

void ModelExecutionTask::resume() {
  if (is_empty()) {
    throw std::runtime_error("Cannot resume an empty or moved-from task");
  }
  if (is_done()) {
    throw std::runtime_error("Cannot resume a completed task");
  }

  auto &promise = handle_.promise();
  std::unique_lock<std::mutex> lock(promise.mutex_);

  if (promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::Cancelled ||
      promise.state_ == ModelExecutionTask::promise_type::InternalState::
                            CancellationResuming) {
    throw std::runtime_error("Cannot resume a cancelled task");
  }
  if (promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::CompletionResuming ||
      promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::Running) {
    throw std::runtime_error(
        "Cannot resume task with an active completion claim");
  }
  if (promise.state_ ==
      ModelExecutionTask::promise_type::InternalState::Waiting) {
    throw std::runtime_error(
        "Cannot resume task waiting for an external operation");
  }

  promise.state_ = ModelExecutionTask::promise_type::InternalState::Running;
  lock.unlock();
  resume_with_kind(ResumeKind::Initial);
}

void ModelExecutionTask::destroy() noexcept {
  if (handle_) {
    handle_.destroy();
    handle_ = nullptr;
  }
}

bool ModelExecutionTask::is_done() const noexcept {
  if (!handle_) {
    return false;
  }
  std::lock_guard<std::mutex> lock(handle_.promise().mutex_);
  auto &promise = handle_.promise();
  if (promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::Cancelled ||
      promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::Success) {
    return true;
  }
  return false;
}

ModelExecutionTaskState ModelExecutionTask::state() const noexcept {
  if (!handle_) {
    return ModelExecutionTaskState::Empty;
  }
  std::lock_guard<std::mutex> lock(handle_.promise().mutex_);
  auto &promise = handle_.promise();
  switch (promise.state_) {
  case ModelExecutionTask::promise_type::InternalState::InitialSuspended:
    return ModelExecutionTaskState::Suspended;
  case ModelExecutionTask::promise_type::InternalState::Running:
  case ModelExecutionTask::promise_type::InternalState::CompletionResuming:
  case ModelExecutionTask::promise_type::InternalState::CancellationResuming:
    return ModelExecutionTaskState::Resuming;
  case ModelExecutionTask::promise_type::InternalState::Waiting:
    return ModelExecutionTaskState::Waiting;
  case ModelExecutionTask::promise_type::InternalState::Success:
    return ModelExecutionTaskState::Success;
  case ModelExecutionTask::promise_type::InternalState::Cancelled:
    return ModelExecutionTaskState::Cancelled;
  }
  return ModelExecutionTaskState::Empty;
}

// Task-owner API for M1.2

bool ModelExecutionTask::has_pending_operation() const noexcept {
  if (is_empty() || is_done()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(handle_.promise().mutex_);
  auto &promise = handle_.promise();
  return promise.state_ ==
         ModelExecutionTask::promise_type::InternalState::Waiting;
}

PendingModelOperation ModelExecutionTask::get_pending_operation() const {
  if (is_empty()) {
    throw std::runtime_error("Cannot query pending operation on empty task");
  }
  std::lock_guard<std::mutex> lock(handle_.promise().mutex_);
  auto &promise = handle_.promise();
  if (promise.state_ !=
      ModelExecutionTask::promise_type::InternalState::Waiting) {
    throw std::runtime_error("No pending operation is active");
  }
  return promise.pending_op_;
}

void ModelExecutionTask::bind_identity(
    const ModelExecutionUnitIdentity &identity) {
  if (is_empty()) {
    throw std::runtime_error("Cannot bind identity on empty task");
  }
  if (is_done()) {
    throw std::runtime_error("Cannot bind identity on a completed task");
  }

  auto &promise = handle_.promise();
  std::lock_guard<std::mutex> lock(promise.mutex_);

  if (promise.is_bound_) {
    throw std::runtime_error(
        "Task has already been bound and cannot be rebound");
  }

  if (promise.state_ !=
      ModelExecutionTask::promise_type::InternalState::InitialSuspended) {
    throw std::runtime_error(
        "Identity binding is allowed only before initial resume");
  }

  if (!identity.is_valid()) {
    throw std::runtime_error("Cannot bind an invalid unit identity");
  }

  promise.bound_identity_ = identity;
  promise.is_bound_ = true;
}

void ModelExecutionTask::bind_authority(
    const ModelExecutionUnitTensorBindings &bindings) {
  if (is_empty())
    throw std::runtime_error("Cannot bind authority on empty task");
  if (is_done())
    throw std::runtime_error("Cannot bind authority on a completed task");
  bindings.validate();
  auto &promise = handle_.promise();
  std::lock_guard<std::mutex> lock(promise.mutex_);
  if (promise.is_bound_)
    throw std::runtime_error(
        "Task has already been bound and cannot be rebound");
  if (promise.state_ !=
      ModelExecutionTask::promise_type::InternalState::InitialSuspended)
    throw std::runtime_error(
        "Authority binding is allowed only before initial resume");
  promise.bound_authority_.emplace(bindings);
  promise.bound_identity_ = bindings.unit_identity();
  promise.is_bound_ = true;
}

void ModelExecutionTask::cancel() {
  if (is_empty()) {
    throw std::runtime_error("Cannot cancel an empty or moved-from task");
  }

  auto &promise = handle_.promise();
  std::unique_lock<std::mutex> lock(promise.mutex_);

  // 1. Check cancelled_ state first
  if (promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::Cancelled ||
      promise.state_ == ModelExecutionTask::promise_type::InternalState::
                            CancellationResuming) {
    return;
  }

  // 2. Reject if completion already owns op_claimed_
  if (promise.state_ ==
      ModelExecutionTask::promise_type::InternalState::Success) {
    throw std::runtime_error("Cannot cancel a completed task");
  }

  // 3. Reject if actively resuming (competed/won claim)
  if (promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::CompletionResuming ||
      promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::Running) {
    throw std::runtime_error(
        "Cannot cancel task with an active completion claim");
  }

  // Determine state
  bool was_waiting = (promise.state_ ==
                      ModelExecutionTask::promise_type::InternalState::Waiting);

  if (was_waiting) {
    promise.state_ =
        ModelExecutionTask::promise_type::InternalState::CancellationResuming;
    lock.unlock();
    resume_with_kind(ResumeKind::Cancellation);
  } else {
    promise.state_ = ModelExecutionTask::promise_type::InternalState::Cancelled;
  }
}

void ModelExecutionTask::complete_operation_payload(
    ModelOperationIdentity seq,
    ModelOperationResultPayload result_payload) noexcept {
  if (is_empty())
    ::vulformer::process_fatal_invariant("model execution task invariant");

  auto &promise = handle_.promise();
  std::unique_lock<std::mutex> lock(promise.mutex_);

  if (promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::Cancelled ||
      promise.state_ == ModelExecutionTask::promise_type::InternalState::
                            CancellationResuming) {
    ::vulformer::process_fatal_invariant("model execution task invariant");
  }
  if (promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::CompletionResuming ||
      promise.state_ ==
          ModelExecutionTask::promise_type::InternalState::Running) {
    ::vulformer::process_fatal_invariant("model execution task invariant");
  }
  if (promise.state_ ==
      ModelExecutionTask::promise_type::InternalState::Success) {
    ::vulformer::process_fatal_invariant("model execution task invariant");
  }

  if (promise.state_ !=
      ModelExecutionTask::promise_type::InternalState::Waiting) {
    ::vulformer::process_fatal_invariant("model execution task invariant");
  }
  if (promise.pending_op_.sequence != seq) {
    ::vulformer::process_fatal_invariant("model execution task invariant");
  }

  std::visit(
      [&](const auto &result) {
        using Result = std::remove_cvref_t<decltype(result)>;
        if constexpr (SupportedModelOperationResult<Result>) {
          constexpr auto expected = ResultToOperationKind<Result>::kind;
          if (promise.pending_op_.kind != expected)
            ::vulformer::process_fatal_invariant("model execution task invariant");
          using Contract = ModelOperationTraits<expected>;
          const auto *request = std::get_if<typename Contract::request_type>(
              &promise.pending_op_.payload);
          if (!request)
            ::vulformer::process_fatal_invariant("model execution task invariant");
          Contract::validate_result(*request, result);
        } else {
          ::vulformer::process_fatal_invariant("model execution task invariant");
        }
      },
      result_payload);

  // Validation passed failure-atomically; perform state mutation and resume
  promise.state_ =
      ModelExecutionTask::promise_type::InternalState::CompletionResuming;
  promise.op_result_ = std::move(result_payload);
  lock.unlock();

  resume_with_kind(ResumeKind::Completion);
}

ModelExecutionUnitResult ModelExecutionTask::take_result() {
  if (is_empty()) {
    throw std::runtime_error("Cannot extract result from empty task");
  }
  auto &promise = handle_.promise();
  std::lock_guard<std::mutex> lock(promise.mutex_);

  if (promise.state_ !=
      ModelExecutionTask::promise_type::InternalState::Success) {
    throw std::runtime_error("Cannot extract result from non-successful task");
  }
  if (!promise.result_) {
    throw std::runtime_error("Result has already been consumed");
  }
  ModelExecutionUnitResult result(std::move(*promise.result_));
  promise.result_.reset();
  return result;
}

} // namespace vulformer
