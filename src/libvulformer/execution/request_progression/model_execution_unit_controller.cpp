#include "execution/request_progression/model_execution_unit_controller.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include <limits>

namespace vulformer {

namespace {
struct InProgressGuard {
  bool &flag;
  explicit InProgressGuard(bool &f) : flag(f) {
    if (flag) {
      throw std::runtime_error(
          "Controller has an active operation in progress");
    }
    flag = true;
  }
  ~InProgressGuard() { flag = false; }
};
} // namespace

ModelExecutionUnitController::ModelExecutionUnitController(
    ModelExecutionUnitTensorBindings bindings)
    : state_(ModelExecutionUnitControllerState::Ready),
      bindings_(std::move(bindings)),
      request_id_(bindings_.unit_identity().request_id),
      current_unit_(bindings_.unit_identity().unit_index), commit_count_(0),
      active_task_(), in_progress_(false) {
  if (!request_id_.is_valid()) {
    throw std::runtime_error(
        "Controller must be constructed with a valid request identity");
  }
}

ModelExecutionUnitControllerState
ModelExecutionUnitController::state() const noexcept {
  return state_;
}

std::uint64_t ModelExecutionUnitController::current_unit() const noexcept {
  return current_unit_;
}

std::uint64_t ModelExecutionUnitController::commit_count() const noexcept {
  return commit_count_;
}

bool ModelExecutionUnitController::has_committed_unit_result() const noexcept {
  return committed_unit_result_.has_value();
}

ModelExecutionUnitResult
ModelExecutionUnitController::take_committed_unit_result() {
  if (!committed_unit_result_) {
    throw std::runtime_error("No committed unit result is available");
  }
  ModelExecutionUnitResult result(std::move(*committed_unit_result_));
  committed_unit_result_.reset();
  return result;
}

const ModelExecutionUnitResult &
ModelExecutionUnitController::committed_unit_result() const {
  if (!committed_unit_result_)
    throw std::runtime_error("No committed unit result is available");
  return *committed_unit_result_;
}

const ModelExecutionUnitTensorBindings &
ModelExecutionUnitController::bindings() const noexcept {
  return bindings_;
}

ModelExecutionUnitIdentity
ModelExecutionUnitController::current_unit_identity() const noexcept {
  return ModelExecutionUnitIdentity{request_id_, current_unit_};
}

bool ModelExecutionUnitController::has_active_unit() const noexcept {
  return !active_task_.is_empty();
}

bool ModelExecutionUnitController::has_pending_operation() const noexcept {
  return active_task_.has_pending_operation();
}

PendingModelOperation
ModelExecutionUnitController::get_pending_operation() const {
  if (active_task_.is_empty()) {
    throw std::runtime_error("No active unit task to query");
  }
  return active_task_.get_pending_operation();
}

void ModelExecutionUnitController::validate_start_preflight() const {
  if (in_progress_) {
    throw std::runtime_error("Controller has an active operation in progress");
  }
  if (state_ != ModelExecutionUnitControllerState::Ready) {
    throw std::runtime_error("Controller is not in Ready state");
  }
  if (has_active_unit() || !prepared_task_.is_empty()) {
    throw std::runtime_error(
        "Controller already has an active or prepared unit");
  }

  if (committed_unit_result_) {
    throw std::runtime_error(
        "Committed unit result must be extracted before another start");
  }

  if (!request_id_.is_valid()) {
    throw std::runtime_error("Controller has an invalid request identity");
  }
  bindings_.validate();
  if (bindings_.unit_identity() != current_unit_identity())
    throw std::runtime_error("Controller binding identity mismatch");
}

void ModelExecutionUnitController::start_current_unit(
    ModelExecutionTask &&task) {
  validate_start_preflight();
  if (task.is_empty()) {
    throw std::runtime_error("Cannot start an empty task");
  }
  if (task.state() != ModelExecutionTaskState::Suspended) {
    throw std::runtime_error("Task is not in Suspended state");
  }

  // Preflight check: bind task to the controller's exact current identity
  // failure-atomically. If bind fails, we do NOT consume task ownership!
  task.bind_authority(bindings_);

  start_validated_task(std::move(task));
}

void ModelExecutionUnitController::prepare_task(ModelExecutionTask &&task) {
  validate_start_preflight();
  if (task.is_empty())
    throw std::runtime_error("Cannot prepare an empty task");
  if (task.state() != ModelExecutionTaskState::Suspended)
    throw std::runtime_error("Task is not in Suspended state");
  task.bind_authority(bindings_);
  prepared_task_ = std::move(task);
}

void ModelExecutionUnitController::activate_prepared_current_unit() {
  if (in_progress_ || state_ != ModelExecutionUnitControllerState::Ready ||
      has_active_unit() || prepared_task_.is_empty() ||
      prepared_task_.state() != ModelExecutionTaskState::Suspended ||
      committed_unit_result_ || !request_id_.is_valid())
    throw std::runtime_error("Prepared unit controller is not ready");
  bindings_.validate();
  if (bindings_.unit_identity() != current_unit_identity())
    throw std::runtime_error("Controller binding identity mismatch");
  start_validated_task(std::move(prepared_task_));
}

void ModelExecutionUnitController::start_validated_task(
    ModelExecutionTask &&task) {

  InProgressGuard guard(in_progress_);
  active_task_ = std::move(task);
  state_ = ModelExecutionUnitControllerState::Active;

  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CoroutineResume);
  active_task_.resume();
  settle_task_state();
}

void ModelExecutionUnitController::complete_operation_payload(
    ModelOperationIdentity identity,
    ModelOperationResultPayload result) noexcept {

  if (in_progress_)
    ::vulformer::process_fatal_invariant("model execution unit controller invariant");
  if (state_ != ModelExecutionUnitControllerState::Active ||
      active_task_.is_empty())
    ::vulformer::process_fatal_invariant("model execution unit controller invariant");

  InProgressGuard guard(in_progress_);

  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CoroutineResume);
  std::visit(
      [&](auto &&typed_result) {
        using Result = std::remove_cvref_t<decltype(typed_result)>;
        if constexpr (SupportedModelOperationResult<Result>)
          active_task_.complete_operation(identity, std::move(typed_result));
        else
          ::vulformer::process_fatal_invariant("model execution unit controller invariant");
      },
      std::move(result));
  settle_task_state();
}

void ModelExecutionUnitController::cancel_active_unit() {
  if (in_progress_) {
    throw std::runtime_error("Controller has an active operation in progress");
  }
  if (state_ == ModelExecutionUnitControllerState::Cancelled) {
    return;
  }
  if (active_task_.is_empty() && prepared_task_.is_empty()) {
    return;
  }

  if (active_task_.is_empty()) {
    prepared_task_.destroy();
    state_ = ModelExecutionUnitControllerState::Cancelled;
    return;
  }

  InProgressGuard guard(in_progress_);

  active_task_.cancel();
  settle_task_state();
}

void ModelExecutionUnitController::discard_prevalidated_active_unit() noexcept {
  if (in_progress_ || state_ != ModelExecutionUnitControllerState::Active ||
      active_task_.is_empty() || !prepared_task_.is_empty() ||
      !active_task_.has_pending_operation())
    process_fatal_invariant("prevalidated unit discard state");
  active_task_.destroy();
  state_ = ModelExecutionUnitControllerState::Cancelled;
}

void ModelExecutionUnitController::settle_task_state() noexcept {
  auto tstate = active_task_.state();
  if (tstate == ModelExecutionTaskState::Waiting) {
    state_ = ModelExecutionUnitControllerState::Active;
  } else if (tstate == ModelExecutionTaskState::Success) {
    // 1. extract the candidate exactly once
    auto candidate = active_task_.take_result();

    // 2. validate exact identity and authorized output view.
    candidate.validate_against(bindings_);

    // 3. checked progression arithmetic (overflow preflight check)
    const auto next_unit = checked::try_add(current_unit_, std::uint64_t{1});
    if (!next_unit)
      ::vulformer::process_fatal_invariant("model execution unit controller invariant");

    // 4-6. Commit
    committed_unit_result_.emplace(std::move(candidate));
    commit_count_++;
    current_unit_ = next_unit.value();

    // 7. destroy/reset the completed task
    active_task_.destroy();
    state_ = ModelExecutionUnitControllerState::Ready;
  } else if (tstate == ModelExecutionTaskState::Cancelled) {
    active_task_.destroy();
    state_ = ModelExecutionUnitControllerState::Cancelled;
  } else
    ::vulformer::process_fatal_invariant("model execution unit controller invariant");
}

} // namespace vulformer
