#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include <stdexcept>

namespace vulformer {

struct ModelExecutionRequestRuntimeController::ControllerStorage {
  std::optional<ModelExecutionUnitController> active_unit;
};

ModelExecutionRequestRuntimeController::ModelExecutionRequestRuntimeController(
    ModelExecutionUnitSequence sequence)
    : progression_(std::move(sequence)),
      controller_storage_(std::make_unique<ControllerStorage>()) {}

ModelExecutionRequestRuntimeController::ModelExecutionRequestRuntimeController(
    ModelExecutionUnitSequence sequence,
    std::vector<ModelExecutionUnitTensorBindings> prepared_bindings)
    : progression_(std::move(sequence)),
      controller_storage_(std::make_unique<ControllerStorage>()) {
  if (prepared_bindings.size() != progression_.sequence().unit_count())
    throw std::invalid_argument("prepared unit binding count mismatch");
  prepared_units_.reserve(prepared_bindings.size());
  for (std::size_t index = 0; index < prepared_bindings.size(); ++index) {
    const auto expected = progression_.sequence().unit_at(index).identity();
    prepared_bindings[index].validate();
    if (prepared_bindings[index].unit_identity() != expected)
      throw std::invalid_argument("prepared unit binding identity mismatch");
    if (index == 0) {
      if (prepared_bindings[index].input())
        throw std::invalid_argument("prepared embedding binding has input");
    } else if (!prepared_bindings[index].input())
      throw std::invalid_argument(
          "prepared non-embedding binding has no input");
    prepared_units_.push_back(std::make_unique<ModelExecutionUnitController>(
        std::move(prepared_bindings[index])));
  }
}

ModelExecutionRequestRuntimeController::
    ~ModelExecutionRequestRuntimeController() = default;

ModelExecutionRequestRuntimeController::ModelExecutionRequestRuntimeController(
    ModelExecutionRequestRuntimeController &&other) noexcept
    : progression_(std::move(other.progression_)), state_(other.state_),
      committed_result_(std::move(other.committed_result_)),
      controller_storage_(std::move(other.controller_storage_)),
      prepared_units_(std::move(other.prepared_units_)),
      active_unit_(other.active_unit_),
      active_identity_(other.active_identity_),
      architecture_semantic_authority_(
          std::move(other.architecture_semantic_authority_)),
      prepared_first_operations_activated_(
          other.prepared_first_operations_activated_) {
  other.state_ = ModelExecutionRequestRuntimeState::MovedFrom;
  other.committed_result_.reset();
  other.active_unit_ = nullptr;
  other.active_identity_.reset();
  other.prepared_first_operations_activated_ = false;
}

ModelExecutionRequestRuntimeState
ModelExecutionRequestRuntimeController::state() const noexcept {
  return state_;
}
ModelExecutionRequestId
ModelExecutionRequestRuntimeController::request_id() const noexcept {
  if (state_ == ModelExecutionRequestRuntimeState::MovedFrom)
    return {};
  return progression_.sequence().request_id();
}
const ModelExecutionUnitSequence &
ModelExecutionRequestRuntimeController::sequence() const {
  require_authority();
  return progression_.sequence();
}
ModelExecutionUnitDescriptor
ModelExecutionRequestRuntimeController::current_unit() const {
  require_authority();
  if (state_ == ModelExecutionRequestRuntimeState::Terminal)
    throw std::runtime_error("request runtime is terminal");
  return progression_.current_unit();
}
ModelExecutionUnitIdentity
ModelExecutionRequestRuntimeController::current_unit_identity() const {
  return current_unit().identity();
}
std::uint64_t
ModelExecutionRequestRuntimeController::committed_unit_count() const noexcept {
  return progression_.completed_unit_count();
}
bool ModelExecutionRequestRuntimeController::has_committed_activation()
    const noexcept {
  return state_ != ModelExecutionRequestRuntimeState::MovedFrom &&
         committed_result_.has_value();
}
const TensorHandle &
ModelExecutionRequestRuntimeController::committed_activation() const {
  require_authority();
  if (!committed_result_)
    throw std::runtime_error("request runtime has no committed activation");
  return committed_result_->output();
}
bool ModelExecutionRequestRuntimeController::has_terminal_result()
    const noexcept {
  return state_ == ModelExecutionRequestRuntimeState::Terminal &&
         committed_result_.has_value();
}
ModelExecutionUnitResult
ModelExecutionRequestRuntimeController::take_terminal_result() {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::ResultSettlement);
  require_authority();
  if (state_ != ModelExecutionRequestRuntimeState::Terminal)
    throw std::runtime_error("terminal result requires a terminal request");
  if (!committed_result_)
    throw std::runtime_error("terminal result has already been extracted");
  ModelExecutionUnitResult result(std::move(*committed_result_));
  committed_result_.reset();
  return result;
}
bool ModelExecutionRequestRuntimeController::has_active_unit() const noexcept {
  return active_unit_ != nullptr;
}
bool ModelExecutionRequestRuntimeController::has_prepared_unit_bindings()
    const noexcept {
  return !prepared_units_.empty();
}
bool ModelExecutionRequestRuntimeController::has_pending_operation()
    const noexcept {
  return active_unit_ && active_unit_->has_pending_operation();
}
PendingModelOperation
ModelExecutionRequestRuntimeController::get_pending_operation() const {
  require_active();
  return active_unit_->get_pending_operation();
}

std::vector<PendingModelOperation> ModelExecutionRequestRuntimeController::
    activate_prepared_unit_first_operations() {
  require_authority();
  if (state_ != ModelExecutionRequestRuntimeState::ReadyForUnit ||
      active_unit_ || prepared_units_.empty() ||
      prepared_first_operations_activated_)
    throw std::runtime_error(
        "request runtime cannot activate prepared first operations");
  std::vector<PendingModelOperation> operations;
  operations.reserve(prepared_units_.size());
  try {
    for (auto &unit : prepared_units_) {
      unit->activate_prepared_current_unit();
      if (unit->state() != ModelExecutionUnitControllerState::Active ||
          !unit->has_pending_operation())
        throw std::runtime_error(
            "prepared unit did not yield its first operation");
      operations.push_back(unit->get_pending_operation());
    }
  } catch (...) {
    for (auto &unit : prepared_units_)
      unit->cancel_active_unit();
    state_ = ModelExecutionRequestRuntimeState::Cancelled;
    throw;
  }
  prepared_first_operations_activated_ = true;
  return operations;
}

void ModelExecutionRequestRuntimeController::
    complete_prevalidated_program_through_unit(std::size_t last_unit_index) {
  require_authority();
  const auto current = progression_.completed_unit_count();
  const bool at_unit_boundary =
      state_ == ModelExecutionRequestRuntimeState::ReadyForUnit &&
      !active_unit_ && !active_identity_;
  const bool inside_covered_unit =
      state_ == ModelExecutionRequestRuntimeState::UnitActive && active_unit_ &&
      active_identity_ && current < prepared_units_.size() &&
      active_unit_ == prepared_units_[current].get() &&
      *active_identity_ == progression_.current_unit_identity();
  if ((!at_unit_boundary && !inside_covered_unit) ||
      !prepared_first_operations_activated_ || prepared_units_.empty() ||
      progression_.is_terminal())
    throw std::runtime_error(
        "request runtime cannot complete a prevalidated program tail");
  if (current == 0 || current >= prepared_units_.size() ||
      last_unit_index < current || last_unit_index >= prepared_units_.size())
    throw std::runtime_error(
        "request runtime prevalidated span boundary is invalid");

  // Every future task was advanced only to its first operation during cold
  // semantic preparation. The covering physical program has produced the
  // endpoint binding, so discard only those suspended ordinary-route frames
  // without executing exception-based cancellation or publishing a result.
  for (std::size_t index = current; index <= last_unit_index; ++index)
    prepared_units_[index]->discard_prevalidated_active_unit();
  active_unit_ = nullptr;
  active_identity_.reset();

  auto &endpoint = *prepared_units_[last_unit_index];
  const auto endpoint_identity =
      progression_.sequence().unit_at(last_unit_index).identity();
  if (endpoint.bindings().unit_identity() != endpoint_identity)
    process_fatal_invariant("request runtime prevalidated span binding");
  progression_.commit_prevalidated_through_unit(last_unit_index);
  committed_result_.reset();
  committed_result_.emplace(endpoint_identity,
                            endpoint.bindings().output().tensor());
  state_ = progression_.is_terminal()
               ? ModelExecutionRequestRuntimeState::Terminal
               : ModelExecutionRequestRuntimeState::ReadyForUnit;
}

void ModelExecutionRequestRuntimeController::require_authority() const {
  if (state_ == ModelExecutionRequestRuntimeState::MovedFrom)
    throw std::runtime_error("request runtime is moved from");
}
void ModelExecutionRequestRuntimeController::require_active() const {
  require_authority();
  if (state_ != ModelExecutionRequestRuntimeState::UnitActive || !active_unit_)
    throw std::runtime_error("request runtime has no active unit");
}

void ModelExecutionRequestRuntimeController::validate_start_preflight(
    const ModelExecutionUnitTensorBindings &bindings) const {
  require_authority();
  if (state_ != ModelExecutionRequestRuntimeState::ReadyForUnit || active_unit_)
    throw std::runtime_error("request runtime is not ready for a unit");
  const auto expected = progression_.current_unit_identity();
  bindings.validate();
  if (bindings.unit_identity() != expected)
    throw std::runtime_error("unit tensor binding identity mismatch");
  if (committed_result_) {
    if (!bindings.input() ||
        !same_model_execution_tensor_view(bindings.input()->tensor(),
                                          committed_result_->output()))
      throw std::runtime_error("unit input is not the committed activation");
  } else if (bindings.input()) {
    throw std::runtime_error("embedding unit cannot have a prior activation");
  }
}

void ModelExecutionRequestRuntimeController::start_current_unit(
    ModelExecutionTask &&task, ModelExecutionUnitTensorBindings bindings) {
  validate_start_preflight(bindings);
  validate_task_start_preflight(task);
  if (!controller_storage_ || controller_storage_->active_unit)
    ::vulformer::process_fatal_invariant("model execution request runtime controller invariant");
  auto &candidate =
      controller_storage_->active_unit.emplace(std::move(bindings));
  start_with_controller(std::move(task), candidate);
}

void ModelExecutionRequestRuntimeController::prepare_unit_task(
    std::size_t unit_index, ModelExecutionTask &&task) {
  require_authority();
  if (prepared_units_.empty())
    throw std::runtime_error("request runtime has no prepared unit bindings");
  if (unit_index >= prepared_units_.size())
    throw std::out_of_range("prepared unit task index is out of range");
  prepared_units_[unit_index]->prepare_task(std::move(task));
}

void ModelExecutionRequestRuntimeController::start_current_unit(
    ModelExecutionTask &&task) {
  require_authority();
  if (prepared_units_.empty())
    throw std::runtime_error("request runtime has no prepared unit bindings");
  const auto index = progression_.current_unit_identity().unit_index;
  if (index >= prepared_units_.size())
    ::vulformer::process_fatal_invariant("model execution request runtime controller invariant");
  validate_start_preflight(prepared_units_[index]->bindings());
  start_with_controller(std::move(task), *prepared_units_[index]);
}

void ModelExecutionRequestRuntimeController::start_current_unit() {
  require_authority();
  if (prepared_units_.empty())
    throw std::runtime_error("request runtime has no prepared unit bindings");
  const auto index = progression_.current_unit_identity().unit_index;
  if (index >= prepared_units_.size())
    ::vulformer::process_fatal_invariant("model execution request runtime controller invariant");
  auto &candidate = *prepared_units_[index];
  validate_start_preflight(candidate.bindings());
  if (prepared_first_operations_activated_) {
    if (candidate.state() != ModelExecutionUnitControllerState::Active ||
        !candidate.has_pending_operation())
      throw std::runtime_error(
          "prepared first operation is not available for current unit");
  } else {
    candidate.activate_prepared_current_unit();
  }
  active_unit_ = &candidate;
  active_identity_ = progression_.current_unit_identity();
  state_ = ModelExecutionRequestRuntimeState::UnitActive;
  settle_active_unit();
}

void ModelExecutionRequestRuntimeController::start_with_controller(
    ModelExecutionTask &&task, ModelExecutionUnitController &candidate) {
  validate_task_start_preflight(task);
  const auto expected = progression_.current_unit_identity();
  try {
    candidate.start_current_unit(std::move(task));
  } catch (...) {
    if (prepared_units_.empty())
      controller_storage_->active_unit.reset();
    throw;
  }
  active_unit_ = &candidate;
  active_identity_ = expected;
  state_ = ModelExecutionRequestRuntimeState::UnitActive;
  settle_active_unit();
}

void ModelExecutionRequestRuntimeController::validate_task_start_preflight(
    const ModelExecutionTask &task) {
  if (task.is_empty())
    throw std::runtime_error("cannot start an empty task");
  if (task.state() != ModelExecutionTaskState::Suspended)
    throw std::runtime_error("task is not initially suspended");
}

void ModelExecutionRequestRuntimeController::complete_operation_payload(
    ModelOperationIdentity id, ModelOperationResultPayload result) noexcept {
  require_active();
  std::visit(
      [&](auto &&typed_result) {
        using Result = std::remove_cvref_t<decltype(typed_result)>;
        if constexpr (SupportedModelOperationResult<Result>)
          active_unit_->complete_operation(id, std::move(typed_result));
        else
          ::vulformer::process_fatal_invariant(
              "model execution request runtime controller invariant");
      },
      std::move(result));
  settle_active_unit();
}

ModelExecutionUnitDelivery ModelExecutionUnitDelivery::bind(
    ModelExecutionRequestRuntimeController &runtime,
    ModelExecutionRequestId request, ModelExecutionUnitIdentity unit,
    ModelOperationIdentity operation, bool skip_cancelled) noexcept {
  if (runtime.request_id() != request)
    process_fatal_invariant("E02 delivery binding authority");
  const auto pending = runtime.get_pending_operation();
  if (pending.unit_identity != unit || pending.sequence != operation)
    process_fatal_invariant("E02 delivery pending operation");
  return {&runtime, operation, skip_cancelled};
}

void ModelExecutionRequestRuntimeController::settle_active_unit() noexcept {
  if (!active_unit_)
    return;
  if (active_unit_->state() == ModelExecutionUnitControllerState::Active)
    return;
  if (active_unit_->state() == ModelExecutionUnitControllerState::Cancelled) {
    if (prepared_units_.empty())
      controller_storage_->active_unit.reset();
    active_unit_ = nullptr;
    active_identity_.reset();
    state_ = ModelExecutionRequestRuntimeState::Cancelled;
    return;
  }
  if (active_unit_->state() != ModelExecutionUnitControllerState::Ready ||
      active_unit_->commit_count() != 1 ||
      !active_unit_->has_committed_unit_result()) {
    ::vulformer::process_fatal_invariant("model execution request runtime controller invariant");
  }

  const auto expected = progression_.current_unit();
  const auto &result_view = active_unit_->committed_unit_result();
  if (!active_identity_ || *active_identity_ != expected.identity() ||
      result_view.unit_identity() != expected.identity())
    ::vulformer::process_fatal_invariant("model execution request runtime controller invariant");
  result_view.validate_against(active_unit_->bindings());

  ModelExecutionUnitCandidate candidate{expected};
  candidate.unit.validate_against(progression_.sequence());
  if (progression_.current_unit_identity() != result_view.unit_identity())
    ::vulformer::process_fatal_invariant("model execution request runtime controller invariant");

  progression_.validate_current_unit_candidate(candidate);

  auto result = active_unit_->take_committed_unit_result();
  progression_.commit_validated_current_unit_candidate();
  committed_result_.reset();
  committed_result_.emplace(std::move(result));
  if (prepared_units_.empty())
    controller_storage_->active_unit.reset();
  active_unit_ = nullptr;
  active_identity_.reset();
  state_ = progression_.is_terminal()
               ? ModelExecutionRequestRuntimeState::Terminal
               : ModelExecutionRequestRuntimeState::ReadyForUnit;
}

void ModelExecutionRequestRuntimeController::cancel() {
  require_authority();
  if (state_ == ModelExecutionRequestRuntimeState::Cancelled ||
      state_ == ModelExecutionRequestRuntimeState::Terminal)
    return;
  if (prepared_units_.empty()) {
    if (active_unit_)
      active_unit_->cancel_active_unit();
  } else {
    for (auto &unit : prepared_units_)
      unit->cancel_active_unit();
  }
  if (controller_storage_ && prepared_units_.empty())
    controller_storage_->active_unit.reset();
  active_unit_ = nullptr;
  active_identity_.reset();
  state_ = ModelExecutionRequestRuntimeState::Cancelled;
}
} // namespace vulformer
