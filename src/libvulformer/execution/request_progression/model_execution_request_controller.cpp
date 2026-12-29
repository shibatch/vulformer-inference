#include "execution/request_progression/model_execution_request_controller.hpp"
#include "core/process_fatal.hpp"
#include <stdexcept>

namespace vulformer {

ModelExecutionRequestController::ModelExecutionRequestController(
    ModelExecutionUnitSequence sequence)
    : sequence_(std::move(sequence)) {}
ModelExecutionRequestController::ModelExecutionRequestController(
    ModelExecutionRequestController &&other) noexcept
    : sequence_(std::move(other.sequence_)), state_(other.state_),
      completed_unit_count_(other.completed_unit_count_) {
  other.state_ = ModelExecutionRequestControllerState::MovedFrom;
  other.completed_unit_count_ = 0;
}
ModelExecutionRequestController &ModelExecutionRequestController::operator=(
    ModelExecutionRequestController &&other) noexcept {
  if (this != &other) {
    sequence_ = std::move(other.sequence_);
    state_ = other.state_;
    completed_unit_count_ = other.completed_unit_count_;
    other.state_ = ModelExecutionRequestControllerState::MovedFrom;
    other.completed_unit_count_ = 0;
  }
  return *this;
}
ModelExecutionRequestControllerState
ModelExecutionRequestController::state() const noexcept {
  return state_;
}
bool ModelExecutionRequestController::is_terminal() const noexcept {
  return state_ == ModelExecutionRequestControllerState::Terminal;
}
const ModelExecutionUnitSequence &
ModelExecutionRequestController::sequence() const noexcept {
  return sequence_;
}
std::uint64_t
ModelExecutionRequestController::completed_unit_count() const noexcept {
  return completed_unit_count_;
}
std::uint64_t
ModelExecutionRequestController::total_unit_count() const noexcept {
  return sequence_.unit_count();
}
void ModelExecutionRequestController::require_ready() const {
  if (state_ == ModelExecutionRequestControllerState::MovedFrom)
    throw std::runtime_error("request controller is moved from");
  if (state_ == ModelExecutionRequestControllerState::Terminal)
    throw std::runtime_error("request controller is terminal");
}
ModelExecutionUnitDescriptor
ModelExecutionRequestController::current_unit() const {
  require_ready();
  return sequence_.unit_at(completed_unit_count_);
}
ModelExecutionUnitIdentity
ModelExecutionRequestController::current_unit_identity() const {
  return current_unit().identity();
}
void ModelExecutionRequestController::accept_current_unit_candidate(
    const ModelExecutionUnitCandidate &candidate) {
  validate_current_unit_candidate(candidate);
  commit_validated_current_unit_candidate();
}
void ModelExecutionRequestController::validate_current_unit_candidate(
    const ModelExecutionUnitCandidate &candidate) const {
  require_ready();
  candidate.unit.validate_against(sequence_);
  if (!(candidate.unit == current_unit()))
    throw std::runtime_error("candidate does not match the current unit");
}
void ModelExecutionRequestController::
    commit_validated_current_unit_candidate() noexcept {
  const auto next_completed = completed_unit_count_ + 1;
  const auto next_state = next_completed == sequence_.unit_count()
                              ? ModelExecutionRequestControllerState::Terminal
                              : ModelExecutionRequestControllerState::Ready;
  completed_unit_count_ = next_completed;
  state_ = next_state;
}

void ModelExecutionRequestController::
    commit_prevalidated_through_unit(std::size_t last_unit_index) noexcept {
  if (state_ != ModelExecutionRequestControllerState::Ready ||
      last_unit_index < completed_unit_count_ ||
      last_unit_index >= sequence_.unit_count())
    process_fatal_invariant("request progression prevalidated span");
  completed_unit_count_ = last_unit_index + 1;
  state_ = completed_unit_count_ == sequence_.unit_count()
               ? ModelExecutionRequestControllerState::Terminal
               : ModelExecutionRequestControllerState::Ready;
}

} // namespace vulformer
