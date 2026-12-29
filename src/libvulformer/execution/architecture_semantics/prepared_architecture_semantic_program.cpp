#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include <stdexcept>
#include <utility>

namespace vulformer {

PreparedArchitectureSemanticProgram::PreparedArchitectureSemanticProgram(
    ModelExecutionUnitSequence sequence,
    std::vector<PreparedArchitectureSemanticUnit> units)
    : request_id_(sequence.request_id()) {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::ArchitectureSemanticPreparation);
  if (units.size() != sequence.unit_count())
    throw std::invalid_argument("architecture semantic unit count mismatch");

  std::vector<ModelExecutionUnitTensorBindings> bindings;
  bindings.reserve(units.size());
  first_operation_observers_.reserve(units.size());
  output_bindings_.reserve(units.size());
  for (auto &unit : units) {
    bindings.push_back(unit.bindings_);
    output_bindings_.push_back(unit.bindings_.output().tensor());
    first_operation_observers_.push_back(
        std::move(unit.first_operation_observer_));
  }

  progression_ = std::make_unique<ModelExecutionRequestRuntimeController>(
      std::move(sequence), std::move(bindings));
  for (std::size_t index = 0; index < units.size(); ++index) {
    if (index != 0 && !same_model_execution_tensor_view(
                          units[index].bindings_.input()->tensor(),
                          units[index - 1].bindings_.output().tensor()))
      throw std::runtime_error(
          "architecture semantic unit input is not the prior output");
    units[index].validate_plan_(units[index].bindings_);
  }
  progression_authority_ = std::make_shared<const unsigned char>(0);
  progression_->architecture_semantic_authority_ = progression_authority_;
  for (std::size_t index = 0; index < units.size(); ++index)
    progression_->prepare_unit_task(index, units[index].task_factory_());
}

PreparedArchitectureSemanticProgram::~PreparedArchitectureSemanticProgram() =
    default;

std::unique_ptr<ModelExecutionRequestRuntimeController>
PreparedArchitectureSemanticProgram::take_progression() {
  if (!progression_)
    throw std::logic_error(
        "architecture semantic progression was already taken");
  return std::move(progression_);
}

std::vector<PendingModelOperation>
PreparedArchitectureSemanticProgram::prepare_first_operations(
    ModelExecutionRequestRuntimeController &progression) const {
  if (progression.architecture_semantic_authority_ != progression_authority_ ||
      progression.request_id() != request_id_ ||
      !progression.has_prepared_unit_bindings())
    throw std::runtime_error("architecture semantic progression mismatch");
  return progression.activate_prepared_unit_first_operations();
}

std::span<const TensorHandle>
PreparedArchitectureSemanticProgram::output_bindings() const noexcept {
  return output_bindings_;
}

void PreparedArchitectureSemanticProgram::start_current_unit(
    ModelExecutionRequestRuntimeController &progression) const {
  if (progression.architecture_semantic_authority_ != progression_authority_ ||
      progression.request_id() != request_id_ ||
      !progression.has_prepared_unit_bindings())
    throw std::runtime_error("architecture semantic progression mismatch");
  const auto unit = progression.current_unit_identity().unit_index;
  if (unit >= first_operation_observers_.size())
    throw std::runtime_error("architecture semantic unit is out of range");
  progression.start_current_unit();
  if (const auto &observer = first_operation_observers_[unit]) {
    if (!progression.has_pending_operation())
      throw std::runtime_error(
          "architecture semantic unit has no first operation");
    observer(progression.get_pending_operation().sequence);
  }
}

void PreparedArchitectureSemanticProgram::complete_prevalidated_program_tail(
    ModelExecutionRequestRuntimeController &progression) const {
  const auto count = progression.sequence().unit_count();
  if (!count)
    throw std::runtime_error("architecture semantic program is empty");
  complete_prevalidated_program_through_unit(progression, count - 1);
}

void PreparedArchitectureSemanticProgram::
    complete_prevalidated_program_through_unit(
        ModelExecutionRequestRuntimeController &progression,
        std::size_t last_unit_index) const {
  if (progression.architecture_semantic_authority_ != progression_authority_ ||
      progression.request_id() != request_id_ ||
      !progression.has_prepared_unit_bindings())
    throw std::runtime_error("architecture semantic progression mismatch");
  progression.complete_prevalidated_program_through_unit(last_unit_index);
}

} // namespace vulformer
