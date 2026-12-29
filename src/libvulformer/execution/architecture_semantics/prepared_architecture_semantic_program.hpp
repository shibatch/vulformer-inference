#pragma once

#include "execution/request_progression/model_execution_request_runtime_controller.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

using ArchitectureSemanticFirstOperationObserver =
    std::function<void(ModelOperationIdentity)>;

class PreparedArchitectureSemanticUnit {
public:
  template <class Plan, class TaskFactory>
  PreparedArchitectureSemanticUnit(
      ModelExecutionUnitTensorBindings bindings,
      std::shared_ptr<const Plan> plan, TaskFactory &&task_factory,
      ArchitectureSemanticFirstOperationObserver first_operation_observer = {})
      : bindings_(std::move(bindings)),
        validate_plan_([plan](const ModelExecutionUnitTensorBindings &unit) {
          if (!plan)
            throw std::runtime_error(
                "architecture semantic unit has no execution plan");
          plan->validate_against(unit);
        }),
        task_factory_(
            [plan = std::move(plan),
             task_factory = std::forward<TaskFactory>(task_factory)]() mutable {
              return std::invoke(task_factory, plan);
            }),
        first_operation_observer_(std::move(first_operation_observer)) {}

  PreparedArchitectureSemanticUnit(const PreparedArchitectureSemanticUnit &) =
      delete;
  PreparedArchitectureSemanticUnit &
  operator=(const PreparedArchitectureSemanticUnit &) = delete;
  PreparedArchitectureSemanticUnit(
      PreparedArchitectureSemanticUnit &&) noexcept = default;
  PreparedArchitectureSemanticUnit &
  operator=(PreparedArchitectureSemanticUnit &&) noexcept = delete;

private:
  friend class PreparedArchitectureSemanticProgram;
  ModelExecutionUnitTensorBindings bindings_;
  std::function<void(const ModelExecutionUnitTensorBindings &)> validate_plan_;
  std::function<ModelExecutionTask()> task_factory_;
  ArchitectureSemanticFirstOperationObserver first_operation_observer_;
};

class PreparedArchitectureSemanticProgram {
public:
  PreparedArchitectureSemanticProgram(
      ModelExecutionUnitSequence sequence,
      std::vector<PreparedArchitectureSemanticUnit> units);
  ~PreparedArchitectureSemanticProgram();

  PreparedArchitectureSemanticProgram(
      const PreparedArchitectureSemanticProgram &) = delete;
  PreparedArchitectureSemanticProgram &
  operator=(const PreparedArchitectureSemanticProgram &) = delete;
  PreparedArchitectureSemanticProgram(PreparedArchitectureSemanticProgram &&) =
      delete;
  PreparedArchitectureSemanticProgram &
  operator=(PreparedArchitectureSemanticProgram &&) = delete;

  std::unique_ptr<ModelExecutionRequestRuntimeController> take_progression();
  // Exposes stable first-operation identities for complete-evaluation physical
  // planning without admitting or completing any logical unit.
  std::vector<PendingModelOperation> prepare_first_operations(
      ModelExecutionRequestRuntimeController &progression) const;
  // The sealed output views survive mutable physical workspace reuse.
  std::span<const TensorHandle> output_bindings() const noexcept;
  void
  start_current_unit(ModelExecutionRequestRuntimeController &progression) const;
  // Completes the inclusive endpoint of one physically covered span.
  // Ordinary operation delivery remains the semantic oracle.
  void complete_prevalidated_program_through_unit(
      ModelExecutionRequestRuntimeController &progression,
      std::size_t last_unit_index) const;
  void complete_prevalidated_program_tail(
      ModelExecutionRequestRuntimeController &progression) const;

private:
  ModelExecutionRequestId request_id_;
  std::vector<ArchitectureSemanticFirstOperationObserver>
      first_operation_observers_;
  std::vector<TensorHandle> output_bindings_;
  std::unique_ptr<ModelExecutionRequestRuntimeController> progression_;
  std::shared_ptr<const void> progression_authority_;
};

} // namespace vulformer
