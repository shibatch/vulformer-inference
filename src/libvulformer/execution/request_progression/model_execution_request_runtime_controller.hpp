#pragma once

#include "core/process_fatal.hpp"
#include "execution/request_progression/model_execution_request_controller.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"
#include <optional>
#include <vector>

namespace vulformer {

class PreparedArchitectureSemanticProgram;

enum class ModelExecutionRequestRuntimeState {
  ReadyForUnit,
  UnitActive,
  Terminal,
  Cancelled,
  MovedFrom,
};

class ModelExecutionRequestRuntimeController {
public:
  explicit ModelExecutionRequestRuntimeController(
      ModelExecutionUnitSequence sequence);
  ModelExecutionRequestRuntimeController(
      ModelExecutionUnitSequence sequence,
      std::vector<ModelExecutionUnitTensorBindings> prepared_bindings);
  ~ModelExecutionRequestRuntimeController();
  ModelExecutionRequestRuntimeController(
      const ModelExecutionRequestRuntimeController &) = delete;
  ModelExecutionRequestRuntimeController &
  operator=(const ModelExecutionRequestRuntimeController &) = delete;
  ModelExecutionRequestRuntimeController(
      ModelExecutionRequestRuntimeController &&other) noexcept;
  ModelExecutionRequestRuntimeController &
  operator=(ModelExecutionRequestRuntimeController &&other) = delete;

  ModelExecutionRequestRuntimeState state() const noexcept;
  ModelExecutionRequestId request_id() const noexcept;
  const ModelExecutionUnitSequence &sequence() const;
  ModelExecutionUnitDescriptor current_unit() const;
  ModelExecutionUnitIdentity current_unit_identity() const;
  std::uint64_t committed_unit_count() const noexcept;
  bool has_committed_activation() const noexcept;
  const TensorHandle &committed_activation() const;
  bool has_terminal_result() const noexcept;
  ModelExecutionUnitResult take_terminal_result();
  bool has_active_unit() const noexcept;
  bool has_prepared_unit_bindings() const noexcept;
  bool has_pending_operation() const noexcept;
  PendingModelOperation get_pending_operation() const;
  void prepare_unit_task(std::size_t unit_index, ModelExecutionTask &&task);
  void validate_start_preflight(
      const ModelExecutionUnitTensorBindings &bindings) const;

  void start_current_unit(ModelExecutionTask &&task,
                          ModelExecutionUnitTensorBindings bindings);
  void start_current_unit(ModelExecutionTask &&task);
  void start_current_unit();
  template <SupportedModelOperationResult Result>
  void complete_operation(ModelOperationIdentity identity,
                          Result result) noexcept {
    complete_operation_payload(
        identity, ModelOperationResultPayload(
                      std::in_place_type<std::remove_cvref_t<Result>>,
                      std::move(result)));
  }
  void cancel();

private:
  struct ControllerStorage;
  friend struct ModelExecutionRequestRuntimeDirectAccess;
  friend class PreparedArchitectureSemanticProgram;
  // Advances every sealed prepared task only to its first typed operation.
  // Request progression and unit results remain untouched until the ordinary
  // current-unit start/delivery sequence adopts each waiting task. E08 is the
  // sole caller so family code cannot bypass semantic-program association.
  std::vector<PendingModelOperation> activate_prepared_unit_first_operations();
  // Retires the already-activated frames through one physically covered unit
  // and publishes that unit's sealed output binding. A nonterminal endpoint
  // leaves the next prepared unit ready for ordinary publication. E08 proves
  // that every skipped operation belongs to the same semantic program.
  void complete_prevalidated_program_through_unit(
      std::size_t last_unit_index);
  void require_authority() const;
  void require_active() const;
  static void validate_task_start_preflight(const ModelExecutionTask &task);
  void complete_operation_payload(ModelOperationIdentity identity,
                                  ModelOperationResultPayload result) noexcept;
  void start_with_controller(ModelExecutionTask &&task,
                             ModelExecutionUnitController &controller);
  void settle_active_unit() noexcept;

  ModelExecutionRequestController progression_;
  ModelExecutionRequestRuntimeState state_ =
      ModelExecutionRequestRuntimeState::ReadyForUnit;
  std::optional<ModelExecutionUnitResult> committed_result_;
  std::unique_ptr<ControllerStorage> controller_storage_;
  std::vector<std::unique_ptr<ModelExecutionUnitController>> prepared_units_;
  ModelExecutionUnitController *active_unit_ = nullptr;
  std::optional<ModelExecutionUnitIdentity> active_identity_;
  std::shared_ptr<const void> architecture_semantic_authority_;
  bool prepared_first_operations_activated_ = false;
};

// Bind one exact pending E02 operation to a single unlocked coroutine resume
// and retain its terminal output until the service commits scheduler/KV state.
class ModelExecutionUnitDelivery {
public:
  ModelExecutionRequestRuntimeController *runtime = nullptr;
  ModelOperationIdentity operation;
  bool skip_cancelled = false;
  bool consumed = false;
  bool delivered = false;
  bool terminal = false;
  TensorHandle logits;

  static ModelExecutionUnitDelivery
  bind(ModelExecutionRequestRuntimeController &runtime,
       ModelExecutionRequestId request, ModelExecutionUnitIdentity unit,
       ModelOperationIdentity operation, bool skip_cancelled) noexcept;
  template <SupportedModelOperationResult Result>
  void deliver(Result result) noexcept {
    if (!runtime || consumed)
      process_fatal_invariant("E02 duplicate or unbound delivery");
    consumed = true;
    if (skip_cancelled)
      return;
    runtime->complete_operation(operation, std::move(result));
    delivered = true;
    if (!runtime->has_pending_operation() &&
        runtime->state() == ModelExecutionRequestRuntimeState::Terminal) {
      logits = runtime->take_terminal_result().take_output();
      terminal = true;
    }
  }
};

} // namespace vulformer
