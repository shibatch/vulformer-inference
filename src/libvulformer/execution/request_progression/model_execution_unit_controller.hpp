#pragma once

#include "execution/restricted_coroutine/model_execution_task.hpp"
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>

namespace vulformer {

enum class ModelExecutionUnitControllerState { Ready, Active, Cancelled };

class ModelExecutionUnitController {
public:
  explicit ModelExecutionUnitController(
      ModelExecutionUnitTensorBindings bindings);

  ~ModelExecutionUnitController() noexcept = default;

  // Non-copyable and non-movable for M1.5
  ModelExecutionUnitController(const ModelExecutionUnitController &) = delete;
  ModelExecutionUnitController &
  operator=(const ModelExecutionUnitController &) = delete;
  ModelExecutionUnitController(ModelExecutionUnitController &&) = delete;
  ModelExecutionUnitController &
  operator=(ModelExecutionUnitController &&) = delete;

  ModelExecutionUnitControllerState state() const noexcept;

  std::uint64_t current_unit() const noexcept;
  std::uint64_t commit_count() const noexcept;
  bool has_committed_unit_result() const noexcept;
  const ModelExecutionUnitResult &committed_unit_result() const;
  ModelExecutionUnitResult take_committed_unit_result();
  const ModelExecutionUnitTensorBindings &bindings() const noexcept;

  ModelExecutionUnitIdentity current_unit_identity() const noexcept;

  bool has_active_unit() const noexcept;
  bool has_pending_operation() const noexcept;
  PendingModelOperation get_pending_operation() const;

  void validate_start_preflight() const;
  void prepare_task(ModelExecutionTask &&task);
  void start_current_unit(ModelExecutionTask &&task);
  void activate_prepared_current_unit();

  template <SupportedModelOperationResult Result>
  void complete_operation(ModelOperationIdentity identity,
                          Result result) noexcept {
    complete_operation_payload(
        identity, ModelOperationResultPayload(
                      std::in_place_type<std::remove_cvref_t<Result>>,
                      std::move(result)));
  }

  void cancel_active_unit();

private:
  friend class ModelExecutionUnitControllerTestPeer;
  friend struct ModelExecutionRequestRuntimeControllerTestPeer;
  friend struct ModelExecutionUnitDirectAccess;
  friend class ModelExecutionRequestRuntimeController;

  void complete_operation_payload(ModelOperationIdentity identity,
                                  ModelOperationResultPayload result) noexcept;

  void settle_task_state() noexcept;
  void start_validated_task(ModelExecutionTask &&task);

  // A graph-covering physical program may retire a task whose first yielded
  // operation was validated before submission. Destroying that suspended
  // frame releases its ordinary-route ownership without resuming it through
  // exception-based cancellation; only the request progression owner may use
  // this transition while atomically committing the covered semantic tail.
  void discard_prevalidated_active_unit() noexcept;

  ModelExecutionUnitControllerState state_ =
      ModelExecutionUnitControllerState::Ready;
  ModelExecutionUnitTensorBindings bindings_;
  ModelExecutionRequestId request_id_;
  std::uint64_t current_unit_ = 0;
  std::uint64_t commit_count_ = 0;
  std::optional<ModelExecutionUnitResult> committed_unit_result_;

  ModelExecutionTask active_task_;
  ModelExecutionTask prepared_task_;
  bool in_progress_ = false;
};

} // namespace vulformer
