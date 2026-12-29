#include "execution/architectures/common/operation_driver.hpp"
#include "core/process_fatal.hpp"

#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"

#include <atomic>

namespace vulformer {
namespace {

std::atomic<std::uint64_t> operation_driver_executions{0};
thread_local std::size_t operation_driver_depth = 0;

} // namespace

struct ModelExecutionUnitDirectAccess {
  static void validate(ModelExecutionUnitController &controller) noexcept {
    if (controller.in_progress_ ||
        controller.state_ != ModelExecutionUnitControllerState::Active ||
        controller.active_task_.is_empty() ||
        !controller.active_task_.has_pending_operation())
      ::vulformer::process_fatal_invariant("operation driver invariant");
  }
};

struct ModelExecutionRequestRuntimeDirectAccess {
  static ModelExecutionUnitController &
  active(ModelExecutionRequestRuntimeController &controller) noexcept {
    if (controller.state_ != ModelExecutionRequestRuntimeState::UnitActive ||
        !controller.active_unit_ ||
        !controller.active_unit_->has_pending_operation())
      ::vulformer::process_fatal_invariant("operation driver invariant");
    return *controller.active_unit_;
  }

  static void
  settle(ModelExecutionRequestRuntimeController &controller) noexcept {
    controller.settle_active_unit();
  }
};

void OperationRegistry::register_executor(
    OperationKind kind, OperationExecutorFunction executor) noexcept {
  const auto index = static_cast<std::size_t>(kind);
  if (index >= executors_.size() || executor == nullptr || executors_[index])
    ::vulformer::process_fatal_invariant("operation driver invariant");
  executors_[index] = executor;
}

OperationExecutorFunction
OperationRegistry::get_executor(OperationKind kind) const noexcept {
  const auto index = static_cast<std::size_t>(kind);
  return index < executors_.size() ? executors_[index] : nullptr;
}

void OperationDriver::execute(
    ModelExecutionUnitController &controller) noexcept {
  const bool outermost = operation_driver_depth == 0;
  ++operation_driver_depth;
  execute_impl(controller);
  --operation_driver_depth;
  if (outermost)
    operation_driver_executions.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t operation_driver_execution_count() noexcept {
  return operation_driver_executions.load(std::memory_order_relaxed);
}

OperationDriverExecutionReceipt
execute_pending_operation(ModelExecutionUnitController &controller,
                          OperationDriver &driver) noexcept {
  ModelExecutionUnitDirectAccess::validate(controller);
  driver.execute(controller);
  return {};
}

OperationDriverExecutionReceipt
execute_pending_operation(ModelExecutionRequestRuntimeController &controller,
                          OperationDriver &driver) noexcept {
  driver.execute(ModelExecutionRequestRuntimeDirectAccess::active(controller));
  ModelExecutionRequestRuntimeDirectAccess::settle(controller);
  return {};
}

} // namespace vulformer
