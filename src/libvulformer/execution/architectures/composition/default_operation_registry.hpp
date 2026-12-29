#pragma once

#include "execution/architectures/common/operation_driver.hpp"

namespace vulformer {

// The complete production registry is an upper composition owner because it
// binds concrete executors from every architecture family.
class DefaultOperationDriver final : public OperationDriver {
public:
  DefaultOperationDriver() noexcept;

private:
  void execute_impl(ModelExecutionUnitController &controller) noexcept override;

  OperationRegistry registry_;
};

OperationDriverExecutionReceipt
execute_pending_operation(ModelExecutionUnitController &controller) noexcept;
OperationDriverExecutionReceipt execute_pending_cpu_operation(
    ModelExecutionUnitController &controller) noexcept;
OperationDriverExecutionReceipt execute_pending_operation(
    ModelExecutionRequestRuntimeController &controller) noexcept;
OperationDriverExecutionReceipt execute_pending_cpu_operation(
    ModelExecutionRequestRuntimeController &controller) noexcept;

} // namespace vulformer
