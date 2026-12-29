#pragma once

#include "execution/restricted_coroutine/model_execution_task.hpp"

#include <array>
#include <cstdint>
#include <utility>

namespace vulformer {

class ModelExecutionUnitController;
class ModelExecutionRequestRuntimeController;
class OperationDriver;

class OperationDriverExecutionReceipt final {
public:
  OperationDriverExecutionReceipt(const OperationDriverExecutionReceipt &) =
      delete;
  OperationDriverExecutionReceipt &
  operator=(const OperationDriverExecutionReceipt &) = delete;
  OperationDriverExecutionReceipt(
      OperationDriverExecutionReceipt &&other) noexcept
      : valid_(std::exchange(other.valid_, false)) {}
  OperationDriverExecutionReceipt &
  operator=(OperationDriverExecutionReceipt &&) = delete;

  bool consume() noexcept { return std::exchange(valid_, false); }

private:
  OperationDriverExecutionReceipt() noexcept = default;
  friend OperationDriverExecutionReceipt
  execute_pending_operation(ModelExecutionUnitController &,
                            OperationDriver &) noexcept;
  friend OperationDriverExecutionReceipt
  execute_pending_operation(ModelExecutionRequestRuntimeController &,
                            OperationDriver &) noexcept;

  bool valid_ = true;
};

class OperationDriver {
public:
  virtual ~OperationDriver() = default;
  void execute(ModelExecutionUnitController &controller) noexcept;

private:
  virtual void
  execute_impl(ModelExecutionUnitController &controller) noexcept = 0;
};

using OperationExecutorFunction = void (*)(
    ModelExecutionUnitController &, const PendingModelOperation &) noexcept;

class OperationRegistry final {
public:
  OperationRegistry() noexcept = default;

  void register_executor(OperationKind kind,
                         OperationExecutorFunction executor) noexcept;
  OperationExecutorFunction get_executor(OperationKind kind) const noexcept;

private:
  static constexpr std::size_t kOperationKindCount = operation_kind_count;
  std::array<OperationExecutorFunction, kOperationKindCount> executors_{};
};

std::uint64_t operation_driver_execution_count() noexcept;

OperationDriverExecutionReceipt
execute_pending_operation(ModelExecutionUnitController &controller,
                          OperationDriver &driver) noexcept;
OperationDriverExecutionReceipt
execute_pending_operation(ModelExecutionRequestRuntimeController &controller,
                          OperationDriver &driver) noexcept;

} // namespace vulformer
