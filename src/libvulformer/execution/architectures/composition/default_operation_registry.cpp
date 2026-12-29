#include "execution/architectures/composition/default_operation_registry.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/deepseek/deepseek_v2_operation_executor.hpp"
#include "execution/architectures/deepseek/deepseek_v3_operation_executor.hpp"
#include "execution/architectures/paged_transformer/common/paged_transformer_operation_executors.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/gemma4_operation_executors.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_operation_executors.hpp"
#include "execution/architectures/paged_transformer/routed_experts/routed_expert_operation_executor.hpp"

#include "execution/architectures/vision/siglip_vision_cpu.hpp"

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_reference_operation.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"

#include <limits>

namespace vulformer {
namespace {

void execute_test_model(ModelExecutionUnitController &controller,
                        const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<TestModelRequest>(operation.payload);
  const auto intermediate =
      static_cast<std::int64_t>(request.input) * request.scale;
  const auto result = checked::try_narrow<std::int32_t>(intermediate);
  if (!result)
    ::vulformer::process_fatal_invariant("default operation registry invariant");
  controller.complete_operation(operation.sequence,
                                TestModelOperationResult{result.value()});
}

void execute_cpu_reference(ModelExecutionUnitController &controller,
                           const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<CpuReferenceRequest>(operation.payload);
  controller.complete_operation(operation.sequence,
                                CpuReferenceExecutor::execute(request));
}

void execute_increment(ModelExecutionUnitController &controller,
                       const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<IncrementRequest>(operation.payload);
  if (request.input == std::numeric_limits<int>::max())
    ::vulformer::process_fatal_invariant("default operation registry invariant");
  controller.complete_operation(operation.sequence,
                                IncrementResult{request.input + 1});
}

} // namespace

DefaultOperationDriver::DefaultOperationDriver() noexcept {
  registry_.register_executor(OperationKind::TestModel, execute_test_model);
  registry_.register_executor(OperationKind::CpuReference,
                              execute_cpu_reference);
  registry_.register_executor(OperationKind::Increment, execute_increment);
  register_paged_transformer_common_operation_executors(registry_);
  register_gemma4_operation_executors(registry_);
  register_gpt_oss_operation_executors(registry_);
  register_routed_expert_operation_executor(registry_);
  register_deepseek_v2_operation_executor(registry_);
  register_deepseek_v3_operation_executor(registry_);
  register_siglip_vision_operation_executor(registry_);
}

void DefaultOperationDriver::execute_impl(
    ModelExecutionUnitController &controller) noexcept {
  if (!controller.has_pending_operation())
    ::vulformer::process_fatal_invariant("default operation registry invariant");
  const auto operation = controller.get_pending_operation();
  const auto executor = registry_.get_executor(operation.kind);
  if (!executor)
    ::vulformer::process_fatal_invariant("default operation registry invariant");

  bool pairing_valid = false;
  switch (operation.kind) {
#define VULFORMER_REQUEST_PAIRING_CASE(kind_value, request, result, name)      \
  case OperationKind::kind_value:                                              \
    pairing_valid = std::holds_alternative<request>(operation.payload);        \
    break;
    VULFORMER_MODEL_OPERATION_CONTRACTS(VULFORMER_REQUEST_PAIRING_CASE)
#undef VULFORMER_REQUEST_PAIRING_CASE
  }
  if (!pairing_valid)
    ::vulformer::process_fatal_invariant("default operation registry invariant");
  executor(controller, operation);
}

OperationDriverExecutionReceipt
execute_pending_operation(ModelExecutionUnitController &controller) noexcept {
  DefaultOperationDriver driver;
  return execute_pending_operation(controller, driver);
}

OperationDriverExecutionReceipt execute_pending_cpu_operation(
    ModelExecutionUnitController &controller) noexcept {
  return execute_pending_operation(controller);
}

OperationDriverExecutionReceipt execute_pending_operation(
    ModelExecutionRequestRuntimeController &controller) noexcept {
  DefaultOperationDriver driver;
  return execute_pending_operation(controller, driver);
}

OperationDriverExecutionReceipt execute_pending_cpu_operation(
    ModelExecutionRequestRuntimeController &controller) noexcept {
  return execute_pending_operation(controller);
}

} // namespace vulformer
