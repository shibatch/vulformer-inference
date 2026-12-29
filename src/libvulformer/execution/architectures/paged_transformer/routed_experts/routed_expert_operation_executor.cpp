#include "execution/architectures/paged_transformer/routed_experts/routed_expert_operation_executor.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/common/operation_driver.hpp"
#include "execution/architectures/paged_transformer/routed_experts/cpu_float32_routed_experts.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"

namespace vulformer {

void register_routed_expert_operation_executor(
    OperationRegistry &registry) noexcept {
  registry.register_executor(
      OperationKind::RoutedExperts,
      [](ModelExecutionUnitController &controller,
         const PendingModelOperation &operation) noexcept {
        const auto &request = std::get<RoutedExpertsRequest>(operation.payload);
        if (!request.prepared)
          ::vulformer::process_fatal_invariant("routed expert operation executor invariant");
        CpuFloat32RoutedExpertsExecutor{}.execute(*request.prepared);
        controller.complete_operation(
            operation.sequence,
            RoutedExpertsResult{request.prepared->output().tensor()});
      });
}

} // namespace vulformer
