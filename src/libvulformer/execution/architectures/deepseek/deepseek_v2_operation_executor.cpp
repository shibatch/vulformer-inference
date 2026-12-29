#include "execution/architectures/deepseek/deepseek_v2_operation_executor.hpp"
#include "core/process_fatal.hpp"

#include "execution/architectures/common/operation_driver.hpp"
#include "execution/architectures/deepseek/deepseek_v2_model_execution.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"

namespace vulformer {

void register_deepseek_v2_operation_executor(
    OperationRegistry &registry) noexcept {
  registry.register_executor(
      OperationKind::DeepSeekV2Layer,
      [](ModelExecutionUnitController &controller,
         const PendingModelOperation &operation) noexcept {
        const auto &request =
            std::get<DeepSeekV2LayerRequest>(operation.payload);
        if (!request.prepared)
          ::vulformer::process_fatal_invariant("deepseek v2 operation executor invariant");
        CpuFloat32DeepSeekV2LayerExecutor{}.execute(*request.prepared);
        controller.complete_operation(
            operation.sequence,
            DeepSeekV2LayerResult{request.prepared->output().tensor()});
      });
}

} // namespace vulformer
