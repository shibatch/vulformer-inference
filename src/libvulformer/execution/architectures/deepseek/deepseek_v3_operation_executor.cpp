#include "execution/architectures/deepseek/deepseek_v3_operation_executor.hpp"
#include "core/process_fatal.hpp"

#include "execution/architectures/common/operation_driver.hpp"
#include "execution/architectures/deepseek/deepseek_v3_model_execution.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"

namespace vulformer {

void register_deepseek_v3_operation_executor(
    OperationRegistry &registry) noexcept {
  registry.register_executor(
      OperationKind::DeepSeekV3Layer,
      [](ModelExecutionUnitController &controller,
         const PendingModelOperation &operation) noexcept {
        const auto &request =
            std::get<DeepSeekV3LayerRequest>(operation.payload);
        if (!request.prepared)
          ::vulformer::process_fatal_invariant("deepseek v3 operation executor invariant");
        CpuFloat32DeepSeekV3LayerExecutor{}.execute(*request.prepared);
        controller.complete_operation(
            operation.sequence,
            DeepSeekV3LayerResult{request.prepared->output().tensor()});
      });
}

} // namespace vulformer
