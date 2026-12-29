#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_operation_executors.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/common/operation_driver.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/cpu_float32_gpt_oss_attention.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/cpu_float32_gpt_oss_sliding_attention.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"

namespace vulformer {
namespace {

void execute_full_attention(ModelExecutionUnitController &controller,
                            const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<GptOssFullAttentionRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("gpt oss operation executors invariant");
  CpuFloat32GptOssAttentionExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      GptOssFullAttentionResult{request.prepared->output().tensor()});
}

void execute_sliding_attention(
    ModelExecutionUnitController &controller,
    const PendingModelOperation &operation) noexcept {
  const auto &request =
      std::get<GptOssSlidingAttentionRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("gpt oss operation executors invariant");
  CpuFloat32GptOssSlidingAttentionExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      GptOssSlidingAttentionResult{request.prepared->output().tensor()});
}

void execute_paged_attention(ModelExecutionUnitController &controller,
                             const PendingModelOperation &operation) noexcept {
  const auto &request =
      std::get<GptOssPagedAttentionRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("gpt oss operation executors invariant");
  CpuFloat32GptOssSlidingAttentionExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      GptOssPagedAttentionResult{request.prepared->output().tensor()});
}

} // namespace

void register_gpt_oss_operation_executors(
    OperationRegistry &registry) noexcept {
  registry.register_executor(OperationKind::GptOssFullAttention,
                             execute_full_attention);
  registry.register_executor(OperationKind::GptOssSlidingAttention,
                             execute_sliding_attention);
  registry.register_executor(OperationKind::GptOssPagedAttention,
                             execute_paged_attention);
}

} // namespace vulformer
