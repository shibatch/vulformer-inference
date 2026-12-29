#include "execution/architectures/paged_transformer/gemma4/common/gemma4_operation_executors.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/common/operation_driver.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_embedding_finalization.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_layer_regions.hpp"
#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_paged_attention.hpp"
#include "execution/cpu_provider/cpu_float32_gemma4_ple_conditioning.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"

namespace vulformer {
namespace {

void execute_attention_envelope(
    ModelExecutionUnitController &controller,
    const PendingModelOperation &operation) noexcept {
  const auto &request =
      std::get<Gemma4AttentionEnvelopeRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("gemma4 operation executors invariant");
  CpuFloat32Gemma4AttentionEnvelopeExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      Gemma4AttentionEnvelopeResult{request.prepared->output().tensor()});
}

void execute_paged_attention_envelope(
    ModelExecutionUnitController &controller,
    const PendingModelOperation &operation) noexcept {
  const auto &request =
      std::get<Gemma4PagedAttentionEnvelopeRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("gemma4 operation executors invariant");
  CpuFloat32Gemma4PagedAttentionEnvelopeExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      Gemma4PagedAttentionEnvelopeResult{request.prepared->output().tensor()});
}

void execute_ple(ModelExecutionUnitController &controller,
                 const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<Gemma4PleRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("gemma4 operation executors invariant");
  CpuFloat32Gemma4PleExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence, Gemma4PleResult{request.prepared->output().tensor()});
}

void execute_embedding(ModelExecutionUnitController &controller,
                       const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<Gemma4EmbeddingRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("gemma4 operation executors invariant");
  CpuFloat32Gemma4EmbeddingExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      Gemma4EmbeddingResult{request.prepared->output().tensor()});
}

void execute_ple_conditioning(ModelExecutionUnitController &controller,
                              const PendingModelOperation &operation) noexcept {
  const auto &request =
      std::get<Gemma4PleConditioningRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("gemma4 operation executors invariant");
  CpuFloat32Gemma4PleConditioningExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      Gemma4PleConditioningResult{request.prepared->output().tensor()});
}

void execute_finalization(ModelExecutionUnitController &controller,
                          const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<Gemma4FinalizationRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("gemma4 operation executors invariant");
  CpuFloat32Gemma4FinalizationExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      Gemma4FinalizationResult{request.prepared->output().tensor()});
}

} // namespace

void register_gemma4_operation_executors(OperationRegistry &registry) noexcept {
  registry.register_executor(OperationKind::Gemma4AttentionEnvelope,
                             execute_attention_envelope);
  registry.register_executor(OperationKind::Gemma4PagedAttentionEnvelope,
                             execute_paged_attention_envelope);
  registry.register_executor(OperationKind::Gemma4Ple, execute_ple);
  registry.register_executor(OperationKind::Gemma4Embedding, execute_embedding);
  registry.register_executor(OperationKind::Gemma4PleConditioning,
                             execute_ple_conditioning);
  registry.register_executor(OperationKind::Gemma4Finalization,
                             execute_finalization);
}

} // namespace vulformer
