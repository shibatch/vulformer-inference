#include "execution/architectures/paged_transformer/common/paged_transformer_operation_executors.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/common/operation_driver.hpp"
#include "execution/architectures/paged_transformer/common/cpu_float32_dense_ffn.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"

namespace vulformer {
namespace {

void execute_dense_ffn(ModelExecutionUnitController &controller,
                       const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<DenseFfnRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("paged transformer operation executors invariant");
  CpuFloat32DenseFfnExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence, DenseFfnResult{request.prepared->output().tensor()});
}

void execute_embedding_lookup(ModelExecutionUnitController &controller,
                              const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<EmbeddingLookupRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("paged transformer operation executors invariant");
  CpuFloat32DensePrimitiveExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      EmbeddingLookupResult{request.prepared->output().tensor()});
}

void execute_dense_primitive(ModelExecutionUnitController &controller,
                             const PendingModelOperation &operation) noexcept {
  const auto &request = std::get<DensePrimitiveRequest>(operation.payload);
  CpuFloat32DensePrimitiveExecutor executor;
  std::visit(
      [&](const auto &prepared) {
        if (!prepared)
          ::vulformer::process_fatal_invariant("paged transformer operation executors invariant");
        executor.execute(*prepared);
      },
      request.prepared);
  controller.complete_operation(operation.sequence,
                                DensePrimitiveResult{request.output()});
}

void execute_paged_cached_attention(
    ModelExecutionUnitController &controller,
    const PendingModelOperation &operation) noexcept {
  const auto &request =
      std::get<PagedCachedAttentionRequest>(operation.payload);
  if (!request.prepared)
    ::vulformer::process_fatal_invariant("paged transformer operation executors invariant");
  CpuFloat32PagedCachedAttentionExecutor{}.execute(*request.prepared);
  controller.complete_operation(
      operation.sequence,
      PagedCachedAttentionResult{request.prepared->output().tensor()});
}

} // namespace

void register_paged_transformer_common_operation_executors(
    OperationRegistry &registry) noexcept {
  registry.register_executor(OperationKind::DenseFfn, execute_dense_ffn);
  registry.register_executor(OperationKind::EmbeddingLookup,
                             execute_embedding_lookup);
  registry.register_executor(OperationKind::DensePrimitive,
                             execute_dense_primitive);
  registry.register_executor(OperationKind::PagedCachedAttention,
                             execute_paged_cached_attention);
}

} // namespace vulformer
