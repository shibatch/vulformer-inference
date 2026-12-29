#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_embedding_finalization_coroutine.hpp"
#include "execution/architecture_semantics/model_unit_authoring.hpp"
#include <stdexcept>

namespace vulformer {
Gemma4EmbeddingExecutionPlan::Gemma4EmbeddingExecutionPlan(
    std::shared_ptr<const PreparedCpuFloat32Gemma4Embedding> embedding,
    std::shared_ptr<const PreparedCpuFloat32Gemma4PleConditioning> ple)
    : embedding_(std::move(embedding)), ple_(std::move(ple)) {
  if (!embedding_ ||
      (ple_ && !same_model_execution_tensor_view(
                   embedding_->output().tensor(),
                   ple_->scaled_model_input().tensor())))
    throw std::runtime_error("Gemma 4 embedding prepared chain mismatch");
}
Gemma4EmbeddingExecutionPlan::Gemma4EmbeddingExecutionPlan(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    const Gemma4DenseRequestTensorPlan &request,
    std::vector<std::int64_t> tokens) {
  if (!model || &request.model() != model.get() ||
      tokens.size() != request.packed_rows())
    throw std::runtime_error("Gemma 4 embedding plan association mismatch");
  const auto &config = model->config();
  embedding_ = std::make_shared<PreparedCpuFloat32Gemma4Embedding>(
      tokens, model->global().token_embedding,
      request.tensors().embedding_output, config.vocabulary_size,
      config.hidden_width);
  if (config.ple_enabled) {
    ple_ = std::shared_ptr<const PreparedCpuFloat32Gemma4PleConditioning>(
        prepare_gemma4_dense_ple_conditioning(model, request,
                                              std::move(tokens)));
    if (!same_model_execution_tensor_view(
            embedding_->output().tensor(),
            ple_->scaled_model_input().tensor()) ||
        !same_model_execution_tensor_view(
            ple_->output().tensor(),
            request.tensors().ple_conditioning.tensor()))
      throw std::runtime_error("Gemma 4 embedding plan chain mismatch");
  }
}
const std::shared_ptr<const PreparedCpuFloat32Gemma4Embedding> &
Gemma4EmbeddingExecutionPlan::embedding() const noexcept {
  return embedding_;
}
const std::shared_ptr<const PreparedCpuFloat32Gemma4PleConditioning> &
Gemma4EmbeddingExecutionPlan::ple() const noexcept {
  return ple_;
}
void Gemma4EmbeddingExecutionPlan::validate_against(
    const ModelExecutionUnitTensorBindings &b) const {
  b.validate();
  if (b.unit_identity().unit_index != 0 || b.input() ||
      !same_model_execution_tensor_view(b.output().tensor(),
                                        embedding_->output().tensor()))
    throw std::runtime_error("Gemma 4 embedding authorization mismatch");
}

Gemma4FinalizationExecutionPlan::Gemma4FinalizationExecutionPlan(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    const Gemma4DenseRequestTensorPlan &request) {
  if (!model || &request.model() != model.get())
    throw std::runtime_error("Gemma 4 finalization association mismatch");
  const auto &config = model->config();
  request_unit_index_ = config.layer_count + 1;
  if (!model->global().token_embedding.same_source(model->global().lm_head))
    throw std::runtime_error("Gemma 4 finalization tying mismatch");
  prepared_ = std::make_shared<PreparedCpuFloat32Gemma4Finalization>(
      ModelExecutionTensorBinding::input(
          request.tensors().layers.back().output.tensor()),
      model->global().final_norm_weight, model->global().lm_head,
      request.tensors().final_norm, request.tensors().logits,
      config.rms_norm_epsilon, config.rms_norm_weight_kind,
      config.final_logit_softcap);
}
Gemma4FinalizationExecutionPlan::Gemma4FinalizationExecutionPlan(
    std::shared_ptr<const PreparedCpuFloat32Gemma4Finalization> prepared,
    std::size_t request_unit_index)
    : prepared_(std::move(prepared)), request_unit_index_(request_unit_index) {
  if (!prepared_ || !request_unit_index_)
    throw std::runtime_error("Gemma 4 finalization prepared state is null");
}
const std::shared_ptr<const PreparedCpuFloat32Gemma4Finalization> &
Gemma4FinalizationExecutionPlan::prepared() const noexcept {
  return prepared_;
}
void Gemma4FinalizationExecutionPlan::validate_against(
    const ModelExecutionUnitTensorBindings &b) const {
  b.validate();
  if (b.unit_identity().unit_index != request_unit_index_ || !b.input() ||
      !same_model_execution_tensor_view(b.input()->tensor(),
                                        prepared_->input().tensor()) ||
      !same_model_execution_tensor_view(b.output().tensor(),
                                        prepared_->output().tensor()))
    throw std::runtime_error("Gemma 4 finalization authorization mismatch");
}

namespace {
ModelExecutionTask
embedding_task(std::shared_ptr<const Gemma4EmbeddingExecutionPlan> p) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  auto embedding = co_await unit.execute<OperationKind::Gemma4Embedding>(
      {p->embedding()});
  if (p->ple())
    co_await unit.execute<OperationKind::Gemma4PleConditioning>({p->ple()});
  co_return unit.finish(embedding.output);
}
ModelExecutionTask
finalization_task(std::shared_ptr<const Gemma4FinalizationExecutionPlan> p) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  auto result = co_await unit.execute<OperationKind::Gemma4Finalization>(
      {p->prepared()});
  co_return unit.finish(result.output);
}
} // namespace
ModelExecutionTask make_gemma4_embedding_unit_task(
    std::shared_ptr<const Gemma4EmbeddingExecutionPlan> p) {
  if (!p)
    throw std::runtime_error("Gemma 4 embedding task has no execution plan");
  return embedding_task(std::move(p));
}
void start_gemma4_embedding_unit(
    ModelExecutionUnitController &c,
    std::shared_ptr<const Gemma4EmbeddingExecutionPlan> p) {
  start_model_unit(c, std::move(p), embedding_task);
}
ModelExecutionTask make_gemma4_finalization_unit_task(
    std::shared_ptr<const Gemma4FinalizationExecutionPlan> p) {
  if (!p)
    throw std::runtime_error("Gemma 4 finalization task has no execution plan");
  return finalization_task(std::move(p));
}
void start_gemma4_finalization_unit(
    ModelExecutionUnitController &c,
    std::shared_ptr<const Gemma4FinalizationExecutionPlan> p) {
  start_model_unit(c, std::move(p), finalization_task);
}
} // namespace vulformer
