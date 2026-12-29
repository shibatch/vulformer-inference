#pragma once

#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_model_package.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"

namespace vulformer {

class Gemma4EmbeddingExecutionPlan {
public:
  Gemma4EmbeddingExecutionPlan(
      std::shared_ptr<const PreparedCpuFloat32Gemma4Embedding> embedding,
      std::shared_ptr<const PreparedCpuFloat32Gemma4PleConditioning> ple);
  Gemma4EmbeddingExecutionPlan(
      std::shared_ptr<const Gemma4DenseModelPackage> model,
      const Gemma4DenseRequestTensorPlan &request,
      std::vector<std::int64_t> token_ids);
  Gemma4EmbeddingExecutionPlan(const Gemma4EmbeddingExecutionPlan &) = delete;
  Gemma4EmbeddingExecutionPlan &
  operator=(const Gemma4EmbeddingExecutionPlan &) = delete;
  Gemma4EmbeddingExecutionPlan(Gemma4EmbeddingExecutionPlan &&) = delete;
  Gemma4EmbeddingExecutionPlan &
  operator=(Gemma4EmbeddingExecutionPlan &&) = delete;
  const std::shared_ptr<const PreparedCpuFloat32Gemma4Embedding> &
  embedding() const noexcept;
  const std::shared_ptr<const PreparedCpuFloat32Gemma4PleConditioning> &
  ple() const noexcept;
  void validate_against(const ModelExecutionUnitTensorBindings &) const;

private:
  std::shared_ptr<const PreparedCpuFloat32Gemma4Embedding> embedding_;
  std::shared_ptr<const PreparedCpuFloat32Gemma4PleConditioning> ple_;
};

class Gemma4FinalizationExecutionPlan {
public:
  explicit Gemma4FinalizationExecutionPlan(
      std::shared_ptr<const PreparedCpuFloat32Gemma4Finalization> prepared,
      std::size_t request_unit_index);
  Gemma4FinalizationExecutionPlan(
      std::shared_ptr<const Gemma4DenseModelPackage> model,
      const Gemma4DenseRequestTensorPlan &request);
  Gemma4FinalizationExecutionPlan(const Gemma4FinalizationExecutionPlan &) =
      delete;
  Gemma4FinalizationExecutionPlan &
  operator=(const Gemma4FinalizationExecutionPlan &) = delete;
  Gemma4FinalizationExecutionPlan(Gemma4FinalizationExecutionPlan &&) = delete;
  Gemma4FinalizationExecutionPlan &
  operator=(Gemma4FinalizationExecutionPlan &&) = delete;
  const std::shared_ptr<const PreparedCpuFloat32Gemma4Finalization> &
  prepared() const noexcept;
  void validate_against(const ModelExecutionUnitTensorBindings &) const;

private:
  std::shared_ptr<const PreparedCpuFloat32Gemma4Finalization> prepared_;
  std::size_t request_unit_index_ = 0;
};

void start_gemma4_embedding_unit(
    ModelExecutionUnitController &,
    std::shared_ptr<const Gemma4EmbeddingExecutionPlan>);
ModelExecutionTask make_gemma4_embedding_unit_task(
    std::shared_ptr<const Gemma4EmbeddingExecutionPlan>);
void start_gemma4_finalization_unit(
    ModelExecutionUnitController &,
    std::shared_ptr<const Gemma4FinalizationExecutionPlan>);
ModelExecutionTask make_gemma4_finalization_unit_task(
    std::shared_ptr<const Gemma4FinalizationExecutionPlan>);
} // namespace vulformer
