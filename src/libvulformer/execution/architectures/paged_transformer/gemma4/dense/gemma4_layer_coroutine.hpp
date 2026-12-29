#pragma once

#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_layer_regions.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_model_package.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "execution/restricted_coroutine/model_execution_task.hpp"

namespace vulformer {

class Gemma4DenseLayerExecutionPlan {
public:
  Gemma4DenseLayerExecutionPlan(
      std::uint64_t architecture_layer_index,
      std::shared_ptr<const PreparedCpuFloat32Gemma4AttentionEnvelope>
          attention,
      std::shared_ptr<const PreparedCpuFloat32DenseFfn> ffn,
      std::shared_ptr<const PreparedCpuFloat32Gemma4Ple> ple);

  const std::shared_ptr<const PreparedCpuFloat32Gemma4AttentionEnvelope> &
  attention() const noexcept;
  const std::shared_ptr<const PreparedCpuFloat32DenseFfn> &ffn() const noexcept;
  const std::shared_ptr<const PreparedCpuFloat32Gemma4Ple> &
  ple() const noexcept;
  std::size_t architecture_layer_index() const noexcept;
  std::size_t request_unit_index() const noexcept;
  void validate_against(const ModelExecutionUnitTensorBindings &bindings) const;

private:
  std::size_t architecture_layer_index_;
  std::shared_ptr<const PreparedCpuFloat32Gemma4AttentionEnvelope> attention_;
  std::shared_ptr<const PreparedCpuFloat32DenseFfn> ffn_;
  std::shared_ptr<const PreparedCpuFloat32Gemma4Ple> ple_;
};

class Gemma4Layer2ExecutionPlan final
    : public Gemma4DenseLayerExecutionPlan {
public:
  Gemma4Layer2ExecutionPlan(
      std::uint64_t architecture_layer_index,
      std::shared_ptr<const PreparedCpuFloat32Gemma4AttentionEnvelope>
          attention,
      std::shared_ptr<const PreparedCpuFloat32DenseFfn> ffn,
      std::shared_ptr<const PreparedCpuFloat32Gemma4Ple> ple);
};

std::unique_ptr<Gemma4DenseLayerExecutionPlan> prepare_gemma4_dense_layer(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    const Gemma4DenseRequestTensorPlan &request, std::size_t layer_index);

void start_gemma4_dense_layer_unit(
    ModelExecutionUnitController &controller,
    std::shared_ptr<const Gemma4DenseLayerExecutionPlan> plan);
ModelExecutionTask make_gemma4_dense_layer_unit_task(
    std::shared_ptr<const Gemma4DenseLayerExecutionPlan> plan);

void start_gemma4_layer2_unit(
    ModelExecutionUnitController &controller,
    std::shared_ptr<const Gemma4Layer2ExecutionPlan> plan);

} // namespace vulformer
