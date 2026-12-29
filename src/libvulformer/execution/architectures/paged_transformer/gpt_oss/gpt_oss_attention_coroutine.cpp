#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_attention_coroutine.hpp"
#include "execution/architecture_semantics/model_unit_authoring.hpp"
#include <stdexcept>
#include <utility>
namespace vulformer {
GptOssFullAttentionExecutionPlan::GptOssFullAttentionExecutionPlan(
    std::shared_ptr<const PreparedCpuFloat32GptOssAttention> p)
    : prepared_(std::move(p)) {
  if (!prepared_)
    throw std::runtime_error("GPT-OSS execution plan has null prepared state");
}
const std::shared_ptr<const PreparedCpuFloat32GptOssAttention> &
GptOssFullAttentionExecutionPlan::prepared() const noexcept {
  return prepared_;
}
void GptOssFullAttentionExecutionPlan::validate_against(
    const ModelExecutionUnitTensorBindings &b) const {
  b.validate();
  if (b.unit_identity().unit_index != 1 || !b.input() ||
      !same_model_execution_tensor_view(b.input()->tensor(),
                                        prepared_->input().tensor()) ||
      !same_model_execution_tensor_view(b.output().tensor(),
                                        prepared_->output().tensor()))
    throw std::runtime_error("GPT-OSS execution plan binding mismatch");
}
namespace {
ModelExecutionTask
task(std::shared_ptr<const GptOssFullAttentionExecutionPlan> plan) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  const auto result = co_await unit.execute<OperationKind::GptOssFullAttention>(
      GptOssFullAttentionRequest{plan->prepared()});
  co_return unit.finish(result.output);
}
} // namespace
void start_gpt_oss_full_attention_unit(
    ModelExecutionUnitController &c,
    std::shared_ptr<const GptOssFullAttentionExecutionPlan> p) {
  start_model_unit(c, std::move(p), task);
}
GptOssSlidingAttentionExecutionPlan::GptOssSlidingAttentionExecutionPlan(
    std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention> p)
    : prepared_(std::move(p)) {
  if (!prepared_)
    throw std::runtime_error("GPT-OSS sliding plan has null prepared state");
}
const std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention> &
GptOssSlidingAttentionExecutionPlan::prepared() const noexcept {
  return prepared_;
}
void GptOssSlidingAttentionExecutionPlan::validate_against(
    const ModelExecutionUnitTensorBindings &b) const {
  b.validate();
  if (b.unit_identity().request_id.raw_id() != prepared_->request().value ||
      b.unit_identity().unit_index != 1 || !b.input() ||
      !same_model_execution_tensor_view(b.input()->tensor(),
                                        prepared_->input().tensor()) ||
      !same_model_execution_tensor_view(b.output().tensor(),
                                        prepared_->output().tensor()))
    throw std::runtime_error("GPT-OSS sliding execution plan binding mismatch");
}
namespace {
ModelExecutionTask
sliding_task(std::shared_ptr<const GptOssSlidingAttentionExecutionPlan> plan) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  const auto result =
      co_await unit.execute<OperationKind::GptOssSlidingAttention>(
          GptOssSlidingAttentionRequest{plan->prepared()});
  co_return unit.finish(result.output);
}
} // namespace
void start_gpt_oss_sliding_attention_unit(
    ModelExecutionUnitController &c,
    std::shared_ptr<const GptOssSlidingAttentionExecutionPlan> p) {
  start_model_unit(c, std::move(p), sliding_task);
}
GptOssRoutedExpertsExecutionPlan::GptOssRoutedExpertsExecutionPlan(
    std::shared_ptr<const PreparedCpuFloat32RoutedExperts> p)
    : prepared_(std::move(p)) {
  if (!prepared_)
    throw std::runtime_error(
        "GPT-OSS routed-expert plan has null prepared state");
}
const std::shared_ptr<const PreparedCpuFloat32RoutedExperts> &
GptOssRoutedExpertsExecutionPlan::prepared() const noexcept {
  return prepared_;
}
void GptOssRoutedExpertsExecutionPlan::validate_against(
    const ModelExecutionUnitTensorBindings &b) const {
  b.validate();
  if (b.unit_identity().unit_index != 1 || !b.input() ||
      !same_model_execution_tensor_view(b.input()->tensor(),
                                        prepared_->input().tensor()) ||
      !same_model_execution_tensor_view(b.output().tensor(),
                                        prepared_->output().tensor()))
    throw std::runtime_error("GPT-OSS routed-expert plan binding mismatch");
}
namespace {
ModelExecutionTask
routed_task(std::shared_ptr<const GptOssRoutedExpertsExecutionPlan> plan) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  const auto result = co_await unit.execute<OperationKind::RoutedExperts>(
      RoutedExpertsRequest{plan->prepared()});
  co_return unit.finish(result.output);
}
} // namespace
void start_gpt_oss_routed_experts_unit(
    ModelExecutionUnitController &c,
    std::shared_ptr<const GptOssRoutedExpertsExecutionPlan> p) {
  start_model_unit(c, std::move(p), routed_task);
}
} // namespace vulformer
