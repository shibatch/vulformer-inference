#pragma once
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_model_package.hpp"
#include "execution/request_progression/model_execution_unit_controller.hpp"
namespace vulformer {
class GptOssFullAttentionExecutionPlan {
public:
  explicit GptOssFullAttentionExecutionPlan(
      std::shared_ptr<const PreparedCpuFloat32GptOssAttention>);
  const std::shared_ptr<const PreparedCpuFloat32GptOssAttention> &
  prepared() const noexcept;
  void validate_against(const ModelExecutionUnitTensorBindings &) const;

private:
  std::shared_ptr<const PreparedCpuFloat32GptOssAttention> prepared_;
};
class GptOssSlidingAttentionExecutionPlan {
public:
  explicit GptOssSlidingAttentionExecutionPlan(
      std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention>);
  const std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention> &
  prepared() const noexcept;
  void validate_against(const ModelExecutionUnitTensorBindings &) const;

private:
  std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention> prepared_;
};
class GptOssRoutedExpertsExecutionPlan {
public:
  explicit GptOssRoutedExpertsExecutionPlan(
      std::shared_ptr<const PreparedCpuFloat32RoutedExperts>);
  const std::shared_ptr<const PreparedCpuFloat32RoutedExperts> &
  prepared() const noexcept;
  void validate_against(const ModelExecutionUnitTensorBindings &) const;

private:
  std::shared_ptr<const PreparedCpuFloat32RoutedExperts> prepared_;
};
void start_gpt_oss_full_attention_unit(
    ModelExecutionUnitController &,
    std::shared_ptr<const GptOssFullAttentionExecutionPlan>);
void start_gpt_oss_sliding_attention_unit(
    ModelExecutionUnitController &,
    std::shared_ptr<const GptOssSlidingAttentionExecutionPlan>);
void start_gpt_oss_routed_experts_unit(
    ModelExecutionUnitController &,
    std::shared_ptr<const GptOssRoutedExpertsExecutionPlan>);
} // namespace vulformer
