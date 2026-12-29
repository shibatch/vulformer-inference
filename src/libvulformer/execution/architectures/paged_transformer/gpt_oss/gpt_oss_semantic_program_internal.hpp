#pragma once

#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_complete_model_execution.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_paged_cached_attention_runnables.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace vulformer::gpt_oss_detail {

class EmbeddingPlan final : public PreparedGptOssM17Unit {
public:
  explicit EmbeddingPlan(
      std::shared_ptr<const PreparedCpuFloat32EmbeddingLookup> prepared);
  void
  validate_against(const ModelExecutionUnitTensorBindings &) const override;
  const ModelExecutionTensorBinding &output() const noexcept override;
  std::size_t unit_index() const noexcept override;

  std::shared_ptr<const PreparedCpuFloat32EmbeddingLookup> prepared;
};

class LayerPlan final : public PreparedGptOssM17Unit {
public:
  void
  validate_against(const ModelExecutionUnitTensorBindings &) const override;
  const ModelExecutionTensorBinding &output() const noexcept override;
  std::size_t unit_index() const noexcept override;

  std::size_t layer = 0;
  std::shared_ptr<const PreparedCpuFloat32RmsNorm> input_norm;
  std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention> attention;
  std::shared_ptr<const PreparedCpuFloat32ResidualAdd> attention_residual;
  std::shared_ptr<const PreparedCpuFloat32RmsNorm> post_attention_norm;
  std::shared_ptr<const PreparedCpuFloat32RoutedExperts> routed;
  std::shared_ptr<const PreparedCpuFloat32ResidualAdd> output_residual;
  std::vector<std::size_t> packed_choices;
  std::vector<std::size_t> expert_offsets;
  std::vector<std::size_t> expert_cursors;
  std::optional<CpuPagedCachedAttentionRunnableSubmission> attention_submission;
  CpuExecutionGroupIdentity attention_group_identity;
};

class FinalizationPlan final : public PreparedGptOssM17Unit {
public:
  void
  validate_against(const ModelExecutionUnitTensorBindings &) const override;
  const ModelExecutionTensorBinding &output() const noexcept override;
  std::size_t unit_index() const noexcept override;

  std::size_t unit = 0;
  std::shared_ptr<const PreparedCpuFloat32RmsNorm> norm;
  std::shared_ptr<const PreparedCpuFloat32LinearProjection> projection;
};

struct PreparedSemanticRequest {
  std::vector<int> positions;
  std::shared_ptr<const EmbeddingPlan> embedding;
  std::vector<std::shared_ptr<const LayerPlan>> layers;
  std::shared_ptr<const FinalizationPlan> finalization;
  std::vector<std::int64_t> token_ids;
  std::vector<std::optional<GptOssM17UnitResult>> prepared_results;
  std::unique_ptr<GptOssSemanticProgram> program;
  std::unique_ptr<ModelExecutionRequestRuntimeController> progression;
};

PreparedSemanticRequest
prepare_semantic_request(const std::shared_ptr<const GptOssModelPackage> &model,
                         RequestPagedKvState &paged,
                         std::vector<std::int64_t> tokens,
                         GptOssCompleteRequestTensors &tensors,
                         std::span<const int> logical_to_physical
#ifdef VULFORMER_ENABLE_VULKAN
                         , std::shared_ptr<VulkanKvRequestReservation> gpu_reservation = {}
#endif
                         );

PreparedGemm prepare_float32_expert_gemm(
    std::shared_ptr<const PreparedCpuFloat32RoutedExperts> routed, bool gate_up,
    std::size_t physical_expert, std::string label);

void plan_expert_order(const PreparedCpuFloat32RoutedExperts &routed,
                       std::span<const int> logical_to_physical,
                       std::span<std::size_t> packed_choices,
                       std::span<std::size_t> expert_offsets,
                       std::span<std::size_t> expert_cursors) noexcept;

void apply_swiglu(std::span<const float> gate_up, std::span<float> activated,
                  std::span<float> product, std::size_t begin, std::size_t end,
                  std::size_t choices, std::size_t intermediate_width,
                  float gate_limit, float gate_alpha) noexcept;

void apply_expert_weights_and_merge(std::span<const int> logical_experts,
                                    std::span<const std::size_t> packed_choices,
                                    std::span<const float> expert_output,
                                    std::span<const float> weights,
                                    std::span<float> weighted,
                                    std::span<float> merged, std::size_t rows,
                                    std::size_t top_k, std::size_t hidden_width,
                                    std::size_t expert_count) noexcept;

} // namespace vulformer::gpt_oss_detail
