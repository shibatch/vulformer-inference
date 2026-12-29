#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_model_package.hpp"

#include <climits>
#include <stdexcept>
#include <utility>

namespace vulformer {

class GptOssAttentionRequestPlan::Impl {
public:
  Impl(std::shared_ptr<const GptOssModelPackage> model, std::size_t rows,
       GptOssAttentionRequestTensors tensors)
      : model(std::move(model)), rows(rows), tensors(std::move(tensors)) {}
  std::shared_ptr<const GptOssModelPackage> model;
  std::size_t rows;
  GptOssAttentionRequestTensors tensors;
};

GptOssAttentionRequestPlan::GptOssAttentionRequestPlan(
    std::shared_ptr<const GptOssModelPackage> model, std::size_t rows,
    GptOssAttentionRequestTensors tensors) {
  if (!model || model->config().layer_kinds.size() <= 1 ||
      model->config().layer_kinds[1] != GptOssAttentionKind::Full)
    throw std::runtime_error("GPT-OSS request requires full-attention layer 1");
  if (rows > model->config().maximum_sequence_length)
    throw std::runtime_error(
        "GPT-OSS request row count exceeds maximum sequence length");
  PreparedCpuFloat32GptOssAttention validation(
      rows, tensors.input, model->layer1_attention(), tensors.workspace,
      tensors.output);
  impl_ = std::make_unique<Impl>(std::move(model), rows, std::move(tensors));
}

GptOssAttentionRequestPlan::~GptOssAttentionRequestPlan() = default;

const GptOssModelPackage &GptOssAttentionRequestPlan::model() const noexcept {
  return *impl_->model;
}

std::size_t GptOssAttentionRequestPlan::rows() const noexcept {
  return impl_->rows;
}

const GptOssAttentionRequestTensors &
GptOssAttentionRequestPlan::tensors() const noexcept {
  return impl_->tensors;
}

ModelExecutionUnitTensorBindings
GptOssAttentionRequestPlan::bindings(ModelExecutionRequestId request) const {
  return ModelExecutionUnitTensorBindings(
      ModelExecutionUnitIdentity(request, 1),
      ModelExecutionTensorBinding::input(impl_->tensors.input.tensor()),
      ModelExecutionTensorBinding::output(impl_->tensors.output.tensor()));
}

std::shared_ptr<const PreparedCpuFloat32GptOssAttention>
prepare_gpt_oss_full_attention(std::shared_ptr<const GptOssModelPackage> model,
                               const GptOssAttentionRequestPlan &request) {
  if (!model || &request.model() != model.get())
    throw std::runtime_error("GPT-OSS attention package/request mismatch");
  return std::make_shared<const PreparedCpuFloat32GptOssAttention>(
      request.rows(), request.tensors().input, model->layer1_attention(),
      request.tensors().workspace, request.tensors().output);
}

std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention>
prepare_gpt_oss_sliding_attention(
    std::shared_ptr<const GptOssModelPackage> model,
    RequestPagedKvLayerAuthorization authorization,
    std::span<const int> positions, ModelExecutionTensorBinding input,
    CpuFloat32GptOssSlidingAttentionWorkspace workspace,
    ModelExecutionTensorBinding output, int tile_tokens) {
  if (!model ||
      model->config().layer_kinds[0] != GptOssAttentionKind::Sliding ||
      model->config().sliding_window > static_cast<size_t>(INT_MAX) ||
      authorization.candidate_end() < 0 ||
      static_cast<size_t>(authorization.candidate_end()) >
          model->config().maximum_sequence_length)
    throw std::runtime_error(
        "GPT-OSS package does not support layer-0 sliding attention");
  return std::make_shared<const PreparedCpuFloat32GptOssSlidingAttention>(
      std::move(authorization), positions, std::move(input),
      model->layer0_attention(), std::move(workspace), std::move(output),
      static_cast<int>(model->config().sliding_window), tile_tokens);
}

std::shared_ptr<const PreparedCpuFloat32RoutedExperts>
prepare_gpt_oss_routed_experts(std::shared_ptr<const GptOssModelPackage> model,
                               std::size_t rows,
                               ModelExecutionTensorBinding input,
                               std::span<const int> mapping,
                               CpuFloat32RoutedExpertsWorkspace workspace,
                               ModelExecutionTensorBinding output) {
  if (!model || rows == 0 || rows > model->config().maximum_sequence_length)
    throw std::runtime_error("invalid GPT-OSS routed-expert request");
  const auto &config = model->config();
  return std::make_shared<const PreparedCpuFloat32RoutedExperts>(
      CpuFloat32RoutedExpertsConfig{static_cast<int>(rows),
                                    static_cast<int>(config.hidden_width),
                                    static_cast<int>(config.expert_count),
                                    static_cast<int>(config.experts_per_token),
                                    static_cast<int>(config.intermediate_width),
                                    1.702f, config.swiglu_limit},
      std::move(input), model->layer0_mlp(), mapping, std::move(workspace),
      std::move(output));
}

std::shared_ptr<const PreparedCpuFloat32GptOssSlidingAttention>
prepare_gpt_oss_paged_attention(
    std::shared_ptr<const GptOssModelPackage> model, std::size_t layer,
    RequestPagedKvLayerAuthorization authorization,
    std::span<const int> positions, ModelExecutionTensorBinding input,
    CpuFloat32GptOssSlidingAttentionWorkspace workspace,
    ModelExecutionTensorBinding output, int tile_tokens
#ifdef VULFORMER_ENABLE_VULKAN
    , std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
    std::optional<RequestPagedKvLayerAuthorization> gpu_reader
#endif
    ) {
  if (!model || layer >= model->config().layer_count ||
      authorization.layer() != static_cast<int>(layer))
    throw std::runtime_error("invalid GPT-OSS paged-attention layer");
  const bool sliding =
      model->config().layer_kinds[layer] == GptOssAttentionKind::Sliding;
  const auto &resolved = model->config();
  const CpuFloat32GptOssAttentionConfig config{
      resolved.hidden_width,
      resolved.query_head_count,
      resolved.kv_head_count,
      resolved.head_dimension,
      sliding ? resolved.sliding_window : 0,
      resolved.rope_theta,
      resolved.rope_factor,
      resolved.rope_beta_fast,
      resolved.rope_beta_slow,
      resolved.original_context_length,
      resolved.rope_truncate,
      resolved.rope_inverse_frequencies,
      resolved.rope_magnitude};
  return std::make_shared<const PreparedCpuFloat32GptOssSlidingAttention>(
      config, std::move(authorization), positions, std::move(input),
      model->layer(layer).attention, std::move(workspace), std::move(output),
      sliding ? PagedCachedAttentionVisibility::SlidingCausal
              : PagedCachedAttentionVisibility::FullCausal,
      static_cast<int>(layer), tile_tokens
#ifdef VULFORMER_ENABLE_VULKAN
      , std::move(gpu_reservation), std::move(gpu_reader)
#endif
      );
}

std::shared_ptr<const PreparedCpuFloat32RoutedExperts>
prepare_gpt_oss_routed_experts(std::shared_ptr<const GptOssModelPackage> model,
                               std::size_t layer, std::size_t rows,
                               ModelExecutionTensorBinding input,
                               std::span<const int> mapping,
                               CpuFloat32RoutedExpertsWorkspace workspace,
                               ModelExecutionTensorBinding output) {
  if (!model || layer >= model->config().layer_count || rows == 0 ||
      rows > model->config().maximum_sequence_length)
    throw std::runtime_error("invalid GPT-OSS routed-expert layer");
  const auto &config = model->config();
  return std::make_shared<const PreparedCpuFloat32RoutedExperts>(
      CpuFloat32RoutedExpertsConfig{static_cast<int>(rows),
                                    static_cast<int>(config.hidden_width),
                                    static_cast<int>(config.expert_count),
                                    static_cast<int>(config.experts_per_token),
                                    static_cast<int>(config.intermediate_width),
                                    1.702f, config.swiglu_limit},
      std::move(input), model->layer(layer).mlp, mapping, std::move(workspace),
      std::move(output), model->packed_cpu_authority() != nullptr);
}

} // namespace vulformer
