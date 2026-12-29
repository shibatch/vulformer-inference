#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_layer_regions.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

class PreparedCpuFloat32Gemma4AttentionEnvelope::Impl {
public:
  Impl(CpuFloat32DenseSelfAttentionConfig attention_config,
       ModelExecutionTensorBinding input,
       CpuFloat32Gemma4AttentionEnvelopeParameters parameters,
       CpuFloat32Gemma4AttentionEnvelopeWorkspace workspace,
       ModelExecutionTensorBinding output, float epsilon)
      : rows(attention_config.sequence_length()),
        hidden(attention_config.hidden_width()), input(std::move(input)),
        parameters(std::move(parameters)), workspace(std::move(workspace)),
        output(std::move(output)),
        input_norm(this->input, this->parameters.input_norm_weight,
                   this->workspace.attention_pre_norm, epsilon,
                   RmsNormWeightKind::Direct),
        attention(std::move(attention_config),
                  ModelExecutionTensorBinding::input(
                      this->workspace.attention_pre_norm.tensor()),
                  this->parameters.attention, this->workspace.attention,
                  this->workspace.attention_output),
        post_norm(ModelExecutionTensorBinding::input(
                      this->workspace.attention_output.tensor()),
                  this->parameters.post_attention_norm_weight,
                  this->workspace.attention_post_norm, epsilon,
                  RmsNormWeightKind::Direct),
        residual(this->input,
                 ModelExecutionTensorBinding::input(
                     this->workspace.attention_post_norm.tensor()),
                 this->output) {
    std::vector<const ModelExecutionTensorBinding *> parameters_list{
        &this->parameters.input_norm_weight,
        &this->parameters.attention.query_norm_weight,
        &this->parameters.attention.key_norm_weight,
        &this->parameters.post_attention_norm_weight};
    for (const auto *weight : {&this->parameters.attention.query_weight,
                               &this->parameters.attention.key_weight,
                               &this->parameters.attention.value_weight,
                               &this->parameters.attention.output_weight})
      if (const auto *binding = weight->float32_binding_if())
        parameters_list.push_back(binding);
    for (const auto *bias : {&this->parameters.attention.query_bias,
                             &this->parameters.attention.key_bias,
                             &this->parameters.attention.value_bias,
                             &this->parameters.attention.output_bias})
      if (*bias)
        parameters_list.push_back(&bias->value());
    const std::vector<const ModelExecutionTensorBinding *> scratch_list{
        &this->workspace.attention_pre_norm,
        &this->workspace.attention.query_projected,
        &this->workspace.attention.key_projected,
        &this->workspace.attention.value_projected,
        &this->workspace.attention.query_post_norm,
        &this->workspace.attention.key_post_norm,
        &this->workspace.attention.value_post_norm,
        &this->workspace.attention.query_post_rope,
        &this->workspace.attention.key_post_rope,
        &this->workspace.attention.raw_scores,
        &this->workspace.attention.scaled_scores,
        &this->workspace.attention.masked_scores,
        &this->workspace.attention.probabilities,
        &this->workspace.attention.context,
        &this->workspace.attention_output,
        &this->workspace.attention_post_norm};
    if (model_execution_tensor_views_overlap(this->input.tensor(),
                                             this->output.tensor()))
      throw std::runtime_error("attention envelope input overlaps output");
    for (const auto *parameter : parameters_list)
      if (model_execution_tensor_views_overlap(parameter->tensor(),
                                               this->output.tensor()))
        throw std::runtime_error(
            "attention envelope parameter overlaps output");
    for (std::size_t index = 0; index < scratch_list.size(); ++index) {
      if (model_execution_tensor_views_overlap(scratch_list[index]->tensor(),
                                               this->input.tensor()) ||
          model_execution_tensor_views_overlap(scratch_list[index]->tensor(),
                                               this->output.tensor()))
        throw std::runtime_error(
            "attention envelope scratch overlaps input or output");
      for (const auto *parameter : parameters_list)
        if (model_execution_tensor_views_overlap(scratch_list[index]->tensor(),
                                                 parameter->tensor()))
          throw std::runtime_error(
              "attention envelope scratch overlaps parameter");
      for (std::size_t other = index + 1; other < scratch_list.size(); ++other)
        if (model_execution_tensor_views_overlap(scratch_list[index]->tensor(),
                                                 scratch_list[other]->tensor()))
          throw std::runtime_error("attention envelope scratch views overlap");
    }
  }

  std::size_t rows, hidden;
  ModelExecutionTensorBinding input;
  CpuFloat32Gemma4AttentionEnvelopeParameters parameters;
  CpuFloat32Gemma4AttentionEnvelopeWorkspace workspace;
  ModelExecutionTensorBinding output;
  PreparedCpuFloat32RmsNorm input_norm;
  PreparedCpuFloat32DenseSelfAttention attention;
  PreparedCpuFloat32RmsNorm post_norm;
  PreparedCpuFloat32ResidualAdd residual;
};

PreparedCpuFloat32Gemma4AttentionEnvelope::
    PreparedCpuFloat32Gemma4AttentionEnvelope(
        CpuFloat32DenseSelfAttentionConfig attention_config,
        ModelExecutionTensorBinding input,
        CpuFloat32Gemma4AttentionEnvelopeParameters parameters,
        CpuFloat32Gemma4AttentionEnvelopeWorkspace workspace,
        ModelExecutionTensorBinding output, float epsilon)
    : impl_(std::make_unique<Impl>(
          std::move(attention_config), std::move(input), std::move(parameters),
          std::move(workspace), std::move(output), epsilon)) {}
PreparedCpuFloat32Gemma4AttentionEnvelope::
    ~PreparedCpuFloat32Gemma4AttentionEnvelope() = default;
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4AttentionEnvelope::input() const noexcept {
  return impl_->input;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4AttentionEnvelope::output() const noexcept {
  return impl_->output;
}
std::size_t
PreparedCpuFloat32Gemma4AttentionEnvelope::packed_rows() const noexcept {
  return impl_->rows;
}
std::size_t
PreparedCpuFloat32Gemma4AttentionEnvelope::hidden_width() const noexcept {
  return impl_->hidden;
}
void CpuFloat32Gemma4AttentionEnvelopeExecutor::execute(
    const PreparedCpuFloat32Gemma4AttentionEnvelope &prepared) const noexcept {
  auto &state = *prepared.impl_;
  CpuFloat32DensePrimitiveExecutor dense;
  dense.execute(state.input_norm);
  CpuFloat32DenseSelfAttentionExecutor{}.execute(state.attention);
  dense.execute(state.post_norm);
  dense.execute(state.residual);
}

} // namespace vulformer
