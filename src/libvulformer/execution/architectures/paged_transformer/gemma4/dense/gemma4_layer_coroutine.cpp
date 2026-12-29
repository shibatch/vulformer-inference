#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_layer_coroutine.hpp"
#include "execution/architecture_semantics/model_unit_authoring.hpp"
#include <stdexcept>
#include <utility>

namespace vulformer {

Gemma4DenseLayerExecutionPlan::Gemma4DenseLayerExecutionPlan(
    std::uint64_t architecture_layer_index,
    std::shared_ptr<const PreparedCpuFloat32Gemma4AttentionEnvelope> attention,
    std::shared_ptr<const PreparedCpuFloat32DenseFfn> ffn,
    std::shared_ptr<const PreparedCpuFloat32Gemma4Ple> ple)
    : architecture_layer_index_(architecture_layer_index),
      attention_(std::move(attention)), ffn_(std::move(ffn)),
      ple_(std::move(ple)) {
  if (!attention_ || !ffn_ || !ple_)
    throw std::runtime_error("Gemma 4 execution plan has null prepared state");
  if (!same_model_execution_tensor_view(attention_->output().tensor(),
                                        ffn_->input().tensor()) ||
      !same_model_execution_tensor_view(ffn_->output().tensor(),
                                        ple_->hidden_input().tensor()))
    throw std::runtime_error("Gemma 4 execution plan tensor chain mismatch");
  if (attention_->packed_rows() != ffn_->config().packed_rows() ||
      attention_->packed_rows() != ple_->packed_rows() ||
      attention_->hidden_width() != ffn_->config().hidden_width() ||
      attention_->hidden_width() != ple_->hidden_width())
    throw std::runtime_error("Gemma 4 execution plan dimensions mismatch");
}

Gemma4Layer2ExecutionPlan::Gemma4Layer2ExecutionPlan(
    std::uint64_t architecture_layer_index,
    std::shared_ptr<const PreparedCpuFloat32Gemma4AttentionEnvelope> attention,
    std::shared_ptr<const PreparedCpuFloat32DenseFfn> ffn,
    std::shared_ptr<const PreparedCpuFloat32Gemma4Ple> ple)
    : Gemma4DenseLayerExecutionPlan(architecture_layer_index,
                                   std::move(attention), std::move(ffn),
                                   std::move(ple)) {
  if (architecture_layer_index != 2)
    throw std::runtime_error("Gemma 4 layer-2 plan requires layer 2");
}

const std::shared_ptr<const PreparedCpuFloat32Gemma4AttentionEnvelope> &
Gemma4DenseLayerExecutionPlan::attention() const noexcept {
  return attention_;
}
const std::shared_ptr<const PreparedCpuFloat32DenseFfn> &
Gemma4DenseLayerExecutionPlan::ffn() const noexcept {
  return ffn_;
}
const std::shared_ptr<const PreparedCpuFloat32Gemma4Ple> &
Gemma4DenseLayerExecutionPlan::ple() const noexcept {
  return ple_;
}
std::size_t
Gemma4DenseLayerExecutionPlan::architecture_layer_index() const noexcept {
  return architecture_layer_index_;
}
std::size_t Gemma4DenseLayerExecutionPlan::request_unit_index() const noexcept {
  return architecture_layer_index_ + 1;
}

void Gemma4DenseLayerExecutionPlan::validate_against(
    const ModelExecutionUnitTensorBindings &bindings) const {
  bindings.validate();
  if (bindings.unit_identity().unit_index != request_unit_index())
    throw std::runtime_error("Gemma 4 layer plan request unit mismatch");
  if (!bindings.input())
    throw std::runtime_error("Gemma 4 layer plan requires a unit input");
  if (!same_model_execution_tensor_view(bindings.input()->tensor(),
                                        attention_->input().tensor()))
    throw std::runtime_error("Gemma 4 layer plan input authorization mismatch");
  if (!same_model_execution_tensor_view(bindings.output().tensor(),
                                        ple_->output().tensor()))
    throw std::runtime_error(
        "Gemma 4 layer plan output authorization mismatch");
}

namespace {
ModelExecutionTask
gemma4_dense_layer_task(
    std::shared_ptr<const Gemma4DenseLayerExecutionPlan> plan) {
  const auto unit = co_await GetModelUnitContextAwaiter{};

  co_await unit.execute<OperationKind::Gemma4AttentionEnvelope>(
      Gemma4AttentionEnvelopeRequest{plan->attention()});

  co_await unit.execute<OperationKind::DenseFfn>(DenseFfnRequest{plan->ffn()});

  const auto ple = co_await unit.execute<OperationKind::Gemma4Ple>(
      Gemma4PleRequest{plan->ple()});
  co_return unit.finish(ple.output);
}
} // namespace

std::unique_ptr<Gemma4DenseLayerExecutionPlan> prepare_gemma4_dense_layer(
    std::shared_ptr<const Gemma4DenseModelPackage> model,
    const Gemma4DenseRequestTensorPlan &request, std::size_t layer_index) {
  if (!model || &request.model() != model.get() ||
      layer_index >= model->config().layer_count)
    throw std::runtime_error("Gemma 4 layer preparation association mismatch");
  const auto &config = model->config();
  const auto &parameters = model->layer(layer_index);
  if (config.kv_storage_layer(layer_index) != layer_index ||
      !parameters.key_weight || !parameters.key_norm_weight)
    throw std::runtime_error(
        "uncached Gemma 4 layer cannot consume shared KV state");
  const auto &layer = request.tensors().layers[layer_index];
  const auto &input = layer_index == 0
                          ? request.tensors().embedding_output
                          : request.tensors().layers[layer_index - 1].output;
  auto attention =
      std::make_shared<const PreparedCpuFloat32Gemma4AttentionEnvelope>(
          gemma4_dense_self_attention_config(*model, request, layer_index),
          ModelExecutionTensorBinding::input(input.tensor()),
          CpuFloat32Gemma4AttentionEnvelopeParameters{
              parameters.input_norm_weight,
              CpuFloat32DenseSelfAttentionParameters{
                  parameters.query_weight, parameters.query_bias,
                  *parameters.key_weight, parameters.key_bias,
                  parameters.value_weight ? *parameters.value_weight
                                          : *parameters.key_weight,
                  parameters.value_bias, parameters.query_norm_weight,
                  *parameters.key_norm_weight, parameters.output_weight,
                  parameters.output_bias},
              parameters.post_attention_norm_weight},
          CpuFloat32Gemma4AttentionEnvelopeWorkspace{
              layer.attention_pre_norm, layer.attention,
              layer.attention_projection, layer.attention_post_norm},
          layer.attention_residual, config.rms_norm_epsilon);
  auto ffn = std::make_shared<const PreparedCpuFloat32DenseFfn>(
      CpuFloat32DenseFfnConfig(
          request.packed_rows(), config.hidden_width,
          config.feed_forward_width(layer_index), config.rms_norm_epsilon,
          CpuFloat32DenseFfnActivation::GeluPytorchTanh),
      ModelExecutionTensorBinding::input(layer.attention_residual.tensor()),
      CpuFloat32DenseFfnParameters{
          parameters.pre_ffn_norm_weight, parameters.ffn_gate_weight,
          parameters.ffn_gate_bias, parameters.ffn_up_weight,
          parameters.ffn_up_bias, parameters.ffn_down_weight,
          parameters.ffn_down_bias, parameters.post_ffn_norm_weight},
      layer.ffn, layer.ffn_residual);
  const auto slice = request.ple_conditioning_for_layer(layer_index);
  auto ple = std::make_shared<const PreparedCpuFloat32Gemma4Ple>(
      request.packed_rows(), config.hidden_width, config.ple_width,
      config.rms_norm_epsilon,
      ModelExecutionTensorBinding::input(layer.ffn_residual.tensor()),
      ModelExecutionTensorBinding::input(slice.tensor), slice.layer_index,
      config.layer_count, slice.row_stride_bytes, slice.row_width_bytes,
      CpuFloat32Gemma4PleParameters{
          parameters.ple_gate_weight, parameters.ple_projection_weight,
          parameters.post_ple_norm_weight, parameters.layer_scalar},
      layer.ple, layer.output);
  return std::make_unique<Gemma4DenseLayerExecutionPlan>(
      layer_index, std::move(attention), std::move(ffn), std::move(ple));
}

void start_gemma4_dense_layer_unit(
    ModelExecutionUnitController &controller,
    std::shared_ptr<const Gemma4DenseLayerExecutionPlan> plan) {
  start_model_unit(controller, std::move(plan), gemma4_dense_layer_task);
}

ModelExecutionTask make_gemma4_dense_layer_unit_task(
    std::shared_ptr<const Gemma4DenseLayerExecutionPlan> plan) {
  if (!plan)
    throw std::runtime_error("Gemma 4 layer task has no execution plan");
  return gemma4_dense_layer_task(std::move(plan));
}

void start_gemma4_layer2_unit(
    ModelExecutionUnitController &controller,
    std::shared_ptr<const Gemma4Layer2ExecutionPlan> plan) {
  if (!plan || plan->architecture_layer_index() != 2)
    throw std::runtime_error("Gemma 4 layer-2 start requires layer 2");
  start_gemma4_dense_layer_unit(controller, std::move(plan));
}

} // namespace vulformer
