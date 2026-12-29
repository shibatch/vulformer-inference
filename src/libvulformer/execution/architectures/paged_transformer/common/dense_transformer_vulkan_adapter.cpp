#include "dense_transformer_vulkan_adapter.hpp"

namespace vulformer {

// Retain the existing profile and source views while constructing the common
// model; this conversion does not prepare or submit provider work.
std::shared_ptr<const DenseTransformerExecutionModel>
bind_transformer_execution_profile(
    std::shared_ptr<const TransformerVulkanExecutionProfile> profile) {
  if (!profile)
    throw std::invalid_argument("common execution profile is absent");
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(profile->config().layer_count);
  for (std::size_t layer = 0; layer < profile->config().layer_count; ++layer)
    layers.push_back(profile->layer(layer));
  return std::make_shared<const DenseTransformerExecutionModel>(
      profile->model_instance(), profile->config(), profile->global(),
      std::move(layers), profile->packed_source(), profile,
      profile->packed_expert_authority(), profile->config().activation_storage,
      profile->qwen4_source());
}

// Bind CPU/model source facts to the explicitly requested Vulkan policy and
// caller lifetime root. Physical preparation still belongs to the backend.
std::shared_ptr<const TransformerVulkanExecutionProfile>
adapt_dense_transformer_execution_for_common_vulkan(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    std::shared_ptr<const void> lifetime_owner,
    TransformerVulkanEvaluationComposition evaluation_composition) {
  if (!model || !lifetime_owner)
    throw std::invalid_argument(
        "dense Transformer Vulkan representation is absent");
  auto config = model->config();
  config.activation_storage = model->activation_storage();
  std::vector<TransformerLayerParameters> layers;
  layers.reserve(model->config().layer_count);
  for (std::size_t layer = 0; layer < model->config().layer_count; ++layer)
    layers.push_back(model->layer(layer));
  std::shared_ptr<const Qwen4MoeModelPackage> qwen4;
  if (model->qwen4())
    qwen4 = std::shared_ptr<const Qwen4MoeModelPackage>(model, model->qwen4());
  return std::make_shared<const TransformerVulkanExecutionProfile>(
      model->model_instance(), std::move(config), model->global(),
      std::move(layers), std::move(lifetime_owner), model->packed_source(),
      model->packed_expert_authority(), evaluation_composition, std::move(qwen4));
}

} // namespace vulformer
