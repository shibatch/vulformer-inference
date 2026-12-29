#include "deepseek_v2_model_package.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/architectures/paged_transformer/common/transformer_mla_projection.hpp"
#include "model/gguf/packed_gguf_model_package.hpp"

#include <cmath>
#include <utility>

namespace vulformer {

// Resolve immutable source topology without allocating absorbed matrix planes.
// Capacity queries and the materialized model consume this same geometry.
TransformerExecutionConfig
common_deepseek_v2_execution_config(const DeepSeekV2ModelPackage &package) {
  const auto &source = package.config();
  TransformerExecutionConfig config;
  config.activation_storage = package.activation_storage();
  // Source CPU layers round only their retained hidden output; norms, compact
  // attention and shared/routed FFN intermediates retain Float32 arithmetic.
  config.cpu_float32_intermediates = true;
  config.vocabulary_size = source.vocabulary_size;
  config.hidden_width = source.hidden_width;
  config.layer_count = source.layer_count;
  config.maximum_sequence_length = source.maximum_sequence_length;
  config.query_head_count = source.query_head_count;
  config.kv_head_count = 1;
  config.mla_attention.emplace(
      TransformerMlaProjectionGeometry{
          source.query_head_count, source.query_key_nonrotary_width,
          source.kv_low_rank_width, source.value_head_width},
      source.query_key_rotary_width, source.query_low_rank_width);
  config.head_dimension = config.mla_attention->raw_query_head_width();
  config.rotary_dimension = source.query_key_rotary_width;
  config.rms_norm_epsilon = source.rms_norm_epsilon;
  config.rope_theta = source.rope.theta;
  config.rope_inverse_frequencies = source.rope.inverse_frequencies;
  config.rope_magnitude = source.rope.attention_factor;
  config.split_half_rope = source.rope.split_half;
  config.rope_type = package.packed_source()
                         ? package.packed_source()->model_config().rope_type
                         : "materialized";
  config.rope_scaling_factor =
      package.packed_source()
          ? package.packed_source()->model_config().rope_scaling_factor
          : 1.0f;
  config.uses_rope = TransformerLayerSchedule::all_rope(source.layer_count);
  config.activation = "silu";
  config.tied_embeddings = source.tied_embeddings;
  config.attention_scale = source.attention_scale.value_or(
      1.0f / std::sqrt(static_cast<float>(config.head_dimension)));
  const bool routed = source.first_moe_layer < source.layer_count;
  config.intermediate_width = routed ? source.routed_expert_intermediate_width
                                     : source.dense_intermediate_width;
  config.dense_intermediate_width =
      routed ? source.shared_expert_intermediate_width
             : source.dense_intermediate_width;
  config.expert_count = source.routed_expert_count;
  config.active_expert_count = source.selected_expert_count;
  config.normalize_topk_probabilities = source.normalize_selected_probabilities;
  config.routed_scaling_factor = source.routed_scaling_factor;
  config.feed_forward_composition =
      routed ? TransformerFeedForwardComposition::DenseAndRoutedExperts
             : TransformerFeedForwardComposition::DenseOnly;
  std::vector<TransformerFeedForwardComposition> schedule;
  schedule.reserve(source.layer_count);
  for (std::size_t index = 0; index < source.layer_count; ++index) {
    const bool moe = package.layer(index).kind == DeepSeekV2LayerKind::Moe;
    schedule.push_back(
        moe ? TransformerFeedForwardComposition::DenseAndRoutedExperts
            : TransformerFeedForwardComposition::DenseOnly);
    config.layer_intermediate_width.push_back(
        moe ? source.shared_expert_intermediate_width
            : source.dense_intermediate_width);
  }
  config.layer_feed_forward_composition =
      TransformerFeedForwardSchedule::from_compositions(std::move(schedule));
  config.resolve_layer_geometry();
  return config;
}

// Preserve source weights and lifetime before selecting a physical provider.
// Only the canonical MLA projection plan materializes the two absorbed planes.
std::shared_ptr<const DenseTransformerExecutionModel>
adapt_deepseek_v2_for_common_execution(
    std::shared_ptr<const DeepSeekV2ModelPackage> package) {
  if (!package)
    throw std::invalid_argument(
        "DeepSeek V2 common execution package is absent");
  const auto &source = package->config();
  auto config = common_deepseek_v2_execution_config(*package);
  const bool routed = config.has_routed_experts();
  std::vector<TransformerLayerParameters> layers;
  std::vector<TransformerRetainedExpertAuthority::Layer> experts;
  layers.reserve(source.layer_count);
  experts.reserve(source.layer_count);
  for (std::size_t index = 0; index < source.layer_count; ++index) {
    const auto &original = package->layer(index);
    const bool moe = original.kind == DeepSeekV2LayerKind::Moe;
    const auto &dense = moe ? original.moe->shared_expert : *original.dense_mlp;
    const auto router = [&]() -> ModelExecutionTensorBinding {
      if (!moe)
        return {};
      const auto &weight = original.moe->router_weight;
      if (weight.is_packed() || weight.is_bf16())
        throw DeepSeekV2Unsupported(
            "common execution router requires a retained Float32 parameter");
      return weight.float32_binding();
    }();
    TransformerLayerParameters layer{
        .input_norm_weight = original.input_norm_weight,
        .query_weight = original.attention.query_weight,
        .key_weight = original.attention.kv_a_weight,
        .output_weight = original.attention.output_weight,
        .post_attention_norm_weight = original.post_attention_norm_weight,
        .gate_weight = dense.gate_weight,
        .up_weight = dense.up_weight,
        .down_weight = dense.down_weight,
        .router_weight = router};
    TransformerRetainedExpertAuthority::Layer matrices;
    if (moe) {
      for (const auto &expert : original.moe->routed_experts) {
        matrices.gate_up.push_back(expert.gate_weight);
        matrices.up.push_back(expert.up_weight);
        matrices.down.push_back(expert.down_weight);
      }
    }
    layer.mla_attention.emplace(TransformerMlaLayerParameters{
        original.attention.kv_a_norm_weight,
        TransformerMlaProjectionPlan(config.mla_attention->projection(),
                                     original.attention.kv_b_weight)
            .materialize(),
        original.attention.query_ingress_weight,
        original.attention.query_latent_norm_weight});
    layers.push_back(std::move(layer));
    experts.push_back(std::move(matrices));
  }
  const auto &global = package->global();
  auto authority =
      routed ? std::make_shared<const TransformerRetainedExpertAuthority>(
                   std::move(experts))
             : std::shared_ptr<const TransformerRetainedExpertAuthority>{};
  return std::make_shared<const DenseTransformerExecutionModel>(
      package->identity().model_instance, std::move(config),
      TransformerGlobalParameters{global.token_embedding,
                                  global.final_norm_weight,
                                  global.output_weight},
      std::move(layers), package->packed_source(),
      std::shared_ptr<const void>(package, package.get()), std::move(authority),
      package->activation_storage());
}

} // namespace vulformer
