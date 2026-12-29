#include "gemma4_dense_execution_adapter.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_model_package.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

TransformerExecutionConfig common_gemma4_dense_execution_config(
    const Gemma4DenseModelPackage &package) {
  const auto &source = package.config();
  if (source.has_moe)
    throw std::invalid_argument("dense Gemma4 adapter received routed MoE");
  TransformerExecutionConfig config;
  config.activation_storage = package.activation_storage();
  config.vocabulary_size = source.vocabulary_size;
  config.hidden_width = source.hidden_width;
  config.intermediate_width = source.intermediate_width;
  config.layer_count = source.layer_count;
  config.maximum_sequence_length = source.maximum_sequence_length;
  config.query_head_count = source.query_head_count;
  config.kv_head_count = source.kv_head_count;
  config.head_dimension = source.head_dimension;
  config.rms_norm_epsilon = source.rms_norm_epsilon;
  config.rope_theta = source.full_rope_theta;
  config.tied_embeddings = source.tied_embeddings;
  config.rotary_dimension = source.head_dimension;
  config.rope_scaling_factor = 1.0f;
  config.rope_type = "default";
  config.activation = "gelu_pytorch_tanh";
  config.sliding_attention = std::any_of(
      source.layer_kinds.begin(), source.layer_kinds.end(),
      [](auto kind) { return kind == Gemma4DenseAttentionKind::Sliding; });
  config.attention_bias = source.projection_bias;
  config.mlp_bias = source.projection_bias;
  config.split_half_rope = source.rotary_layout ==
                           CpuFloat32DenseRotaryLayout::SplitHalfProportional;
  config.uses_rope = TransformerLayerSchedule::all_rope(source.layer_count);
  config.qk_norm = true;
  config.value_norm = true;
  config.one_plus_rms_norm =
      source.rms_norm_weight_kind == RmsNormWeightKind::OnePlusWeight;
  config.gelu_activation = true;
  config.embedding_scale = std::sqrt(static_cast<float>(source.hidden_width));
  config.attention_scale = 1.0f;
  config.final_logit_softcap = source.final_logit_softcap;
  config.post_attention_norm_before_residual = true;
  config.pre_feedforward_norm = true;
  config.post_feedforward_norm = true;
  config.ple_vocabulary_size = source.ple_vocabulary_size;
  config.ple_width = source.ple_width;
  config.ple_enabled = source.ple_enabled;
  config.layer_output_scalar = true;
  config.layer_rope_theta.reserve(source.layer_count);
  config.layer_rotary_dimension.reserve(source.layer_count);
  config.layer_query_head_count.reserve(source.layer_count);
  config.layer_kv_head_count.reserve(source.layer_count);
  config.layer_head_dimension.reserve(source.layer_count);
  config.layer_query_projection_width.reserve(source.layer_count);
  config.layer_kv_projection_width.reserve(source.layer_count);
  config.layer_intermediate_width = source.layer_intermediate_width;
  config.layer_sliding_attention.reserve(source.layer_count);
  config.layer_sliding_window.reserve(source.layer_count);
  config.layer_value_from_key_projection.reserve(source.layer_count);
  config.layer_resolved_rope_frequencies.reserve(source.layer_count);
  config.layer_kv_storage = source.layer_kv_storage;
  for (const auto &geometry : source.layer_geometry) {
    // Package resolution gives full layers one immutable frequency table;
    // sliding layers retain their independent theta. Preserve the resolved
    // payload instead of reconstructing suppressed pairs from the head width.
    config.layer_resolved_rope_frequencies.push_back(
        !geometry.rope_inverse_frequencies.empty());
    if (!geometry.rope_inverse_frequencies.empty() &&
        config.rope_inverse_frequencies.empty()) {
      config.rope_inverse_frequencies = geometry.rope_inverse_frequencies;
      config.rope_type = "materialized";
    }
    config.layer_rope_theta.push_back(geometry.rope_theta);
    config.layer_rotary_dimension.push_back(geometry.rotary_dimension);
    config.layer_query_head_count.push_back(geometry.query_head_count);
    config.layer_kv_head_count.push_back(geometry.kv_head_count);
    config.layer_head_dimension.push_back(geometry.query_head_dimension);
    config.layer_query_projection_width.push_back(
        geometry.query_projection_width);
    config.layer_kv_projection_width.push_back(geometry.key_projection_width);
    config.layer_sliding_attention.push_back(static_cast<std::uint8_t>(
        geometry.kind == Gemma4DenseAttentionKind::Sliding));
    config.layer_sliding_window.push_back(geometry.sliding_window);
    config.layer_value_from_key_projection.push_back(static_cast<std::uint8_t>(
        geometry.value_source == Gemma4DenseValueSource::KeyProjection));
  }
  return config;
}

std::shared_ptr<const DenseTransformerExecutionModel>
adapt_gemma4_dense_for_common_execution(
    std::shared_ptr<const Gemma4DenseModelPackage> package) {
  if (!package)
    throw std::invalid_argument("dense Gemma4 execution adapter package is absent");
  const auto &source = package->config();
  auto config = common_gemma4_dense_execution_config(*package);

  std::vector<TransformerLayerParameters> layers;
  layers.reserve(source.layer_count);
  const auto &global = package->global();
  const auto projection_row_bytes = source.hidden_width * sizeof(float);
  const auto projection_layer_bytes = source.ple_width * projection_row_bytes;
  for (std::size_t index = 0; index < source.layer_count; ++index) {
    const auto &p = package->layer(index);
    const auto &kv = package->layer(source.kv_storage_layer(index));
    if (!kv.key_weight || !kv.key_norm_weight)
      throw std::invalid_argument(
          "dense Gemma4 KV owner parameters are absent");
    const auto &geometry = source.attention(index);
    auto conditioning_projection = [&] {
      if (!source.ple_enabled)
        return ModelExecutionTensorBinding{};
      const auto projection_offset =
          global.ple_model_projection.tensor().offset_bytes() +
          index * projection_layer_bytes;
      return ModelExecutionTensorBinding::parameter(TensorHandle(
          TensorDesc::f32({static_cast<std::int64_t>(source.ple_width),
                           static_cast<std::int64_t>(source.hidden_width)}),
          global.ple_model_projection.tensor().storage(), projection_offset,
          projection_layer_bytes),
          std::string(global.ple_model_projection.source_name()));
    }();
    auto value_norm_storage = TensorStorage::make_host(
        Place::local_cpu(), TensorMemoryKind::HostPageable,
        geometry.value_norm_width * sizeof(float));
    auto *value_norm_values =
        reinterpret_cast<float *>(value_norm_storage->host_ptr());
    std::fill_n(value_norm_values, geometry.value_norm_width, 1.0f);
    auto value_norm = ModelExecutionTensorBinding::generated_parameter(TensorHandle(
        TensorDesc::f32({static_cast<std::int64_t>(geometry.value_norm_width)}),
        std::move(value_norm_storage)));
    TransformerLayerParameters adapted{
        p.input_norm_weight,
        p.query_weight,
        *kv.key_weight,
        kv.value_weight ? std::optional<TransformerWeightParameter>(
                              TransformerWeightParameter(*kv.value_weight))
                        : std::nullopt,
        p.output_weight,
        p.post_attention_norm_weight,
        p.ffn_gate_weight,
        p.ffn_up_weight,
        p.ffn_down_weight,
        p.query_norm_weight,
        *kv.key_norm_weight,
        p.query_bias ? *p.query_bias : ModelExecutionTensorBinding{},
        p.key_bias ? *p.key_bias : ModelExecutionTensorBinding{},
        p.value_bias ? *p.value_bias : ModelExecutionTensorBinding{},
        p.output_bias ? *p.output_bias : ModelExecutionTensorBinding{},
        p.pre_ffn_norm_weight,
        p.post_ffn_norm_weight,
        p.ple_gate_weight,
        p.ple_projection_weight,
        p.post_ple_norm_weight,
        p.layer_scalar,
        p.ffn_gate_bias ? *p.ffn_gate_bias : ModelExecutionTensorBinding{},
        p.ffn_up_bias ? *p.ffn_up_bias : ModelExecutionTensorBinding{},
        p.ffn_down_bias ? *p.ffn_down_bias : ModelExecutionTensorBinding{},
        std::move(conditioning_projection),
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        std::move(value_norm)};
    layers.push_back(std::move(adapted));
  }
  return std::make_shared<const DenseTransformerExecutionModel>(
      package->identity().model_instance, std::move(config),
      TransformerGlobalParameters{
          global.token_embedding, global.final_norm_weight, global.lm_head,
          global.ple_token_embedding, global.ple_model_projection,
          global.ple_projection_norm},
      std::move(layers), std::shared_ptr<const PackedGgufModelPackage>{},
      std::shared_ptr<const void>(package, package.get()),
      std::shared_ptr<const TransformerPackedExpertAuthority>{},
      package->activation_storage());
}

} // namespace vulformer
