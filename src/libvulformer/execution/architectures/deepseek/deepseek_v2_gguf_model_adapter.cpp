#include "execution/architectures/deepseek/deepseek_v2_model_package.hpp"

#include "execution/cpu_provider/gguf_weight_parameter_adapter.hpp"
#include "gguf_model.hpp"
#include "model/gguf/gguf_tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace vulformer {
namespace {

// Translate source-declared numerical policy, never source identity.
// Unsupported projection/router semantics fail before any native package is
// published.
DeepSeekV2ResolvedConfig
resolve_gguf_config(const PackedGgufModelConfigSnapshot &source) {
  if (source.architecture != "deepseek2" || !source.mla)
    throw DeepSeekV2Invalid("DeepSeek V2 GGUF MLA source is missing");
  const auto &mla = *source.mla;
  if (std::any_of(mla.layer_split_kv_b.begin(), mla.layer_split_kv_b.end(),
                  [](auto split) { return split != 0; }))
    throw DeepSeekV2Unsupported("DeepSeek GGUF split KV expansion is pending");
  if (source.leading_dense_layer_count < source.layer_count &&
      !source.shared_expert_feed_forward_length)
    throw DeepSeekV2Unsupported(
        "DeepSeek GGUF routed-only FFN composition is pending");
  // GGUF's default DeepSeek2 gate is softmax. Sigmoid/group-limited routing
  // requires its own semantic plan, not a decoder or format-specific kernel.
  if (source.expert_gating_function > 1)
    throw DeepSeekV2Unsupported(
        "DeepSeek GGUF non-softmax expert routing is pending");
  DeepSeekV2ResolvedConfig c;
  c.vocabulary_size = source.vocabulary_size;
  c.tokenizer_size = source.vocabulary_size;
  c.hidden_width = source.embedding_length;
  c.layer_count = source.layer_count;
  c.maximum_sequence_length = source.context_length;
  c.query_head_count = source.head_count;
  c.kv_head_count = source.kv_head_count;
  c.query_key_nonrotary_width = mla.key_nonrotary_width;
  c.query_key_rotary_width = mla.rotary_width;
  c.value_head_width = mla.value_head_width;
  c.kv_low_rank_width = mla.kv_low_rank_width;
  c.query_low_rank_width = mla.query_low_rank_width;
  c.rms_norm_epsilon = source.rms_norm_epsilon;
  c.dense_intermediate_width = source.feed_forward_length;
  c.first_moe_layer = source.leading_dense_layer_count;
  c.routed_expert_count = source.expert_count;
  c.selected_expert_count = source.active_expert_count;
  c.routed_expert_intermediate_width = source.expert_feed_forward_length;
  c.shared_expert_count = source.shared_expert_count;
  c.shared_expert_intermediate_width = source.shared_expert_feed_forward_length;
  c.routed_scaling_factor = source.routed_scaling_factor;
  c.normalize_selected_probabilities = source.normalize_topk_probabilities;
  c.tied_embeddings = source.tied_embeddings;
  c.rope.theta = source.rope_frequency_base;
  c.rope.attention_factor = source.rope_attention_factor;
  c.rope.split_half = source.split_half_rope;
  if (source.rope_type == "yarn") {
    c.rope.inverse_frequencies = source.rope_inverse_frequencies;
    // DeepSeek's nonzero all-dimension coefficient cancels the standard
    // rotary magnitude gain, while the independent score scale retains it.
    if (source.rope_yarn_log_multiplier == 0.0f)
      c.rope.attention_factor *=
          1.0f + 0.1f * std::log(source.rope_scaling_factor);
    const float scale_magnitude =
        c.rope.attention_factor *
        (1.0f + source.rope_yarn_log_multiplier *
                    std::log(source.rope_scaling_factor));
    c.attention_scale = scale_magnitude * scale_magnitude /
                        std::sqrt(static_cast<float>(mla.key_nonrotary_width +
                                                     mla.rotary_width));
  } else {
    c.rope.inverse_frequencies = source.rope_inverse_frequencies;
    if (c.rope.inverse_frequencies.empty()) {
      c.rope.inverse_frequencies.resize(mla.rotary_width / 2);
      for (std::size_t pair = 0; pair < c.rope.inverse_frequencies.size();
           ++pair)
        c.rope.inverse_frequencies[pair] =
            std::pow(c.rope.theta, -static_cast<float>(2 * pair) /
                                       static_cast<float>(mla.rotary_width)) /
            source.rope_scaling_factor;
    }
    c.attention_scale = 1.0f / std::sqrt(static_cast<float>(
                                   mla.key_nonrotary_width + mla.rotary_width));
  }
  if (!std::isfinite(c.rope.attention_factor) ||
      !std::isfinite(*c.attention_scale) ||
      std::any_of(
          c.rope.inverse_frequencies.begin(), c.rope.inverse_frequencies.end(),
          [](float value) { return !std::isfinite(value) || value <= 0.0f; }))
    throw DeepSeekV2Invalid(
        "DeepSeek GGUF resolved rotary policy is not finite");
  return c;
}

} // namespace

// Retain one canonical source and bind its matrix/expert views through the
// common representation adapter. Only small normalization parameters are F32
// views; constructing this CPU package does not materialize packed model
// weights.
DeepSeekV2ProductionAssets
load_deepseek_v2_gguf_production_assets(const std::string &path) {
  auto source = load_packed_gguf_model_package(path);
  auto config = resolve_gguf_config(source->model_config());
  source =
      with_packed_gguf_execution_capabilities(std::move(source), true, false);
  const auto weight = [&](const std::string &name, PackedGgufTensorRole role) {
    return make_transformer_packed_gguf_weight_parameter(
        source, source->tensor(name), role);
  };
  const auto parameter = [&](const std::string &name) {
    return make_transformer_retained_gguf_parameter(source,
                                                    source->tensor(name));
  };
  auto embedding =
      weight("token_embd.weight", PackedGgufTensorRole::TokenEmbedding);
  DeepSeekV2GlobalParameters global{
      embedding, parameter("output_norm.weight"),
      config.tied_embeddings
          ? embedding
          : weight("output.weight", PackedGgufTensorRole::OutputProjection)};
  std::vector<DeepSeekV2LayerParameters> layers;
  layers.reserve(config.layer_count);
  for (std::size_t index = 0; index < config.layer_count; ++index) {
    const auto prefix = "blk." + std::to_string(index) + ".";
    const auto mlp = [&](const std::string &suffix) {
      return DeepSeekV2MlpParameters{
          weight(prefix + "ffn_gate" + suffix + ".weight",
                 PackedGgufTensorRole::FfnProjection),
          weight(prefix + "ffn_up" + suffix + ".weight",
                 PackedGgufTensorRole::FfnProjection),
          weight(prefix + "ffn_down" + suffix + ".weight",
                 PackedGgufTensorRole::FfnProjection)};
    };
    DeepSeekV2LayerParameters layer{
        .kind = index < config.first_moe_layer ? DeepSeekV2LayerKind::Dense
                                               : DeepSeekV2LayerKind::Moe,
        .input_norm_weight = parameter(prefix + "attn_norm.weight"),
        .attention = {weight(prefix + (config.query_low_rank_width
                                           ? "attn_q_b.weight"
                                           : "attn_q.weight"),
                             PackedGgufTensorRole::AttentionProjection),
                      weight(prefix + "attn_kv_a_mqa.weight",
                             PackedGgufTensorRole::AttentionProjection),
                      parameter(prefix + "attn_kv_a_norm.weight"),
                      weight(prefix + "attn_kv_b.weight",
                             PackedGgufTensorRole::AttentionProjection),
                      weight(prefix + "attn_output.weight",
                             PackedGgufTensorRole::AttentionProjection),
                      config.query_low_rank_width
                          ? std::optional<TransformerWeightParameter>{weight(
                                prefix + "attn_q_a.weight",
                                PackedGgufTensorRole::AttentionProjection)}
                          : std::nullopt,
                      config.query_low_rank_width
                          ? parameter(prefix + "attn_q_a_norm.weight")
                          : ModelExecutionTensorBinding{}},
        .post_attention_norm_weight = parameter(prefix + "ffn_norm.weight")};
    if (layer.kind == DeepSeekV2LayerKind::Dense) {
      layer.dense_mlp.emplace(mlp(""));
    } else {
      DeepSeekV2MoeParameters moe{weight(prefix + "ffn_gate_inp.weight",
                                         PackedGgufTensorRole::FfnProjection),
                                  {},
                                  mlp("_shexp")};
      const auto &gate = source->tensor(prefix + "ffn_gate_exps.weight");
      const auto &up = source->tensor(prefix + "ffn_up_exps.weight");
      const auto &down = source->tensor(prefix + "ffn_down_exps.weight");
      moe.routed_experts.reserve(config.routed_expert_count);
      for (std::size_t expert = 0; expert < config.routed_expert_count;
           ++expert)
        moe.routed_experts.push_back(
            {make_transformer_gguf_expert_weight_parameter(source, gate,
                                                           gate.role, expert),
             make_transformer_gguf_expert_weight_parameter(source, up, up.role,
                                                           expert),
             make_transformer_gguf_expert_weight_parameter(source, down,
                                                           down.role, expert)});
      layer.moe.emplace(std::move(moe));
    }
    layers.push_back(std::move(layer));
  }
  GGUFModel reader;
  reader.load(source->storage_view(), source->capability().source_identity);
  auto tokenizer = std::make_shared<GGUFTokenizer>(
      reader, GGUFTokenizer::Admission::ExactProduction);
  const auto vocabulary = tokenizer->get_vocab_size();
  const auto eos = tokenizer->get_eos_id();
  if (vocabulary <= 0 ||
      static_cast<std::size_t>(vocabulary) != config.vocabulary_size ||
      eos < 0 || eos >= vocabulary || !tokenizer->is_eos(eos))
    throw DeepSeekV2Invalid("invalid DeepSeek V2 GGUF tokenizer authority");
  const auto source_identity = source->capability().source_identity;
  DeepSeekV2ModelIdentity identity{source->capability().model_id,
                                   {source_identity, source_identity},
                                   issue_model_instance_authority()};
  auto model =
      std::shared_ptr<const DeepSeekV2ModelPackage>(new DeepSeekV2ModelPackage(
          std::move(identity), std::move(config), std::move(global),
          std::move(layers), tokenizer, ActivationStorageMode::Float32,
          source));
  return {std::move(model),
          std::move(tokenizer),
          {source_identity, source_identity}};
}

} // namespace vulformer
