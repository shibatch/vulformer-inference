#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"

#include "model/hf/hf_config_utils.hpp"
#include "model/hf/hf_model.hpp"
#include "model/rotary/power_frequencies.hpp"
#include "model_utils.hpp"

#include <algorithm>
#include <filesystem>
#include <cmath>
#include <stdexcept>

namespace vulformer {
namespace {

std::size_t positive(const nlohmann::json &source, const char *key) {
  const auto number = checked::try_narrow<std::size_t>(
      hf_config_get_required<std::int64_t>(source, key));
  if (!number || number.value() == 0)
    throw std::invalid_argument(std::string("Invalid Qwen 4 field ") + key);
  return number.value();
}

Qwen4ResidualMixParameters load_mix(HFModel &source, const std::string &prefix,
                                    std::size_t hidden, std::size_t streams,
                                    std::size_t rank, bool inject) {
  const auto wide = to_int64_checked(checked_mul(hidden, streams));
  const auto low_rank = to_int64_checked(rank);
  Qwen4ResidualMixParameters result{
      load_transformer_hf_parameter(source, prefix + "hc_norm.weight", {wide}),
      load_transformer_hf_weight(source, prefix + "input_mix_weight_down.weight",
                                 {low_rank, wide}),
      load_transformer_hf_weight(source, prefix + "input_mix_weight_up.weight",
                                 {wide, low_rank}),
      std::nullopt, RmsNormWeightKind::OnePlusWeight};
  if (inject)
    result.injection.emplace(load_transformer_hf_weight(
        source, prefix + "block_inject_weight.weight", {to_int64_checked(streams), wide}));
  return result;
}

Qwen4MoeLayerPackage load_layer(HFModel &source, const nlohmann::json &text,
                               const TransformerExecutionConfig &config,
                               const std::string &prefix, std::size_t streams,
                               std::size_t rank, bool recurrent) {
  const auto hidden = to_int64_checked(config.hidden_width);
  const auto query_elements = checked_mul(config.query_head_count, config.head_dimension);
  const auto projection_width = to_int64_checked(query_elements);
  const auto gated_projection_width = to_int64_checked(checked_mul(std::size_t{2}, query_elements));
  const auto kv_width = to_int64_checked(checked_mul(config.kv_head_count, config.head_dimension));
  const auto head_dimension = to_int64_checked(config.head_dimension);
  const auto shared = to_int64_checked(config.dense_intermediate_width);
  const auto weight = [&](const std::string &name, std::int64_t rows, std::int64_t columns) {
    return load_transformer_hf_weight(source, prefix + name, {rows, columns});
  };
  const auto param = [&](const std::string &name, std::vector<std::int64_t> extent) {
    return load_transformer_hf_parameter(source, prefix + name, extent);
  };
  const auto empty = ModelExecutionTensorBinding{};
  std::optional<TransformerGatedDeltaLayerParameters> delta;
  std::optional<Qwen4IndexerParameters> indexer;
  if (recurrent) {
    const auto &g = *config.gated_delta;
    const auto channels = to_int64_checked(g.convolution_width());
    const auto heads = to_int64_checked(g.value_heads());
    delta.emplace(TransformerGatedDeltaLayerParameters{
        weight("linear_attn.in_proj_qkv.weight", channels, hidden),
        weight("linear_attn.in_proj_b.weight", heads, hidden),
        param("linear_attn.conv1d.weight", {channels, 1, to_int64_checked(g.convolution_kernel())}),
        param("linear_attn.A_log", {heads}), param("linear_attn.dt_bias", {heads}),
        param("linear_attn.norm.weight", {to_int64_checked(g.value_dim())}),
        weight("linear_attn.in_proj_z.weight", to_int64_checked(g.value_width()), hidden),
        weight("linear_attn.in_proj_a.weight", heads, hidden)});
  } else {
    const auto heads = positive(text, "indexer_n_heads");
    const auto width = positive(text, "indexer_head_dim");
    const auto group = positive(text, "indexer_compress_ratio");
    const auto budget = positive(text, "indexer_budget");
    if (budget % group != 0 || positive(text, "indexer_kv_heads") != 1 ||
        config.rotary_dimension > width)
      throw std::invalid_argument("Unsupported Qwen 4 indexer geometry");
    indexer.emplace(Qwen4IndexerParameters{
        heads, width, group, budget,
        weight("self_attn.indexer.index_qk_proj.weight",
               to_int64_checked(checked_mul(checked_add(heads, std::size_t{1}), width)), hidden),
        std::nullopt,
        param("self_attn.indexer.q_layernorm.weight", {to_int64_checked(width)}),
        param("self_attn.indexer.k_layernorm.weight", {to_int64_checked(width)}),
        RmsNormWeightKind::OnePlusWeight});
  }
  auto shared_gate = param("mlp.shared_expert_gate.weight", {1, hidden});
  const auto scalar_desc = TensorDesc::f32({hidden});
  TransformerLayerParameters ordinary{
      .query_weight = recurrent ? TransformerWeightParameter(empty)
                                : weight("self_attn.q_proj.weight", gated_projection_width, hidden),
      .key_weight = recurrent ? TransformerWeightParameter(empty)
                              : weight("self_attn.k_proj.weight", kv_width, hidden),
      .value_weight = recurrent ? std::nullopt
                                : std::optional(weight("self_attn.v_proj.weight", kv_width, hidden)),
      .output_weight = recurrent
          ? weight("linear_attn.out_proj.weight", hidden,
                   to_int64_checked(config.gated_delta->value_width()))
          : weight("self_attn.o_proj.weight", hidden, projection_width),
      .gate_weight = weight("mlp.shared_expert.gate_proj.weight", shared, hidden),
      .up_weight = weight("mlp.shared_expert.up_proj.weight", shared, hidden),
      .down_weight = weight("mlp.shared_expert.down_proj.weight", hidden, shared),
      .query_norm_weight = recurrent ? empty : param("self_attn.q_norm.weight", {head_dimension}),
      .key_norm_weight = recurrent ? empty : param("self_attn.k_norm.weight", {head_dimension}),
      .router_weight = param("mlp.gate.weight", {to_int64_checked(config.expert_count), hidden}),
      .shared_expert_gate_weight = ModelExecutionTensorBinding::parameter(TensorHandle(
          scalar_desc, shared_gate.tensor().storage(), shared_gate.tensor().offset_bytes(),
          scalar_desc.byte_size), std::string(shared_gate.source_name())),
      .gated_delta = std::move(delta)};
  return {std::move(ordinary), load_transformer_hf_routed_experts(
              source, prefix + "mlp.experts.", config.expert_count, config.hidden_width,
              config.intermediate_width),
          load_mix(source, prefix + "attn_hyper_connection.", config.hidden_width,
                   streams, rank, true),
          load_mix(source, prefix + "mlp_hyper_connection.", config.hidden_width,
                   streams, rank, true),
          std::move(indexer), std::nullopt};
}

Qwen4MoePlePackage load_ple(HFModel &source, const nlohmann::json &text,
                           const std::string &prefix, std::size_t layer,
                           std::size_t hidden_width, std::size_t streams) {
  auto embedding = Qwen4PleEmbedding::from_hf(source, layer);
  const auto inputs = to_int64_checked(embedding.width());
  const auto hidden = to_int64_checked(hidden_width);
  const auto full = to_int64_checked(checked_mul(hidden_width, streams));
  const auto kernel = to_int64_checked(positive(text, "ple_conv_kernel_size"));
  const auto norm = [&](const std::string &key) {
    return load_transformer_hf_parameter(source, prefix + key, {full});
  };
  const auto convolution = load_transformer_hf_parameter(
      source, prefix + "conv1d.weight", {full, 1, kernel});
  const auto shape = TensorDesc::f32({full, kernel});
  return {std::move(embedding),
          {load_transformer_hf_weight(source, prefix + "key_proj.weight", {full, inputs}),
           load_transformer_hf_weight(source, prefix + "value_proj.weight", {hidden, inputs}),
           norm("norm_key.weight"), norm("norm_query.weight"), norm("norm_conv.weight"),
           ModelExecutionTensorBinding::parameter(TensorHandle(
               shape, convolution.tensor().storage(), convolution.tensor().offset_bytes(),
               shape.byte_size), std::string(convolution.source_name())),
           RmsNormWeightKind::OnePlusWeight},
          positive(text, "ngram_size")};
}

TransformerExecutionConfig resolve(const nlohmann::json &text,
                                    const nlohmann::json &head_owner) {
  TransformerExecutionConfig conf;
  conf.vocabulary_size = positive(text, "vocab_size");
  conf.hidden_width = positive(text, "hidden_size");
  conf.layer_count = positive(text, "num_hidden_layers");
  conf.maximum_sequence_length = positive(text, "max_position_embeddings");
  conf.query_head_count = positive(text, "num_attention_heads");
  conf.kv_head_count = positive(text, "num_key_value_heads");
  conf.head_dimension = positive(text, "head_dim");
  conf.expert_count = positive(text, "num_experts");
  conf.active_expert_count = positive(text, "num_experts_per_tok");
  conf.intermediate_width = positive(text, "moe_intermediate_size");
  conf.dense_intermediate_width = positive(text, "shared_expert_intermediate_size");
  conf.rms_norm_epsilon = hf_config_get_required<float>(text, "rms_norm_eps");
  conf.tied_embeddings = hf_config_get_opt<bool>(head_owner, "tie_word_embeddings", false);
  conf.activation = hf_config_get_opt<std::string>(text, "hidden_act", "silu");
  if (conf.activation != "silu" || hf_config_get_opt<bool>(text, "attention_bias", false) ||
      conf.active_expert_count > conf.expert_count ||
      conf.query_head_count % conf.kv_head_count != 0 ||
      !std::isfinite(conf.rms_norm_epsilon) || conf.rms_norm_epsilon <= 0.0F)
    throw std::invalid_argument("Unsupported Qwen 4 MoE backbone configuration");
  conf.shared_expert_gate = true;
  conf.normalize_topk_probabilities = hf_config_get_opt<bool>(text, "norm_topk_prob", true);
  conf.feed_forward_composition = TransformerFeedForwardComposition::DenseAndRoutedExperts;
  conf.qk_norm = true;
  conf.attention_query_gate = true;
  conf.one_plus_rms_norm = true;
  conf.split_half_rope = true;
  const auto &rope = text.at("rope_parameters");
  conf.rope_theta = hf_config_get_required<float>(rope, "rope_theta");
  const auto factor = hf_config_get_required<double>(rope, "partial_rotary_factor");
  if (hf_config_get_opt<std::string>(rope, "rope_type", "default") != "default" ||
      !std::isfinite(factor) || factor <= 0 || factor > 1 ||
      !std::isfinite(conf.rope_theta) || conf.rope_theta <= 0.0F)
    throw std::invalid_argument("Unsupported Qwen 4 text rotary configuration");
  conf.rotary_dimension = static_cast<std::size_t>(conf.head_dimension * factor);
  if (conf.rotary_dimension == 0 || conf.rotary_dimension % 2 != 0)
    throw std::invalid_argument("Invalid Qwen 4 rotary width");
  conf.rotary_split_half_span = conf.rotary_dimension;
  conf.rope_inverse_frequencies = resolve_reciprocal_power_frequencies_float32(
      conf.rope_theta, conf.rotary_dimension);
  conf.rope_type = "materialized";
  conf.rope_scaling_factor = 1.0F;
  const auto &types = text.at("layer_types");
  if (!types.is_array() || types.size() != conf.layer_count)
    throw std::invalid_argument("Invalid Qwen 4 layer schedule");
  std::vector<std::uint8_t> rotate;
  for (const auto &type : types) {
    const bool linear = type == "linear_attention";
    if (!linear && type != "full_attention" && type != "indexed_attention")
      throw std::invalid_argument("Unknown Qwen 4 attention type");
    conf.layer_attention.push_back(linear ? TransformerAttentionKind::GatedDelta
                                          : TransformerAttentionKind::PagedSoftmax);
    rotate.push_back(!linear);
  }
  conf.uses_rope = TransformerLayerSchedule::from_binary_values(std::move(rotate), conf.layer_count);
  if (std::ranges::find(conf.layer_attention, TransformerAttentionKind::GatedDelta) !=
      conf.layer_attention.end()) {
    const auto gate = hf_config_get_opt<std::string>(text, "output_gate_type", "sigmoid");
    if (gate != "sigmoid" && gate != "silu")
      throw std::invalid_argument("Unknown Qwen 4 recurrent output gate");
    conf.gated_delta.emplace(
        positive(text, "linear_num_key_heads"), positive(text, "linear_num_value_heads"),
        positive(text, "linear_key_head_dim"), positive(text, "linear_value_head_dim"),
        positive(text, "linear_conv_kernel_dim"), GatedDeltaHeadOrder::GroupedByKey,
        gate == "sigmoid" ? GatedDeltaOutputGate::Sigmoid : GatedDeltaOutputGate::Silu);
  }
  return conf;
}

} // namespace

Qwen4MoeModelPackage load_qwen4_moe_hf_model_package(const std::string &directory) {
  HFModel source;
  if (!source.load_config(directory) || !source.load_tensor_metadata(directory))
    throw std::invalid_argument("Cannot read Qwen 4 Hugging Face package");
  const auto &outer = source.get_config();
  const auto type = hf_config_get_required<std::string>(outer, "model_type");
  const bool wrapped = type == "qwen4_moe";
  if (!wrapped && type != "qwen4_moe_text")
    throw std::invalid_argument("Expected Qwen 4 MoE text weights");
  const auto &text = wrapped ? outer.at("text_config") : outer;
  auto config = resolve(text, outer);
  const auto streams = positive(text, "hc_count");
  const auto rank = positive(text, "hc_lowrank");
  const std::string root = wrapped ? "model.language_model." : "model.";
  const auto vocab = to_int64_checked(config.vocabulary_size);
  const auto hidden = to_int64_checked(config.hidden_width);
  auto embedding = load_transformer_hf_weight(source, root + "embed_tokens.weight", {vocab, hidden});
  auto head = config.tied_embeddings ? embedding
                                     : load_transformer_hf_weight(source, "lm_head.weight", {vocab, hidden});
  auto head_mix = load_mix(source, root + "hyper_connection_mixer.", config.hidden_width,
                           streams, rank, false);
  std::vector<Qwen4MoeLayerPackage> layers;
  const auto ple_layers = hf_config_get_opt_array(text, "ple_layer_ids")
                              .value_or(nlohmann::json::array());
  for (const auto &layer : ple_layers)
    if (!layer.is_number_integer() || layer < 1 || layer > config.layer_count)
      throw std::invalid_argument("Invalid Qwen 4 PLE layer number");
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    const auto prefix = root + "layers." + std::to_string(layer) + ".";
    const auto recurrent = config.attention_kind(layer) == TransformerAttentionKind::GatedDelta;
    layers.push_back(load_layer(source, text, config, prefix, streams, rank, recurrent));
    if (std::find(ple_layers.begin(), ple_layers.end(), layer + 1) != ple_layers.end())
      layers.back().ple.emplace(load_ple(source, text, prefix + "ple.", layer,
                                        config.hidden_width, streams));
  }
  std::optional<Qwen4MoeMtpPackage> mtp;
  const auto draft = hf_config_get_opt_object(text, "mtp").value_or(nlohmann::json::object());
  const auto draft_layers = hf_config_get_opt<std::int64_t>(
      draft, "num_hidden_layers", hf_config_get_opt<std::int64_t>(text, "mtp_num_hidden_layers", 0));
  if (draft_layers != 0) {
    if (draft_layers != 1 || hf_config_get_opt<bool>(text, "mtp_use_dedicated_embeddings", false))
      throw std::invalid_argument("Unsupported Qwen 4 MTP checkpoint layout");
    const auto wide = to_int64_checked(checked_mul(config.hidden_width, streams));
    const auto theta = hf_config_get_opt<float>(draft, "rope_theta", config.rope_theta);
    if (!std::isfinite(theta) || theta <= 0.0F)
      throw std::invalid_argument("Invalid Qwen 4 MTP rotary base");
    mtp.emplace(Qwen4MoeMtpPackage{
        {load_transformer_hf_parameter(source, "mtp.pre_fc_norm_embedding.weight", {hidden}),
         load_transformer_hf_parameter(source, "mtp.pre_fc_norm_hidden.weight", {wide}),
         Qwen4SplitMtpProjection{
             load_transformer_hf_weight(source, "mtp.fc_embedding.weight", {hidden, hidden}),
             load_transformer_hf_weight(source, "mtp.fc_hidden.weight", {hidden, hidden})},
         RmsNormWeightKind::OnePlusWeight},
        load_layer(source, text, config, "mtp.layers.0.", streams, rank, false),
        load_mix(source, "mtp.hyper_connection_mixer.", config.hidden_width, streams, rank, false),
        theta});
  }
  return {std::move(config), streams, rank, std::move(embedding), std::move(head),
          std::move(head_mix), std::move(layers), std::move(mtp), source.loaded_source_identity(),
          std::filesystem::path(directory).lexically_normal().filename().string()};
}

std::shared_ptr<const DenseTransformerExecutionModel>
prepare_qwen4_moe_execution_model(ModelInstanceAuthority model_instance,
                                  Qwen4MoeModelPackage package) {
  if (!package.streams)
    throw std::invalid_argument("Qwen 4 requires parallel residual streams");
  auto source = std::make_shared<Qwen4MoeModelPackage>(std::move(package));
  auto config = source->transformer;
  config.parallel_residual_streams = source->streams;
  TransformerGlobalParameters global{source->token_embedding, {}, source->lm_head};
  std::vector<TransformerLayerParameters> layers;
  std::vector<TransformerRetainedExpertAuthority::Layer> experts;
  layers.reserve(source->layers.size());
  experts.reserve(source->layers.size());
  for (const auto &layer : source->layers) {
    layers.push_back(layer.transformer);
    experts.push_back(layer.experts);
  }
  return std::make_shared<DenseTransformerExecutionModel>(
      model_instance, std::move(config), std::move(global), std::move(layers),
      nullptr, nullptr,
      std::make_shared<TransformerRetainedExpertAuthority>(std::move(experts)),
      ActivationStorageMode::Float32, std::move(source));
}

std::shared_ptr<const DenseTransformerExecutionModel>
prepare_qwen4_mtp_execution_model(const DenseTransformerExecutionModel &target) {
  const auto *source = target.qwen4();
  if (!source || !source->mtp || source->draft_input)
    throw std::invalid_argument("Qwen 4 target has no native MTP layer");
  const auto &draft = *source->mtp;
  auto config = source->transformer;
  config.layer_count = 1;
  config.layer_attention = {TransformerAttentionKind::PagedSoftmax};
  config.gated_delta.reset();
  config.uses_rope = TransformerLayerSchedule::all_rope(1);
  config.rope_theta = draft.rope_theta;
  config.rope_inverse_frequencies = resolve_reciprocal_power_frequencies_float32(
      draft.rope_theta, config.rotary_dimension);
  return prepare_qwen4_moe_execution_model(issue_model_instance_authority(),
      {std::move(config), source->streams, source->mix_rank,
       source->token_embedding, source->lm_head, draft.head_mix, {draft.layer},
       std::nullopt, source->source_identity, source->model_id, draft.input});
}

} // namespace vulformer
