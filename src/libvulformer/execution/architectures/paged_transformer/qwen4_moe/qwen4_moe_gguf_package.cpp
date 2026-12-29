#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"

#include "execution/cpu_provider/gguf_weight_parameter_adapter.hpp"
#include "format/gguf/gguf_document_set.hpp"
#include "model/gguf/packed_gguf_model_package.hpp"
#include "model/rotary/power_frequencies.hpp"
#include "model_utils.hpp"

#include <algorithm>
#include <filesystem>
#include <cmath>
#include <stdexcept>

namespace vulformer {
namespace {

using Role = PackedGgufTensorRole;
using Requirement = PackedGgufTensorRequirement;
using Metadata = gguf::Document::MetadataValue;

struct Qwen4GgufLayout {
  TransformerExecutionConfig config;
  std::size_t streams, rank, indexer_heads, indexer_width, budget;
  std::vector<std::size_t> indexer_groups;
  std::optional<std::size_t> ple_layer;
  std::size_t ple_width = 0, ple_kernel = 0, ple_dilation = 0;
  bool mtp;
};

std::size_t positive(const gguf::Document &source, const std::string &name) {
  const auto value = checked::try_narrow<std::size_t>(source.get_int("qwen4exp." + name, 0));
  if (!value || value.value() == 0)
    throw std::invalid_argument("Invalid Qwen 4 GGUF metadata " + name);
  return value.value();
}

template <class T> T array_integer(const Metadata &value) {
  return std::visit([](const auto &entry) -> T {
    using Entry = std::decay_t<decltype(entry)>;
    if constexpr (std::is_integral_v<Entry> && !std::is_same_v<Entry, bool>) {
      if (const auto converted = checked::try_narrow<T>(entry))
        return converted.value();
    }
    throw std::invalid_argument("Invalid Qwen 4 GGUF metadata array");
  }, value.value);
}

Qwen4GgufLayout resolve(const gguf::DocumentSet &files) {
  const auto &source = files.primary();
  const auto *type = source.get_metadata_value<std::string>("general.architecture");
  if (!type || *type != "qwen4exp")
    throw std::invalid_argument("Expected Qwen 4 GGUF text weights");
  Qwen4GgufLayout layout{};
  auto &config = layout.config;
  const auto value = [&](const char *name) { return positive(source, name); };
  const auto vocab = files.find_tensor("token_embd.weight");
  if (!vocab || vocab->info.dims.size() != 2 || vocab->info.dims[1] == 0)
    throw std::invalid_argument("Invalid Qwen 4 GGUF embedding matrix");
  config.vocabulary_size = vocab->info.dims[1];
  config.hidden_width = value("embedding_length");
  const auto all_layers = value("block_count");
  const auto mtp = source.get_int("qwen4exp.nextn_predict_layers", 0);
  if (mtp < 0 || mtp > 1 || all_layers <= static_cast<std::size_t>(mtp))
    throw std::invalid_argument("Unsupported Qwen 4 GGUF predictor count");
  layout.mtp = mtp != 0;
  config.layer_count = all_layers - mtp;
  config.maximum_sequence_length = value("context_length");
  config.query_head_count = value("attention.head_count");
  config.kv_head_count = value("attention.head_count_kv");
  config.head_dimension = value("attention.key_length");
  config.rotary_dimension = value("rope.dimension_count");
  config.rotary_split_half_span = config.rotary_dimension;
  config.rope_theta = source.get_float("qwen4exp.rope.freq_base", 0.0F);
  config.rms_norm_epsilon = source.get_float("qwen4exp.attention.layer_norm_rms_epsilon", 0.0F);
  config.expert_count = value("expert_count");
  config.active_expert_count = value("expert_used_count");
  config.intermediate_width = value("expert_feed_forward_length");
  config.dense_intermediate_width = value("expert_shared_feed_forward_length");
  layout.streams = value("hyper_connection.count");
  layout.rank = value("hyper_connection.low_rank");
  layout.indexer_heads = value("attention.indexer.head_count");
  layout.indexer_width = value("attention.indexer.key_length");
  layout.budget = value("attention.indexer.top_k");
  if (config.query_head_count % config.kv_head_count != 0 ||
      config.head_dimension != value("attention.value_length") ||
      config.rotary_dimension % 2 != 0 || config.rotary_dimension > config.head_dimension ||
      config.rotary_dimension > layout.indexer_width ||
      config.active_expert_count > config.expert_count ||
      !std::isfinite(config.rope_theta) || config.rope_theta <= 0.0F ||
      !std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0.0F)
    throw std::invalid_argument("Unsupported Qwen 4 GGUF attention geometry");
  config.activation = "silu";
  config.split_half_rope = true;
  config.qk_norm = true;
  config.attention_query_gate = true;
  config.shared_expert_gate = true;
  config.tied_embeddings = !files.find_tensor("output.weight");
  config.feed_forward_composition = TransformerFeedForwardComposition::DenseAndRoutedExperts;
  config.rope_inverse_frequencies = resolve_reciprocal_power_frequencies_float32(
      config.rope_theta, config.rotary_dimension);
  config.rope_scaling_factor = 1.0F;
  config.rope_type = "materialized";
  const auto *recurrent = source.get_metadata_value<std::vector<Metadata>>(
      "qwen4exp.attention.recurrent_layers");
  const auto *ratios = source.get_metadata_value<std::vector<Metadata>>(
      "qwen4exp.attention.compress_ratios");
  if (!recurrent || recurrent->size() != all_layers || !ratios || ratios->size() != all_layers)
    throw std::invalid_argument("Qwen 4 GGUF schedules do not cover the checkpoint");
  std::vector<std::uint8_t> rope;
  for (std::size_t layer = 0; layer < all_layers; ++layer) {
    const auto *linear = std::get_if<bool>(&recurrent->at(layer).value);
    const auto ratio = array_integer<std::size_t>(ratios->at(layer));
    if (!linear || (*linear && (ratio != 0 || layer >= config.layer_count)) ||
        (!*linear && (ratio == 0 || layout.budget % ratio != 0)))
      throw std::invalid_argument("Invalid Qwen 4 GGUF layer compression schedule");
    layout.indexer_groups.push_back(ratio);
    if (layer < config.layer_count) {
      config.layer_attention.push_back(*linear ? TransformerAttentionKind::GatedDelta
                                                : TransformerAttentionKind::PagedSoftmax);
      rope.push_back(!*linear);
    }
  }
  config.uses_rope = TransformerLayerSchedule::from_binary_values(std::move(rope), config.layer_count);
  if (std::ranges::find(config.layer_attention, TransformerAttentionKind::GatedDelta) !=
      config.layer_attention.end()) {
    const auto width = value("ssm.state_size");
    const auto heads = value("ssm.time_step_rank");
    if (checked_mul(width, heads) != value("ssm.inner_size"))
      throw std::invalid_argument("Qwen 4 GGUF recurrent widths disagree");
    config.gated_delta.emplace(value("ssm.group_count"), heads, width, width,
                               value("ssm.conv_kernel"), GatedDeltaHeadOrder::TiledAcrossKeys,
                               GatedDeltaOutputGate::Sigmoid);
  }
  const auto *ple = source.get_metadata_value<std::vector<Metadata>>("qwen4exp.ple.layers");
  if (ple && !ple->empty()) {
    const auto layer = array_integer<std::size_t>(ple->front());
    if (ple->size() != 1 || layer >= config.layer_count)
      throw std::invalid_argument("Unsupported Qwen 4 GGUF PLE layer inventory");
    layout.ple_layer = layer;
    layout.ple_kernel = value("ple.conv_kernel");
    layout.ple_dilation = value("ple.ngram_size");
    if (layout.ple_dilation < 2)
      throw std::invalid_argument("Invalid Qwen 4 GGUF PLE n-gram order");
    layout.ple_width = checked_mul(
        checked_mul(layout.ple_dilation - 1, value("ple.heads_per_ngram")),
        value("embedding_length_per_layer_input"));
  }
  return layout;
}

struct LayerLayout {
  bool joined_attention_mix;
  bool joined_feed_forward_mix;
  bool joined_recurrent_input;
  bool joined_recurrent_gates;
  bool vector_shared_gate;
};

std::string layer_prefix(std::size_t layer) {
  return "blk." + std::to_string(layer) + ".";
}

void declare_mix(std::vector<Requirement> &required, const std::string &prefix,
                 std::size_t width, std::size_t streams, std::size_t rank,
                 bool injection, bool joined) {
  required.push_back({prefix + "norm.weight", {width}, Role::Normalization, true});
  required.push_back({prefix + "up.weight", {rank, width}, Role::FfnProjection});
  if (joined) {
    required.push_back({prefix + "down_inject.weight", {width, checked_add(rank, streams)},
                        Role::FfnProjection});
  } else {
    required.push_back({prefix + "down.weight", {width, rank}, Role::FfnProjection});
    if (injection)
      required.push_back({prefix + "inject.weight", {width, streams}, Role::FfnProjection});
  }
}

void declare_layer(std::vector<Requirement> &required, const Qwen4GgufLayout &layout,
                   std::size_t layer, const LayerLayout &representation) {
  const auto &c = layout.config;
  const auto hidden = c.hidden_width;
  const auto wide = checked_mul(hidden, layout.streams);
  const auto prefix = layer_prefix(layer);
  declare_mix(required, prefix + "hc_attn_", wide, layout.streams, layout.rank,
              true, representation.joined_attention_mix);
  declare_mix(required, prefix + "hc_ffn_", wide, layout.streams, layout.rank,
              true, representation.joined_feed_forward_mix);
  const auto weight = [&](const char *name, std::vector<std::uint64_t> shape, Role role) {
    required.push_back({prefix + name, std::move(shape), role});
  };
  const auto parameter = [&](const char *name, std::vector<std::uint64_t> shape) {
    required.push_back({prefix + name, std::move(shape), Role::RetainedFloatingOperation, true});
  };
  constexpr auto attn = Role::AttentionProjection;
  constexpr auto ffn = Role::FfnProjection;
  if (layout.indexer_groups[layer] == 0) {
    const auto &g = *c.gated_delta;
    if (representation.joined_recurrent_input)
      weight("attn_qkv_gate.weight", {hidden, g.qkvz_width()}, attn);
    else {
      weight("attn_qkv.weight", {hidden, g.convolution_width()}, attn);
      weight("attn_gate.weight", {hidden, g.value_width()}, attn);
    }
    if (representation.joined_recurrent_gates)
      weight("ssm_beta_alpha.weight", {hidden, g.beta_decay_width()}, attn);
    else {
      weight("ssm_beta.weight", {hidden, g.value_heads()}, attn);
      weight("ssm_alpha.weight", {hidden, g.value_heads()}, attn);
    }
    weight("ssm_out.weight", {g.value_width(), hidden}, attn);
    parameter("ssm_conv1d.weight", {g.convolution_kernel(), g.convolution_width()});
    parameter("ssm_a", {g.value_heads()});
    parameter("ssm_dt.bias", {g.value_heads()});
    parameter("ssm_norm.weight", {g.value_dim()});
  } else {
    const auto query = checked_mul(c.query_head_count, c.head_dimension);
    const auto kv = checked_mul(c.kv_head_count, c.head_dimension);
    weight("attn_q.weight", {hidden, checked_mul(query, std::size_t{2})}, attn);
    weight("attn_k.weight", {hidden, kv}, attn);
    weight("attn_v.weight", {hidden, kv}, attn);
    weight("attn_output.weight", {query, hidden}, attn);
    parameter("attn_q_norm.weight", {c.head_dimension});
    parameter("attn_k_norm.weight", {c.head_dimension});
    weight("indexer.q_proj.weight", {hidden, checked_mul(layout.indexer_heads, layout.indexer_width)}, attn);
    weight("indexer.k_proj.weight", {hidden, layout.indexer_width}, attn);
    parameter("indexer.q_norm.weight", {layout.indexer_width});
    parameter("indexer.k_norm.weight", {layout.indexer_width});
  }
  parameter("ffn_gate_inp.weight", {hidden, c.expert_count});
  if (representation.vector_shared_gate)
    parameter("ffn_gate_inp_shexp.weight", {hidden});
  else
    parameter("ffn_gate_inp_shexp.weight", {hidden, 1});
  weight("ffn_gate_shexp.weight", {hidden, c.dense_intermediate_width}, ffn);
  weight("ffn_up_shexp.weight", {hidden, c.dense_intermediate_width}, ffn);
  weight("ffn_down_shexp.weight", {c.dense_intermediate_width, hidden}, ffn);
  weight("ffn_gate_exps.weight", {hidden, c.intermediate_width, c.expert_count}, ffn);
  weight("ffn_up_exps.weight", {hidden, c.intermediate_width, c.expert_count}, ffn);
  weight("ffn_down_exps.weight", {c.intermediate_width, hidden, c.expert_count}, ffn);
  if (layout.ple_layer == layer) {
    weight("ple_key.weight", {layout.ple_width, wide}, ffn);
    weight("ple_value.weight", {layout.ple_width, hidden}, ffn);
    for (const auto *name : {"ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"})
      parameter(name, {wide});
    parameter("ple_conv1d.weight", {layout.ple_kernel, wide});
  }
}

using Owner = std::shared_ptr<const PackedGgufModelPackage>;

TransformerWeightParameter weight(const Owner &owner, const std::string &name) {
  const auto &tensor = owner->tensor(name);
  return make_transformer_packed_gguf_weight_parameter(owner, tensor, tensor.role);
}

ModelExecutionTensorBinding parameter(const Owner &owner, const std::string &name) {
  return make_transformer_retained_gguf_parameter(owner, owner->tensor(name));
}

ModelExecutionTensorBinding reshape(ModelExecutionTensorBinding source,
                                     std::vector<std::int64_t> shape) {
  const auto desc = TensorDesc::f32(std::move(shape));
  const auto &tensor = source.tensor();
  if (desc.byte_size != tensor.desc().byte_size)
    throw std::invalid_argument("Qwen 4 GGUF tensor reshape changes its extent");
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(desc, tensor.storage(), tensor.offset_bytes(), desc.byte_size),
      std::string(source.source_name()));
}

Qwen4ResidualMixParameters mix(const Owner &owner, const std::string &prefix,
                               const Qwen4GgufLayout &layout, bool injection, bool joined) {
  const auto down = weight(owner, prefix + (joined ? "down_inject.weight" : "down.weight"));
  auto result = Qwen4ResidualMixParameters{
      parameter(owner, prefix + "norm.weight"),
      joined ? down.row_subrange(0, layout.rank) : down,
      weight(owner, prefix + "up.weight"), std::nullopt, RmsNormWeightKind::Direct};
  if (injection)
    result.injection.emplace(joined ? down.row_subrange(layout.rank, layout.streams)
                                    : weight(owner, prefix + "inject.weight"));
  return result;
}

Qwen4MoeLayerPackage bind_layer(const gguf::DocumentSet &files, const Owner &owner,
                                const Qwen4GgufLayout &layout, std::size_t layer,
                                const LayerLayout &representation) {
  const auto prefix = layer_prefix(layer);
  const auto w = [&](const char *name) { return weight(owner, prefix + name); };
  const auto p = [&](const char *name) { return parameter(owner, prefix + name); };
  const auto &config = layout.config;
  const auto empty = ModelExecutionTensorBinding{};
  const auto recurrent = layout.indexer_groups[layer] == 0;
  std::optional<TransformerGatedDeltaLayerParameters> delta;
  std::optional<Qwen4IndexerParameters> indexer;
  if (recurrent) {
    const auto &g = *config.gated_delta;
    const auto input = w(representation.joined_recurrent_input ? "attn_qkv_gate.weight" : "attn_qkv.weight");
    const auto gates = w(representation.joined_recurrent_gates ? "ssm_beta_alpha.weight" : "ssm_beta.weight");
    delta.emplace(TransformerGatedDeltaLayerParameters{
        representation.joined_recurrent_input ? input.row_subrange(0, g.convolution_width()) : input,
        representation.joined_recurrent_gates ? gates.row_subrange(0, g.value_heads()) : gates,
        reshape(p("ssm_conv1d.weight"),
                {to_int64_checked(g.convolution_width()), 1, to_int64_checked(g.convolution_kernel())}),
        resolve_transformer_gguf_decay_log(p("ssm_a")), p("ssm_dt.bias"), p("ssm_norm.weight"),
        representation.joined_recurrent_input
            ? input.row_subrange(g.convolution_width(), g.value_width()) : w("attn_gate.weight"),
        representation.joined_recurrent_gates
            ? gates.row_subrange(g.value_heads(), g.value_heads()) : w("ssm_alpha.weight")});
  } else {
    indexer.emplace(Qwen4IndexerParameters{
        layout.indexer_heads, layout.indexer_width, layout.indexer_groups[layer], layout.budget,
        w("indexer.q_proj.weight"), w("indexer.k_proj.weight"),
        p("indexer.q_norm.weight"), p("indexer.k_norm.weight"), RmsNormWeightKind::Direct});
  }
  TransformerLayerParameters transformer{
      .query_weight = recurrent ? TransformerWeightParameter(empty) : w("attn_q.weight"),
      .key_weight = recurrent ? TransformerWeightParameter(empty) : w("attn_k.weight"),
      .value_weight = recurrent ? std::nullopt : std::optional(w("attn_v.weight")),
      .output_weight = w(recurrent ? "ssm_out.weight" : "attn_output.weight"),
      .gate_weight = w("ffn_gate_shexp.weight"),
      .up_weight = w("ffn_up_shexp.weight"),
      .down_weight = w("ffn_down_shexp.weight"),
      .query_norm_weight = recurrent ? empty : p("attn_q_norm.weight"),
      .key_norm_weight = recurrent ? empty : p("attn_k_norm.weight"),
      .router_weight = p("ffn_gate_inp.weight"),
      .shared_expert_gate_weight = reshape(p("ffn_gate_inp_shexp.weight"),
                                             {to_int64_checked(config.hidden_width)}),
      .gated_delta = std::move(delta)};
  TransformerRetainedExpertAuthority::Layer experts;
  for (std::size_t expert = 0; expert < config.expert_count; ++expert) {
    const auto view = [&](const char *name) {
      return make_transformer_gguf_expert_weight_parameter(
          owner, owner->tensor(prefix + name), Role::FfnProjection, expert);
    };
    experts.gate_up.push_back(view("ffn_gate_exps.weight"));
    experts.up.push_back(view("ffn_up_exps.weight"));
    experts.down.push_back(view("ffn_down_exps.weight"));
  }
  std::optional<Qwen4MoePlePackage> ple;
  if (layout.ple_layer == layer)
    ple.emplace(Qwen4MoePlePackage{
        Qwen4PleEmbedding::from_gguf(files),
        {w("ple_key.weight"), w("ple_value.weight"), p("ple_norm_key.weight"),
         p("ple_norm_query.weight"), p("ple_norm_conv.weight"), p("ple_conv1d.weight"),
         RmsNormWeightKind::Direct},
        layout.ple_dilation});
  return {std::move(transformer), std::move(experts),
          mix(owner, prefix + "hc_attn_", layout, true, representation.joined_attention_mix),
          mix(owner, prefix + "hc_ffn_", layout, true, representation.joined_feed_forward_mix),
          std::move(indexer), std::move(ple)};
}

} // namespace

Qwen4MoeModelPackage load_qwen4_moe_gguf_model_package(const std::string &path) {
  const gguf::DocumentSet source(path);
  auto layout = resolve(source);
  const auto &c = layout.config;
  const auto hidden = c.hidden_width;
  const auto wide = checked_mul(hidden, layout.streams);
  std::vector<Requirement> required{
      {"token_embd.weight", {hidden, c.vocabulary_size}, Role::TokenEmbedding}};
  if (!c.tied_embeddings)
    required.push_back({"output.weight", {hidden, c.vocabulary_size}, Role::OutputProjection});
  declare_mix(required, "output_hc_", wide, layout.streams, layout.rank, false, false);
  std::vector<LayerLayout> representations;
  std::size_t backbone_tensor_count = 0;
  for (std::size_t layer = 0; layer < layout.indexer_groups.size(); ++layer) {
    const auto prefix = layer_prefix(layer);
    const auto exists = [&](const char *name) { return source.find_tensor(prefix + name).has_value(); };
    const auto shared_gate = source.find_tensor(prefix + "ffn_gate_inp_shexp.weight");
    const auto &r = representations.emplace_back(
        exists("hc_attn_down_inject.weight"), exists("hc_ffn_down_inject.weight"),
        exists("attn_qkv_gate.weight"), exists("ssm_beta_alpha.weight"),
        shared_gate && shared_gate->info.n_dims == 1);
    declare_layer(required, layout, layer, r);
    if (layer + 1 == c.layer_count)
      backbone_tensor_count = required.size();
  }
  const auto draft = layer_prefix(c.layer_count) + "nextn.";
  if (layout.mtp) {
    declare_mix(required, draft + "hc_head_", wide, layout.streams, layout.rank, false, false);
    required.push_back({draft + "eh_proj.weight",
                        {checked_mul(hidden, std::size_t{2}), hidden}, Role::FfnProjection});
    required.push_back({draft + "enorm.weight", {hidden}, Role::Normalization, true});
    required.push_back({draft + "hnorm.weight", {wide}, Role::Normalization, true});
  }
  PackedGgufModelConfigSnapshot description;
  description.architecture = "qwen4exp";
  description.layer_count = c.layer_count;
  const auto owner = retain_packed_gguf_tensors(
      source.documents(), std::move(description), "qwen4exp-text", required);
  std::vector<Qwen4MoeLayerPackage> layers;
  for (std::size_t layer = 0; layer < c.layer_count; ++layer)
    layers.push_back(bind_layer(source, owner, layout, layer, representations[layer]));
  std::optional<Qwen4MoeMtpPackage> mtp;
  if (layout.mtp)
    mtp.emplace(Qwen4MoeMtpPackage{
        {parameter(owner, draft + "enorm.weight"), parameter(owner, draft + "hnorm.weight"),
         weight(owner, draft + "eh_proj.weight"), RmsNormWeightKind::Direct},
        bind_layer(source, owner, layout, c.layer_count, representations.back()),
        mix(owner, draft + "hc_head_", layout, false, false), c.rope_theta});
  auto embedding = weight(owner, "token_embd.weight");
  auto head = c.tied_embeddings ? embedding : weight(owner, "output.weight");
  return {std::move(layout.config), layout.streams, layout.rank, std::move(embedding),
          std::move(head), mix(owner, "output_hc_", layout, false, false), std::move(layers),
          std::move(mtp), owner->capability().source_identity,
          std::filesystem::path(path).filename().string(), std::nullopt,
          owner, backbone_tensor_count};
}

} // namespace vulformer
