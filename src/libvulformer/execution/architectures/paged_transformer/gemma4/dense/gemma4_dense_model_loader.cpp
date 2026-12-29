#include "execution/cpu_provider/gguf_weight_parameter_adapter.hpp"
#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_dense_model_loader.hpp"

#include "execution/model_instance/packed_gguf_model_package.hpp"
#include "gguf_model.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "model/hf/hf_config_utils.hpp"
#include "model/hf/hf_model.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <filesystem>
#include <limits>

namespace vulformer {
namespace {

TensorHandle make_tensor(std::vector<int64_t> shape);

TransformerWeightParameter
packed_weight(const std::shared_ptr<const PackedGgufModelPackage> &package,
              const std::string &name, PackedGgufTensorRole role) {
  return make_transformer_packed_gguf_weight_parameter(
      package, package->tensor(name), role);
}

ModelExecutionTensorBinding
retained_parameter(const std::shared_ptr<const PackedGgufModelPackage> &package,
                   const std::string &name) {
  return make_transformer_retained_gguf_parameter(package,
                                                   package->tensor(name));
}

// PLE projection operands use the existing Float32 operation owner, so only
// these admitted GGUF matrices are decoded once when their source is packed.
ModelExecutionTensorBinding materialized_ple_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const std::string &name) {
  return make_transformer_materialized_gguf_parameter(
      package, package->tensor(name));
}

TensorHandle make_tensor(std::vector<int64_t> shape) {
  auto desc = TensorDesc::f32(std::move(shape));
  const auto bytes = desc.byte_size;
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, bytes);
  return TensorHandle(std::move(desc), std::move(storage), 0, bytes);
}

ModelExecutionTensorBinding parameter(HFModel &reader, const std::string &name,
                                      std::vector<int64_t> shape) {
  HFModel::TensorInfo info;
  std::vector<uint8_t> raw;
  if (!reader.get_tensor_info(name, info))
    throw std::runtime_error("missing dense Gemma 4 tensor: " + name);
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (info.shape != expected)
    throw std::runtime_error("dense Gemma 4 tensor shape mismatch: " + name);
  if (!reader.read_tensor_data(name, raw))
    throw std::runtime_error("unreadable dense Gemma 4 tensor: " + name);
  const auto values = HFModel::to_float32(raw, info.dtype);
  auto handle = make_tensor(std::move(shape));
  if (values.size() != handle.desc().element_count)
    throw std::runtime_error("dense Gemma 4 tensor size mismatch: " + name);
  std::memcpy(handle.storage()->host_ptr(), values.data(),
              handle.desc().byte_size);
  return ModelExecutionTensorBinding::parameter(std::move(handle), name);
}

TransformerWeightParameter weight_parameter(HFModel &reader,
                                            const std::string &name,
                                            std::vector<int64_t> shape) {
  HFModel::TensorInfo info;
  if (!reader.get_tensor_info(name, info))
    throw std::runtime_error("missing dense Gemma 4 tensor: " + name);
  const std::vector<std::size_t> expected(shape.begin(), shape.end());
  if (info.shape != expected || shape.size() != 2)
    throw std::runtime_error("dense Gemma 4 tensor shape mismatch: " + name);
  if (info.dtype != "BF16")
    return TransformerWeightParameter(
        parameter(reader, name, std::move(shape)));
  std::vector<std::uint8_t> raw;
  if (!reader.read_tensor_data(name, raw))
    throw std::runtime_error("unreadable dense Gemma 4 tensor: " + name);
  auto owner =
      std::make_shared<const std::vector<std::uint8_t>>(std::move(raw));
  return TransformerWeightParameter(TransformerBf16WeightBinding(
      std::move(owner), name, static_cast<std::size_t>(shape[0]),
      static_cast<std::size_t>(shape[1])));
}

Gemma4DenseLayerParameters load_layer(HFModel &reader, std::size_t index,
                                      const Config &config) {
  const auto prefix = "model.layers." + std::to_string(index) + ".";
  const auto geometry = resolve_gemma4_dense_layer_geometry(config, index);
  const auto hidden = static_cast<std::int64_t>(config.dim);
  const auto intermediate = static_cast<std::int64_t>(
      resolve_gemma4_dense_layer_feed_forward_width(config, index));
  const auto query = static_cast<std::int64_t>(geometry.query_projection_width);
  const auto kv = static_cast<std::int64_t>(geometry.key_projection_width);
  const auto head = static_cast<std::int64_t>(geometry.query_norm_width);
  const auto ple =
      static_cast<std::int64_t>(config.hidden_size_per_layer_input);
  const auto shared_begin = static_cast<std::size_t>(config.n_layers -
                                                     config.num_kv_shared_layers);
  const bool owns_kv = index < shared_begin;
  return {
      parameter(reader, prefix + "input_layernorm.weight", {hidden}),
      weight_parameter(reader, prefix + "self_attn.q_proj.weight",
                       {query, hidden}),
      std::nullopt,
      owns_kv ? std::optional<TransformerWeightParameter>(weight_parameter(
                    reader, prefix + "self_attn.k_proj.weight", {kv, hidden}))
              : std::nullopt,
      std::nullopt,
      owns_kv && geometry.value_source ==
                     Gemma4DenseValueSource::IndependentProjection
          ? std::optional<TransformerWeightParameter>(
                TransformerWeightParameter(weight_parameter(
                    reader, prefix + "self_attn.v_proj.weight", {kv, hidden})))
          : std::nullopt,
      std::nullopt,
      parameter(reader, prefix + "self_attn.q_norm.weight", {head}),
      owns_kv ? std::optional<ModelExecutionTensorBinding>(
                    parameter(reader, prefix + "self_attn.k_norm.weight",
                              {head}))
              : std::nullopt,
      weight_parameter(reader, prefix + "self_attn.o_proj.weight",
                       {hidden, query}),
      std::nullopt,
      parameter(reader, prefix + "post_attention_layernorm.weight", {hidden}),
      parameter(reader, prefix + "pre_feedforward_layernorm.weight", {hidden}),
      weight_parameter(reader, prefix + "mlp.gate_proj.weight",
                       {intermediate, hidden}),
      std::nullopt,
      weight_parameter(reader, prefix + "mlp.up_proj.weight",
                       {intermediate, hidden}),
      std::nullopt,
      weight_parameter(reader, prefix + "mlp.down_proj.weight",
                       {hidden, intermediate}),
      std::nullopt,
      parameter(reader, prefix + "post_feedforward_layernorm.weight", {hidden}),
      config.hidden_size_per_layer_input > 0
          ? parameter(reader, prefix + "per_layer_input_gate.weight",
                      {ple, hidden})
          : ModelExecutionTensorBinding{},
      config.hidden_size_per_layer_input > 0
          ? parameter(reader, prefix + "per_layer_projection.weight",
                      {hidden, ple})
          : ModelExecutionTensorBinding{},
      config.hidden_size_per_layer_input > 0
          ? parameter(reader, prefix + "post_per_layer_input_norm.weight",
                      {hidden})
          : ModelExecutionTensorBinding{},
      parameter(reader, prefix + "layer_scalar", {1})};
}

Gemma4DenseLoadResult malformed(std::string reason) {
  return {Gemma4DenseLoadStatus::Malformed, {}, std::move(reason), 0};
}

} // namespace

Gemma4DenseLoadResult
classify_production_gemma4_dense_model(const std::string &directory) {
  try {
    const std::filesystem::path path(directory);
    if (!std::filesystem::is_directory(path))
      return {Gemma4DenseLoadStatus::NotGemma4Hf,
              {},
              "input is not a Hugging Face directory",
              0};
    HFModel reader;
    reader.load_config(directory);
    const auto config = parse_hf_config(reader.get_config());
    if (!config.is_gemma4_text)
      return {Gemma4DenseLoadStatus::NotGemma4Hf,
              {},
              "model family is not dense Gemma 4 text",
              0};
    if (config.moe_intermediate_size != 0 || config.enable_moe_block ||
        !config.tie_word_embeddings)
      return {Gemma4DenseLoadStatus::UnsupportedGemma4,
              {},
              "unsupported dense Gemma 4 architecture semantics",
              0};
    return {Gemma4DenseLoadStatus::Supported,
            {},
            {},
            static_cast<std::size_t>(config.seq_len)};
  } catch (const std::exception &error) {
    return malformed(error.what());
  }
}

Gemma4DenseLoadResult
load_production_gemma4_dense_model_package(const std::string &directory) {
  const auto classification = classify_production_gemma4_dense_model(directory);
  if (classification.status != Gemma4DenseLoadStatus::Supported)
    return classification;
  try {
    HFModel reader;
    reader.load_config(directory);
    const auto config = parse_hf_config(reader.get_config());
    if (!reader.load_tensor_metadata(directory))
      throw std::runtime_error("dense Gemma 4 weights are unavailable");
    const auto hidden = static_cast<std::int64_t>(config.dim);
    const auto vocabulary = static_cast<std::int64_t>(config.vocab_size);
    const auto layers = static_cast<std::int64_t>(config.n_layers);
    const auto ple =
        static_cast<std::int64_t>(config.hidden_size_per_layer_input);
    auto embedding = weight_parameter(reader, "model.embed_tokens.weight",
                                      {vocabulary, hidden});
    auto tied = embedding;
    const bool ple_enabled = config.hidden_size_per_layer_input > 0;
    Gemma4DenseGlobalParameters global{
        std::move(embedding),
        ple_enabled
            ? std::optional<TransformerWeightParameter>(weight_parameter(
                  reader, "model.embed_tokens_per_layer.weight",
                  {vocabulary, layers * ple}))
            : std::nullopt,
        ple_enabled
            ? parameter(reader, "model.per_layer_model_projection.weight",
                        {layers * ple, hidden})
            : ModelExecutionTensorBinding{},
        ple_enabled
            ? parameter(reader, "model.per_layer_projection_norm.weight", {ple})
            : ModelExecutionTensorBinding{},
        parameter(reader, "model.norm.weight", {hidden}),
        std::move(tied)};
    std::vector<Gemma4DenseLayerParameters> layer_parameters;
    layer_parameters.reserve(static_cast<std::size_t>(config.n_layers));
    for (int layer = 0; layer < config.n_layers; ++layer)
      layer_parameters.push_back(
          load_layer(reader, static_cast<std::size_t>(layer), config));
    const auto &source = reader.get_config();
    auto package = std::make_shared<const Gemma4DenseModelPackage>(
        Gemma4DenseModelIdentity{
            source.value(
                "_name_or_path",
                source.value("model_type", std::string("gemma4_text"))),
            {},
            reader.loaded_source_identity()},
        config, std::move(global), std::move(layer_parameters));
    return {Gemma4DenseLoadStatus::Supported,
            std::move(package),
            {},
            classification.maximum_sequence_length};
  } catch (const ModelInstanceAuthorityExhausted &) {
    throw;
  } catch (const std::exception &error) {
    return malformed(error.what());
  }
}

Gemma4DenseGgufProductionAssets
load_production_gemma4_dense_gguf(const std::string &path) {
  auto packed = load_q1_2_packed_gguf_model_package(path);
  const auto &source = packed->model_config();
  if (source.architecture != "gemma4" || source.layer_count == 0 ||
      source.layer_kv_head_count.size() != source.layer_count ||
      source.layer_head_dimension.size() != source.layer_count ||
      source.layer_rotary_dimension.size() != source.layer_count ||
      source.layer_rope_theta.size() != source.layer_count ||
      source.layer_sliding_attention.size() != source.layer_count ||
      source.layer_feed_forward_length.size() != source.layer_count ||
      source.layer_value_from_key_projection.size() != source.layer_count ||
      !source.attention_k_eq_v)
    throw std::runtime_error("invalid packed dense Gemma 4 configuration");
  const auto narrow = [](std::size_t value, const char *name) {
    if (!value ||
        value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error(std::string("packed Gemma 4 ") + name +
                               " is not representable");
    return static_cast<int>(value);
  };
  const auto first_sliding =
      std::find(source.layer_sliding_attention.begin(),
                source.layer_sliding_attention.end(), std::uint8_t{1});
  const auto first_full =
      std::find(source.layer_sliding_attention.begin(),
                source.layer_sliding_attention.end(), std::uint8_t{0});
  if (first_sliding == source.layer_sliding_attention.end() ||
      first_full == source.layer_sliding_attention.end())
    throw std::runtime_error(
        "packed Gemma 4 requires sliding and full attention geometry");
  const auto local = static_cast<std::size_t>(
      first_sliding - source.layer_sliding_attention.begin());
  const auto global = static_cast<std::size_t>(
      first_full - source.layer_sliding_attention.begin());
  Config config{};
  config.dim = narrow(source.embedding_length, "hidden width");
  config.hidden_dim = narrow(source.feed_forward_length, "FFN width");
  config.n_layers = narrow(source.layer_count, "layer count");
  config.n_heads = narrow(source.head_count, "query head count");
  config.n_kv_heads =
      narrow(source.layer_kv_head_count[local], "local KV head count");
  config.vocab_size = narrow(source.vocabulary_size, "vocabulary size");
  config.seq_len = narrow(source.context_length, "context length");
  config.head_size =
      narrow(source.layer_head_dimension[local], "local head dimension");
  config.global_head_dim =
      narrow(source.layer_head_dimension[global], "global head dimension");
  config.num_global_key_value_heads =
      narrow(source.layer_kv_head_count[global], "global KV head count");
  config.is_gemma4_text = true;
  config.attention_k_eq_v = true;
  config.layer_value_from_key_projection =
      source.layer_value_from_key_projection;
  config.num_kv_shared_layers =
      source.kv_shared_layers
          ? narrow(source.kv_shared_layers, "shared KV layer count")
          : 0;
  config.hidden_size_per_layer_input =
      source.ple_width ? narrow(source.ple_width, "PLE width") : 0;
  config.vocab_size_per_layer_input =
      source.ple_width ? config.vocab_size : 0;
  config.partial_rotary_factor = 1.0F;
  config.query_pre_attn_scalar =
      static_cast<float>(source.layer_head_dimension[global]);
  config.sliding_window = narrow(source.sliding_window, "sliding window");
  config.rope_theta_sliding = source.layer_rope_theta[local];
  config.rope_theta_full = source.layer_rope_theta[global];
  config.rms_norm_eps = source.rms_norm_epsilon;
  config.rms_norm_weight_kind = RmsNormWeightKind::Direct;
  config.ffn_activation_kind = FfnActivationKind::GeluPytorchTanh;
  config.tie_word_embeddings = source.tied_embeddings;
  config.final_softcap = source.final_logit_softcap;
  config.use_split_half_rope = true;
  config.layer_types.reserve(source.layer_count);
  config.layer_head_dimensions.reserve(source.layer_count);
  config.layer_key_value_heads.reserve(source.layer_count);
  config.layer_rotary_dimensions.reserve(source.layer_count);
  config.layer_hidden_dimensions.reserve(source.layer_count);
  config.full_rope_inverse_frequencies = source.rope_inverse_frequencies;
  for (std::size_t layer = 0; layer < source.layer_count; ++layer) {
    const auto sliding = source.layer_sliding_attention[layer];
    config.layer_types.push_back(sliding ? "sliding_attention"
                                         : "full_attention");
    config.layer_head_dimensions.push_back(
        narrow(source.layer_head_dimension[layer], "layer head dimension"));
    config.layer_key_value_heads.push_back(
        narrow(source.layer_kv_head_count[layer], "layer KV head count"));
    config.layer_rotary_dimensions.push_back(
        narrow(source.layer_rotary_dimension[layer], "layer rotary dimension"));
    config.layer_hidden_dimensions.push_back(narrow(
        source.layer_feed_forward_length[layer], "layer FFN width"));
  }

  Gemma4DenseGlobalParameters global_parameters{
      packed_weight(packed, "token_embd.weight",
                    PackedGgufTensorRole::TokenEmbedding),
      source.ple_width
          ? std::optional<TransformerWeightParameter>(packed_weight(
                packed, "per_layer_token_embd.weight",
                PackedGgufTensorRole::TokenEmbedding))
          : std::nullopt,
      source.ple_width
          ? materialized_ple_parameter(packed, "per_layer_model_proj.weight")
          : ModelExecutionTensorBinding{},
      source.ple_width
          ? retained_parameter(packed, "per_layer_proj_norm.weight")
          : ModelExecutionTensorBinding{},
      retained_parameter(packed, "output_norm.weight"),
      packed_weight(packed, "token_embd.weight",
                    PackedGgufTensorRole::TokenEmbedding)};
  std::vector<Gemma4DenseLayerParameters> layers;
  layers.reserve(source.layer_count);
  const auto shared_begin = source.layer_count - source.kv_shared_layers;
  for (std::size_t layer = 0; layer < source.layer_count; ++layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    const bool owns_kv = layer < shared_begin;
    const bool independent_value =
        owns_kv && source.layer_value_from_key_projection[layer] == 0;
    layers.push_back(Gemma4DenseLayerParameters{
        retained_parameter(packed, prefix + "attn_norm.weight"),
        packed_weight(packed, prefix + "attn_q.weight",
                      PackedGgufTensorRole::AttentionProjection),
        std::nullopt,
        owns_kv
            ? std::optional<TransformerWeightParameter>(packed_weight(
                  packed, prefix + "attn_k.weight",
                  PackedGgufTensorRole::AttentionProjection))
            : std::nullopt,
        std::nullopt,
        independent_value
            ? std::optional<TransformerWeightParameter>(
                  packed_weight(packed, prefix + "attn_v.weight",
                                PackedGgufTensorRole::AttentionProjection))
            : std::nullopt,
        std::nullopt,
        retained_parameter(packed, prefix + "attn_q_norm.weight"),
        owns_kv ? std::optional<ModelExecutionTensorBinding>(
                      retained_parameter(packed,
                                         prefix + "attn_k_norm.weight"))
                : std::nullopt,
        packed_weight(packed, prefix + "attn_output.weight",
                      PackedGgufTensorRole::AttentionProjection),
        std::nullopt,
        retained_parameter(packed, prefix + "post_attention_norm.weight"),
        retained_parameter(packed, prefix + "ffn_norm.weight"),
        packed_weight(packed, prefix + "ffn_gate.weight",
                      PackedGgufTensorRole::FfnProjection),
        std::nullopt,
        packed_weight(packed, prefix + "ffn_up.weight",
                      PackedGgufTensorRole::FfnProjection),
        std::nullopt,
        packed_weight(packed, prefix + "ffn_down.weight",
                      PackedGgufTensorRole::FfnProjection),
        std::nullopt,
        retained_parameter(packed, prefix + "post_ffw_norm.weight"),
        source.ple_width
            ? materialized_ple_parameter(packed, prefix + "inp_gate.weight")
            : ModelExecutionTensorBinding{},
        source.ple_width
            ? materialized_ple_parameter(packed, prefix + "proj.weight")
            : ModelExecutionTensorBinding{},
        source.ple_width
            ? retained_parameter(packed, prefix + "post_norm.weight")
            : ModelExecutionTensorBinding{},
        retained_parameter(packed, prefix + "layer_output_scale.weight")});
  }
  auto package = std::make_shared<const Gemma4DenseModelPackage>(
      Gemma4DenseModelIdentity{packed->capability().model_id,
                               packed->capability().source_identity,
                               packed->capability().source_identity},
      config, std::move(global_parameters), std::move(layers));
  GGUFModel reader;
  reader.load(packed->storage_view(), packed->capability().capability_id);
  auto tokenizer = std::make_shared<GGUFTokenizer>(
      reader, GGUFTokenizer::Admission::ExactProduction);
  return {std::move(package), std::move(tokenizer),
          packed->capability().source_identity, std::move(packed)};
}

} // namespace vulformer
