#include "execution/cpu_provider/gguf_weight_parameter_adapter.hpp"
#include "execution/architectures/paged_transformer/qwen3_dense/qwen3_dense_production_assets.hpp"

#include "execution/model_instance/packed_gguf_model_package.hpp"
#include "gguf_model.hpp"
#include "io/file/file_io.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "model/hf/hf_tokenizer.hpp"

#include <filesystem>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace vulformer {
namespace {

std::string read_required(const std::filesystem::path &path) {
  if (!std::filesystem::is_regular_file(path))
    throw std::runtime_error("dense Qwen production asset is missing: " +
                             path.filename().string());
  auto payload = file_io::read_binary_until_stream_stop(path);
  if (!payload)
    throw std::runtime_error("unreadable dense Qwen production asset");
  return std::move(payload).value();
}

std::string read_optional(const std::filesystem::path &path) {
  if (!std::filesystem::exists(path))
    return {};
  return read_required(path);
}

} // namespace

Qwen3DenseProductionAssets
load_r5_2_qwen3_dense_production_assets(const std::string &model_directory) {
  return load_dense_qwen_hf_production_assets(model_directory);
}

Qwen3DenseProductionAssets
load_dense_qwen_hf_production_assets(const std::string &model_directory) {
  const std::filesystem::path directory(model_directory);
  const auto tokenizer_config_payload =
      read_required(directory / "tokenizer_config.json");
  const auto tokenizer_payload = read_required(directory / "tokenizer.json");
  const auto generation_config_payload =
      read_optional(directory / "generation_config.json");
  auto model = load_r5_1_qwen3_dense_model_package(model_directory);
  auto tokenizer = std::make_shared<HFTokenizer>(
      tokenizer_payload, tokenizer_config_payload, generation_config_payload,
      HFTokenizer::LoadedPayloads{});
  if (tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) >
          model->config().vocabulary_size ||
      tokenizer->get_eos_id() < 0 ||
      static_cast<std::size_t>(tokenizer->get_eos_id()) >=
          model->config().vocabulary_size)
    throw std::runtime_error("dense Qwen model/tokenizer metadata mismatch");
  LoadedModelSourceIdentity source_identity{
      model->identity().revision, tokenizer->loaded_source_identity()};
  return {std::move(model), std::move(tokenizer), std::move(source_identity)};
}

namespace {

TransformerWeightParameter
qwen3_gguf_weight(const std::shared_ptr<const PackedGgufModelPackage> &package,
                  const std::string &name, PackedGgufTensorRole role) {
  return make_transformer_packed_gguf_weight_parameter(
      package, package->tensor(name), role);
}

ModelExecutionTensorBinding
qwen3_gguf_float(const std::shared_ptr<const PackedGgufModelPackage> &package,
                 const std::string &name) {
  return make_transformer_retained_gguf_parameter(package,
                                                   package->tensor(name));
}

Qwen3DenseLayerParameters
qwen3_gguf_layer(const std::shared_ptr<const PackedGgufModelPackage> &package,
                 std::size_t layer,
                 const PackedGgufModelConfigSnapshot &config) {
  const auto prefix = "blk." + std::to_string(layer) + ".";
  const auto optional_bias = [&](const char *suffix) {
    return qwen3_gguf_float(package, prefix + suffix);
  };
  return {
      qwen3_gguf_float(package, prefix + "attn_norm.weight"),
      config.qk_norm ? qwen3_gguf_float(package, prefix + "attn_q_norm.weight")
                     : ModelExecutionTensorBinding{},
      config.qk_norm ? qwen3_gguf_float(package, prefix + "attn_k_norm.weight")
                     : ModelExecutionTensorBinding{},
      qwen3_gguf_weight(package, prefix + "attn_q.weight",
                        PackedGgufTensorRole::AttentionProjection),
      config.query_key_value_bias ? optional_bias("attn_q.bias")
                                  : ModelExecutionTensorBinding{},
      qwen3_gguf_weight(package, prefix + "attn_k.weight",
                        PackedGgufTensorRole::AttentionProjection),
      config.query_key_value_bias ? optional_bias("attn_k.bias")
                                  : ModelExecutionTensorBinding{},
      qwen3_gguf_weight(package, prefix + "attn_v.weight",
                        PackedGgufTensorRole::AttentionProjection),
      config.query_key_value_bias ? optional_bias("attn_v.bias")
                                  : ModelExecutionTensorBinding{},
      qwen3_gguf_weight(package, prefix + "attn_output.weight",
                        PackedGgufTensorRole::AttentionProjection),
      config.output_bias ? optional_bias("attn_output.bias")
                         : ModelExecutionTensorBinding{},
      qwen3_gguf_float(package, prefix + "ffn_norm.weight"),
      qwen3_gguf_weight(package, prefix + "ffn_gate.weight",
                        PackedGgufTensorRole::FfnProjection),
      qwen3_gguf_weight(package, prefix + "ffn_up.weight",
                        PackedGgufTensorRole::FfnProjection),
      qwen3_gguf_weight(package, prefix + "ffn_down.weight",
                        PackedGgufTensorRole::FfnProjection)};
}

} // namespace

Qwen3DenseProductionAssets
load_qwen3_dense_gguf_production_assets(const std::string &gguf_path) {
  return load_dense_qwen_gguf_production_assets(gguf_path);
}

Qwen3DenseProductionAssets
load_dense_qwen_gguf_production_assets(const std::string &gguf_path) {
  auto packed = load_q1_2_packed_gguf_model_package(gguf_path);
  const auto &source = packed->model_config();
  if ((source.architecture != "qwen2" && source.architecture != "qwen3") ||
      !source.head_count || source.embedding_length % source.head_count != 0)
    throw std::runtime_error("invalid packed dense Qwen semantics");
  const auto head_dimension = source.head_dimension;
  const bool has_output = packed->contains_tensor("output.weight");
  const std::string output_name =
      has_output ? "output.weight" : "token_embd.weight";
  Qwen3DenseGlobalParameters global{
      qwen3_gguf_weight(packed, "token_embd.weight",
                        PackedGgufTensorRole::TokenEmbedding),
      qwen3_gguf_float(packed, "output_norm.weight"),
      qwen3_gguf_weight(packed, output_name,
                        has_output ? PackedGgufTensorRole::OutputProjection
                                   : PackedGgufTensorRole::TokenEmbedding)};
  std::vector<Qwen3DenseLayerParameters> layers;
  layers.reserve(source.layer_count);
  for (std::size_t layer = 0; layer < source.layer_count; ++layer)
    layers.push_back(qwen3_gguf_layer(packed, layer, source));
  Qwen3DenseResolvedConfig config;
  config.architecture = source.architecture == "qwen2"
                            ? DenseQwenArchitecture::Qwen2
                            : DenseQwenArchitecture::Qwen3;
  config.vocabulary_size = source.vocabulary_size;
  config.hidden_width = source.embedding_length;
  config.intermediate_width = source.feed_forward_length;
  config.layer_count = source.layer_count;
  config.maximum_sequence_length = source.context_length;
  config.query_head_count = source.head_count;
  config.kv_head_count = source.kv_head_count;
  config.head_dimension = head_dimension;
  config.rms_norm_epsilon = source.rms_norm_epsilon;
  config.rope_theta = source.rope_frequency_base;
  config.tied_embeddings = source.tied_embeddings;
  config.query_key_value_bias = source.query_key_value_bias;
  config.output_bias = source.output_bias;
  config.rotary_dimension = head_dimension;
  config.rope_scaling_factor = 1.0F;
  config.rope_type = "default";
  config.activation = "silu";
  config.qk_norm = source.qk_norm;
  // Retain the GGUF owner's Q/K row-layout decision for both CPU and Vulkan.
  config.rotary_layout = source.split_half_rope
                             ? DenseQwenRotaryLayout::SplitHalf
                             : DenseQwenRotaryLayout::Interleaved;
  auto model = std::make_shared<const Qwen3DenseModelPackage>(
      Qwen3DenseModelIdentity{packed->capability().model_id,
                              packed->capability().source_identity},
      std::move(config), std::move(global), std::move(layers), packed);
  GGUFModel reader;
  reader.load(packed->storage_view(), packed->capability().source_identity);
  auto tokenizer = std::make_shared<GGUFTokenizer>(
      reader, GGUFTokenizer::Admission::ExactProduction);
  const auto vocabulary = tokenizer->get_vocab_size();
  const auto eos = tokenizer->get_eos_id();
  if (vocabulary <= 0 ||
      static_cast<std::size_t>(vocabulary) != source.vocabulary_size ||
      eos < 0 || eos >= vocabulary || !tokenizer->is_eos(eos))
    throw std::runtime_error("invalid packed dense Qwen tokenizer metadata");
  const auto source_identity = packed->capability().source_identity;
  return {
      std::move(model), std::move(tokenizer),
      {source_identity, source_identity}};
}

} // namespace vulformer
