#include "execution/architectures/paged_transformer/gemma4/common/gemma4_mtp_assistant.hpp"

#include "core/bytes/binary16.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/common/transformer_execution_description.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_rotary.hpp"
#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "format/gguf/gguf_document.hpp"
#include "io/file/file_io.hpp"
#include "kv/kv_block_codec.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "model/hf/hf_model.hpp"
#include "tokenizer/common/generic_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace vulformer {

void Gemma4MtpDraftDepth::observe(std::size_t generated_tokens,
                                  std::size_t accepted_tokens,
                                  std::size_t maximum_tokens) noexcept {
  if (!first_verified_token_)
    first_verified_token_ = generated_tokens - accepted_tokens;
  // Each round generates at least one token, so a new sample in the same
  // slot replaces a round outside the rolling window.
  recent_[generated_tokens % window_tokens] = {generated_tokens, accepted_tokens};
  preferred_tokens_ = std::min(preferred_tokens_, maximum_tokens);
  if (generated_tokens - first_verified_token_ < window_tokens - 1)
    return;

  const auto oldest = generated_tokens - window_tokens;
  std::size_t rounds = 0;
  std::size_t accepted_sum = 0;
  for (const auto &round : recent_) {
    if (round.end_token > oldest) {
      ++rounds;
      accepted_sum += round.accepted_tokens;
    }
  }
  last_decision_ = Decision{preferred_tokens_, static_cast<double>(accepted_sum) / rounds};
  // Keep both thresholds strict, using integers for the rolling mean.
  if (preferred_tokens_ < maximum_tokens &&
      2 * accepted_sum > rounds * (2 * preferred_tokens_ - 1))
    ++preferred_tokens_;
  else if (preferred_tokens_ > 1 && accepted_sum < rounds * (preferred_tokens_ - 1))
    --preferred_tokens_;
}

namespace {

using Floats = std::vector<float>;
using Shape = std::vector<std::size_t>;

std::invalid_argument invalid(const std::string &detail) {
  return std::invalid_argument("Gemma 4 MTP assistant: " + detail);
}

std::size_t product(std::size_t left, std::size_t right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw invalid("tensor extent overflow");
  return result.value();
}

std::size_t positive(std::int64_t value, const std::string &name) {
  const auto size = checked::try_narrow<std::size_t>(value);
  if (!size || size.value() == 0)
    throw invalid("invalid or absent " + name);
  return size.value();
}

float positive_scalar(float value, const std::string &name) {
  if (!std::isfinite(value) || value <= 0.0F)
    throw invalid("invalid or absent " + name);
  return value;
}

struct Attention {
  Gemma4MtpAttentionGeometry kv;
  std::size_t query_heads;
  Floats inverse_frequencies;
};

struct Layer {
  bool sliding;
  Floats input_norm;
  Floats query;
  Floats query_norm;
  Floats attention_output;
  Floats post_attention_norm;
  Floats ffn_norm;
  Floats gate;
  Floats up;
  Floats down;
  Floats post_ffn_norm;
  float output_scale;
};

struct OrderedHead {
  Floats centroids;
  std::vector<std::size_t> token_order;
  std::size_t top_k = 0;
};

struct LayerSource {
  bool sliding;
  std::size_t intermediate_width;
};

} // namespace

struct Gemma4MtpAssistant::Package {
  std::size_t width;
  std::size_t target_width;
  std::size_t vocabulary;
  std::vector<std::string> vocabulary_pieces;
  std::size_t window;
  float epsilon;
  Attention sliding;
  Attention full;
  Floats pre_projection;
  Floats post_projection;
  Floats output_norm;
  Floats output;
  OrderedHead ordered;
  std::vector<Layer> layers;
};

namespace {

using Package = Gemma4MtpAssistant::Package;
using Json = nlohmann::json;

void validate_attention(const Attention &attention) {
  if (attention.kv.width % 2 != 0 ||
      attention.query_heads % attention.kv.heads != 0 ||
      attention.inverse_frequencies.size() != attention.kv.width / 2)
    throw invalid("incompatible query and KV head geometry");
}

Floats inverse_frequencies(std::size_t width, std::size_t pairs, float theta) {
  Floats frequencies(width / 2);
  for (std::size_t i = 0; i < pairs; ++i)
    frequencies[i] = std::pow(theta, -2.0F * static_cast<float>(i) /
                                         static_cast<float>(width));
  return frequencies;
}

std::size_t elements(const Shape &shape) {
  return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, product);
}

Floats hf_parameter(HFModel &file, const std::string &name,
                    const Shape &shape) {
  HFModel::TensorInfo info;
  std::vector<std::uint8_t> bytes;
  if (!file.get_tensor_info(name, info) || info.shape != shape ||
      (info.dtype != "F32" && info.dtype != "F16" && info.dtype != "BF16") ||
      !file.read_tensor_data(name, bytes))
    throw invalid("missing or incompatible tensor " + name);
  auto values = HFModel::to_float32(bytes, info.dtype);
  if (values.size() != elements(shape))
    throw invalid("invalid tensor extent " + name);
  return values;
}

Floats gguf_parameter(const gguf::Document &file, const std::string &name,
                      const Shape &shape) {
  const auto found = file.get_tensors().find(name);
  if (found == file.get_tensors().end() ||
      !std::equal(shape.rbegin(), shape.rend(), found->second.dims.begin(),
                  found->second.dims.end()))
    throw invalid("missing or incompatible tensor " + name);
  const auto type = found->second.type;
  const auto geometry = gguf::Document::tensor_type_geometry(type);
  const auto payload = file.retained_tensor_view(found->second).bytes();
  if (!geometry || shape.back() % geometry->block_values != 0)
    throw invalid("invalid tensor encoding " + name);
  Floats values(elements(shape));
  if (payload.size() !=
      product(values.size() / geometry->block_values, geometry->block_bytes))
    throw invalid("invalid tensor extent " + name);
  if (type == 0) {
    std::memcpy(values.data(), payload.data(), payload.size());
  } else if (type == 1 || type == 30) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      std::uint16_t bits;
      std::memcpy(&bits, payload.data() + i * sizeof(bits), sizeof(bits));
      values[i] = type == 1 ? bytes::binary16(bits) : bytes::bfloat16(bits);
    }
  } else {
    const auto format = direct_packed_weight_format(geometry->physical_format);
    const auto width = geometry->block_values;
    const auto block_bytes = geometry->block_bytes;
    for (std::size_t i = 0; i < values.size() / width; ++i)
      decode_direct_packed_cpu_block(
          format, payload.subspan(i * block_bytes, block_bytes),
          std::span(values).subspan(i * width, width));
  }
  return values;
}

template <class Read>
void load_weights(Package &model, const std::vector<LayerSource> &layers,
                  bool hf, Read read) {
  const auto width = model.width;
  const auto target = model.target_width;
  model.pre_projection =
      read(hf ? "pre_projection.weight" : "nextn.pre_projection.weight",
           {width, product(2, target)});
  model.post_projection =
      read(hf ? "post_projection.weight" : "nextn.post_projection.weight",
           {target, width});
  model.output_norm =
      read(hf ? "model.norm.weight" : "output_norm.weight", {width});
  model.output = read(hf ? "model.embed_tokens.weight" : "token_embd.weight",
                      {model.vocabulary, width});

  model.layers.reserve(layers.size());
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const auto &layer = layers[i];
    const auto prefix =
        (hf ? "model.layers." : "blk.") + std::to_string(i) + ".";
    const auto param = [&](const char *hf_name, const char *gguf_name,
                           const Shape &shape) {
      return read(prefix + (hf ? hf_name : gguf_name), shape);
    };
    const auto &attention = layer.sliding ? model.sliding : model.full;
    const auto q = product(attention.query_heads, attention.kv.width);
    const auto ff = layer.intermediate_width;
    model.layers.push_back(
        {layer.sliding,
         param("input_layernorm.weight", "attn_norm.weight", {width}),
         param("self_attn.q_proj.weight", "attn_q.weight", {q, width}),
         param("self_attn.q_norm.weight", "attn_q_norm.weight",
               {attention.kv.width}),
         param("self_attn.o_proj.weight", "attn_output.weight", {width, q}),
         param("post_attention_layernorm.weight", "post_attention_norm.weight",
               {width}),
         param("pre_feedforward_layernorm.weight", "ffn_norm.weight", {width}),
         param("mlp.gate_proj.weight", "ffn_gate.weight", {ff, width}),
         param("mlp.up_proj.weight", "ffn_up.weight", {ff, width}),
         param("mlp.down_proj.weight", "ffn_down.weight", {width, ff}),
         param("post_feedforward_layernorm.weight", "post_ffw_norm.weight",
               {width}),
         param("layer_scalar", "layer_output_scale.weight", {1}).front()});
  }
}

std::size_t dimension(const Json &config, const char *name) {
  return positive(config.at(name).get<std::int64_t>(), name);
}

Attention hf_attention(const Json &text, bool sliding) {
  const auto &rope = text.at("rope_parameters")
                         .at(sliding ? "sliding_attention" : "full_attention");
  const auto width = dimension(text, sliding ? "head_dim" : "global_head_dim");
  const auto theta =
      positive_scalar(rope.at("rope_theta").get<float>(), "rope_theta");
  const auto type = rope.at("rope_type").get<std::string>();
  if (type != "default" && type != "proportional")
    throw invalid("unsupported rotary frequency policy");
  const auto partial = positive_scalar(
      rope.value("partial_rotary_factor", 1.0F), "partial_rotary_factor");
  if (partial > 1.0F || (type == "default" && partial != 1.0F))
    throw invalid("invalid rotary extent");
  const auto global_heads = text.find("num_global_key_value_heads");
  const auto heads =
      !sliding && global_heads != text.end() && !global_heads->is_null()
          ? positive(global_heads->get<std::int64_t>(), global_heads.key())
          : dimension(text, "num_key_value_heads");
  Attention result{
      {heads, width},
      dimension(text, "num_attention_heads"),
      inverse_frequencies(
          width,
          static_cast<std::size_t>(partial * static_cast<float>(width / 2)),
          theta)};
  validate_attention(result);
  return result;
}

void load_ordered_head(Package &model, HFModel &file, const Json &config) {
  const auto count = dimension(config, "num_centroids");
  const auto top_k = dimension(config, "centroid_intermediate_top_k");
  if (top_k > count || model.vocabulary % count != 0)
    throw invalid("incompatible centroid geometry");
  const std::string name = "masked_embedding.token_ordering";
  HFModel::TensorInfo info;
  std::vector<std::uint8_t> raw;
  if (!file.get_tensor_info(name, info) ||
      info.shape != Shape{model.vocabulary} || info.dtype != "I64" ||
      !file.read_tensor_data(name, raw) ||
      raw.size() != product(model.vocabulary, sizeof(std::int64_t)))
    throw invalid("missing or incompatible tensor " + name);
  std::vector<bool> seen(model.vocabulary);
  model.ordered.token_order.reserve(model.vocabulary);
  for (std::size_t i = 0; i < model.vocabulary; ++i) {
    std::int64_t token;
    std::memcpy(&token, raw.data() + i * sizeof(token), sizeof(token));
    const auto index = checked::try_narrow<std::size_t>(token);
    if (!index || index.value() >= seen.size() || seen[index.value()])
      throw invalid("token ordering is not a vocabulary permutation");
    seen[index.value()] = true;
    model.ordered.token_order.push_back(index.value());
  }
  model.ordered.centroids = hf_parameter(
      file, "masked_embedding.centroids.weight", {count, model.width});
  model.ordered.top_k = top_k;
}

std::vector<std::string> load_hf_vocabulary(
    const std::filesystem::path &directory, std::size_t vocabulary) {
  const auto path = directory / "tokenizer.json";
  if (!std::filesystem::is_regular_file(path))
    return {}; // A numerical reference may intentionally load weights only.
  const auto contents = file_io::read_binary_until_stream_stop(path);
  if (!contents)
    throw invalid("cannot read assistant tokenizer");
  const auto tokenizer = Json::parse(contents.value());
  const auto &vocab = tokenizer.at("model").at("vocab");
  std::vector<std::string> result(vocabulary);
  const auto set = [&](std::size_t id, const Json &spelling) {
    if (id >= result.size())
      throw invalid("assistant tokenizer token ID exceeds its vocabulary");
    result[id] = spelling.get<std::string>();
  };
  if (vocab.is_object()) {
    for (const auto &[spelling, id] : vocab.items())
      set(id.get<std::size_t>(), spelling);
  } else if (vocab.is_array()) {
    for (std::size_t id = 0; id < vocab.size(); ++id)
      set(id, vocab.at(id).at(0));
  } else {
    throw invalid("unsupported assistant tokenizer vocabulary");
  }
  if (const auto added = tokenizer.find("added_tokens"); added != tokenizer.end())
    for (const auto &token : *added)
      set(token.at("id").get<std::size_t>(), token.at("content"));
  return result;
}

Package load_hf(const std::filesystem::path &directory) {
  HFModel reader;
  if (!reader.load_config(directory.string()) ||
      !reader.load_tensor_metadata(directory.string()))
    throw invalid("cannot open Hugging Face package " + directory.string());
  const auto &config = reader.get_config();
  const auto type = config.at("model_type").get<std::string>();
  if (type != "gemma4_assistant" && type != "gemma4_unified_assistant")
    throw invalid("Hugging Face model type is not a Gemma 4 assistant");
  const auto &text = config.at("text_config");
  const auto count = dimension(text, "num_hidden_layers");
  if (dimension(text, "num_kv_shared_layers") != count ||
      text.value("attention_bias", false) ||
      text.value("enable_moe_block", false) ||
      text.value("hidden_size_per_layer_input", 0) != 0 ||
      text.value("use_double_wide_mlp", false) ||
      !config.value("tie_word_embeddings", true) ||
      text.value("hidden_activation", "") != "gelu_pytorch_tanh")
    throw invalid("unsupported assistant layer configuration");
  Package model{};
  model.width = dimension(text, "hidden_size");
  model.target_width = dimension(config, "backbone_hidden_size");
  model.vocabulary = dimension(text, "vocab_size");
  model.vocabulary_pieces = load_hf_vocabulary(directory, model.vocabulary);
  model.window = dimension(text, "sliding_window");
  model.epsilon =
      positive_scalar(text.at("rms_norm_eps").get<float>(), "rms_norm_eps");
  model.sliding = hf_attention(text, true);
  model.full = hf_attention(text, false);
  const auto intermediate = dimension(text, "intermediate_size");
  const auto types = text.at("layer_types").get<std::vector<std::string>>();
  if (types.size() != count)
    throw invalid("attention pattern length disagrees with layer count");
  std::vector<LayerSource> layers;
  for (const auto &name : types) {
    if (name != "sliding_attention" && name != "full_attention")
      throw invalid("unknown layer attention type " + name);
    layers.push_back({name == "sliding_attention", intermediate});
  }
  load_weights(model, layers, true,
               [&](const std::string &name, const Shape &shape) {
                 return hf_parameter(reader, name, shape);
               });
  if (config.value("use_ordered_embeddings", false))
    load_ordered_head(model, reader, config);
  return model;
}

using MetadataArray = std::vector<gguf::Document::MetadataValue>;

std::size_t layer_dimension(const gguf::Document &file, const std::string &key,
                            std::size_t index, std::size_t layers) {
  const auto *array = file.get_metadata_value<MetadataArray>(key);
  if (!array)
    return positive(file.get_int(key), key);
  if (array->size() != layers)
    throw invalid("invalid per-layer array " + key);
  return std::visit(
      [&](const auto &value) -> std::size_t {
        using Value = std::decay_t<decltype(value)>;
        if constexpr (std::is_integral_v<Value> &&
                      !std::is_same_v<Value, bool>) {
          const auto result = checked::try_narrow<std::size_t>(value);
          if (result && result.value() > 0)
            return result.value();
        }
        throw invalid("invalid per-layer dimension " + key);
      },
      (*array)[index].value);
}

Package load_gguf(const std::filesystem::path &path) {
  constexpr std::string_view prefix = "gemma4-assistant.";
  const auto key = [&](std::string_view suffix) {
    return std::string(prefix) + std::string(suffix);
  };
  gguf::Document reader;
  const auto file = std::make_shared<const file_io::ReadOnlyMappedFile>(
      path, "Gemma 4 MTP assistant GGUF");
  const auto payload = file->bytes();
  const auto view = bytes::try_immutable_byte_view(
      file, payload, bytes::try_byte_range(0, payload.size()).value());
  if (!view || !reader.load(view.value(), path.string()))
    throw invalid("cannot read GGUF " + path.string());
  const auto *architecture =
      reader.get_metadata_value<std::string>("general.architecture");
  if (!architecture || *architecture != "gemma4-assistant")
    throw invalid("GGUF architecture is not gemma4-assistant");
  const auto size = [&](std::string_view name) {
    return positive(reader.get_int(key(name)), key(name));
  };
  const auto count = size("block_count");
  if (size("attention.shared_kv_layers") != count ||
      size("nextn_predict_layers") != count ||
      reader.get_int(key("embedding_length_per_layer_input")) != 0)
    throw invalid("unsupported GGUF assistant layer configuration");
  if (reader.get_tensors().contains("masked_embd_centroids.weight") ||
      reader.get_tensors().contains("masked_embd_ordering"))
    throw invalid("an assistant with ordered embeddings requires its Hugging "
                  "Face package");
  const auto *pattern = reader.get_metadata_value<MetadataArray>(
      key("attention.sliding_window_pattern"));
  if (!pattern || pattern->size() != count)
    throw invalid("incompatible GGUF attention pattern");

  Package model{};
  model.width = size("embedding_length");
  model.target_width = size("embedding_length_out");
  const auto *vocab = reader.get_metadata_value<MetadataArray>(
      "tokenizer.ggml.tokens");
  if (!vocab || vocab->empty())
    throw invalid("GGUF vocabulary is empty");
  model.vocabulary = vocab->size();
  model.vocabulary_pieces.reserve(model.vocabulary);
  for (const auto &piece : *vocab) {
    const auto *spelling = std::get_if<std::string>(&piece.value);
    if (!spelling)
      throw invalid("GGUF vocabulary contains a non-string token");
    model.vocabulary_pieces.push_back(*spelling);
  }
  model.window = size("attention.sliding_window");
  model.epsilon =
      positive_scalar(reader.get_float(key("attention.layer_norm_rms_epsilon")),
                      "GGUF RMS epsilon");

  std::vector<LayerSource> layers;
  layers.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto *sliding = std::get_if<bool>(&(*pattern)[i].value);
    if (!sliding)
      throw invalid("invalid GGUF attention pattern member");
    const auto name = [&](std::string_view field) {
      return *sliding ? std::string(field) + "_swa" : std::string(field);
    };
    auto &attention = *sliding ? model.sliding : model.full;
    const auto width = size(name("attention.key_length"));
    if (size(name("attention.value_length")) != width ||
        size(name("rope.dimension_count")) != width)
      throw invalid("incompatible GGUF K/V or rotary widths");
    const auto kv_heads =
        layer_dimension(reader, key("attention.head_count_kv"), i, count);
    const auto q_heads =
        layer_dimension(reader, key("attention.head_count"), i, count);
    if (attention.kv.heads != 0 &&
        (attention.kv.heads != kv_heads || attention.query_heads != q_heads))
      throw invalid(
          "GGUF layers of the same attention type disagree on head count");
    if (attention.kv.heads == 0) {
      const auto theta = positive_scalar(
          reader.get_float(key(name("rope.freq_base"))), "GGUF RoPE theta");
      attention = {{kv_heads, width},
                   q_heads,
                   inverse_frequencies(width, width / 2, theta)};
      validate_attention(attention);
      if (!*sliding) {
        const auto factors =
            gguf_parameter(reader, "rope_freqs.weight", {width / 2});
        for (std::size_t pair = 0; pair < factors.size(); ++pair)
          attention.inverse_frequencies[pair] /=
              positive_scalar(factors[pair], "GGUF RoPE frequency factor");
      }
    }
    layers.push_back(
        {*sliding,
         layer_dimension(reader, key("feed_forward_length"), i, count)});
  }
  if (model.sliding.kv.heads == 0 || model.full.kv.heads == 0)
    throw invalid("GGUF must describe both shared attention types");
  load_weights(model, layers, false,
               [&](const std::string &name, const Shape &shape) {
                 return gguf_parameter(reader, name, shape);
               });
  return model;
}

float projection_dot(std::span<const float> input, const float *weight) {
  // Independent lanes let the compiler vectorize without fast-math or
  // contracting FP32 products. The scalar remainder preserves odd widths.
  std::array<float, 16> sum{};
  const auto vector_end = input.size() / sum.size() * sum.size();
  for (std::size_t column = 0; column < vector_end; column += sum.size())
    for (std::size_t lane = 0; lane < sum.size(); ++lane)
      sum[lane] += input[column + lane] * weight[column + lane];
  return std::inner_product(input.begin() + vector_end, input.end(),
                            weight + vector_end,
                            std::accumulate(sum.begin(), sum.end(), 0.0F));
}

void matvec(std::span<const float> weight, std::span<const float> input,
            std::span<float> output) {
  ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::MtpProjection);
  for (std::size_t row = 0; row < output.size(); ++row)
    output[row] = std::inner_product(input.begin(), input.end(),
                                     weight.data() + row * input.size(), 0.0F);
}

void rms_norm(std::span<const float> input, std::span<const float> weight,
              float epsilon, std::span<float> output) {
  const auto square =
      std::inner_product(input.begin(), input.end(), input.begin(), 0.0F);
  const auto scale =
      1.0F / std::sqrt(square / static_cast<float>(input.size()) + epsilon);
  for (std::size_t i = 0; i < input.size(); ++i)
    output[i] = (input[i] * scale) * weight[i];
}

struct VisibleKv {
  std::size_t tokens;
  std::span<const float> keys;
  std::span<const float> values;
};

VisibleKv visible_kv(const Gemma4MtpKvView &view, std::size_t committed_tokens,
                     std::size_t head_stride, std::size_t window) {
  const auto count = std::min(committed_tokens, window);
  const auto first = committed_tokens - count;
  if (count == 0 || view.keys.size() != view.values.size() ||
      view.keys.size() % head_stride != 0 || view.first_position > first ||
      committed_tokens - view.first_position > view.keys.size() / head_stride)
    throw invalid(
        "target KV view does not cover the requested committed prefix");
  const auto begin = (first - view.first_position) * head_stride;
  const auto length = count * head_stride;
  return {count, view.keys.subspan(begin, length),
          view.values.subspan(begin, length)};
}

template <class VisitRows>
void cross_attention(Gemma4MtpAttentionGeometry geometry,
                     std::span<const float> query, std::span<float> output,
                     const VisitRows &visit) {
  const auto width = geometry.width;
  if (!width || !geometry.heads || query.empty() ||
      query.size() != output.size() || query.size() % width != 0 ||
      (query.size() / width) % geometry.heads != 0)
    process_fatal_invariant("Gemma 4 MTP cross-attention query geometry");
  const auto query_heads = query.size() / width;
  const auto group_size = query_heads / geometry.heads;
  for (std::size_t head = 0; head < query_heads; ++head) {
    const auto q = query.subspan(head * width, width);
    auto result = output.subspan(head * width, width);
    std::fill(result.begin(), result.end(), 0.0F);
    // Online softmax keeps the workspace independent of context length.
    float peak = -std::numeric_limits<float>::infinity();
    float sum = 0.0F;
    visit(head / group_size,
          [&](std::span<const float> key, std::span<const float> value) {
            const float score =
                std::inner_product(q.begin(), q.end(), key.begin(), 0.0F);
            const auto next_peak = std::max(score, peak);
            const auto keep = std::exp(peak - next_peak);
            const auto weight = std::exp(score - next_peak);
            for (std::size_t i = 0; i < width; ++i)
              result[i] = result[i] * keep + weight * value[i];
            sum = sum * keep + weight;
            peak = next_peak;
          });
    for (auto &coordinate : result)
      coordinate /= sum;
  }
}

class ReferenceAttentionReader final : public Gemma4MtpAttentionReader {
public:
  ReferenceAttentionReader(Gemma4MtpAttentionGeometry geometry, VisibleKv kv)
      : geometry_(geometry), kv_(kv) {}

  void attend(std::span<const float> query, std::span<float> context) override {
    const auto stride = geometry_.width * geometry_.heads;
    cross_attention(geometry_, query, context, [&](auto head, const auto &row) {
      for (std::size_t token = 0; token < kv_.tokens; ++token) {
        const auto offset = token * stride + head * geometry_.width;
        row(kv_.keys.subspan(offset, geometry_.width),
            kv_.values.subspan(offset, geometry_.width));
      }
    });
  }

private:
  Gemma4MtpAttentionGeometry geometry_;
  VisibleKv kv_;
};

void output_logits(const Package &model, std::span<const float> hidden,
                   std::span<float> logits) {
  if (model.ordered.top_k == 0) {
    for (std::size_t token = 0; token < logits.size(); ++token)
      logits[token] = projection_dot(hidden, model.output.data() + token * model.width);
    return;
  }
  const auto &ordered = model.ordered;
  const auto count = ordered.centroids.size() / model.width;
  const auto group_size = model.vocabulary / count;
  Floats scores(count);
  matvec(ordered.centroids, hidden, scores);
  std::vector<std::size_t> groups(count);
  std::iota(groups.begin(), groups.end(), 0);
  std::partial_sort(groups.begin(), groups.begin() + ordered.top_k,
                    groups.end(), [&](auto a, auto b) {
                      return scores[a] > scores[b] ||
                             (scores[a] == scores[b] && a < b);
                    });
  float minimum = std::numeric_limits<float>::infinity();
  std::fill(logits.begin(), logits.end(), minimum);
  for (const auto group : std::span(groups).first(ordered.top_k)) {
    for (const auto token : std::span(ordered.token_order)
                                .subspan(group * group_size, group_size)) {
      logits[token] =
          std::inner_product(hidden.begin(), hidden.end(),
                             model.output.data() + token * model.width, 0.0F);
      minimum = std::min(minimum, logits[token]);
    }
  }
  for (auto &logit : logits)
    if (logit == std::numeric_limits<float>::infinity())
      logit = minimum - 1.0F;
}

// One immutable host token plane can be strided Float32 or canonical block
// KV. Decode a single head into the caller's reusable scratch when needed.
std::span<const float> host_head(const KvTensorLayout &layout,
                                 const float *float_begin, int float_stride,
                                 const std::byte *encoded_begin,
                                 std::size_t encoded_stride, std::size_t token,
                                 std::size_t head, std::span<float> scratch) {
  const auto width = scratch.size();
  if (!layout.block_format)
    return {float_begin + token * static_cast<std::size_t>(float_stride) +
                head * width,
            width};
  constexpr std::size_t block_width = 32;
  const auto groups = (width + block_width - 1) / block_width;
  const auto bytes_per_group = kv_block_payload_bytes(*layout.block_format);
  const auto *encoded = reinterpret_cast<const std::uint8_t *>(
                            encoded_begin + token * encoded_stride) +
                        head * groups * bytes_per_group;
  for (std::size_t group = 0; group < groups; ++group) {
    const auto first = group * block_width;
    decode_kv_block(
        *layout.block_format,
        {encoded + group * bytes_per_group, bytes_per_group},
        scratch.subspan(first, std::min(block_width, width - first)));
  }
  return scratch;
}

void validate_host_plane(const KvTensorLayout &layout, const float *unpacked,
                         int float_stride, const std::byte *packed,
                         std::size_t packed_stride,
                         Gemma4MtpAttentionGeometry geometry) {
  const bool compatible =
      layout.block_format
          ? packed && layout.rotary_dim == 0 &&
                std::cmp_equal(layout.head_count, geometry.heads) &&
                std::cmp_equal(layout.head_dim, geometry.width) &&
                packed_stride == layout.entry_stride_bytes
          : unpacked && layout.element_type == KvElementType::F32 &&
                std::cmp_greater_equal(float_stride,
                                       product(geometry.heads, geometry.width));
  if (!compatible)
    process_fatal_invariant("Gemma 4 MTP committed CPU attention layout");
}

} // namespace

Gemma4MtpAssistant::Gemma4MtpAssistant(std::shared_ptr<const Package> package)
    : package_(std::move(package)) {}

Gemma4MtpAssistant Gemma4MtpAssistant::load(const std::filesystem::path &path) {
  try {
    return Gemma4MtpAssistant(std::make_shared<const Package>(
        std::filesystem::is_directory(path) ? load_hf(path) : load_gguf(path)));
  } catch (const Json::exception &error) {
    throw invalid(error.what());
  }
}

std::size_t Gemma4MtpAssistant::target_hidden_width() const noexcept {
  return package_->target_width;
}

std::size_t Gemma4MtpAssistant::vocabulary_size() const noexcept {
  return package_->vocabulary;
}

std::size_t Gemma4MtpAssistant::sliding_window() const noexcept {
  return package_->window;
}

Gemma4MtpAttentionGeometry
Gemma4MtpAssistant::kv_geometry(bool sliding) const noexcept {
  return sliding ? package_->sliding.kv : package_->full.kv;
}

std::size_t Gemma4MtpAssistant::query_heads(bool sliding) const noexcept {
  return sliding ? package_->sliding.query_heads : package_->full.query_heads;
}

bool Gemma4MtpAssistant::uses_ordered_embeddings() const noexcept {
  return package_->ordered.top_k != 0;
}

std::vector<Gemma4MtpMatrix> Gemma4MtpAssistant::projection_matrices() const {
  const auto &model = *package_;
  std::vector<Gemma4MtpMatrix> matrices;
  matrices.reserve(model.layers.size() * 5 + 3);
  const auto add = [&](std::span<const float> values, std::size_t columns) {
    matrices.push_back({values, values.size() / columns, columns});
  };
  add(model.pre_projection, 2 * model.target_width);
  for (const auto &layer : model.layers) {
    add(layer.query, model.width);
    add(layer.attention_output, layer.query.size() / model.width);
  }
  add(model.post_projection, model.width);
  if (!uses_ordered_embeddings())
    add(model.output, model.width);
  return matrices;
}

std::vector<Gemma4MtpFeedForward> Gemma4MtpAssistant::feed_forward_matrices() const {
  std::vector<Gemma4MtpFeedForward> matrices;
  matrices.reserve(package_->layers.size());
  for (const auto &layer : package_->layers)
    matrices.push_back({layer.gate, layer.up, layer.down, package_->width});
  return matrices;
}

std::vector<std::span<const float>>
Gemma4MtpAssistant::normalization_and_rotary_weights() const {
  const auto &model = *package_;
  std::vector<std::span<const float>> weights{
      model.sliding.inverse_frequencies, model.full.inverse_frequencies,
      model.output_norm};
  weights.reserve(weights.size() + model.layers.size() * 5);
  for (const auto &layer : model.layers)
    weights.insert(weights.end(), {layer.input_norm, layer.query_norm,
        layer.post_attention_norm, layer.ffn_norm, layer.post_ffn_norm});
  return weights;
}

void Gemma4MtpAssistant::validate_target_vocabulary(const Tokenizer &target) const {
  const auto *tokenizer = dynamic_cast<const GenericTokenizer *>(&target);
  if (!tokenizer || package_->vocabulary_pieces.empty())
    throw invalid("both packages must include a tokenizer vocabulary");
  const auto &target_pieces = tokenizer->vocabulary_pieces();
  if (target_pieces.empty() || target_pieces.size() > package_->vocabulary)
    throw invalid("target tokenizer extent disagrees with assistant");
  for (std::size_t id = 0; id < target_pieces.size(); ++id)
    if (target.token_is_generation_legal(static_cast<int>(id)) &&
        package_->vocabulary_pieces[id] != target_pieces[id])
      throw invalid("target tokenizer maps ID " + std::to_string(id) +
                    " to a different token");
}

Gemma4MtpSharedLayers Gemma4MtpAssistant::shared_target_layers(
    const TransformerExecutionConfig &target) const {
  if (target.hidden_width != package_->target_width ||
      target.vocabulary_size != package_->vocabulary)
    throw invalid("target hidden width or vocabulary disagrees with assistant");
  const auto find = [&](bool sliding) {
    for (std::size_t i = target.layer_count; i > 0; --i) {
      const auto layer = i - 1;
      if (target.attention_kind(layer) !=
              TransformerAttentionKind::PagedSoftmax ||
          target.uses_resident_kv(layer) ||
          target.layer_is_sliding(layer) != sliding)
        continue;
      const auto expected = kv_geometry(sliding);
      if (target.kv_heads(layer) != expected.heads ||
          target.attention_head_dimension(layer) != expected.width ||
          target.kv_storage_value_dimension(layer) != expected.width)
        throw invalid("target shared layer has an incompatible KV head layout");
      return layer;
    }
    throw invalid(sliding ? "target has no local KV writer"
                          : "target has no full-attention KV writer");
  };
  return {find(true), find(false)};
}

void Gemma4MtpAssistant::forward_cpu(const Gemma4MtpAssistantInput &input,
                                     std::span<float> logits,
                                     std::span<float> projected_hidden) const {
  const auto &model = *package_;
  const auto sliding = visible_kv(
      input.sliding, input.committed_tokens,
      product(model.sliding.kv.heads, model.sliding.kv.width), model.window);
  const auto full =
      visible_kv(input.full, input.committed_tokens,
                 product(model.full.kv.heads, model.full.kv.width),
                 std::numeric_limits<std::size_t>::max());
  ReferenceAttentionReader sliding_reader(model.sliding.kv, sliding);
  ReferenceAttentionReader full_reader(model.full.kv, full);
  forward_with_target_kv(
      {input.target_token_embedding, input.previous_hidden, input.position},
      {sliding_reader, full_reader}, logits, projected_hidden);
}

void Gemma4MtpAssistant::forward_with_target_kv(
    const Gemma4MtpDraftInput &input, Gemma4MtpTargetKvReaders readers,
    std::span<float> logits, std::span<float> projected_hidden,
    Gemma4MtpProjectionExecutor *projections) const {
  const Gemma4MtpDraftRow row{input, readers, logits, projected_hidden};
  forward_batch({&row, 1}, projections);
}

static Gemma4MtpAttentionProjection assistant_attention_weights(
    const Gemma4MtpAssistant::Package &model, const Layer &layer) {
  const auto &attention = layer.sliding ? model.sliding : model.full;
  return {layer.query, layer.query_norm, attention.inverse_frequencies,
          layer.attention_output, attention.query_heads, model.epsilon, layer.sliding};
}

static std::vector<Gemma4MtpLayerWeights> assistant_layer_weights(
    const Gemma4MtpAssistant::Package &model) {
  std::vector<Gemma4MtpLayerWeights> layers;
  layers.reserve(model.layers.size());
  for (const auto &layer : model.layers)
    layers.push_back({assistant_attention_weights(model, layer),
                      {layer.gate, layer.up, layer.down, model.width},
                      layer.input_norm, layer.post_attention_norm,
                      layer.ffn_norm, layer.post_ffn_norm, layer.output_scale});
  return layers;
}

bool Gemma4MtpAssistant::propose_resident(
    std::span<const Gemma4MtpDraftMember> members, std::size_t eligible_tokens,
    Gemma4MtpProjectionExecutor &projections) const {
  if (uses_ordered_embeddings())
    return false;
  const auto &model = *package_;
  const auto layers = assistant_layer_weights(model);
  return projections.propose_resident(
      {model.pre_projection, layers, model.output_norm, model.output,
       model.post_projection, model.epsilon}, members, eligible_tokens);
}

void Gemma4MtpAssistant::forward_batch(
    std::span<const Gemma4MtpDraftRow> rows,
    Gemma4MtpProjectionExecutor *projections,
    std::span<std::int64_t> candidates, std::size_t eligible_tokens) const {
  if (rows.empty())
    return;
  const auto &model = *package_;
  const auto batch = rows.size();
  const bool device_selection = !candidates.empty();
  if (device_selection && (!projections || uses_ordered_embeddings() ||
      candidates.size() != batch || !eligible_tokens || eligible_tokens > model.vocabulary))
    throw invalid("incompatible device draft selection");
  const auto row = [](std::span<float> buffer, std::size_t width,
                      std::size_t index) {
    return buffer.subspan(index * width, width);
  };
  const auto project = [&](std::span<const float> weight, std::span<float> source,
                           std::span<float> result) {
    if (projections) {
      ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::MtpProjection);
      projections->multiply(weight, source, result, batch);
    } else {
      for (std::size_t index = 0; index < batch; ++index)
        matvec(weight, row(source, source.size() / batch, index),
               row(result, result.size() / batch, index));
    }
  };
  const auto concat_width = product(2, model.target_width);
  Floats concat(product(batch, concat_width));
  for (std::size_t index = 0; index < batch; ++index) {
    const auto &member = rows[index];
    if (member.input.target_token_embedding.size() != model.target_width ||
        member.input.previous_hidden.size() != model.target_width ||
        (!member.projected_hidden.empty() &&
         member.projected_hidden.size() != model.target_width) ||
        member.logits.size() != (device_selection ? 0 : model.vocabulary))
      throw invalid("incompatible target embedding, hidden state or vocabulary");
    auto destination = row(concat, concat_width, index);
    auto hidden = std::ranges::copy(member.input.target_token_embedding,
                                   destination.begin()).out;
    std::ranges::copy(member.input.previous_hidden,
                      hidden);
  }
  Floats previous;
  if (std::ranges::any_of(rows, [](const auto &member) {
        return !member.projected_hidden.empty();
      }))
    previous.resize(product(batch, model.target_width));
  const auto publish_recurrence = [&] {
    for (std::size_t index = 0; index < batch; ++index)
      if (!rows[index].projected_hidden.empty())
        std::ranges::copy(row(previous, model.target_width, index),
                          rows[index].projected_hidden.begin());
  };
  if (device_selection) {
    const auto layers = assistant_layer_weights(model);
    if (projections->forward_resident(
            {model.pre_projection, layers, model.output_norm, model.output,
             model.post_projection, model.epsilon},
            concat, rows, eligible_tokens, candidates, previous)) {
      publish_recurrence();
      return;
    }
  }
  const auto hidden_elements = product(batch, model.width);
  Floats hidden(hidden_elements), normalized(hidden_elements), projected(hidden_elements);
  const auto normalize = [&](Floats &input, std::span<const float> weight,
                             Floats &output) {
    for (std::size_t index = 0; index < batch; ++index)
      rms_norm(row(input, model.width, index), weight, model.epsilon,
               row(output, model.width, index));
  };
  project(model.pre_projection, concat, hidden);
  Floats query, context, gate, up;
  for (const auto &layer : model.layers) {
    const auto &attention = layer.sliding ? model.sliding : model.full;
    const auto width = attention.kv.width;
    const auto q = product(attention.query_heads, width);
    normalize(hidden, layer.input_norm, normalized);
    bool resident = false;
    if (projections) {
      ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::MtpAttention);
      resident = projections->project_resident_attention(
          assistant_attention_weights(model, layer), normalized, rows, projected);
    }
    if (!resident) {
      query.resize(product(batch, q));
      context.resize(query.size());
      project(layer.query, normalized, query);
      for (std::size_t index = 0; index < batch; ++index) {
        const auto &member = rows[index];
        const auto query_row = row(query, q, index);
        for (std::size_t head = 0; head < attention.query_heads; ++head) {
          auto head_query = query_row.subspan(head * width, width);
          rms_norm(head_query, layer.query_norm, model.epsilon, head_query);
        }
        execute_cpu_rotary(query_row, query_row,
                           {1, attention.query_heads, width, width, member.input.position},
                           attention.inverse_frequencies, 1.0F, true);
        ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::MtpAttention);
        (layer.sliding ? member.readers.sliding : member.readers.full)
            .attend(query_row, row(context, q, index));
      }
      project(layer.attention_output, context, projected);
    }
    normalize(projected, layer.post_attention_norm, projected);
    for (std::size_t i = 0; i < hidden.size(); ++i)
      hidden[i] += projected[i];
    normalize(hidden, layer.ffn_norm, normalized);
    if (projections) {
      ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::MtpProjection);
      projections->feed_forward(
          {layer.gate, layer.up, layer.down, model.width}, normalized, projected, batch);
    } else {
      const auto ff = layer.gate.size() / model.width;
      gate.resize(product(batch, ff));
      up.resize(gate.size());
      project(layer.gate, normalized, gate);
      project(layer.up, normalized, up);
      for (std::size_t i = 0; i < gate.size(); ++i)
        gate[i] = cpu_float32_gelu_pytorch_tanh(gate[i]) * up[i];
      project(layer.down, gate, projected);
    }
    normalize(projected, layer.post_ffn_norm, projected);
    for (std::size_t i = 0; i < hidden.size(); ++i)
      hidden[i] = (hidden[i] + projected[i]) * layer.output_scale;
  }
  normalize(hidden, model.output_norm, normalized);
  {
    ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::MtpVocabulary);
    if (device_selection) {
      projections->finish_draft(model.output, model.post_projection,
                                normalized, eligible_tokens, candidates, previous);
    } else if (projections && !uses_ordered_embeddings()) {
      Floats logits(product(batch, model.vocabulary));
      projections->multiply(model.output, normalized, logits, batch);
      for (std::size_t index = 0; index < batch; ++index)
        std::ranges::copy(row(logits, model.vocabulary, index), rows[index].logits.begin());
    } else {
      for (std::size_t index = 0; index < batch; ++index)
        output_logits(model, row(normalized, model.width, index), rows[index].logits);
    }
  }
  if (!previous.empty()) {
    if (!device_selection)
      project(model.post_projection, normalized, previous);
    publish_recurrence();
  }
}

struct Gemma4MtpHostAttentionReader::State {
  Gemma4MtpAttentionGeometry geometry;
  RequestPagedKvCommittedHostView view;
  Floats key_scratch;
  Floats value_scratch;
};

Gemma4MtpHostAttentionReader::Gemma4MtpHostAttentionReader(
    Gemma4MtpAttentionGeometry geometry, RequestPagedKvCommittedHostView view) {
  if (!geometry.heads || !geometry.width || view.ranges().empty())
    process_fatal_invariant("Gemma 4 MTP committed CPU attention is empty");
  for (const auto &range : view.ranges()) {
    validate_host_plane(range.key_layout, range.keys, range.key_row_stride,
                        range.key_bytes, range.key_entry_stride_bytes,
                        geometry);
    validate_host_plane(range.value_layout, range.values,
                        range.value_row_stride, range.value_bytes,
                        range.value_entry_stride_bytes, geometry);
  }
  state_ = std::make_unique<State>(State{geometry, std::move(view),
                                         Floats(geometry.width),
                                         Floats(geometry.width)});
}

Gemma4MtpHostAttentionReader::~Gemma4MtpHostAttentionReader() = default;

void Gemma4MtpHostAttentionReader::attend(std::span<const float> query,
                                          std::span<float> context) {
  cross_attention(
      state_->geometry, query, context, [&](auto head, const auto &row) {
        for (const auto &range : state_->view.ranges()) {
          for (int token = 0; token < range.token_count; ++token) {
            row(host_head(range.key_layout, range.keys, range.key_row_stride,
                          range.key_bytes, range.key_entry_stride_bytes,
                          static_cast<std::size_t>(token), head,
                          state_->key_scratch),
                host_head(range.value_layout, range.values,
                          range.value_row_stride, range.value_bytes,
                          range.value_entry_stride_bytes,
                          static_cast<std::size_t>(token), head,
                          state_->value_scratch));
          }
        }
      });
}

} // namespace vulformer
