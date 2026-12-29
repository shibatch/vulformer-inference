#include "execution/architectures/paged_transformer/smollm3/smollm3_hf_adapter.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vulformer {
namespace {

std::size_t resolved_size(const nlohmann::json &source, const char *key,
                          std::size_t default_value) {
  if (!source.contains(key))
    return default_value;
  const auto &value = source.at(key);
  if (!value.is_number_integer())
    throw std::runtime_error(std::string("SmolLM3 config field is invalid: ") +
                             key);
  std::uint64_t resolved = 0;
  if (value.is_number_unsigned()) {
    resolved = value.get<std::uint64_t>();
  } else {
    const auto signed_value = value.get<std::int64_t>();
    if (signed_value <= 0)
      throw std::runtime_error(
          std::string("SmolLM3 config field is unsupported: ") + key);
    resolved = static_cast<std::uint64_t>(signed_value);
  }
  if (resolved == 0 || resolved > std::numeric_limits<std::size_t>::max())
    throw std::runtime_error(
        std::string("SmolLM3 config field is unsupported: ") + key);
  return static_cast<std::size_t>(resolved);
}

float resolved_float(const nlohmann::json &source, const char *key,
                     float default_value) {
  if (!source.contains(key))
    return default_value;
  const auto &value = source.at(key);
  if (!value.is_number())
    throw std::runtime_error(std::string("SmolLM3 config field is invalid: ") +
                             key);
  const auto resolved = value.get<float>();
  if (!std::isfinite(resolved) || resolved <= 0.0F)
    throw std::runtime_error(
        std::string("SmolLM3 config field is unsupported: ") + key);
  return resolved;
}

bool resolved_bool(const nlohmann::json &source, const char *key,
                   bool default_value) {
  if (!source.contains(key))
    return default_value;
  if (!source.at(key).is_boolean())
    throw std::runtime_error(std::string("SmolLM3 config field is invalid: ") +
                             key);
  return source.at(key).get<bool>();
}

std::string resolved_string(const nlohmann::json &source, const char *key,
                            std::string default_value) {
  if (!source.contains(key))
    return default_value;
  if (!source.at(key).is_string())
    throw std::runtime_error(std::string("SmolLM3 config field is invalid: ") +
                             key);
  return source.at(key).get<std::string>();
}

TransformerLayerSchedule resolve_rope_schedule(const nlohmann::json &source,
                                               std::size_t layer_count) {
  std::vector<std::uint8_t> result;
  result.reserve(layer_count);
  if (source.contains("no_rope_layers") &&
      !source.at("no_rope_layers").is_null()) {
    const auto &values = source.at("no_rope_layers");
    if (!values.is_array() || values.size() < layer_count)
      throw std::runtime_error("unsupported SmolLM3 no-RoPE schedule length");
    for (std::size_t index = 0; index < values.size(); ++index) {
      const auto &value = values.at(index);
      std::uint8_t resolved = 0;
      if (value.is_boolean()) {
        resolved = static_cast<std::uint8_t>(value.get<bool>());
      } else if (value.is_number_unsigned()) {
        const auto integer = value.get<std::uint64_t>();
        if (integer > 1)
          throw std::runtime_error(
              "unsupported SmolLM3 no-RoPE schedule value");
        resolved = static_cast<std::uint8_t>(integer);
      } else if (value.is_number_integer()) {
        const auto integer = value.get<std::int64_t>();
        if (integer != 0 && integer != 1)
          throw std::runtime_error(
              "unsupported SmolLM3 no-RoPE schedule value");
        resolved = static_cast<std::uint8_t>(integer);
      } else {
        throw std::runtime_error("unsupported SmolLM3 no-RoPE schedule value");
      }
      if (index < layer_count)
        result.push_back(resolved);
    }
  } else {
    std::uint64_t interval = 4;
    if (source.contains("no_rope_layer_interval")) {
      const auto &value = source.at("no_rope_layer_interval");
      if (!value.is_number_integer())
        throw std::runtime_error("unsupported SmolLM3 no-RoPE layer interval");
      if (value.is_number_unsigned()) {
        interval = value.get<std::uint64_t>();
      } else {
        const auto signed_interval = value.get<std::int64_t>();
        interval =
            signed_interval < 0
                ? std::uint64_t{0} - static_cast<std::uint64_t>(signed_interval)
                : static_cast<std::uint64_t>(signed_interval);
      }
      if (!interval)
        throw std::runtime_error("unsupported SmolLM3 no-RoPE layer interval");
    }
    for (std::size_t layer = 0; layer < layer_count; ++layer)
      result.push_back(
          static_cast<std::uint8_t>(layer % interval != interval - 1));
  }
  if (result.empty())
    throw std::runtime_error("unsupported empty SmolLM3 no-RoPE schedule");
  return TransformerLayerSchedule::from_binary_values(std::move(result),
                                                      layer_count);
}

void validate_layer_types(const nlohmann::json &source,
                          std::size_t layer_count) {
  if (!source.contains("layer_types") || source.at("layer_types").is_null())
    return;
  const auto &types = source.at("layer_types");
  if (!types.is_array() || types.size() < layer_count)
    throw std::runtime_error("unsupported SmolLM3 layer-type schedule");
  for (const auto &type : types)
    if (!type.is_string() || type.get<std::string>() != "full_attention")
      throw std::runtime_error("unsupported SmolLM3 attention semantics");
}

} // namespace

Transformers453SmolLM3ResolvedConfig
resolve_transformers_4_53_0_smollm3_config(const nlohmann::json &source) {
  if (!source.contains("model_type") || !source.at("model_type").is_string() ||
      source.at("model_type").get<std::string>() != "smollm3")
    throw std::runtime_error(
        "Transformers 4.53.0 SmolLM3 resolver requires model_type smollm3");

  Transformers453SmolLM3ResolvedConfig result;
  result.hidden_act = resolved_string(source, "hidden_act", "silu");
  result.hidden_size = resolved_size(source, "hidden_size", 2048);
  result.intermediate_size = resolved_size(source, "intermediate_size", 11008);
  result.num_hidden_layers =
      resolve_transformers_4_53_0_smollm3_layer_count(source);
  result.num_attention_heads = resolved_size(source, "num_attention_heads", 16);
  if (!source.contains("num_key_value_heads")) {
    result.num_key_value_heads = 4;
  } else if (source.at("num_key_value_heads").is_null()) {
    result.num_key_value_heads = result.num_attention_heads;
  } else {
    result.num_key_value_heads =
        resolved_size(source, "num_key_value_heads", 4);
  }
  result.vocab_size = resolved_size(source, "vocab_size", 128256);
  result.max_position_embeddings =
      resolved_size(source, "max_position_embeddings", 32768);
  result.rms_norm_eps = resolved_float(source, "rms_norm_eps", 1e-6F);
  result.rope_theta = resolved_float(source, "rope_theta", 2000000.0F);
  result.tie_word_embeddings =
      resolved_bool(source, "tie_word_embeddings", true);
  result.attention_bias = resolved_bool(source, "attention_bias", false);
  result.use_sliding_window =
      resolved_bool(source, "use_sliding_window", false);
  if (source.contains("head_dim"))
    result.head_dim = resolved_size(source, "head_dim", 0);
  result.has_rope_scaling =
      source.contains("rope_scaling") && !source.at("rope_scaling").is_null();
  validate_layer_types(source, result.num_hidden_layers);
  result.uses_rope = resolve_rope_schedule(source, result.num_hidden_layers);
  return result;
}

std::size_t
resolve_transformers_4_53_0_smollm3_layer_count(const nlohmann::json &source) {
  if (!source.contains("model_type") || !source.at("model_type").is_string() ||
      source.at("model_type").get<std::string>() != "smollm3")
    throw std::runtime_error(
        "Transformers 4.53.0 SmolLM3 resolver requires model_type smollm3");
  return resolved_size(source, "num_hidden_layers", 36);
}

SmolLM3ResolvedConfig
resolve_hf_smollm3_dense_config(const nlohmann::json &source) {
  const auto resolved = resolve_transformers_4_53_0_smollm3_config(source);
  if (resolved.hidden_act != "silu" || resolved.attention_bias ||
      resolved.use_sliding_window || resolved.has_rope_scaling)
    throw std::runtime_error("unsupported SmolLM3 configuration");

  SmolLM3ResolvedConfig config;
  config.vocabulary_size = resolved.vocab_size;
  config.hidden_width = resolved.hidden_size;
  config.intermediate_width = resolved.intermediate_size;
  config.layer_count = resolved.num_hidden_layers;
  config.maximum_sequence_length = resolved.max_position_embeddings;
  config.query_head_count = resolved.num_attention_heads;
  config.kv_head_count = resolved.num_key_value_heads;
  config.head_dimension = resolved.head_dim.value_or(
      resolved.hidden_size / resolved.num_attention_heads);
  config.rms_norm_epsilon = resolved.rms_norm_eps;
  config.rope_theta = resolved.rope_theta;
  config.tied_embeddings = resolved.tie_word_embeddings;
  config.rotary_dimension = config.head_dimension;
  config.rope_scaling_factor = 1.0F;
  config.rope_type = "default";
  config.activation = "silu";
  config.split_half_rope = true;
  config.uses_rope = resolved.uses_rope;
  return config;
}

} // namespace vulformer
