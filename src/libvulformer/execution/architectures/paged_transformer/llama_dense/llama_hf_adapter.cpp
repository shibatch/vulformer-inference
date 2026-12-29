#include "execution/architectures/paged_transformer/llama_dense/llama_hf_adapter.hpp"

#include "core/checked/checked.hpp"
#include "model/rotary/power_frequencies.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vulformer {
namespace {

std::size_t required_size(const nlohmann::json &config, const char *key) {
  if (!config.contains(key) || !config.at(key).is_number_integer())
    throw std::runtime_error(
        std::string("dense Llama config field is invalid: ") + key);
  const auto &value = config.at(key);
  std::uint64_t resolved = 0;
  if (value.is_number_unsigned()) {
    resolved = value.get<std::uint64_t>();
  } else {
    const auto signed_value = value.get<std::int64_t>();
    if (signed_value <= 0)
      throw std::runtime_error(
          std::string("dense Llama config field is unsupported: ") + key);
    resolved = static_cast<std::uint64_t>(signed_value);
  }
  const auto narrowed = checked::try_narrow<std::size_t>(resolved);
  if (!resolved || !narrowed)
    throw std::runtime_error(
        std::string("dense Llama config field is unsupported: ") + key);
  return narrowed.value();
}

std::vector<float> resolve_rope_frequencies(const nlohmann::json &scaling,
                                            std::size_t dimension, float theta,
                                            float &factor, std::string &type) {
  if (!scaling.is_object() || dimension == 0 || dimension % 2 != 0 ||
      !std::isfinite(theta) || theta <= 0.0F)
    throw std::runtime_error("invalid dense Llama RoPE scaling");
  const auto type_field = scaling.contains("rope_type") ? "rope_type" : "type";
  if (!scaling.contains(type_field) || !scaling.at(type_field).is_string() ||
      !scaling.contains("factor") || !scaling.at("factor").is_number())
    throw std::runtime_error("invalid dense Llama RoPE scaling");
  type = scaling.at(type_field).get<std::string>();
  factor = scaling.at("factor").get<float>();
  if (!std::isfinite(factor) || factor < 1.0F ||
      (type != "linear" && type != "llama3"))
    throw std::runtime_error("unsupported dense Llama RoPE scaling");
  std::vector<float> result(dimension / 2);
  float low_factor = 1.0F;
  float high_factor = 1.0F;
  std::size_t original_context = 0;
  if (type == "llama3") {
    if (!scaling.contains("low_freq_factor") ||
        !scaling.at("low_freq_factor").is_number() ||
        !scaling.contains("high_freq_factor") ||
        !scaling.at("high_freq_factor").is_number() ||
        !scaling.contains("original_max_position_embeddings") ||
        !scaling.at("original_max_position_embeddings").is_number_integer())
      throw std::runtime_error("invalid dense Llama 3 RoPE scaling");
    low_factor = scaling.at("low_freq_factor").get<float>();
    high_factor = scaling.at("high_freq_factor").get<float>();
    const auto original =
        scaling.at("original_max_position_embeddings").get<std::int64_t>();
    if (!std::isfinite(low_factor) || !std::isfinite(high_factor) ||
        low_factor <= 0.0F || high_factor <= low_factor || original <= 0)
      throw std::runtime_error("invalid dense Llama 3 RoPE scaling");
    original_context = static_cast<std::size_t>(original);
  }
  for (std::size_t pair = 0; pair < result.size(); ++pair) {
    float frequency = std::pow(theta, -static_cast<float>(pair * 2) /
                                          static_cast<float>(dimension));
    if (type == "linear") {
      frequency /= factor;
    }
    result[pair] = frequency;
  }
  if (type == "llama3")
    scale_rotary_frequencies_by_wavelength_float32(
        result, factor, low_factor, high_factor, original_context);
  return result;
}

} // namespace

LlamaDenseResolvedConfig
resolve_hf_llama_dense_config(const nlohmann::json &source) {
  if (source.value("model_type", std::string{}) != "llama")
    throw std::runtime_error("unsupported dense Llama configuration");
  if (source.contains("rope_parameters") &&
      !source.at("rope_parameters").is_null() &&
      !source.at("rope_parameters").is_object())
    throw std::runtime_error("unsupported dense Llama RoPE parameters");
  const auto rope = source.contains("rope_parameters") &&
                            source.at("rope_parameters").is_object()
                        ? source.at("rope_parameters")
                        : nlohmann::json::object();
  const auto nested_rope_type = rope.value("rope_type", std::string("default"));
  if (source.value("hidden_act", "") != "silu" ||
      source.value("attention_bias", false) ||
      source.value("mlp_bias", false) ||
      source.value("use_sliding_window", false) ||
      nested_rope_type != "default" || rope.value("factor", 1.0F) != 1.0F)
    throw std::runtime_error("unsupported dense Llama configuration");

  LlamaDenseResolvedConfig config;
  config.hidden_width = required_size(source, "hidden_size");
  config.query_head_count = required_size(source, "num_attention_heads");
  config.kv_head_count = required_size(source, "num_key_value_heads");
  config.head_dimension =
      source.contains("head_dim") && source.at("head_dim").is_number_integer()
          ? required_size(source, "head_dim")
          : config.hidden_width / config.query_head_count;
  config.layer_count = required_size(source, "num_hidden_layers");
  config.vocabulary_size = required_size(source, "vocab_size");
  config.intermediate_width = required_size(source, "intermediate_size");
  config.maximum_sequence_length =
      required_size(source, "max_position_embeddings");
  config.rms_norm_epsilon = source.value("rms_norm_eps", 0.0F);
  config.rope_theta =
      rope.value("rope_theta", source.value("rope_theta", 0.0F));
  config.tied_embeddings = source.value("tie_word_embeddings", false);
  config.rotary_dimension = config.head_dimension;
  config.rope_scaling_factor = 1.0F;
  config.rope_type = "default";
  if (source.contains("rope_scaling") && !source.at("rope_scaling").is_null())
    config.rope_inverse_frequencies = resolve_rope_frequencies(
        source.at("rope_scaling"), config.head_dimension, config.rope_theta,
        config.rope_scaling_factor, config.rope_type);
  config.activation = "silu";
  config.split_half_rope = true;
  config.uses_rope = TransformerLayerSchedule::all_rope(config.layer_count);
  return config;
}

} // namespace vulformer
