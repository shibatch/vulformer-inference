#include "model/hf/hf_config_utils.hpp"
#include "model_utils.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vulformer {

namespace {

void throw_invalid_type(std::string_view key, std::string_view expected, std::string_view actual) {
    throw std::runtime_error(std::string("HF config key '") + std::string(key) + "' has invalid type: expected " + std::string(expected) + ", got " + std::string(actual));
}

void throw_missing(std::string_view key) {
    throw std::runtime_error(std::string("HF config key '") + std::string(key) + "' is missing or null");
}

float parse_rope_attention_factor(const nlohmann::json& rope_config,
                                  const std::string& rope_type,
                                  float factor) {
    if (rope_config.contains("attention_factor") &&
        !rope_config.at("attention_factor").is_null()) {
        return hf_config_get_required<float>(rope_config, "attention_factor");
    }
    if (rope_type != "yarn") {
        return hf_config_get_opt<float>(rope_config, "mscale", 1.0f);
    }

    auto yarn_mscale = [](float scale, float multiplier) {
        return scale <= 1.0f ? 1.0f : 0.1f * multiplier * std::log(scale) + 1.0f;
    };
    const bool has_mscale = rope_config.contains("mscale") &&
                            !rope_config.at("mscale").is_null();
    const bool has_mscale_all = rope_config.contains("mscale_all_dim") &&
                                !rope_config.at("mscale_all_dim").is_null();
    const float mscale = has_mscale
        ? hf_config_get_required<float>(rope_config, "mscale") : 0.0f;
    const float mscale_all = has_mscale_all
        ? hf_config_get_required<float>(rope_config, "mscale_all_dim") : 0.0f;
    return has_mscale && has_mscale_all && mscale != 0.0f && mscale_all != 0.0f
        ? yarn_mscale(factor, mscale) / yarn_mscale(factor, mscale_all)
        : yarn_mscale(factor, 1.0f);
}

} // namespace

// --- Optional Helpers ---

template <>
int hf_config_get_opt<int>(const nlohmann::json& j, std::string_view key, const int& default_value) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return default_value;
    if (!it->is_number_integer()) {
        throw_invalid_type(key, "integer", it->type_name());
    }
    return it->get<int>();
}

template <>
int64_t hf_config_get_opt<int64_t>(const nlohmann::json& j, std::string_view key, const int64_t& default_value) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return default_value;
    if (!it->is_number_integer()) {
        throw_invalid_type(key, "integer", it->type_name());
    }
    return it->get<int64_t>();
}

template <>
float hf_config_get_opt<float>(const nlohmann::json& j, std::string_view key, const float& default_value) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return default_value;
    if (!it->is_number()) {
        throw_invalid_type(key, "number", it->type_name());
    }
    return it->get<float>();
}

template <>
double hf_config_get_opt<double>(const nlohmann::json& j, std::string_view key, const double& default_value) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return default_value;
    if (!it->is_number()) {
        throw_invalid_type(key, "number", it->type_name());
    }
    return it->get<double>();
}

template <>
bool hf_config_get_opt<bool>(const nlohmann::json& j, std::string_view key, const bool& default_value) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return default_value;
    if (!it->is_boolean()) {
        throw_invalid_type(key, "boolean", it->type_name());
    }
    return it->get<bool>();
}

template <>
std::string hf_config_get_opt<std::string>(const nlohmann::json& j, std::string_view key, const std::string& default_value) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return default_value;
    if (!it->is_string()) {
        throw_invalid_type(key, "string", it->type_name());
    }
    return it->get<std::string>();
}

// --- Required Helpers ---

template <>
int hf_config_get_required<int>(const nlohmann::json& j, std::string_view key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) throw_missing(key);
    if (!it->is_number_integer()) throw_invalid_type(key, "integer", it->type_name());
    return it->get<int>();
}

template <>
int64_t hf_config_get_required<int64_t>(const nlohmann::json& j, std::string_view key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) throw_missing(key);
    if (!it->is_number_integer()) throw_invalid_type(key, "integer", it->type_name());
    return it->get<int64_t>();
}

template <>
float hf_config_get_required<float>(const nlohmann::json& j, std::string_view key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) throw_missing(key);
    if (!it->is_number()) throw_invalid_type(key, "number", it->type_name());
    return it->get<float>();
}

template <>
double hf_config_get_required<double>(const nlohmann::json& j, std::string_view key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) throw_missing(key);
    if (!it->is_number()) throw_invalid_type(key, "number", it->type_name());
    return it->get<double>();
}

template <>
bool hf_config_get_required<bool>(const nlohmann::json& j, std::string_view key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) throw_missing(key);
    if (!it->is_boolean()) throw_invalid_type(key, "boolean", it->type_name());
    return it->get<bool>();
}

template <>
std::string hf_config_get_required<std::string>(const nlohmann::json& j, std::string_view key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) throw_missing(key);
    if (!it->is_string()) throw_invalid_type(key, "string", it->type_name());
    return it->get<std::string>();
}

// --- Complex Helpers ---

std::optional<nlohmann::json> hf_config_get_opt_object(const nlohmann::json& j, std::string_view key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return std::nullopt;
    if (!it->is_object()) {
        throw_invalid_type(key, "object", it->type_name());
    }
    return *it;
}

std::optional<nlohmann::json> hf_config_get_opt_array(const nlohmann::json& j, std::string_view key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return std::nullopt;
    if (!it->is_array()) {
        throw_invalid_type(key, "array", it->type_name());
    }
    return *it;
}

// --- Parser extraction ---

Config parse_hf_config(const nlohmann::json& hf_config) {
    Config config;

    const std::string model_type = hf_config_get_required<std::string>(hf_config, "model_type");
    if (model_type == "gemma3" || model_type == "gemma4") {
        throw std::runtime_error("HuggingFace model type '" + model_type + "' (multimodal wrapper) is not supported yet. Only '" + model_type + "_text' is supported.");
    }
    if (model_type == "gemma4_vision" || model_type == "gemma4_audio") {
        throw std::runtime_error("HuggingFace model type '" + model_type + "' is not supported yet. Only 'gemma4_text' is supported.");
    }

    config.is_gemma3_text = (model_type == "gemma3_text");
    config.is_gemma4_text = (model_type == "gemma4_text");
    config.is_gemma2 = (model_type == "gemma2");
    config.attn_softcap = hf_config_get_opt<float>(hf_config, "attn_logit_softcapping", 0.0f);
    config.final_softcap = hf_config_get_opt<float>(hf_config, "final_logit_softcapping", 0.0f);
    config.rms_norm_eps = hf_config_get_opt<float>(hf_config, "rms_norm_eps", 1e-5f);
    config.rope_freq_base = (float)hf_config_get_opt<double>(hf_config, "rope_theta", 10000.0);

    if (auto rope_params = hf_config_get_opt_object(hf_config, "rope_parameters")) {
        auto& rp = *rope_params;
        config.rope_freq_base = hf_config_get_opt<float>(rp, "rope_theta", config.rope_freq_base);
        config.rope_scaling_type = hf_config_get_opt<std::string>(rp, "rope_type", hf_config_get_opt<std::string>(rp, "type", ""));
        config.rope_scaling_factor = hf_config_get_opt<float>(rp, "factor", 1.0f);
        config.rope_scaling_low_freq_factor = hf_config_get_opt<float>(rp, "low_freq_factor", 1.0f);
        config.rope_scaling_high_freq_factor = hf_config_get_opt<float>(rp, "high_freq_factor", 1.0f);
        config.rope_scaling_orig_max_pos = hf_config_get_opt<int>(rp, "original_max_position_embeddings", 0);
        config.rope_scaling_beta_fast = hf_config_get_opt<float>(rp, "beta_fast", 32.0f);
        config.rope_scaling_beta_slow = hf_config_get_opt<float>(rp, "beta_slow", 1.0f);
        config.rope_scaling_mscale = parse_rope_attention_factor(
            rp, config.rope_scaling_type, config.rope_scaling_factor);
        config.rope_scaling_truncate =
            hf_config_get_opt<bool>(rp, "truncate", true);
    } else if (auto rope_scaling = hf_config_get_opt_object(hf_config, "rope_scaling")) {
        auto& rs = *rope_scaling;
        config.rope_freq_base =
            hf_config_get_opt<float>(rs, "rope_theta", config.rope_freq_base);
        config.rope_scaling_type = hf_config_get_opt<std::string>(rs, "rope_type", hf_config_get_opt<std::string>(rs, "type", ""));
        config.rope_scaling_factor = hf_config_get_opt<float>(rs, "factor", 1.0f);
        config.rope_scaling_low_freq_factor = hf_config_get_opt<float>(rs, "low_freq_factor", 1.0f);
        config.rope_scaling_high_freq_factor = hf_config_get_opt<float>(rs, "high_freq_factor", 1.0f);
        config.rope_scaling_orig_max_pos = hf_config_get_opt<int>(rs, "original_max_position_embeddings", 0);
        config.rope_scaling_beta_fast = hf_config_get_opt<float>(rs, "beta_fast", 32.0f);
        config.rope_scaling_beta_slow = hf_config_get_opt<float>(rs, "beta_slow", 1.0f);
        config.rope_scaling_mscale = parse_rope_attention_factor(
            rs, config.rope_scaling_type, config.rope_scaling_factor);
        config.rope_scaling_truncate =
            hf_config_get_opt<bool>(rs, "truncate", true);
    }

    config.is_qwen3 = (model_type == "qwen3" || model_type == "qwen3_moe");
    config.is_qwen3_moe = (model_type == "qwen3_moe");
    config.is_gpt_oss = (model_type == "gpt_oss");
    config.is_mixtral = (model_type == "mixtral");

    if (config.is_mixtral) {
        config.norm_topk_prob = true;
    } else if (config.is_qwen3_moe) {
        config.norm_topk_prob = hf_config_get_opt<bool>(hf_config, "norm_topk_prob", false);
    }

    config.dim = hf_config_get_required<int>(hf_config, "hidden_size");
    config.hidden_dim = hf_config_get_opt<int>(hf_config, "intermediate_size", 0);
    config.n_layers = hf_config_get_required<int>(hf_config, "num_hidden_layers");
    config.n_heads = hf_config_get_required<int>(hf_config, "num_attention_heads");
    config.n_kv_heads = hf_config_get_opt<int>(hf_config, "num_key_value_heads", config.n_heads);
    config.vocab_size = hf_config_get_required<int>(hf_config, "vocab_size");
    config.seq_len = hf_config_get_required<int>(hf_config, "max_position_embeddings");
    config.n_experts = hf_config_get_opt<int>(hf_config, "num_local_experts", 0);
    config.n_experts_active = hf_config_get_opt<int>(hf_config, "num_experts_per_tok", 0);
    config.tie_word_embeddings =
        hf_config_get_opt<bool>(hf_config, "tie_word_embeddings", false);

    if (config.is_qwen3_moe) {
        config.hidden_dim = hf_config_get_opt<int>(hf_config, "moe_intermediate_size", config.hidden_dim);
        config.shared_expert_intermediate_dim = hf_config_get_opt<int>(hf_config, "shared_expert_intermediate_size", 0);
    }

    config.head_size = hf_config_get_opt<int>(hf_config, "head_dim", config.dim / config.n_heads);

    if (config.is_gemma2) {
        config.rms_norm_weight_kind = RmsNormWeightKind::OnePlusWeight;
        config.query_pre_attn_scalar =
            hf_config_get_opt<float>(hf_config, "query_pre_attn_scalar", 256.0f);
        if (!std::isfinite(config.query_pre_attn_scalar) ||
            config.query_pre_attn_scalar <= 0.0f) {
            throw std::runtime_error(
                "Gemma 2 'query_pre_attn_scalar' must be positive, found: " +
                std::to_string(config.query_pre_attn_scalar));
        }
        config.sliding_window =
            hf_config_get_opt<int>(hf_config, "sliding_window", 4096);
        if (config.sliding_window <= 0) {
            throw std::runtime_error(
                "Gemma 2 'sliding_window' must be positive, found: " +
                std::to_string(config.sliding_window));
        }

        const auto activation = hf_config_get_opt<std::string>(
            hf_config, "hidden_activation",
            hf_config_get_opt<std::string>(hf_config, "hidden_act",
                                           "gelu_pytorch_tanh"));
        if (activation == "gelu_pytorch_tanh" || activation == "gelu_fast") {
            config.ffn_activation_kind = FfnActivationKind::GeluPytorchTanh;
        } else {
            throw std::runtime_error("Unsupported Gemma 2 activation: " + activation);
        }

        if (auto layer_types = hf_config_get_opt_array(hf_config, "layer_types")) {
            if (layer_types->size() != static_cast<std::size_t>(config.n_layers)) {
                throw std::runtime_error(
                    "Gemma 2 'layer_types' array size mismatch: expected " +
                    std::to_string(config.n_layers) + ", but found " +
                    std::to_string(layer_types->size()));
            }
            config.layer_types.reserve(layer_types->size());
            for (const auto &entry : *layer_types) {
                if (!entry.is_string()) {
                    throw std::runtime_error(
                        "Gemma 2 'layer_types' entries must be strings");
                }
                const auto type = entry.get<std::string>();
                if (type != "sliding_attention" && type != "full_attention") {
                    throw std::runtime_error(
                        "Gemma 2 unsupported attention layer type: " + type);
                }
                config.layer_types.push_back(type);
            }
        } else {
            config.layer_types.reserve(static_cast<std::size_t>(config.n_layers));
            for (int layer = 0; layer < config.n_layers; ++layer) {
                config.layer_types.push_back(
                    (layer + 1) % 2 == 0 ? "full_attention" : "sliding_attention");
            }
        }
    }

    if (config.is_gpt_oss) {
        config.hidden_dim = hf_config_get_required<int>(hf_config, "intermediate_size");
        config.n_kv_heads = hf_config_get_required<int>(hf_config, "num_key_value_heads");
        config.head_size = hf_config_get_required<int>(hf_config, "head_dim");
        config.sliding_window = hf_config_get_required<int>(hf_config, "sliding_window");
        config.n_experts = hf_config_get_required<int>(hf_config, "num_local_experts");
        config.n_experts_active =
            hf_config_get_required<int>(hf_config, "num_experts_per_tok");

        const auto layer_types = hf_config_get_opt_array(hf_config, "layer_types");
        if (!layer_types) {
            throw std::runtime_error("GPT-OSS config is missing 'layer_types' array");
        }
        if (layer_types->size() != static_cast<size_t>(config.n_layers)) {
            throw std::runtime_error(
                "GPT-OSS 'layer_types' array size mismatch: expected " +
                std::to_string(config.n_layers) + ", but found " +
                std::to_string(layer_types->size()));
        }
        config.layer_types.reserve(layer_types->size());
        for (const auto &entry : *layer_types) {
            if (!entry.is_string()) {
                throw std::runtime_error(
                    "GPT-OSS 'layer_types' entries must be strings");
            }
            const std::string type = entry.get<std::string>();
            if (type != "sliding_attention" && type != "full_attention") {
                throw std::runtime_error(
                    "GPT-OSS unsupported attention layer type: " + type);
            }
            config.layer_types.push_back(type);
        }
        const auto rope = hf_config_get_opt_object(hf_config, "rope_parameters");
        if (!rope) {
            throw std::runtime_error(
                "GPT-OSS config is missing 'rope_parameters' object");
        }
        config.rope_scaling_truncate =
            hf_config_get_required<bool>(*rope, "truncate");

        if (config.dim <= 0 || config.hidden_dim <= 0 || config.n_layers <= 0 ||
            config.n_heads <= 0 || config.n_kv_heads <= 0 ||
            config.head_size <= 0 || config.sliding_window <= 0 ||
            config.n_experts <= 0 || config.n_experts_active <= 0 ||
            config.n_heads % config.n_kv_heads != 0 ||
            config.n_experts_active > config.n_experts) {
            throw std::runtime_error(
                "GPT-OSS config contains inconsistent architecture dimensions");
        }
    }

    config.use_split_half_rope = true; // Use split-half RoPE for HF models by default

    config.has_qkv_bias = hf_config_get_opt<bool>(hf_config, "attention_bias", hf_config_get_opt<bool>(hf_config, "qkv_bias", false));

    if (model_type == "qwen2" || model_type == "qwen3" || model_type == "qwen3_moe") {
        bool has_attention_bias = hf_config.contains("attention_bias");
        bool has_qkv_bias_field = hf_config.contains("qkv_bias");
        if (!has_attention_bias && !has_qkv_bias_field) {
            config.has_qkv_bias = true;
        }
    }

    if (config.is_gemma4_text) {
      config.n_experts = hf_config_get_opt<int>(hf_config, "num_experts", 0);
      config.n_experts_active =
          hf_config_get_opt<int>(hf_config, "top_k_experts", 0);
      config.moe_intermediate_size =
          hf_config_get_opt<int>(hf_config, "moe_intermediate_size", 0);
      const bool any_expert_geometry = config.n_experts != 0 ||
                                       config.n_experts_active != 0 ||
                                       config.moe_intermediate_size != 0;
      if (hf_config_get_opt<bool>(hf_config, "enable_moe_block", false) &&
          !any_expert_geometry) {
        throw std::runtime_error(
            "Gemma 4 MoE enablement contradicts zero expert geometry");
      }
      config.enable_moe_block = any_expert_geometry;
      if (config.enable_moe_block) {
        if (config.n_experts <= 0)
          throw std::runtime_error("Gemma 4 MoE enabled but num_experts <= 0");
        if (config.n_experts_active <= 0)
          throw std::runtime_error(
              "Gemma 4 MoE enabled but top_k_experts <= 0");
        if (config.n_experts_active > config.n_experts)
          throw std::runtime_error("Gemma 4 MoE top_k_experts > num_experts");
        if (config.moe_intermediate_size <= 0)
          throw std::runtime_error(
              "Gemma 4 MoE enabled but moe_intermediate_size <= 0");
      }

        if (hf_config_get_opt<bool>(hf_config, "use_double_wide_mlp", false)) {
            throw std::runtime_error("Gemma 4 double-wide MLP is not supported in this PR");
        }
        config.attention_k_eq_v =
            hf_config_get_opt<bool>(hf_config, "attention_k_eq_v", false);
        config.num_kv_shared_layers =
            hf_config_get_opt<int>(hf_config, "num_kv_shared_layers", 0);
        if (config.num_kv_shared_layers < 0 ||
            config.num_kv_shared_layers > config.n_layers)
            throw std::runtime_error("Gemma 4 shared KV layer count is invalid");

        config.rms_norm_weight_kind = RmsNormWeightKind::Direct;
        config.hidden_size_per_layer_input = hf_config_get_opt<int>(hf_config, "hidden_size_per_layer_input", 0);
        config.vocab_size_per_layer_input = hf_config_get_opt<int>(hf_config, "vocab_size_per_layer_input", 0);
        config.global_head_dim = hf_config_get_opt<int>(hf_config, "global_head_dim", config.head_size);
        config.num_global_key_value_heads = hf_config_get_opt<int>(
            hf_config, "num_global_key_value_heads", config.n_kv_heads);
        config.sliding_window = hf_config_get_opt<int>(hf_config, "sliding_window", 0);

        if (auto layer_types = hf_config_get_opt_array(hf_config, "layer_types")) {
            auto& lt = *layer_types;
            if (lt.size() != (size_t)config.n_layers) {
                throw std::runtime_error("Gemma 4 'layer_types' array size mismatch: expected " + std::to_string(config.n_layers) + ", but found " + std::to_string(lt.size()));
            }
            config.layer_types.resize(config.n_layers);
            for (int l = 0; l < config.n_layers; l++) {
                std::string type = lt[l].get<std::string>();
                if (type != "sliding_attention" && type != "full_attention") {
                    throw std::runtime_error("Gemma 4 unsupported attention layer type: " + type);
                }
                config.layer_types[l] = type;
            }
        } else {
            config.layer_types.resize(config.n_layers);
            for (int l = 0; l < config.n_layers; l++) {
                if ((l + 1) % 6 == 0 || l == config.n_layers - 1) {
                    config.layer_types[l] = "full_attention";
                } else {
                    config.layer_types[l] = "sliding_attention";
                }
            }
        }

        config.layer_head_dimensions.resize(
            static_cast<std::size_t>(config.n_layers));
        config.layer_key_value_heads.resize(
            static_cast<std::size_t>(config.n_layers));
        for (int layer = 0; layer < config.n_layers; ++layer) {
            const bool full =
                config.layer_types[static_cast<std::size_t>(layer)] ==
                "full_attention";
            config.layer_head_dimensions[static_cast<std::size_t>(layer)] =
                full ? config.global_head_dim : config.head_size;
            config.layer_key_value_heads[static_cast<std::size_t>(layer)] =
                full && config.attention_k_eq_v
                    ? config.num_global_key_value_heads
                    : config.n_kv_heads;
        }
        if (const auto per_layer =
                hf_config_get_opt_object(hf_config, "per_layer_config")) {
            for (const auto &[key, value] : per_layer->items()) {
                std::size_t consumed = 0;
                std::size_t layer = 0;
                try {
                    layer = std::stoull(key, &consumed);
                } catch (const std::exception &) {
                    throw std::runtime_error(
                        "Gemma 4 per_layer_config key is not a layer index: " +
                        key);
                }
                if (consumed != key.size() ||
                    layer >= static_cast<std::size_t>(config.n_layers) ||
                    !value.is_object())
                    throw std::runtime_error(
                        "Gemma 4 per_layer_config entry is invalid: " + key);
                config.layer_head_dimensions[layer] =
                    hf_config_get_opt<int>(
                        value, "head_dim", config.layer_head_dimensions[layer]);
                config.layer_key_value_heads[layer] =
                    hf_config_get_opt<int>(value, "num_key_value_heads",
                                           config.layer_key_value_heads[layer]);
            }
        }

        bool has_sliding = false;
        for (const auto& type : config.layer_types) {
            if (type == "sliding_attention") has_sliding = true;
        }
        if (has_sliding && config.sliding_window <= 0) {
            throw std::runtime_error("Gemma 4 sliding_attention requires positive sliding_window, but found: " + std::to_string(config.sliding_window));
        }

        if (auto rope_params = hf_config_get_opt_object(hf_config, "rope_parameters")) {
            auto& rp = *rope_params;
            if (auto sa = hf_config_get_opt_object(rp, "sliding_attention")) {
                config.rope_theta_sliding = hf_config_get_opt<float>(*sa, "rope_theta", 10000.0f);
            }
            if (auto fa = hf_config_get_opt_object(rp, "full_attention")) {
                config.rope_theta_full = hf_config_get_opt<float>(*fa, "rope_theta", 1000000.0f);
                config.partial_rotary_factor = hf_config_get_opt<float>(*fa, "partial_rotary_factor", 1.0f);
            }
        }
        config.layer_rotary_dimensions.resize(
            static_cast<std::size_t>(config.n_layers));
        for (int layer = 0; layer < config.n_layers; ++layer) {
            const auto index = static_cast<std::size_t>(layer);
            const bool full = config.layer_types[index] == "full_attention";
            const auto factor = full ? config.partial_rotary_factor : 1.0f;
            const auto rotary =
                static_cast<float>(config.layer_head_dimensions[index]) *
                factor;
            if (!std::isfinite(rotary) || rotary <= 0.0f ||
                rotary > static_cast<float>(std::numeric_limits<int>::max()) ||
                std::floor(rotary) != rotary)
                throw std::runtime_error(
                    "Gemma 4 per-layer rotary dimension is invalid");
            config.layer_rotary_dimensions[index] =
                static_cast<int>(rotary);
        }

        std::string activation = hf_config_get_opt<std::string>(hf_config, "hidden_activation", hf_config_get_opt<std::string>(hf_config, "hidden_act", ""));
        if (activation == "gelu_pytorch_tanh" || activation == "gelu_fast") {
            config.ffn_activation_kind = FfnActivationKind::GeluPytorchTanh;
        } else if (activation == "silu") {
            config.ffn_activation_kind = FfnActivationKind::Silu;
        } else {
            throw std::runtime_error("Unsupported Gemma 4 activation: " + activation);
        }

        config.query_pre_attn_scalar = hf_config_get_opt<float>(hf_config, "query_pre_attn_scalar", (float)config.head_size);
    }

    if (config.is_gemma3_text) {
        config.rms_norm_weight_kind = RmsNormWeightKind::OnePlusWeight;
        config.query_pre_attn_scalar = hf_config_get_opt<float>(hf_config, "query_pre_attn_scalar", 0.0f);
        if (config.query_pre_attn_scalar <= 0.0f) {
            throw std::runtime_error("Gemma 3 'query_pre_attn_scalar' must be positive, found: " + std::to_string(config.query_pre_attn_scalar));
        }
        config.sliding_window = hf_config_get_opt<int>(hf_config, "sliding_window", 0);

        auto layer_types = hf_config_get_opt_array(hf_config, "layer_types");
        if (!layer_types) {
            throw std::runtime_error("Gemma 3 config is missing 'layer_types' array");
        }
        auto& lt = *layer_types;
        if (lt.size() != (size_t)config.n_layers) {
            throw std::runtime_error("Gemma 3 'layer_types' array size mismatch: expected " + std::to_string(config.n_layers) + ", but found " + std::to_string(lt.size()));
        }
        config.layer_types.resize(config.n_layers);
        bool has_sliding = false;
        for (int l = 0; l < config.n_layers; l++) {
            std::string type = lt[l].get<std::string>();
            if (type != "sliding_attention" && type != "full_attention") {
                throw std::runtime_error("Gemma 3 unsupported attention layer type: " + type);
            }
            config.layer_types[l] = type;
            if (type == "sliding_attention") has_sliding = true;
        }

        if (has_sliding && config.sliding_window <= 0) {
            throw std::runtime_error("Gemma 3 sliding_attention requires positive sliding_window, but found: " + std::to_string(config.sliding_window));
        }

        if (auto rope_params = hf_config_get_opt_object(hf_config, "rope_parameters")) {
            auto& rp = *rope_params;
            if (auto sa = hf_config_get_opt_object(rp, "sliding_attention")) {
                config.rope_theta_sliding = hf_config_get_opt<float>(*sa, "rope_theta", 10000.0f);
                config.rope_scaling_factor_sliding =
                    hf_config_get_opt<float>(*sa, "factor", 1.0f);
            }
            if (auto fa = hf_config_get_opt_object(rp, "full_attention")) {
                config.rope_theta_full = hf_config_get_opt<float>(*fa, "rope_theta", 1000000.0f);
                config.rope_scaling_factor_full =
                    hf_config_get_opt<float>(*fa, "factor", 1.0f);
            }
        }

        std::string activation = hf_config_get_opt<std::string>(hf_config, "hidden_activation", hf_config_get_opt<std::string>(hf_config, "hidden_act", ""));
        if (activation == "gelu_pytorch_tanh" || activation == "gelu_fast") {
            config.ffn_activation_kind = FfnActivationKind::GeluPytorchTanh;
        } else if (activation == "silu") {
            config.ffn_activation_kind = FfnActivationKind::Silu;
        } else {
            throw std::runtime_error("Unsupported Gemma 3 activation: " + activation);
        }
    }

    return config;
}

} // namespace vulformer
