#pragma once
#include <cstdint>
#include <vector>
#include <string>
#include <memory>

enum class RmsNormWeightKind {
    Direct,
    OnePlusWeight,
};

enum class FfnActivationKind {
    Silu,
    GeluPytorchTanh,
};

struct Config {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
    // MoE parameters
    int n_experts = 0;
    int n_experts_active = 0;
    // Qwen 3 parameters
    bool is_qwen3 = false;
    bool is_qwen3_moe = false;
    bool is_gpt_oss = false;
    bool is_mixtral = false;
    int head_size = 0;
    // Gemma 2 parameters
    bool is_gemma2 = false;
    float attn_softcap = 0;
    float final_softcap = 0;
    float rms_norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_split_half_rope = false;
    bool has_qkv_bias = false;

    // Gemma 3 parameters
    bool is_gemma3_text = false;
    // Gemma 4 parameters
    bool is_gemma4_text = false;
    bool enable_moe_block = false;
    int moe_intermediate_size = 0;
    int hidden_size_per_layer_input = 0;
    int vocab_size_per_layer_input = 0;
    float partial_rotary_factor = 1.0f;
    int global_head_dim = 0;
    int num_global_key_value_heads = 0;
    std::vector<int> layer_head_dimensions;
    std::vector<int> layer_key_value_heads;
    std::vector<int> layer_rotary_dimensions;
    // Optional exact per-layer dense FFN widths; an empty inventory means the
    // scalar hidden_dim applies to every layer.
    std::vector<int> layer_hidden_dimensions;
    std::vector<float> full_rope_inverse_frequencies;
    bool attention_k_eq_v = false;
    std::vector<std::uint8_t> layer_value_from_key_projection;
    int num_kv_shared_layers = 0;

    float query_pre_attn_scalar = 0.0f;
    int sliding_window = 0;
    std::vector<std::string> layer_types;
    float rope_theta_sliding = 10000.0f;
    float rope_theta_full = 1000000.0f;
    float rope_scaling_factor_sliding = 1.0f;
    float rope_scaling_factor_full = 1.0f;
    RmsNormWeightKind rms_norm_weight_kind = RmsNormWeightKind::Direct;
    FfnActivationKind ffn_activation_kind = FfnActivationKind::Silu;

    // RoPE scaling parameters (Llama 3 / multiband / YaRN)
    std::string rope_scaling_type = "";
    float rope_scaling_factor = 1.0f;
    float rope_scaling_low_freq_factor = 1.0f;
    float rope_scaling_high_freq_factor = 1.0f;
    int rope_scaling_orig_max_pos = 0;
    float rope_scaling_beta_fast = 32.0f;
    float rope_scaling_beta_slow = 1.0f;
    float rope_scaling_mscale = 1.0f;
    bool rope_scaling_truncate = true;

    // Qwen 3 MoE parameters
    int shared_expert_intermediate_dim = 0;
    bool norm_topk_prob = false;
    bool tie_word_embeddings = false;
};
