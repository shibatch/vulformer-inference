#include "layer_program.hpp"
#include "model.hpp"
#include <stdexcept>
#include <string>

namespace vulformer {

namespace {

bool layer_stage_is_attention_pre(LayerStageKind stage) {
    return stage == LayerStageKind::AttentionPre;
}

bool layer_stage_is_attention_kv(LayerStageKind stage) {
    return stage == LayerStageKind::AttentionKv;
}

bool layer_stage_is_attention_post(LayerStageKind stage) {
    return stage == LayerStageKind::AttentionPost;
}

bool layer_stage_is_dense_ffn_up_gate(LayerStageKind stage) {
    return stage == LayerStageKind::DenseFfnUpGate;
}

bool layer_stage_is_dense_ffn_down(LayerStageKind stage) {
    return stage == LayerStageKind::DenseFfnDown;
}

bool layer_stage_is_moe_ffn(LayerStageKind stage) {
    return stage == LayerStageKind::MoeFfn;
}

bool layer_stage_is_resident_dense_ffn(LayerStageKind stage) {
    return stage == LayerStageKind::ResidentDenseFfn;
}

bool layer_stage_is_gemma4_hybrid_ffn(LayerStageKind stage) {
    return stage == LayerStageKind::Gemma4HybridFfn;
}

bool layer_stage_is_gemma4_ple(LayerStageKind stage) {
    return stage == LayerStageKind::Gemma4Ple;
}

bool layer_stage_is_terminal_ffn(LayerStageKind stage) {
    return layer_stage_is_dense_ffn_down(stage) || layer_stage_is_moe_ffn(stage) || layer_stage_is_resident_dense_ffn(stage) || layer_stage_is_gemma4_hybrid_ffn(stage) || layer_stage_is_gemma4_ple(stage);
}

} // namespace

LayerStageInfo layer_stage_info(LayerStageKind stage) {
    switch (stage) {
        case LayerStageKind::AttentionPre:
            return { stage, "AttentionPre", false, false };
        case LayerStageKind::AttentionKv:
            return { stage, "AttentionKv", true, false };
        case LayerStageKind::AttentionPost:
            return { stage, "AttentionPost", true, false };
        case LayerStageKind::DenseFfnUpGate:
            return { stage, "DenseFfnUpGate", false, false };
        case LayerStageKind::DenseFfnDown:
            return { stage, "DenseFfnDown", false, true };
        case LayerStageKind::MoeFfn:
            return { stage, "MoeFfn", false, true };
        case LayerStageKind::ResidentDenseFfn:
            return { stage, "ResidentDenseFfn", false, true };
        case LayerStageKind::Gemma4HybridFfn:
            return { stage, "Gemma4HybridFfn", false, true };
        case LayerStageKind::Gemma4Ple:
            return { stage, "Gemma4Ple", false, true };
        default:
            return { stage, "Unknown", false, false };
    }
}

LayerProgram build_layer_program_for_layer(const Config& config, int layer_idx, bool use_resident_ffn) {
    (void)layer_idx;
    LayerProgram prog{};

    if (config.is_gemma4_text) {
        prog.stages[0] = LayerStageKind::AttentionPre;
        prog.stages[1] = LayerStageKind::AttentionKv;
        prog.stages[2] = LayerStageKind::AttentionPost;
        if (config.enable_moe_block) {
            prog.stages[3] = LayerStageKind::Gemma4HybridFfn;
            prog.count = 4;
        } else {
            prog.stages[3] = LayerStageKind::DenseFfnUpGate;
            prog.stages[4] = LayerStageKind::DenseFfnDown;
            prog.count = 5;
        }
        if (config.hidden_size_per_layer_input > 0) {
            prog.stages[prog.count++] = LayerStageKind::Gemma4Ple;
        }
    } else if (config.n_experts > 0) {
        prog.stages[0] = LayerStageKind::AttentionPre;
        prog.stages[1] = LayerStageKind::AttentionKv;
        prog.stages[2] = LayerStageKind::AttentionPost;
        prog.stages[3] = LayerStageKind::MoeFfn;
        prog.count = 4;
    } else if (use_resident_ffn) {
        prog.stages[0] = LayerStageKind::AttentionPre;
        prog.stages[1] = LayerStageKind::AttentionKv;
        prog.stages[2] = LayerStageKind::AttentionPost;
        prog.stages[3] = LayerStageKind::ResidentDenseFfn;
        prog.count = 4;
    } else {
        prog.stages[0] = LayerStageKind::AttentionPre;
        prog.stages[1] = LayerStageKind::AttentionKv;
        prog.stages[2] = LayerStageKind::AttentionPost;
        prog.stages[3] = LayerStageKind::DenseFfnUpGate;
        prog.stages[4] = LayerStageKind::DenseFfnDown;
        prog.count = 5;
    }
    validate_layer_program(prog, config);
    return prog;
}

void validate_layer_program(const LayerProgram& program, const Config& config) {
    if (program.count == 0) {
        throw std::runtime_error("LayerProgram validation failed: program is empty");
    }
    if (program.count > program.stages.size()) {
        throw std::runtime_error("LayerProgram validation failed: count exceeds capacity");
    }

    bool seen_pre = false;
    bool seen_kv = false;
    bool seen_upgate = false;
    bool seen_down = false;
    bool seen_moe = false;
    bool seen_resident_ffn = false;
    int terminal_ffn_count = 0;
    bool terminal_ffn_seen = false;

    for (std::size_t i = 0; i < program.count; ++i) {
        LayerStageKind stage = program.stages[i];

        if (terminal_ffn_seen && !config.is_gemma4_text) {
             throw std::runtime_error("LayerProgram validation failed: no stage allowed after terminal FFN stage");
        }

        if (layer_stage_is_attention_pre(stage)) {
            seen_pre = true;
        } else if (layer_stage_is_attention_kv(stage)) {
            if (!seen_pre) {
                throw std::runtime_error("LayerProgram validation failed: AttentionKv appears before AttentionPre");
            }
            seen_kv = true;
        } else if (layer_stage_is_attention_post(stage)) {
            if (!seen_pre) {
                throw std::runtime_error("LayerProgram validation failed: AttentionPost appears before AttentionPre");
            }
            if (!seen_kv) {
                throw std::runtime_error("LayerProgram validation failed: AttentionPost appears before AttentionKv");
            }
        } else if (layer_stage_is_dense_ffn_up_gate(stage)) {
            seen_upgate = true;
        } else if (layer_stage_is_dense_ffn_down(stage)) {
            if (!seen_upgate) {
                throw std::runtime_error("LayerProgram validation failed: DenseFfnDown appears without DenseFfnUpGate");
            }
            seen_down = true;
        } else if (layer_stage_is_moe_ffn(stage)) {
            seen_moe = true;
        } else if (layer_stage_is_resident_dense_ffn(stage)) {
            seen_resident_ffn = true;
        } else if (layer_stage_is_gemma4_hybrid_ffn(stage)) {
            // No specific dependencies other than being in terminal ffn position
        } else if (layer_stage_is_gemma4_ple(stage)) {
            // Gemma 4 PLE is a terminal stage, but it depends on a previous FFN block
            if (!seen_down && !layer_stage_is_gemma4_hybrid_ffn(program.stages[i-1])) {
                 throw std::runtime_error("LayerProgram validation failed: Gemma4Ple appears before an FFN block");
            }
        }

        if (layer_stage_is_terminal_ffn(stage)) {
            terminal_ffn_count++;
            terminal_ffn_seen = true;
        }
    }

    if (!config.is_gemma4_text && terminal_ffn_count != 1) {
        throw std::runtime_error("LayerProgram validation failed: exactly one terminal FFN stage required, found " + std::to_string(terminal_ffn_count));
    }
    if (config.is_gemma4_text && terminal_ffn_count < 1) {
        throw std::runtime_error("LayerProgram validation failed: at least one terminal FFN stage required, found " + std::to_string(terminal_ffn_count));
    }

    if (seen_moe && (seen_upgate || seen_down || seen_resident_ffn)) {
        throw std::runtime_error("LayerProgram validation failed: MoeFfn mixed with other FFN stages");
    }

    if (seen_resident_ffn && (seen_upgate || seen_down)) {
        throw std::runtime_error("LayerProgram validation failed: ResidentDenseFfn mixed with standard Dense FFN stages");
    }

    if (seen_upgate && !seen_down) {
         throw std::runtime_error("LayerProgram validation failed: DenseFfnUpGate not followed by DenseFfnDown");
    }
}

} // namespace vulformer
