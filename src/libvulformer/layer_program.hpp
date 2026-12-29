#pragma once

#include <cstddef>
#include <array>

struct Config;

namespace vulformer {

enum class LayerStageKind {
    AttentionPre,
    AttentionKv,
    AttentionPost,
    DenseFfnUpGate,
    DenseFfnDown,
    MoeFfn,
    ResidentDenseFfn,
    Gemma4HybridFfn,
    Gemma4Ple,
};

struct LayerStageInfo {
    LayerStageKind kind;
    const char* name;
    bool requires_qkv_data;
    bool completes_ffn;
};

struct LayerProgram {
    std::array<LayerStageKind, 8> stages;
    std::size_t count;
};

LayerStageInfo layer_stage_info(LayerStageKind stage);
LayerProgram build_layer_program_for_layer(const Config& config, int layer_idx, bool use_resident_ffn = false);
void validate_layer_program(const LayerProgram& program, const Config& config);

} // namespace vulformer
