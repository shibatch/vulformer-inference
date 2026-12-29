#pragma once

#include "execution/placement/fixed_weight_placement_plan.hpp"
#include "model/gguf/packed_gguf_model_package.hpp"

#include <functional>
#include <span>
#include <vector>

namespace vulformer {

using FixedWeightGgufProvider =
    std::function<bool(const PackedGgufTensorDescriptor &)>;

// Preserve the public GGUF tensor spelling while exposing each separately
// addressable expert slice. The package loader has already validated physical
// type, role, shape and range; provider eligibility remains caller-owned.
std::vector<FixedWeightUnit>
fixed_weight_gguf_inventory(std::span<const PackedGgufTensorDescriptor> tensors,
                            std::size_t layer_count, std::size_t expert_count,
                            const FixedWeightGgufProvider &cpu_provider,
                            const FixedWeightGgufProvider &gpu_provider);

// GPT-OSS GGUF converts separate gate/up planes into one retained MXFP4
// source. Restore every original GGUF dependency before the common linker
// resolves physical source owners and public TENSOR_PREFIX rules.
void restore_gpt_oss_gguf_source_roles(
    std::span<FixedWeightResidentSourceRole> roles);

} // namespace vulformer
