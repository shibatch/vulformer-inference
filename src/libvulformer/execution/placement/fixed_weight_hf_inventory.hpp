#pragma once

#include "execution/placement/fixed_weight_placement_plan.hpp"
#include "model/hf/hf_model.hpp"

#include <functional>
#include <span>
#include <vector>

namespace vulformer {

using FixedWeightHfProvider = std::function<bool(const HFModel::TensorInfo &)>;

// The validated Safetensors metadata supplies original names and ranges.
// Packed expert tensors expose independently placeable leading expert slices;
// separately named experts keep the expert index already present in the name.
std::vector<FixedWeightUnit>
fixed_weight_hf_inventory(std::span<const HFModel::TensorInfo> tensors,
                          std::size_t layer_count,
                          const FixedWeightHfProvider &cpu_provider,
                          const FixedWeightHfProvider &gpu_provider);

} // namespace vulformer
