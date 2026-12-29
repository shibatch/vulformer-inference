#pragma once

#include <vulformer/vulformer.h>

#include <optional>
#include <string_view>

namespace vulformer::application {

// Both command-line applications accept the same spelling. Defaults and
// device-dependent policy remain with the caller rather than this decoder.
inline std::optional<vulformer_kv_placement>
parse_kv_placement(std::string_view value) {
  if (value == "cpu")
    return VULFORMER_KV_PLACEMENT_CPU;
  if (value == "gpu")
    return VULFORMER_KV_PLACEMENT_GPU_ONLY;
  if (value == "adaptive")
    return VULFORMER_KV_PLACEMENT_ADAPTIVE;
  if (value == "weight-aligned")
    return VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED;
  if (value == "weight-offload")
    return VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD;
  return std::nullopt;
}

} // namespace vulformer::application
