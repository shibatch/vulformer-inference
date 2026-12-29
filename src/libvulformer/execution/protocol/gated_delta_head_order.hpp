#pragma once

#include <cstddef>

namespace vulformer {

// Projection/state value-head order determines which Q/K head each value
// consumes. HF groups values by key; the Qwen35 GGUF producer tiles keys.
// Keep packed payloads intact and carry their numerical ordering explicitly.
enum class GatedDeltaHeadOrder { GroupedByKey, TiledAcrossKeys };

// Callers validate positive, divisible head counts before executing the rule.
inline std::size_t gated_delta_key_head(
    std::size_t value_head, std::size_t key_heads, std::size_t value_heads,
    GatedDeltaHeadOrder order) noexcept {
  return order == GatedDeltaHeadOrder::TiledAcrossKeys
             ? value_head % key_heads
             : value_head / (value_heads / key_heads);
}

} // namespace vulformer
