#pragma once

#include "core/checked/checked.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <stdexcept>

namespace vulformer {

// Avoid splitting an individual allocation across physical segments.
// Allow for bridge generations and a minimum transfer inventory,
// then fund whole slot pairs. Uncommitted bytes remain available for wider
// transfers. All inputs are aligned byte counts, including the budget.
inline std::size_t transformer_mapped_growth_target(
    std::size_t budget, std::size_t mapped_floor, std::size_t transfer_floor,
    std::size_t bridge_bytes, std::size_t slot_transfer, std::size_t slot_mapped,
    std::size_t slots) {
  if (!slot_mapped || mapped_floor > budget || transfer_floor > budget - mapped_floor ||
      bridge_bytes > budget - mapped_floor)
    return mapped_floor;
  const auto pair = checked::try_add(slot_transfer, slot_mapped);
  if (!pair)
    throw std::overflow_error("host arena slot pair overflows");
  const auto count = std::min({slots, (budget - bridge_bytes) / pair.value(),
                               (budget - transfer_floor) / slot_mapped});
  // The quotient bounds the product by the budget.
  return std::max(mapped_floor, count * slot_mapped);
}

// Already resolved execution/placement observations. In particular, CPU KV
// does not imply a CPU weight layer. The coordinator/provider retains those
// decisions; this value describes only the resulting bootstrap inventory.
struct TransformerRetainedBankGeometry {
  std::size_t request_slots;
  std::size_t maximum_batch_members;
  std::size_t resource_lanes;
  bool cyclic_workspace;
  bool unified_local_spans;
  bool cpu_dense_layer;
  bool multislot_retained_prefill;
  bool dynamic_execution_slots = false;
};

// Canonical native bootstrap counts, independent of physical buffer creation.
// Tensor/bridge layout owners still resolve the actual bytes. Appended request
// groups add their own storage; they do not reserve the bootstrap transition
// cohort again or resize any live bank.
struct TransformerRetainedBankRequirements {
  std::size_t workspace_slots;
  std::size_t input_bridge_banks;
  std::size_t cpu_return_context_banks;
};

inline std::size_t transformer_retained_workspace_slots(
    std::size_t execution_slots, std::size_t transition_slots) {
  const auto slots = checked::try_add(execution_slots, transition_slots);
  if (!slots)
    throw std::overflow_error("cyclic transition bank capacity overflows");
  return slots.value();
}

inline std::size_t transformer_appended_transition_slots(
    std::size_t existing, std::size_t added, std::size_t maximum_members) {
  return std::min(added, maximum_members - std::min(existing, maximum_members));
}

// The compiled decode cohort needs one backing for all of its rows. Slot
// growth preserves live backings, so fund a wider segment when the published
// capacity first needs it. Round those milestones up to amortize repeated
// single-slot growth, capped by the actual member/row ceiling of the layout.
inline std::size_t transformer_appended_decode_workspace_slots(
    std::size_t existing, std::size_t added, std::size_t transition_slots,
    std::size_t maximum_cohort) {
  const auto ordinary = transformer_retained_workspace_slots(added, transition_slots);
  const auto previous = std::min(existing, maximum_cohort);
  const auto next = std::min(transformer_retained_workspace_slots(existing, added),
                             maximum_cohort);
  const auto rounded = [&](std::size_t width) {
    // A rounded width above the ceiling also covers the ceiling. Avoid
    // forming that power of two when it is not representable.
    if (width > std::bit_floor(maximum_cohort))
      return maximum_cohort;
    return std::bit_ceil(width);
  };
  return next > rounded(previous) ? std::max(ordinary, rounded(next)) : ordinary;
}

inline TransformerRetainedBankRequirements plan_transformer_retained_banks(
    const TransformerRetainedBankGeometry &geometry) {
  const auto add = [](std::size_t left, std::size_t right,
                      const char *diagnostic) {
    const auto result = checked::try_add(left, right);
    if (!result)
      throw std::overflow_error(diagnostic);
    return result.value();
  };
  // GPU input may keep a member's old workspace while the next layer's pre
  // phase obtains a distinct interval. Dynamic groups acquire both lifetimes
  // as slots are published. Fixed services fund a complete transition cohort.
  const auto workspace_slots = geometry.cyclic_workspace
      ? transformer_retained_workspace_slots(
            geometry.request_slots, geometry.dynamic_execution_slots
                ? transformer_appended_transition_slots(
                      0, geometry.request_slots, geometry.maximum_batch_members)
                : geometry.maximum_batch_members)
      : 0;
  const auto input_bridge_banks = add(
      geometry.resource_lanes,
      add(add(geometry.unified_local_spans ? geometry.request_slots : 0,
              geometry.cpu_dense_layer ? geometry.request_slots : 0,
              "attention bridge bank count overflows"),
          add(geometry.multislot_retained_prefill && geometry.request_slots > 1
                  ? 1 : 0,
              workspace_slots, "attention bridge bank count overflows"),
          "attention bridge bank count overflows"),
      "attention bridge bank count overflows");
  return {workspace_slots, input_bridge_banks,
          geometry.cyclic_workspace ? geometry.request_slots : 0};
}

} // namespace vulformer
