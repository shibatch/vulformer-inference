#pragma once

#include "execution/placement/fixed_weight_placement_plan.hpp"
#include "kv/request_paged_kv_state.hpp"

#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace vulformer {

struct FixedWeightAlignedKvPlan {
  std::vector<KvPageResidencyTier> physical_layer_residency;
  std::vector<int> cpu_storage_layers;
};

// A shared physical KV owner cannot follow two different weight providers.
// Resolve that conflict before allocating either the host subset or GPU pool.
inline FixedWeightAlignedKvPlan plan_fixed_weight_aligned_kv(
    const RequestPagedKvConfig &geometry,
    std::span<const FixedWeightPlace> dense_layer_places) {
  if (dense_layer_places.size() !=
      static_cast<std::size_t>(geometry.layer_count))
    throw std::invalid_argument("weight-aligned KV layer count differs");
  const auto physical_count = geometry.physical_layer_count();
  std::vector<std::optional<FixedWeightPlace>> owner_places(
      static_cast<std::size_t>(physical_count));
  for (std::size_t layer = 0; layer < dense_layer_places.size(); ++layer) {
    const auto owner = geometry.storage_layer(static_cast<int>(layer));
    auto &place = owner_places.at(static_cast<std::size_t>(owner));
    if (place && *place != dense_layer_places[layer])
      throw std::invalid_argument(
          "weight-aligned KV shared physical layer has conflicting CPU/GPU weights");
    place = dense_layer_places[layer];
  }
  FixedWeightAlignedKvPlan plan;
  plan.physical_layer_residency.resize(static_cast<std::size_t>(physical_count));
  std::size_t gpu_storage_count = 0;
  for (int physical = 0; physical < physical_count; ++physical) {
    const auto owner = geometry.storage_layer(physical);
    if (owner != physical) {
      plan.physical_layer_residency[static_cast<std::size_t>(physical)] =
          plan.physical_layer_residency.at(static_cast<std::size_t>(owner));
      continue;
    }
    const auto place = owner_places.at(static_cast<std::size_t>(physical));
    if (!place)
      throw std::invalid_argument("weight-aligned KV physical owner is absent");
    const bool cpu = *place == FixedWeightPlace::Cpu;
    plan.physical_layer_residency[static_cast<std::size_t>(physical)] =
        cpu ? KvPageResidencyTier::Cpu : KvPageResidencyTier::Gpu;
    if (cpu)
      plan.cpu_storage_layers.push_back(physical);
    else
      ++gpu_storage_count;
  }
  if (plan.cpu_storage_layers.empty() || !gpu_storage_count)
    throw std::invalid_argument(
        "weight-aligned KV needs both CPU and GPU physical layers");
  return plan;
}

} // namespace vulformer
