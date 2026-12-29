#pragma once

#include "execution/placement/fixed_weight_placement_plan.hpp"
#include "execution/placement/local_device_inventory.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace vulformer {

struct LocalGpuPlacementBudget {
  std::size_t physical_device_index;
  std::uint64_t bytes;
};

// The application scopes these preferences to synchronous service creation.
class ScopedLocalGpuPlacementBudgets final {
public:
  explicit ScopedLocalGpuPlacementBudgets(std::span<const LocalGpuPlacementBudget> budgets);
  ~ScopedLocalGpuPlacementBudgets();
  ScopedLocalGpuPlacementBudgets(const ScopedLocalGpuPlacementBudgets &) = delete;
  ScopedLocalGpuPlacementBudgets &operator=(const ScopedLocalGpuPlacementBudgets &) = delete;
  static std::optional<std::uint64_t> for_device(std::size_t physical_device_index);

private:
  std::span<const LocalGpuPlacementBudget> previous_;
};

struct LocalSharedExpertGroup {
  std::size_t layer = 0;
  std::vector<std::size_t> source_unit_indices;
};

struct LocalDenseActivationBoundary {
  std::size_t destination_layer = 0;
  LocalDeviceHandle source;
  LocalDeviceHandle destination;
};

// A direct, source-qualified assignment. Native rule resolution will produce
// this same shape in M21.1; it does not replace the one-GPU Q4.5 plan.
class LocalFixedWeightAssignment final {
public:
  LocalFixedWeightAssignment(
      std::shared_ptr<const LocalDeviceInventory> inventory,
      std::shared_ptr<const FixedWeightSourceManifest> manifest,
      std::vector<LocalDeviceHandle> source_places, std::size_t layer_count,
      std::span<const std::size_t> expert_counts = {},
      std::span<const LocalSharedExpertGroup> shared_expert_groups = {});

  const LocalDeviceInventory &inventory() const noexcept { return *inventory_; }
  const std::shared_ptr<const LocalDeviceInventory> &
  inventory_owner() const noexcept {
    return inventory_;
  }
  const FixedWeightSourceManifest &manifest() const noexcept {
    return *manifest_;
  }
  const std::shared_ptr<const FixedWeightSourceManifest> &
  manifest_owner() const noexcept {
    return manifest_;
  }
  std::span<const LocalDeviceHandle> source_places() const noexcept {
    return source_places_;
  }
  LocalDeviceHandle place_for_resident_role(std::string_view role) const;
  // Unit0 is embedding, then decoder layers, then the final output unit.
  // Startup allocation and executable routing share this exact selection.
  LocalDeviceHandle place_for_unit(std::size_t unit_index) const;
  std::optional<LocalDeviceHandle>
  gpu_for_unit_or_preceding(std::size_t unit_index) const;
  std::span<const LocalDeviceHandle> dense_layer_places() const noexcept {
    return dense_layer_places_;
  }
  std::span<const LocalDenseActivationBoundary>
  dense_boundaries() const noexcept {
    return dense_boundaries_;
  }
  std::span<const LocalDeviceHandle> gpu_handles() const noexcept {
    return gpu_handles_;
  }
  std::span<const LocalDeviceHandle> expert_places(std::size_t layer) const {
    return expert_layer_places_.at(layer);
  }
  std::span<const LocalDeviceHandle>
  shared_expert_places(std::size_t layer) const {
    return shared_expert_layer_places_.at(layer);
  }
  bool has_cpu_layer_or_expert() const;
  bool has_cpu_expert() const;
  void validate_whole_source_group(
      std::span<const std::size_t> source_unit_indices) const;
  void validate_shared_kv_placement(
      std::span<const std::size_t> physical_storage_layers) const;
  FixedWeightPlacementPlan
  binary_plan_for(LocalDeviceHandle gpu,
                  FixedWeightResourceProjection projection = {}) const;

private:
  std::shared_ptr<const LocalDeviceInventory> inventory_;
  std::shared_ptr<const FixedWeightSourceManifest> manifest_;
  std::vector<LocalDeviceHandle> source_places_;
  std::vector<LocalDeviceHandle> dense_layer_places_;
  std::vector<LocalDenseActivationBoundary> dense_boundaries_;
  std::vector<LocalDeviceHandle> gpu_handles_;
  std::vector<std::vector<LocalDeviceHandle>> expert_layer_places_;
  std::vector<std::vector<LocalDeviceHandle>> shared_expert_layer_places_;
  std::vector<std::size_t> shared_expert_source_indices_;
};

// The selector uses Q4.5's validated first-match predicate; selector.place is
// ignored because the exact local device handle is the placement authority.
struct LocalFixedWeightRule {
  FixedWeightRule selector;
  LocalDeviceHandle place;
};

struct LocalGpuAutoBudget {
  LocalDeviceHandle place;
  std::uint64_t available_bytes = 0;
};

// Dense source aliases and shared KV make these groups indivisible. Explicit
// device/CPU rules and global-root affinity are applied by the placement policy.
std::vector<std::size_t> local_gpu_layer_group_boundaries(
    const FixedWeightSourceManifest &manifest,
    std::span<const std::size_t> physical_storage_layers);

// Partition ordered indivisible groups among ordered GPUs. The capacity owner
// returns no value for an inadmissible interval, or its KV token horizon.
// Boundaries contain zero and the final group count. All GPUs receive a group.
// The bottleneck optimum uses O(G*N*N) evaluations and O(G*N) state;
// Each interval is evaluated once; capacity owns its resource projection.
std::optional<std::vector<std::size_t>> plan_local_gpu_intervals(
    std::size_t gpu_count, std::size_t group_count,
    const std::function<std::optional<std::size_t>(
        std::size_t gpu, std::size_t begin, std::size_t end)> &capacity);

struct LocalGpuIntervalHorizons {
  std::optional<std::size_t> bootstrap, forecast;
};
struct LocalGpuIntervalSelection {
  std::vector<std::size_t> boundaries;
  bool uses_forecast = false;
};
// Prefer a complete forecast-fitting partition, retaining bootstrap feasibility
// as the only hard requirement. Reuse each priced interval in the second solve
// if no complete forecast fits; never query a different capacity view on retry.
// Startup offload can leave a suffix to the CPU. Prefer the longest feasible
// GPU prefix first, then the existing KV horizon objective.
std::optional<LocalGpuIntervalSelection> plan_local_gpu_intervals_with_forecast(
    std::size_t gpu_count, std::size_t group_count, bool prefer_forecast,
    const std::function<LocalGpuIntervalHorizons(
        std::size_t gpu, std::size_t begin, std::size_t end)> &capacity,
    bool allow_cpu_suffix = false);

struct LocalGpuAssignmentCapacity {
  std::uint64_t excess_bytes = 0;
  std::size_t minimum_kv_pages = 0;
  std::size_t maximum_kv_pages = 0;
};

// Resolve a fixed local plan once, before constructing resident resources.
// The capacities come from the selected Vulkan runtimes' current heap budgets;
// exact physical allocation validation remains with the backend constructor.
LocalFixedWeightAssignment auto_balance_local_gpu_assignment(
    std::shared_ptr<const LocalDeviceInventory> inventory,
    std::shared_ptr<const FixedWeightSourceManifest> manifest,
    std::span<const LocalFixedWeightRule> explicit_rules,
    std::span<const LocalGpuAutoBudget> gpu_budgets,
    std::span<const std::size_t> physical_storage_layers,
    std::size_t layer_count, std::span<const std::size_t> expert_counts = {},
    std::span<const LocalSharedExpertGroup> shared_expert_groups = {});

// Materialize selected semantic-layer intervals through the same first-match
// rule resolver as explicit placement. The leading GPU owns global roots.
LocalFixedWeightAssignment resolve_local_gpu_intervals(
    std::shared_ptr<const LocalDeviceInventory> inventory,
    std::shared_ptr<const FixedWeightSourceManifest> manifest,
    std::span<const LocalFixedWeightRule> explicit_rules,
    std::span<const LocalGpuAutoBudget> devices,
    std::span<const std::size_t> layer_boundaries,
    std::span<const std::size_t> physical_storage_layers,
    std::span<const std::size_t> expert_counts = {},
    std::span<const LocalSharedExpertGroup> shared_expert_groups = {},
    std::optional<LocalDeviceHandle> cpu_suffix_owner = std::nullopt);

LocalFixedWeightAssignment resolve_local_fixed_weight_assignment(
    std::shared_ptr<const LocalDeviceInventory> inventory,
    std::shared_ptr<const FixedWeightSourceManifest> manifest,
    std::span<const LocalFixedWeightRule> rules,
    LocalDeviceHandle default_place, std::size_t layer_count,
    std::span<const std::size_t> expert_counts = {},
    std::span<const LocalSharedExpertGroup> shared_expert_groups = {});

} // namespace vulformer
