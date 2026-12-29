#include "execution/placement/local_fixed_weight_assignment.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace vulformer {

namespace {
thread_local std::span<const LocalGpuPlacementBudget> local_gpu_placement_budgets;
}

ScopedLocalGpuPlacementBudgets::ScopedLocalGpuPlacementBudgets(
    std::span<const LocalGpuPlacementBudget> budgets)
    : previous_(std::exchange(local_gpu_placement_budgets, budgets)) {}

ScopedLocalGpuPlacementBudgets::~ScopedLocalGpuPlacementBudgets() {
  local_gpu_placement_budgets = previous_;
}

std::optional<std::uint64_t> ScopedLocalGpuPlacementBudgets::for_device(
    std::size_t physical_device_index) {
  const auto configured = std::ranges::find(local_gpu_placement_budgets,
      physical_device_index, &LocalGpuPlacementBudget::physical_device_index);
  if (configured == local_gpu_placement_budgets.end())
    return std::nullopt;
  return configured->bytes;
}

std::vector<std::size_t> local_gpu_layer_group_boundaries(
    const FixedWeightSourceManifest &manifest,
    std::span<const std::size_t> physical_storage_layers) {
  const auto layer_count = physical_storage_layers.size();
  std::vector<std::size_t> last_consumer(layer_count);
  for (std::size_t layer = 0; layer < layer_count; ++layer) {
    const auto owner = physical_storage_layers[layer];
    if (owner > layer || physical_storage_layers[owner] != owner)
      throw std::invalid_argument("automatic local shared KV owner is invalid");
    last_consumer[owner] = layer;
  }
  std::map<std::uint64_t, std::pair<std::size_t, std::size_t>> source_owner_span;
  for (const auto &unit : manifest.units())
    if (unit.layer) {
      if (*unit.layer >= layer_count)
        throw std::invalid_argument("automatic local layer index is invalid");
      const auto [span, inserted] = source_owner_span.emplace(
          unit.source_owner, std::pair{*unit.layer, *unit.layer});
      if (!inserted) {
        span->second.first = std::min(span->second.first, *unit.layer);
        span->second.second = std::max(span->second.second, *unit.layer);
      }
    }
  for (const auto &[_, span] : source_owner_span)
    last_consumer[span.first] =
        std::max(last_consumer[span.first], span.second);
  // A source shared with a global root belongs to the leading GPU. Collapse
  // the complete prefix through its last layer into that first group.
  for (const auto &unit : manifest.units())
    if (!unit.layer) {
      const auto found = source_owner_span.find(unit.source_owner);
      if (found != source_owner_span.end() && layer_count)
        last_consumer[0] = std::max(last_consumer[0], found->second.second);
    }
  std::vector<std::size_t> boundaries{0};
  for (std::size_t begin = 0; begin < layer_count;) {
    std::size_t end = begin + 1;
    for (std::size_t layer = begin; layer < end; ++layer) {
      const auto owner = physical_storage_layers[layer];
      if (owner < begin)
        throw std::invalid_argument("automatic local shared KV group overlaps");
      end = std::max({end, last_consumer[owner] + 1, last_consumer[layer] + 1});
    }
    boundaries.push_back(end);
    begin = end;
  }
  return boundaries;
}

static std::optional<std::vector<std::size_t>> solve_local_gpu_intervals(
    std::size_t gpu_count, std::size_t group_count,
    const std::function<std::optional<std::size_t>(
        std::size_t, std::size_t, std::size_t)> &capacity,
    bool allow_cpu_suffix) {
  if (!gpu_count || !group_count || !capacity)
    throw std::invalid_argument("local GPU interval problem is incomplete");
  if (gpu_count > group_count)
    return {};
  struct State {
    std::optional<std::size_t> horizon;
    std::size_t begin = 0;
  };
  std::vector<std::vector<State>> states(
      gpu_count + 1, std::vector<State>(group_count + 1));
  states[0][0].horizon = std::numeric_limits<std::size_t>::max();
  for (std::size_t used = 1; used <= gpu_count; ++used) {
    const auto last_end = group_count - (gpu_count - used);
    for (std::size_t end = used; end <= last_end; ++end) {
      auto &destination = states[used][end];
      for (std::size_t begin = used - 1; begin < end; ++begin) {
        const auto &prefix = states[used - 1][begin];
        if (!prefix.horizon)
          continue;
        const auto interval = capacity(used - 1, begin, end);
        if (!interval)
          continue;
        const auto horizon = std::min(*prefix.horizon, *interval);
        // A larger prefix bottleneck dominates for every possible suffix.
        // Equal scores retain the first boundary, giving deterministic ties.
        if (!destination.horizon || horizon > *destination.horizon)
          destination = {horizon, begin};
      }
    }
  }
  auto end = group_count;
  if (allow_cpu_suffix)
    while (end > gpu_count && !states[gpu_count][end].horizon)
      --end;
  if (!states[gpu_count][end].horizon)
    return {};
  std::vector<std::size_t> boundaries(gpu_count + 1);
  boundaries.back() = end;
  for (std::size_t used = gpu_count; used != 0; --used)
    boundaries[used - 1] = states[used][boundaries[used]].begin;
  return boundaries;
}

std::optional<std::vector<std::size_t>> plan_local_gpu_intervals(
    std::size_t gpu_count, std::size_t group_count,
    const std::function<std::optional<std::size_t>(
        std::size_t, std::size_t, std::size_t)> &capacity) {
  return solve_local_gpu_intervals(gpu_count, group_count, capacity, false);
}

std::optional<LocalGpuIntervalSelection> plan_local_gpu_intervals_with_forecast(
    std::size_t gpu_count, std::size_t group_count, bool prefer_forecast,
    const std::function<LocalGpuIntervalHorizons(
        std::size_t, std::size_t, std::size_t)> &capacity,
    bool allow_cpu_suffix) {
  if (!capacity)
    throw std::invalid_argument("local GPU interval capacity is absent");
  std::map<std::array<std::size_t, 3>, LocalGpuIntervalHorizons> cache;
  const auto solve = [&](bool forecast, bool partial) {
    return solve_local_gpu_intervals(
        gpu_count, group_count,
        [&](std::size_t gpu, std::size_t begin, std::size_t end) {
          const std::array key{gpu, begin, end};
          auto found = cache.find(key);
          if (found == cache.end())
            found = cache.emplace(key, capacity(gpu, begin, end)).first;
          const auto &priced = found->second;
          return forecast && priced.bootstrap ? priced.forecast : priced.bootstrap;
        }, partial);
  };
  if (prefer_forecast)
    if (auto selected = solve(true, false))
      return LocalGpuIntervalSelection{std::move(*selected), true};
  if (auto selected = solve(false, false))
    return LocalGpuIntervalSelection{std::move(*selected), false};
  if (!allow_cpu_suffix)
    return {};
  auto selected = solve(false, true);
  if (!selected)
    return {};
  // Forecasting future slots cannot move an extra layer to the CPU.
  if (prefer_forecast)
    if (auto forecast = solve(true, true);
        forecast && forecast->back() == selected->back())
      return LocalGpuIntervalSelection{std::move(*forecast), true};
  return LocalGpuIntervalSelection{std::move(*selected), false};
}

LocalFixedWeightAssignment::LocalFixedWeightAssignment(
    std::shared_ptr<const LocalDeviceInventory> inventory,
    std::shared_ptr<const FixedWeightSourceManifest> manifest,
    std::vector<LocalDeviceHandle> source_places, std::size_t layer_count,
    std::span<const std::size_t> expert_counts,
    std::span<const LocalSharedExpertGroup> shared_expert_groups)
    : inventory_(std::move(inventory)), manifest_(std::move(manifest)),
      source_places_(std::move(source_places)) {
  if (!inventory_ || !manifest_ || !layer_count ||
      source_places_.size() != manifest_->units().size())
    throw std::invalid_argument("local fixed weight assignment is incomplete");
  const auto units = manifest_->units();
  if (!expert_counts.empty() && expert_counts.size() != layer_count)
    throw std::invalid_argument("local expert count shape differs");
  std::vector<bool> shared_expert_source(units.size(), false);
  for (const auto &group : shared_expert_groups) {
    if (group.layer >= layer_count || group.source_unit_indices.empty())
      throw std::invalid_argument("local shared expert group is invalid");
    for (const auto index : group.source_unit_indices) {
      if (index >= units.size() || units[index].layer != group.layer ||
          units[index].expert || shared_expert_source[index])
        throw std::invalid_argument("local shared expert source is invalid");
      shared_expert_source[index] = true;
      shared_expert_source_indices_.push_back(index);
    }
  }
  std::unordered_map<std::uint64_t, LocalDeviceHandle> physical_sources;
  std::vector<std::optional<LocalDeviceHandle>> dense(layer_count);
  std::vector<std::vector<std::optional<LocalDeviceHandle>>> experts(
      layer_count);
  if (!expert_counts.empty())
    for (std::size_t layer = 0; layer < layer_count; ++layer)
      experts[layer].resize(expert_counts[layer]);
  for (std::size_t index = 0; index < units.size(); ++index) {
    const auto &unit = units[index];
    const auto handle = source_places_[index];
    const auto &device = inventory_->device(handle);
    if (!unit.source_owner ||
        (device.kind == LocalDeviceKind::Cpu && !unit.cpu_supported) ||
        (device.kind == LocalDeviceKind::Vulkan && !unit.gpu_supported))
      throw std::invalid_argument(
          "local fixed weight source has an unsupported assignment");
    const auto [owner, inserted] =
        physical_sources.emplace(unit.source_owner, handle);
    if (!inserted && owner->second != handle)
      throw std::invalid_argument("tied fixed weight source spans devices");
    if (unit.expert) {
      if (!unit.layer || *unit.layer >= layer_count || expert_counts.empty() ||
          *unit.expert >= experts[*unit.layer].size())
        throw std::invalid_argument("local expert index is invalid");
      auto &place = experts[*unit.layer][*unit.expert];
      if (place && *place != handle)
        throw std::invalid_argument("local whole expert spans devices");
      place = handle;
    } else if (unit.layer && !shared_expert_source[index]) {
      if (*unit.layer >= layer_count)
        throw std::invalid_argument("local dense layer index is out of range");
      auto &place = dense[*unit.layer];
      if (place && *place != handle)
        throw std::invalid_argument("local dense layer spans devices");
      place = handle;
    }
    if (device.kind == LocalDeviceKind::Vulkan &&
        std::find(gpu_handles_.begin(), gpu_handles_.end(), handle) ==
            gpu_handles_.end())
      gpu_handles_.push_back(handle);
  }
  dense_layer_places_.reserve(layer_count);
  for (const auto &place : dense) {
    if (!place)
      throw std::invalid_argument("local dense layer is unplaced");
    dense_layer_places_.push_back(*place);
  }
  std::vector<LocalDeviceHandle> ended_gpu_regions;
  std::optional<LocalDeviceHandle> previous;
  for (const auto place : dense_layer_places_) {
    if (previous && *previous != place &&
        inventory_->device(*previous).kind == LocalDeviceKind::Vulkan)
      ended_gpu_regions.push_back(*previous);
    if (std::find(ended_gpu_regions.begin(), ended_gpu_regions.end(), place) !=
        ended_gpu_regions.end())
      throw std::invalid_argument("local GPU dense layers are not contiguous");
    previous = place;
  }
  for (std::size_t layer = 1; layer < dense_layer_places_.size(); ++layer)
    if (dense_layer_places_[layer - 1] != dense_layer_places_[layer])
      dense_boundaries_.push_back(
          {layer, dense_layer_places_[layer - 1], dense_layer_places_[layer]});
  expert_layer_places_.resize(layer_count);
  for (std::size_t layer = 0; layer < layer_count; ++layer)
    for (const auto place : experts[layer]) {
      if (!place)
        throw std::invalid_argument("local whole expert is unplaced");
      expert_layer_places_[layer].push_back(*place);
    }
  shared_expert_layer_places_.resize(layer_count);
  for (const auto &group : shared_expert_groups) {
    const auto place = source_places_[group.source_unit_indices.front()];
    validate_whole_source_group(group.source_unit_indices);
    shared_expert_layer_places_[group.layer].push_back(place);
  }
  std::vector<std::optional<LocalDeviceHandle>> resident(
      manifest_->roles().size());
  for (const auto &link : manifest_->links()) {
    auto &place = resident.at(link.resident_index);
    const auto source = source_places_.at(link.source_unit_index);
    if (place && *place != source)
      throw std::invalid_argument("local resident role spans devices");
    place = source;
  }
  if (gpu_handles_.empty())
    throw std::invalid_argument("local assignment selects no GPU resource");
}

void LocalFixedWeightAssignment::validate_shared_kv_placement(
    std::span<const std::size_t> physical_storage_layers) const {
  if (physical_storage_layers.empty())
    return;
  if (physical_storage_layers.size() != dense_layer_places_.size())
    throw std::invalid_argument("local shared KV owner count differs");
  for (std::size_t layer = 0; layer < physical_storage_layers.size(); ++layer) {
    const auto owner = physical_storage_layers[layer];
    if (owner > layer || physical_storage_layers[owner] != owner)
      throw std::invalid_argument("local shared KV physical owner is invalid");
    if (dense_layer_places_[layer] != dense_layer_places_[owner])
      throw std::invalid_argument("local shared KV group spans devices");
  }
}

void LocalFixedWeightAssignment::validate_whole_source_group(
    std::span<const std::size_t> source_unit_indices) const {
  if (source_unit_indices.empty())
    throw std::invalid_argument("local source group is empty");
  std::optional<LocalDeviceHandle> selected;
  for (const auto index : source_unit_indices) {
    if (index >= source_places_.size())
      throw std::invalid_argument("local source group index is invalid");
    const auto place = source_places_[index];
    if (selected && *selected != place)
      throw std::invalid_argument("local source group spans devices");
    selected = place;
  }
}

FixedWeightPlacementPlan LocalFixedWeightAssignment::binary_plan_for(
    LocalDeviceHandle gpu, FixedWeightResourceProjection projection) const {
  if (inventory_->device(gpu).kind != LocalDeviceKind::Vulkan ||
      std::find(gpu_handles_.begin(), gpu_handles_.end(), gpu) ==
          gpu_handles_.end())
    throw std::invalid_argument("GPU is absent from local assignment");
  std::vector<FixedWeightPlace> binary;
  binary.reserve(source_places_.size());
  for (const auto place : source_places_)
    binary.push_back(place == gpu ? FixedWeightPlace::Gpu
                                  : FixedWeightPlace::Cpu);
  return {std::move(binary),
          projection,
          {manifest_->links().begin(), manifest_->links().end()},
          shared_expert_source_indices_};
}

LocalDeviceHandle LocalFixedWeightAssignment::place_for_resident_role(
    std::string_view role) const {
  const auto resident = manifest_->resident_index(role);
  if (!resident)
    throw std::invalid_argument("local resident role is absent");
  std::optional<LocalDeviceHandle> selected;
  for (const auto &link : manifest_->links())
    if (link.resident_index == *resident) {
      const auto place = source_places_.at(link.source_unit_index);
      if (selected && *selected != place)
        throw std::invalid_argument("local resident role spans devices");
      selected = place;
    }
  if (!selected)
    throw std::invalid_argument("local resident role has no physical source");
  return *selected;
}

// This is the existing executable unit mapping, now also available before
// allocating a backend. No allocation or provider construction is needed.
LocalDeviceHandle LocalFixedWeightAssignment::place_for_unit(
    std::size_t unit_index) const {
  const auto layers = dense_layer_places();
  if (unit_index == 0)
    return place_for_resident_role("token_embedding");
  if (unit_index <= layers.size())
    return layers[unit_index - 1];
  if (unit_index == layers.size() + 1)
    return manifest().finalization_place([&](std::string_view role) {
      return place_for_resident_role(role);
    });
  throw std::out_of_range("local executable unit is out of range");
}

std::optional<LocalDeviceHandle>
LocalFixedWeightAssignment::gpu_for_unit_or_preceding(
    std::size_t unit_index) const {
  // At most the preceding layer prefix; no device work, locks or waits.
  for (auto unit = unit_index;; --unit) {
    const auto handle = place_for_unit(unit);
    if (inventory_->device(handle).kind == LocalDeviceKind::Vulkan)
      return handle;
    if (!unit)
      return {};
  }
}

bool LocalFixedWeightAssignment::has_cpu_layer_or_expert() const {
  const auto cpu = [&](LocalDeviceHandle place) {
    return inventory_->device(place).kind == LocalDeviceKind::Cpu;
  };
  if (std::any_of(dense_layer_places_.begin(), dense_layer_places_.end(), cpu))
    return true;
  return has_cpu_expert();
}

bool LocalFixedWeightAssignment::has_cpu_expert() const {
  const auto cpu = [&](LocalDeviceHandle place) {
    return inventory_->device(place).kind == LocalDeviceKind::Cpu;
  };
  for (const auto &places : expert_layer_places_)
    if (std::any_of(places.begin(), places.end(), cpu))
      return true;
  for (const auto &places : shared_expert_layer_places_)
    if (std::any_of(places.begin(), places.end(), cpu))
      return true;
  return false;
}

LocalFixedWeightAssignment resolve_local_fixed_weight_assignment(
    std::shared_ptr<const LocalDeviceInventory> inventory,
    std::shared_ptr<const FixedWeightSourceManifest> manifest,
    std::span<const LocalFixedWeightRule> rules,
    LocalDeviceHandle default_place, std::size_t layer_count,
    std::span<const std::size_t> expert_counts,
    std::span<const LocalSharedExpertGroup> shared_expert_groups) {
  if (!inventory || !manifest || manifest->units().empty())
    throw std::invalid_argument("local placement inventory is incomplete");
  (void)inventory->device(default_place);
  for (const auto &rule : rules) {
    (void)inventory->device(rule.place);
    (void)fixed_weight_rule_matches(rule.selector, manifest->units().front());
  }
  std::vector<LocalDeviceHandle> places;
  places.reserve(manifest->units().size());
  for (const auto &unit : manifest->units()) {
    auto place = default_place;
    for (const auto &rule : rules)
      if (fixed_weight_rule_matches(rule.selector, unit)) {
        place = rule.place;
        break;
      }
    places.push_back(place);
  }
  LocalFixedWeightAssignment result(std::move(inventory), std::move(manifest),
                                    std::move(places), layer_count,
                                    expert_counts, shared_expert_groups);
  return result;
}

LocalFixedWeightAssignment resolve_local_gpu_intervals(
    std::shared_ptr<const LocalDeviceInventory> inventory,
    std::shared_ptr<const FixedWeightSourceManifest> manifest,
    std::span<const LocalFixedWeightRule> explicit_rules,
    std::span<const LocalGpuAutoBudget> devices,
    std::span<const std::size_t> layer_boundaries,
    std::span<const std::size_t> physical_storage_layers,
    std::span<const std::size_t> expert_counts,
    std::span<const LocalSharedExpertGroup> shared_expert_groups,
    std::optional<LocalDeviceHandle> cpu_suffix_owner) {
  if (devices.empty() || layer_boundaries.size() != devices.size() + 1 ||
      layer_boundaries.front() != 0 ||
      layer_boundaries.back() > physical_storage_layers.size() ||
      (layer_boundaries.back() != physical_storage_layers.size() &&
       (!cpu_suffix_owner || !inventory ||
        inventory->device(*cpu_suffix_owner).kind != LocalDeviceKind::Cpu)))
    throw std::invalid_argument("local GPU interval boundaries are invalid");
  std::vector<LocalFixedWeightRule> rules(explicit_rules.begin(),
                                         explicit_rules.end());
  for (std::size_t gpu = 0; gpu < devices.size(); ++gpu) {
    if (layer_boundaries[gpu] >= layer_boundaries[gpu + 1])
      throw std::invalid_argument("local GPU interval is empty or reversed");
    FixedWeightRule selector;
    selector.kind = FixedWeightRuleKind::LayerRange;
    selector.layer_begin = layer_boundaries[gpu];
    selector.layer_end = layer_boundaries[gpu + 1];
    rules.push_back({std::move(selector), devices[gpu].place});
  }
  if (layer_boundaries.back() < physical_storage_layers.size()) {
    FixedWeightRule selector;
    selector.kind = FixedWeightRuleKind::LayerRange;
    selector.layer_begin = layer_boundaries.back();
    selector.layer_end = physical_storage_layers.size();
    rules.push_back({std::move(selector), *cpu_suffix_owner});
  }
  // Explicit CPU/expert overrides retain first-match precedence. The existing
  // resolver validates source ties, whole experts and contiguous GPU regions.
  auto result = resolve_local_fixed_weight_assignment(
      std::move(inventory), std::move(manifest), rules, devices.front().place,
      physical_storage_layers.size(), expert_counts, shared_expert_groups);
  result.validate_shared_kv_placement(physical_storage_layers);
  return result;
}

LocalFixedWeightAssignment auto_balance_local_gpu_assignment(
    std::shared_ptr<const LocalDeviceInventory> inventory,
    std::shared_ptr<const FixedWeightSourceManifest> manifest,
    std::span<const LocalFixedWeightRule> explicit_rules,
    std::span<const LocalGpuAutoBudget> gpu_budgets,
    std::span<const std::size_t> physical_storage_layers,
    std::size_t layer_count, std::span<const std::size_t> expert_counts,
    std::span<const LocalSharedExpertGroup> shared_expert_groups) {
  if (!inventory || !manifest || layer_count == 0 || gpu_budgets.size() < 2 ||
      expert_counts.size() != layer_count ||
      physical_storage_layers.size() != layer_count)
    throw std::invalid_argument(
        "automatic local GPU placement shape is invalid");
  for (const auto &budget : gpu_budgets)
    if (inventory->device(budget.place).kind != LocalDeviceKind::Vulkan ||
        budget.available_bytes == 0)
      throw std::invalid_argument(
          "automatic local GPU has no available heap budget");
  std::vector<std::optional<LocalDeviceHandle>> cpu_layers(layer_count);
  for (const auto &rule : explicit_rules) {
    if (rule.selector.kind == FixedWeightRuleKind::ExpertRange)
      continue;
    if (rule.selector.kind != FixedWeightRuleKind::LayerRange ||
        inventory->device(rule.place).kind != LocalDeviceKind::Cpu ||
        rule.selector.layer_begin >= rule.selector.layer_end ||
        rule.selector.layer_end > layer_count)
      throw std::invalid_argument(
          "automatic local GPU placement accepts CPU layer and expert "
          "overrides only");
    for (std::size_t layer = rule.selector.layer_begin;
         layer < rule.selector.layer_end; ++layer) {
      if (cpu_layers[layer] && *cpu_layers[layer] != rule.place)
        throw std::invalid_argument("automatic CPU layer overrides disagree");
      cpu_layers[layer] = rule.place;
    }
  }

  const auto units = manifest->units();
  std::uint64_t global_bytes = 0;
  std::vector<std::uint64_t> dense_bytes(layer_count, 0);
  std::vector<std::vector<std::uint64_t>> expert_bytes(layer_count);
  for (std::size_t layer = 0; layer < layer_count; ++layer)
    expert_bytes[layer].resize(expert_counts[layer]);
  std::map<std::uint64_t, bool> global_owners;
  for (const auto &unit : units)
    if (!unit.layer)
      global_owners.emplace(unit.source_owner, true);
  std::map<std::uint64_t, bool> seen_owner;
  const auto add_bytes = [](std::uint64_t &target, std::uint64_t amount) {
    target = amount > std::numeric_limits<std::uint64_t>::max() - target
                 ? std::numeric_limits<std::uint64_t>::max()
                 : target + amount;
  };
  for (const auto &unit : units) {
    if (unit.layer && global_owners.contains(unit.source_owner))
      continue;
    if (!seen_owner.emplace(unit.source_owner, true).second)
      continue;
    const auto bytes = unit.resident_size_bytes.value_or(
        unit.source_size_bytes.value_or(1));
    if (!unit.layer) {
      add_bytes(global_bytes, bytes);
      continue;
    }
    if (*unit.layer >= layer_count)
      throw std::invalid_argument("automatic local layer index is invalid");
    if (unit.expert) {
      if (*unit.expert >= expert_bytes[*unit.layer].size())
        throw std::invalid_argument("automatic local expert index is invalid");
      add_bytes(expert_bytes[*unit.layer][*unit.expert], bytes);
    } else {
      add_bytes(dense_bytes[*unit.layer], bytes);
    }
  }
  struct DenseGroup {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::uint64_t dense_bytes = 0;
    std::uint64_t placement_bytes = 0;
    std::optional<LocalDeviceHandle> cpu_place;
  };
  std::vector<DenseGroup> groups;
  const auto boundaries = local_gpu_layer_group_boundaries(
      *manifest, physical_storage_layers);
  std::size_t last_global_tied_layer = 0;
  bool has_global_tied_layer = false;
  for (const auto &unit : units)
    if (unit.layer && !unit.expert &&
        global_owners.contains(unit.source_owner)) {
      last_global_tied_layer = std::max(last_global_tied_layer, *unit.layer);
      has_global_tied_layer = true;
    }
  for (std::size_t group_index = 1; group_index < boundaries.size();
       ++group_index) {
    const auto begin = boundaries[group_index - 1];
    const auto end = boundaries[group_index];
    DenseGroup group{begin, end, 0, 0, {}};
    for (std::size_t layer = begin; layer < end; ++layer) {
      if (cpu_layers[layer]) {
        if (group.cpu_place && *group.cpu_place != *cpu_layers[layer])
          throw std::invalid_argument(
              "automatic shared layer group has conflicting CPU owners");
        group.cpu_place = cpu_layers[layer];
      }
      add_bytes(group.dense_bytes, dense_bytes[layer]);
      add_bytes(group.placement_bytes, dense_bytes[layer]);
      // Full expert layers are the cheapest retained route. Account for them
      // when selecting the dense owner, then spill only a true budget excess.
      for (const auto bytes : expert_bytes[layer])
        add_bytes(group.placement_bytes, bytes);
    }
    groups.push_back(group);
  }
  long double total_budget = 0;
  long double total_placement_bytes = global_bytes;
  for (const auto &budget : gpu_budgets)
    total_budget += budget.available_bytes;
  for (const auto &group : groups)
    if (!group.cpu_place)
      total_placement_bytes +=
          std::max<std::uint64_t>(group.placement_bytes, 1);
  std::vector<LocalDeviceHandle> dense_places(layer_count,
                                              gpu_budgets.front().place);
  std::vector<long double> charged(gpu_budgets.size(), 0);
  charged.front() = global_bytes;
  std::size_t gpu = 0;
  long double assigned_bytes = global_bytes;
  long double cumulative_budget = gpu_budgets.front().available_bytes;
  std::vector<std::size_t> remaining_gpu_groups(groups.size() + 1);
  for (std::size_t index = groups.size(); index != 0; --index)
    remaining_gpu_groups[index - 1] =
        remaining_gpu_groups[index] + !groups[index - 1].cpu_place.has_value();
  bool assigned_gpu_group = false;
  bool crossed_cpu_group = false;
  for (std::size_t index = 0; index < groups.size(); ++index) {
    if (groups[index].cpu_place) {
      for (std::size_t layer = groups[index].begin; layer < groups[index].end;
           ++layer)
        dense_places[layer] = *groups[index].cpu_place;
      crossed_cpu_group |= assigned_gpu_group;
      continue;
    }
    if (crossed_cpu_group) {
      if (gpu + 1 == gpu_budgets.size())
        throw std::invalid_argument(
            "automatic GPU placement needs another device after CPU layers");
      ++gpu;
      cumulative_budget += gpu_budgets[gpu].available_bytes;
      crossed_cpu_group = false;
    }
    const auto weight = static_cast<long double>(
        std::max<std::uint64_t>(groups[index].placement_bytes, 1));
    if (gpu + 1 < gpu_budgets.size() && assigned_gpu_group &&
        (!has_global_tied_layer ||
         groups[index].begin > last_global_tied_layer) &&
        (assigned_bytes + weight / 2) >
            total_placement_bytes * cumulative_budget / total_budget &&
        remaining_gpu_groups[index] >= gpu_budgets.size() - gpu - 1) {
      ++gpu;
      cumulative_budget += gpu_budgets[gpu].available_bytes;
    }
    for (std::size_t layer = groups[index].begin; layer < groups[index].end;
         ++layer)
      dense_places[layer] = gpu_budgets[gpu].place;
    charged[gpu] += groups[index].dense_bytes;
    assigned_bytes += weight;
    assigned_gpu_group = true;
  }

  struct Expert {
    std::size_t layer;
    std::size_t index;
    std::uint64_t bytes;
  };
  std::vector<Expert> experts;
  for (std::size_t layer = 0; layer < layer_count; ++layer)
    for (std::size_t expert = 0; expert < expert_counts[layer]; ++expert)
      experts.push_back(
          {layer, expert,
           std::max<std::uint64_t>(expert_bytes[layer][expert], 1)});
  std::stable_sort(experts.begin(), experts.end(),
                   [](const auto &left, const auto &right) {
                     return left.bytes > right.bytes;
                   });
  std::vector<std::vector<LocalDeviceHandle>> expert_places(layer_count);
  for (std::size_t layer = 0; layer < layer_count; ++layer)
    expert_places[layer].resize(expert_counts[layer],
                                gpu_budgets.front().place);
  std::map<std::uint64_t, LocalDeviceHandle> physical_places;
  for (const auto &[owner, _] : global_owners)
    physical_places.emplace(owner, gpu_budgets.front().place);
  for (const auto &unit : units)
    if (!unit.expert && unit.layer)
      physical_places.emplace(unit.source_owner, dense_places[*unit.layer]);
  // Preserve manifest order within each expert, including aliased sources.
  // Candidate refinement repeats this operation: index once in O(U + E)
  // instead of scanning all U source units twice for each of E experts.
  std::vector<std::vector<std::vector<std::size_t>>> expert_sources(layer_count);
  for (std::size_t layer = 0; layer < layer_count; ++layer)
    expert_sources[layer].resize(expert_counts[layer]);
  for (std::size_t index = 0; index < units.size(); ++index) {
    const auto &unit = units[index];
    if (!unit.expert)
      continue;
    if (!unit.layer || *unit.layer >= layer_count ||
        *unit.expert >= expert_counts[*unit.layer])
      throw std::invalid_argument("automatic local expert index is invalid");
    expert_sources[*unit.layer][*unit.expert].push_back(index);
  }
  for (const auto &expert : experts) {
    std::optional<LocalDeviceHandle> forced;
    for (const auto index : expert_sources[expert.layer][expert.index]) {
        const auto &unit = units[index];
        for (const auto &rule : explicit_rules)
          if (fixed_weight_rule_matches(rule.selector, unit)) {
            if (forced && *forced != rule.place)
              throw std::invalid_argument(
                  "automatic local expert override splits a whole expert");
            forced = rule.place;
            break;
          }
        const auto bound = physical_places.find(unit.source_owner);
        if (bound != physical_places.end()) {
          if (forced && *forced != bound->second)
            throw std::invalid_argument(
                "automatic local expert override splits a physical source");
          forced = bound->second;
        }
      }
    const auto preferred = std::find_if(
        gpu_budgets.begin(), gpu_budgets.end(), [&](const auto &budget) {
          return budget.place == dense_places[expert.layer];
        });
    auto best = static_cast<std::size_t>(preferred - gpu_budgets.begin());
    if (!forced && preferred != gpu_budgets.end() &&
        charged[best] + expert.bytes > gpu_budgets[best].available_bytes)
      for (std::size_t candidate = 0; candidate < gpu_budgets.size();
           ++candidate)
        if (candidate != best &&
            charged[candidate] + expert.bytes <=
                gpu_budgets[candidate].available_bytes &&
            (charged[best] + expert.bytes >
                 gpu_budgets[best].available_bytes ||
             (charged[candidate] + expert.bytes) /
                     gpu_budgets[candidate].available_bytes <
                 (charged[best] + expert.bytes) /
                     gpu_budgets[best].available_bytes))
          best = candidate;
    const auto place = forced.value_or(preferred == gpu_budgets.end()
                                           ? dense_places[expert.layer]
                                           : gpu_budgets[best].place);
    expert_places[expert.layer][expert.index] = place;
    for (const auto index : expert_sources[expert.layer][expert.index])
      physical_places.emplace(units[index].source_owner, place);
    for (std::size_t candidate = 0; candidate < gpu_budgets.size(); ++candidate)
      if (gpu_budgets[candidate].place == place)
        charged[candidate] += expert.bytes;
  }
  std::vector<LocalDeviceHandle> source_places;
  source_places.reserve(units.size());
  for (const auto &unit : units) {
    if (!unit.layer)
      source_places.push_back(gpu_budgets.front().place);
    else if (unit.expert)
      source_places.push_back(expert_places[*unit.layer][*unit.expert]);
    else
      source_places.push_back(dense_places[*unit.layer]);
  }
  LocalFixedWeightAssignment result(std::move(inventory), std::move(manifest),
                                    std::move(source_places), layer_count,
                                    expert_counts, shared_expert_groups);
  result.validate_shared_kv_placement(physical_storage_layers);
  return result;
}

} // namespace vulformer
