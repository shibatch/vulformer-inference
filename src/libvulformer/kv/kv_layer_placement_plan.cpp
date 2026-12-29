#include "kv/kv_layer_placement_plan.hpp"

#include "core/checked/checked.hpp"
#include "model_utils.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace vulformer {
namespace {

auto stable_identity_key(const KvPhysicalPlacementIdentity &identity) {
  return std::tuple{identity.request.value, identity.storage_layer,
                    identity.physical_owner, identity.generation,
                    identity.request_epoch};
}

// Destination order is logical, not a movement generation or allocator ID.
// Distinct owners in a validated plan cannot share this complete logical key.
auto logical_owner_key(const KvPhysicalPlacementUnitSpec &unit) {
  return std::tuple{unit.identity.request.value, unit.identity.request_epoch,
                    unit.consuming_semantic_layers.front(),
                    unit.identity.storage_layer};
}

// Page order is local to one physical KV owner. Different devices and
// independent fixed pools on the same device do not compare request demands.
auto ordering_key(const KvPhysicalPlacementUnitSpec &unit) {
  const auto &resource = unit.charge.resources.front().resource;
  return std::tuple{resource.target_runtime, resource.target_device,
                    resource.fixed_pool_identity, unit.identity.storage_layer};
}

// One contiguous index for this invocation, never a retained placement answer.
// Complete identities remain significant even when the caller permutes its
// target. O(U log U) work and O(U) storage, without one allocation per tree node.
std::vector<std::size_t> placement_target_indices(
    std::span<const KvPhysicalPlacementUnitSpec> units,
    std::span<const KvPhysicalPlacementDecision> proposed) {
  if (proposed.size() != units.size())
    throw std::invalid_argument(
        "KV page-order target has an incomplete owner set");
  using Key = decltype(stable_identity_key(units.front().identity));
  std::vector<std::pair<Key, std::size_t>> sorted;
  sorted.reserve(proposed.size());
  for (std::size_t index = 0; index < proposed.size(); ++index)
    sorted.emplace_back(stable_identity_key(proposed[index].identity), index);
  std::sort(sorted.begin(), sorted.end());
  for (std::size_t index = 1; index < sorted.size(); ++index)
    if (sorted[index - 1].first == sorted[index].first)
      throw std::invalid_argument("KV page-order target has a duplicate owner");
  std::vector<std::size_t> result;
  result.reserve(units.size());
  for (const auto &unit : units) {
    const auto key = stable_identity_key(unit.identity);
    const auto found = std::lower_bound(
        sorted.begin(), sorted.end(), key,
        [](const auto &entry, const auto &identity) {
          return entry.first < identity;
        });
    if (found == sorted.end() || found->first != key)
      throw std::invalid_argument("KV page-order target omits a known owner");
    result.push_back(found->second);
  }
  return result;
}

// Mutating domains does not invalidate the invocation's identity index. Share
// the same frontier operation before and after selecting a capacity victim.
void enforce_gpu_page_order_in_place(
    std::span<const KvPhysicalPlacementUnitSpec> units,
    std::span<KvPhysicalPlacementDecision> selected,
    std::span<const std::size_t> indices) {
  std::map<decltype(ordering_key(units.front())), int> cpu_page_floor;
  for (std::size_t index = 0; index < units.size(); ++index) {
    const auto &unit = units[index];
    const auto tier = selected[indices[index]].domain;
    if (tier != KvPageResidencyTier::Cpu && tier != KvPageResidencyTier::Gpu)
      throw std::invalid_argument("KV page-order target has an invalid tier");
    if (tier == KvPageResidencyTier::Cpu) {
      const auto key = ordering_key(unit);
      auto [floor, inserted] =
          cpu_page_floor.emplace(key, unit.charge.ordering_page_count());
      if (!inserted)
        floor->second =
            std::min(floor->second, unit.charge.ordering_page_count());
    }
  }
  for (std::size_t index = 0; index < units.size(); ++index) {
    const auto &unit = units[index];
    const auto floor = cpu_page_floor.find(ordering_key(unit));
    if (floor != cpu_page_floor.end() &&
        unit.charge.ordering_page_count() > floor->second)
      selected[indices[index]].domain =
          KvPageResidencyTier::Cpu;
  }
}

// Accepts a bound physical heap or a bound fixed-pool layout. The heap
// sentinel alone cannot become an accidental capacity bucket.
bool valid_resource_identity(const KvPlacementResourceIdentity &identity) {
  if (!identity.target_runtime || !identity.target_device)
    return false;
  if (identity.is_fixed_pool())
    return identity.physical_heap ==
               std::numeric_limits<std::uint32_t>::max() &&
           identity.fixed_pool_layout !=
               std::numeric_limits<std::uint32_t>::max();
  return identity.fixed_pool_layout == 0 &&
         identity.physical_heap != std::numeric_limits<std::uint32_t>::max();
}

// Rejects malformed or ambiguous unit declarations before an immutable plan
// becomes available to strategy or later movement owners.
void validate_unit(KvPhysicalPlacementUnitSpec &unit) {
  if (unit.identity.request.value == 0 || unit.identity.request_epoch == 0 ||
      unit.identity.physical_owner == 0 || unit.identity.generation == 0 ||
      unit.identity.storage_layer < 0)
    throw std::invalid_argument("invalid physical KV placement identity");
  if (unit.current_domain != KvPageResidencyTier::Cpu &&
      unit.current_domain != KvPageResidencyTier::Gpu)
    throw std::invalid_argument("invalid physical KV placement domain");
  if (unit.representation != KvPhysicalRepresentation::PagedKeyValue &&
      unit.representation != KvPhysicalRepresentation::CompactMla)
    throw std::invalid_argument("invalid physical KV representation");
  if (unit.charge.retained_page_count < 0 ||
      unit.charge.projected_page_count < unit.charge.retained_page_count ||
      unit.charge.projected_token_count < 0 ||
      unit.charge.ordering_tokens_per_page <= 0 ||
      (unit.charge.ordering_token_count &&
       *unit.charge.ordering_token_count < 0))
    throw std::invalid_argument(
        "invalid physical KV growth projection: request=" +
        std::to_string(unit.identity.request.value) +
        " epoch=" + std::to_string(unit.identity.request_epoch) +
        " owner=" + std::to_string(unit.identity.physical_owner) +
        " generation=" + std::to_string(unit.identity.generation) +
        " layer=" + std::to_string(unit.identity.storage_layer) + " tier=" +
        (unit.current_domain == KvPageResidencyTier::Cpu ? "cpu" : "gpu") +
        " retained_pages=" + std::to_string(unit.charge.retained_page_count) +
        " projected_pages=" + std::to_string(unit.charge.projected_page_count) +
        " projected_tokens=" +
        std::to_string(unit.charge.projected_token_count) +
        " ordering_tokens_per_page=" +
        std::to_string(unit.charge.ordering_tokens_per_page) +
        " ordering_tokens=" +
        (unit.charge.ordering_token_count
             ? std::to_string(*unit.charge.ordering_token_count)
             : "unset") +
        " destination_pages=" +
        (unit.charge.destination_demand
             ? std::to_string(
                   unit.charge.destination_demand->required.page_count)
             : "unset"));
  if (unit.charge.resources.empty())
    throw std::invalid_argument("physical KV placement charge is empty");
  std::sort(unit.charge.resources.begin(), unit.charge.resources.end(),
            [](const auto &left, const auto &right) {
              return left.resource < right.resource;
            });
  for (std::size_t index = 0; index < unit.charge.resources.size(); ++index) {
    const auto &charge = unit.charge.resources[index];
    if (!valid_resource_identity(charge.resource))
      throw std::invalid_argument("invalid physical KV placement resource");
    if (index != 0 &&
        unit.charge.resources[index - 1].resource == charge.resource)
      throw std::invalid_argument("duplicate physical KV placement resource");
    if (charge.actual_allocator_charge_bytes == 0 &&
        charge.projected_growth_charge_bytes == 0)
      throw std::invalid_argument("physical KV resource charge is empty");
    (void)charge.projected_total_charge_bytes();
    if (charge.resource.target_runtime !=
            unit.charge.resources.front().resource.target_runtime ||
        charge.resource.target_device !=
            unit.charge.resources.front().resource.target_device ||
        charge.resource.fixed_pool_identity !=
            unit.charge.resources.front().resource.fixed_pool_identity)
      throw std::invalid_argument(
          "one physical KV unit charges multiple pool owners");
  }

  std::sort(unit.charge.comparison_resources.begin(),
            unit.charge.comparison_resources.end(),
            [](const auto &left, const auto &right) {
              return left.resource < right.resource;
            });
  for (std::size_t index = 0; index < unit.charge.comparison_resources.size();
       ++index) {
    const auto &charge = unit.charge.comparison_resources[index];
    const auto &owner = unit.charge.resources.front().resource;
    if (!valid_resource_identity(charge.resource) ||
        (index && unit.charge.comparison_resources[index - 1].resource ==
                      charge.resource) ||
        charge.resource.target_runtime != owner.target_runtime ||
        charge.resource.target_device != owner.target_device ||
        charge.resource.fixed_pool_identity != owner.fixed_pool_identity ||
        !charge.projected_total_charge_bytes())
      throw std::invalid_argument("invalid physical KV comparison charge");
  }

  if (auto &destination = unit.charge.destination_demand) {
    if (destination->required.token_end < 0 ||
        destination->required.page_count < 0 ||
        destination->preferred.token_end < destination->required.token_end ||
        destination->preferred.page_count < destination->required.page_count)
      throw std::invalid_argument("invalid physical KV destination horizons");
    for (auto *horizon : {&destination->required, &destination->preferred}) {
      if ((horizon->page_count == 0) != horizon->resources.empty())
        throw std::invalid_argument("KV destination horizon has no matching charge");
      auto &charges = horizon->resources;
      std::sort(charges.begin(), charges.end(), [](const auto &a, const auto &b) {
        return a.resource < b.resource;
      });
      for (std::size_t index = 0; index < charges.size(); ++index) {
        const auto &charge = charges[index];
        const auto &owner = unit.charge.resources.front().resource;
        if (!valid_resource_identity(charge.resource) ||
            (index && charges[index - 1].resource == charge.resource) ||
            charge.resource.target_runtime != owner.target_runtime ||
            charge.resource.target_device != owner.target_device ||
            charge.resource.fixed_pool_identity != owner.fixed_pool_identity ||
            !charge.projected_total_charge_bytes())
          throw std::invalid_argument("invalid physical KV destination charge");
      }
    }
  }

  if (unit.consuming_semantic_layers.empty())
    throw std::invalid_argument("physical KV unit has no semantic consumer");
  std::sort(unit.consuming_semantic_layers.begin(),
            unit.consuming_semantic_layers.end());
  if (unit.consuming_semantic_layers.front() < 0 ||
      std::adjacent_find(unit.consuming_semantic_layers.begin(),
                         unit.consuming_semantic_layers.end()) !=
          unit.consuming_semantic_layers.end())
    throw std::invalid_argument("invalid physical KV semantic aliases");
  if (!std::binary_search(unit.consuming_semantic_layers.begin(),
                          unit.consuming_semantic_layers.end(),
                          unit.identity.storage_layer))
    throw std::invalid_argument("physical KV owner is not a semantic consumer");
}

struct BudgetState {
  KvPlacementResourceIdentity resource;
  std::uint64_t available = 0;
  std::uint64_t used = 0;
};

// Copies and orders caller budgets so fit accounting never depends on input
// order and no resource can contribute capacity twice.
std::vector<BudgetState>
canonical_budgets(std::span<const KvPlacementResourceBudget> budgets) {
  if (budgets.empty())
    throw std::invalid_argument("physical KV placement budgets are empty");
  std::vector<BudgetState> result;
  result.reserve(budgets.size());
  for (const auto &budget : budgets) {
    if (!valid_resource_identity(budget.resource))
      throw std::invalid_argument("invalid physical KV placement budget");
    result.push_back({budget.resource, budget.available_bytes, 0});
  }
  std::sort(result.begin(), result.end(),
            [](const auto &left, const auto &right) {
              return left.resource < right.resource;
            });
  if (std::adjacent_find(result.begin(), result.end(),
                         [](const auto &left, const auto &right) {
                           return left.resource == right.resource;
                         }) != result.end())
    throw std::invalid_argument("duplicate physical KV placement budget");
  return result;
}

// Resolves one already validated plan resource to its exact budget bucket.
std::size_t resource_index(std::span<const BudgetState> budgets,
                           const KvPlacementResourceIdentity &resource) {
  const auto found =
      std::lower_bound(budgets.begin(), budgets.end(), resource,
                       [](const BudgetState &budget,
                          const KvPlacementResourceIdentity &candidate) {
                         return budget.resource < candidate;
                       });
  if (found == budgets.end() || found->resource != resource)
    throw std::invalid_argument("physical KV placement budget is missing");
  return static_cast<std::size_t>(found - budgets.begin());
}

struct DominantShare {
  std::uint64_t charge = 0;
  std::uint64_t capacity = 1;
};

// Compares exact rational budget shares without rounding independently
// constrained heap pressure into one byte total.
bool share_less(const DominantShare &left, const DominantShare &right) {
  using Wide = unsigned __int128;
  return static_cast<Wide>(left.charge) * right.capacity <
         static_cast<Wide>(right.charge) * left.capacity;
}

// Returns the comparison price and, separately, actual standalone feasibility.
// Validate every resource even when one capacity is already insufficient.
std::pair<DominantShare, bool>
dominant_share(const KvPlacementChargeProjection &projection,
               std::span<const BudgetState> budgets) {
  // Select required residency before optional runway. Old retained capacity
  // describes transition sources and cannot change this destination price.
  const auto &required = projection.required_destination_resources();
  bool intrinsically_fits = true;
  for (const auto &charge : required)
    if (charge.projected_total_charge_bytes() >
        budgets[resource_index(budgets, charge.resource)].available)
      intrinsically_fits = false;
  DominantShare result;
  const auto &comparison =
      projection.destination_demand || projection.comparison_resources.empty()
          ? required
          : projection.comparison_resources;
  for (const auto &charge : comparison) {
    const auto &budget = budgets[resource_index(budgets, charge.resource)];
    if (!budget.available) {
      // Infinite optional comparison pressure is a rank, not rejection of an
      // already fitting resident. Still validate the remaining resource names.
      result = {1, 0};
      continue;
    }
    const DominantShare candidate{charge.projected_total_charge_bytes(),
                                  budget.available};
    if (result.capacity &&
        (result.charge == 0 || share_less(result, candidate)))
      result = candidate;
  }
  return {result, intrinsically_fits};
}

// Compare dominant budget pressure per retained semantic layer without
// rounding.
bool semantic_share_less(const DominantShare &left, std::size_t left_layers,
                         const DominantShare &right, std::size_t right_layers) {
  // A zero comparison budget ranks after a finite one; two such optional
  // forecasts tie without dividing by zero or changing actual admission.
  if (!left.capacity || !right.capacity)
    return left.capacity != 0 && right.capacity == 0;
  using Wide = unsigned __int128;
  Wide numerator_left = left.charge;
  Wide denominator_left = static_cast<Wide>(left.capacity) * left_layers;
  Wide numerator_right = right.charge;
  Wide denominator_right = static_cast<Wide>(right.capacity) * right_layers;
  bool reversed = false;
  for (;;) {
    const auto quotient_left = numerator_left / denominator_left;
    const auto quotient_right = numerator_right / denominator_right;
    if (quotient_left != quotient_right)
      return reversed ? quotient_left > quotient_right
                      : quotient_left < quotient_right;
    numerator_left %= denominator_left;
    numerator_right %= denominator_right;
    if (numerator_left == 0 || numerator_right == 0)
      return reversed ? numerator_right == 0 && numerator_left != 0
                      : numerator_left == 0 && numerator_right != 0;
    std::swap(numerator_left, denominator_left);
    std::swap(numerator_right, denominator_right);
    reversed = !reversed;
  }
}

// One GPU may own several memory resources; a resumed request may need to
// promote layers on only a subset of the service's devices.
std::set<KvPlacementResourceIdentity> placement_resources(
    std::span<const KvPhysicalPlacementUnitSpec> units) {
  std::set<KvPlacementResourceIdentity> charged_resources;
  for (const auto &unit : units)
    for (const auto &charge : unit.charge.required_destination_resources())
      charged_resources.insert(charge.resource);
  for (const auto &unit : units) {
    for (const auto &charge : unit.charge.resources)
      charged_resources.insert(charge.resource);
    for (const auto &charge : unit.charge.comparison_resources)
      charged_resources.insert(charge.resource);
    if (unit.charge.destination_demand)
      for (const auto &charge : unit.charge.destination_demand->preferred.resources)
        charged_resources.insert(charge.resource);
  }
  return charged_resources;
}

} // namespace

std::vector<std::size_t> kv_placement_target_indices(
    std::span<const KvPhysicalPlacementUnitSpec> units,
    std::span<const KvPhysicalPlacementDecision> proposed) {
  return placement_target_indices(units, proposed);
}

bool operator<(const KvPlacementResourceIdentity &left,
               const KvPlacementResourceIdentity &right) noexcept {
  return std::tie(left.target_runtime, left.target_device, left.physical_heap,
                  left.fixed_pool_identity, left.fixed_pool_layout) <
         std::tie(right.target_runtime, right.target_device,
                  right.physical_heap, right.fixed_pool_identity,
                  right.fixed_pool_layout);
}

std::uint64_t KvPlacementResourceCharge::projected_total_charge_bytes() const {
  const auto total = checked::try_add(actual_allocator_charge_bytes,
                                      projected_growth_charge_bytes);
  if (!total)
    throw std::overflow_error("physical KV placement charge overflows");
  return total.value();
}

int KvPlacementChargeProjection::ordering_page_count() const {
  return ceil_div_tokens_to_pages(
      ordering_token_count.value_or(projected_token_count),
      ordering_tokens_per_page);
}

KvLayerPlacementPlan::KvLayerPlacementPlan(
    std::vector<KvPhysicalPlacementUnitSpec> units) {
  if (units.empty())
    throw std::invalid_argument("physical KV placement plan is empty");
  for (auto &unit : units)
    validate_unit(unit);

  std::sort(units.begin(), units.end(),
            [](const auto &left, const auto &right) {
              return logical_owner_key(left) < logical_owner_key(right);
            });
  std::set<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>>
      physical_owners;
  std::set<std::tuple<std::uint64_t, std::uint64_t, int>> storage_layers;
  std::set<std::tuple<std::uint64_t, std::uint64_t, int>> semantic_layers;
  for (const auto &unit : units) {
    const auto &identity = unit.identity;
    const auto target_runtime =
        unit.charge.resources.front().resource.target_runtime;
    const auto target_device =
        unit.charge.resources.front().resource.target_device;
    for (const auto &charge : unit.charge.resources) {
      if (charge.resource.target_runtime != target_runtime ||
          charge.resource.target_device != target_device)
        throw std::invalid_argument(
            "one physical KV unit spans multiple target devices");
    }
    if (!physical_owners
             .emplace(identity.request.value, identity.request_epoch,
                      identity.physical_owner)
             .second)
      throw std::invalid_argument("duplicate physical KV placement owner");
    if (!storage_layers
             .emplace(identity.request.value, identity.request_epoch,
                      identity.storage_layer)
             .second)
      throw std::invalid_argument("duplicate physical KV storage layer");
    for (const int semantic_layer : unit.consuming_semantic_layers) {
      if (!semantic_layers
               .emplace(identity.request.value, identity.request_epoch,
                        semantic_layer)
               .second)
        throw std::invalid_argument("duplicate physical KV semantic layer");
    }
  }
  units_ = std::move(units);
}

std::vector<KvPlacementResourceBudget> KvLayerPlacementPlan::budgets_from_inventory(
    std::span<const KvPlacementResourceBudget> inventory) const {
  const auto needed = placement_resources(units_);
  std::vector<KvPlacementResourceBudget> budgets;
  for (const auto &entry : inventory)
    if (needed.contains(entry.resource))
      budgets.push_back(entry);
  return budgets;
}

std::vector<KvPhysicalPlacementDecision>
KvLayerPlacementPlan::enforce_gpu_page_order(
    std::span<const KvPhysicalPlacementDecision> proposed) const {
  const auto indices = placement_target_indices(units_, proposed);
  std::vector<KvPhysicalPlacementDecision> result(proposed.begin(), proposed.end());
  enforce_gpu_page_order_in_place(units_, result, indices);
  return result;
}

std::vector<KvPhysicalPlacementDecision> stopped_kv_placement_target(
    const KvLayerPlacementPlan &plan, const KvLayerPlacementStrategy &strategy,
    std::span<const KvPlacementResourceBudget> budgets,
    std::uint64_t revision, ReviewedKvPlacementTarget reviewed) {
  if (reviewed.revision == revision && !reviewed.placements.empty())
    return plan.enforce_gpu_page_order(reviewed.placements);
  const auto selected = strategy.decide(plan, budgets);
  return plan.enforce_gpu_page_order(selected.placements());
}

// Build identity, resource and same-layer indices once. O(U log U) metadata
// for U units; no physical capacity observation or runtime decision is
// retained.
KvLayerPlacementPlan::CapacityRefinement::CapacityRefinement(
    const KvLayerPlacementPlan &plan,
    std::span<const KvPhysicalPlacementDecision> proposed)
    : units_(plan.units()), selected_(proposed.begin(), proposed.end()),
      indices_(placement_target_indices(units_, proposed)) {
  enforce_gpu_page_order_in_place(units_, selected_, indices_);
  using Pool = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>;
  std::map<Pool, std::size_t> pools;
  std::map<decltype(ordering_key(units_.front())), std::size_t> groups;
  for (std::size_t i = 0; i < units_.size(); ++i) {
    const auto &resource = units_[i].charge.resources.front().resource;
    const Pool pool{resource.target_runtime, resource.target_device,
                    resource.fixed_pool_identity};
    auto [owner, added] = pools.emplace(pool, pools.size());
    if (added) {
      owners_.push_back(resource);
      candidates_.emplace_back();
      next_.push_back(0);
    }
    candidates_[owner->second].push_back(i);
    auto [group, new_group] =
        groups.emplace(ordering_key(units_[i]), groups.size());
    if (new_group)
      groups_.emplace_back();
    group_for_unit_.push_back(group->second);
    groups_[group->second].push_back(i);
  }
  const auto rank = [&](std::size_t i) {
    const auto &unit = units_[i];
    return std::tuple{unit.charge.required_destination_pages(),
                      unit.charge.required_destination_tokens(),
                      logical_owner_key(unit)};
  };
  for (auto &candidates : candidates_)
    std::stable_sort(candidates.begin(), candidates.end(),
                     [&](auto a, auto b) { return rank(a) > rank(b); });
  for (auto &group : groups_)
    std::stable_sort(group.begin(), group.end(), [&](auto a, auto b) {
      return units_[a].charge.ordering_page_count() >
             units_[b].charge.ordering_page_count();
    });
  frontier_next_.assign(groups_.size(), 0);
}

// Resource lookup costs O(D) for D owners. Candidate cursors only advance;
// each frontier unit is visited at most once across the invocation. The initial
// normalization means every next victim's same-group floor can only decrease.
std::optional<std::size_t> KvLayerPlacementPlan::CapacityRefinement::demote(
    const KvPlacementResourceIdentity &owner) {
  const auto found =
      std::find_if(owners_.begin(), owners_.end(), [&](const auto &candidate) {
        return candidate.target_runtime == owner.target_runtime &&
               candidate.target_device == owner.target_device &&
               candidate.fixed_pool_identity == owner.fixed_pool_identity;
      });
  if (found == owners_.end())
    return std::nullopt;
  const auto pool = static_cast<std::size_t>(found - owners_.begin());
  auto &next = next_[pool];
  const auto &candidates = candidates_[pool];
  while (next < candidates.size() &&
         selected_[indices_[candidates[next]]].domain ==
             KvPageResidencyTier::Cpu)
    ++next;
  if (next == candidates.size())
    return std::nullopt;
  const auto victim = candidates[next++];
  selected_[indices_[victim]].domain = KvPageResidencyTier::Cpu;
  const auto floor = units_[victim].charge.ordering_page_count();
  const auto group = group_for_unit_[victim];
  auto &frontier = frontier_next_[group];
  const auto &members = groups_[group];
  while (frontier < members.size() &&
         units_[members[frontier]].charge.ordering_page_count() > floor)
    selected_[indices_[members[frontier++]]].domain = KvPageResidencyTier::Cpu;
  return victim;
}

// Compatibility for a single refinement step. Live multi-trial review retains
// CapacityRefinement directly, rather than rebuilding this index each time.
std::optional<KvLayerPlacementPlan::CapacityDemotion>
KvLayerPlacementPlan::demote_for_capacity(
    std::span<const KvPhysicalPlacementDecision> proposed,
    const KvPlacementResourceIdentity &owner) const {
  CapacityRefinement refinement(*this, proposed);
  const auto before = refinement.selected_;
  const auto victim = refinement.demote(owner);
  if (!victim)
    return std::nullopt;
  CapacityDemotion result{*victim, std::move(refinement.selected_), {}};
  for (std::size_t unit = 0; unit < units_.size(); ++unit) {
    const auto index = refinement.indices_[unit];
    if (before[index].domain == KvPageResidencyTier::Gpu &&
        result.placements[index].domain == KvPageResidencyTier::Cpu)
      result.restricted_units.push_back(units_[unit].identity);
  }
  return result;
}

// Publication may advance a movement generation, but it cannot replace a
// request/epoch/physical-layer owner while the complete service is stopped.
// O(U log U) metadata, with no device allocation, numerical work or GPU wait.
void KvLayerPlacementPlan::validate_settled_placement(
    const KvLayerPlacementPlan &before,
    std::span<const KvPhysicalPlacementDecision> target) const {
  const auto fail = [](const KvPhysicalPlacementUnitSpec &unit,
                       const std::string &rule) {
    const auto &resource = unit.charge.resources.front().resource;
    throw std::runtime_error(
        "KV placement check: rule=" + rule +
        " request=" + std::to_string(unit.identity.request.value) +
        " epoch=" + std::to_string(unit.identity.request_epoch) +
        " layer=" + std::to_string(unit.identity.storage_layer) +
        " owner=" + std::to_string(unit.identity.physical_owner) +
        " generation=" + std::to_string(unit.identity.generation) +
        " runtime=" + std::to_string(resource.target_runtime) +
        " pool=" + std::to_string(resource.fixed_pool_identity));
  };
  // This canonical operation also validates target completeness and uniqueness.
  const auto ordered_target = before.enforce_gpu_page_order(target);
  for (std::size_t index = 0; index < target.size(); ++index)
    if (ordered_target[index].domain != target[index].domain) {
      const auto unit =
          std::find_if(before.units_.begin(), before.units_.end(),
                       [&](const auto &candidate) {
                         return candidate.identity == target[index].identity;
                       });
      fail(*unit, "target_page_order");
    }
  if (units_.size() != before.units_.size())
    fail(before.units_.front(),
         "published_owner_count expected=" +
             std::to_string(before.units_.size()) +
             " observed=" + std::to_string(units_.size()));
  const auto owner_key = [](const KvPhysicalPlacementIdentity &id) {
    return std::tuple{id.request.value, id.request_epoch, id.physical_owner,
                      id.storage_layer};
  };
  std::map<decltype(owner_key(units_.front().identity)),
           const KvPhysicalPlacementUnitSpec *>
      observed;
  for (const auto &unit : units_)
    observed.emplace(owner_key(unit.identity), &unit);
  std::map<decltype(stable_identity_key(before.units_.front().identity)),
           KvPageResidencyTier>
      selected;
  for (const auto &entry : target)
    selected.emplace(stable_identity_key(entry.identity), entry.domain);
  std::vector<KvPhysicalPlacementDecision> current;
  for (const auto &old : before.units_) {
    const auto found = observed.find(owner_key(old.identity));
    if (found == observed.end())
      fail(old, "published_owner_missing");
    const auto &unit = *found->second;
    const auto expected = selected.at(stable_identity_key(old.identity));
    if (unit.current_domain != expected)
      fail(unit, "published_tier expected=" +
                     std::to_string(static_cast<int>(expected)) + " observed=" +
                     std::to_string(static_cast<int>(unit.current_domain)));
    if (unit.identity.generation < old.identity.generation ||
        (old.current_domain != expected &&
         unit.identity.generation == old.identity.generation))
      fail(unit, "movement_generation previous=" +
                     std::to_string(old.identity.generation));
    if (unit.representation != old.representation ||
        unit.consuming_semantic_layers != old.consuming_semantic_layers ||
        ordering_key(unit) != ordering_key(old) ||
        unit.charge.ordering_tokens_per_page !=
            old.charge.ordering_tokens_per_page ||
        unit.charge.projected_token_count != old.charge.projected_token_count ||
        unit.charge.ordering_token_count != old.charge.ordering_token_count)
      fail(unit, "stopped_owner_geometry_changed");
    current.push_back({unit.identity, unit.current_domain});
  }
  const auto ordered_current = enforce_gpu_page_order(current);
  for (std::size_t index = 0; index < current.size(); ++index)
    if (ordered_current[index].domain != current[index].domain)
      fail(*observed.at(owner_key(current[index].identity)),
           "published_page_order");
}

KvLayerPlacementDecision::KvLayerPlacementDecision(
    std::vector<KvPhysicalPlacementDecision> placements,
    std::vector<KvPlacementResourceUsage> gpu_usage)
    : placements_(std::move(placements)), gpu_usage_(std::move(gpu_usage)) {}

SmallestChargedKvPlacementStrategy::SmallestChargedKvPlacementStrategy(
    int threshold, int horizon)
    : long_context_threshold_tokens_(threshold),
      promotion_headroom_tokens_(horizon) {
  if (threshold < 0 || horizon < 0)
    throw std::invalid_argument(
        "KV placement token options must be nonnegative");
}

KvLayerPlacementDecision SmallestChargedKvPlacementStrategy::decide(
    const KvLayerPlacementPlan &plan,
    std::span<const KvPlacementResourceBudget> gpu_budgets) const {
  struct Candidate {
    std::size_t plan_index = 0;
    DominantShare dominant;
  };
  struct LayerGroup {
    std::vector<Candidate> candidates;
    std::size_t next = 0;
    std::size_t level_remaining = 0;
    int cpu_page_floor = std::numeric_limits<int>::max();
    bool blocked_higher = false;
    int largest_selected_pages = -1;
    int smallest_unselected_pages = std::numeric_limits<int>::max();
  };
  const auto units = plan.units();
  auto budgets = canonical_budgets(gpu_budgets);
  const auto charged_resources = placement_resources(units);
  for (const auto &budget : budgets)
    if (!charged_resources.contains(budget.resource))
      throw std::invalid_argument(
          "physical KV placement budget has no charged unit");

  using GroupKey = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, int>;
  std::map<GroupKey, LayerGroup> groups;
  std::vector<bool> eligible(units.size(), false);
  std::vector<LayerGroup *> group_for_unit(units.size());
  for (std::size_t index = 0; index < units.size(); ++index) {
    auto &group = groups[ordering_key(units[index])];
    group_for_unit[index] = &group;
    const auto [dominant, intrinsically_fits] =
        dominant_share(units[index].charge, budgets);
    if (units[index].gpu_destination_compatible && intrinsically_fits &&
        (!long_context_threshold_tokens_ ||
         units[index].charge.required_destination_tokens() <
             long_context_threshold_tokens_)) {
      group.candidates.push_back({index, dominant});
      eligible[index] = true;
    } else
      group.cpu_page_floor = std::min(
          group.cpu_page_floor, units[index].charge.ordering_page_count());
  }
  for (auto &[key, group] : groups)
    std::sort(
        group.candidates.begin(), group.candidates.end(),
        [units](const Candidate &left, const Candidate &right) {
          const auto a = units[left.plan_index].charge.ordering_page_count();
          const auto b = units[right.plan_index].charge.ordering_page_count();
          return a != b ? a < b
                        : logical_owner_key(units[left.plan_index]) <
                              logical_owner_key(units[right.plan_index]);
        });

  using QueueEntry = std::pair<LayerGroup *, Candidate>;
  const auto lower_priority = [units](const QueueEntry &left,
                                      const QueueEntry &right) {
    const auto &a = units[left.second.plan_index];
    const auto &b = units[right.second.plan_index];
    if (semantic_share_less(
            left.second.dominant, a.consuming_semantic_layers.size(),
            right.second.dominant, b.consuming_semantic_layers.size()))
      return false;
    if (semantic_share_less(
            right.second.dominant, b.consuming_semantic_layers.size(),
            left.second.dominant, a.consuming_semantic_layers.size()))
      return true;
    if (a.charge.required_destination_pages() != b.charge.required_destination_pages())
      return a.charge.required_destination_pages() > b.charge.required_destination_pages();
    if (a.consuming_semantic_layers.size() !=
        b.consuming_semantic_layers.size())
      return a.consuming_semantic_layers.size() <
             b.consuming_semantic_layers.size();
    return logical_owner_key(a) > logical_owner_key(b);
  };
  std::priority_queue<QueueEntry, std::vector<QueueEntry>,
                      decltype(lower_priority)>
      pending(lower_priority);
  const auto enqueue_level = [&](LayerGroup &group) {
    if (group.next == group.candidates.size() || group.blocked_higher)
      return;
    const auto pages = units[group.candidates[group.next].plan_index]
                           .charge.ordering_page_count();
    if (pages > group.cpu_page_floor)
      return;
    while (group.next < group.candidates.size() &&
           units[group.candidates[group.next].plan_index]
                   .charge.ordering_page_count() == pages) {
      pending.emplace(&group, group.candidates[group.next++]);
      ++group.level_remaining;
    }
  };
  for (auto &[key, group] : groups)
    enqueue_level(group);

  std::vector<bool> selected(units.size(), false);
  while (!pending.empty()) {
    const auto [group, candidate] = pending.top();
    pending.pop();
    const auto &unit = units[candidate.plan_index];
    bool fits = true;
    for (const auto &charge : unit.charge.required_destination_resources()) {
      const auto index = resource_index(budgets, charge.resource);
      if (charge.projected_total_charge_bytes() >
          budgets[index].available - budgets[index].used) {
        fits = false;
        break;
      }
    }
    if (!fits) {
      group->cpu_page_floor =
          std::min(group->cpu_page_floor, unit.charge.ordering_page_count());
      group->blocked_higher = true;
    } else {
      selected[candidate.plan_index] = true;
      for (const auto &charge : unit.charge.required_destination_resources()) {
        const auto index = resource_index(budgets, charge.resource);
        budgets[index].used += charge.projected_total_charge_bytes();
      }
    }
    if (--group->level_remaining == 0)
      enqueue_level(*group);
  }

  // Repair a bounded first-choice error without exploring a knapsack-sized
  // frontier. A selected terminal unit may be exchanged for one currently
  // CPU unit when that retains more semantic layers, or the same number on
  // fewer pages. Both page order and every independent budget still hold.
  std::vector<std::vector<std::pair<std::size_t, std::uint64_t>>> unit_charges(
      units.size());
  for (std::size_t index = 0; index < units.size(); ++index)
    for (const auto &charge : units[index].charge.required_destination_resources())
      unit_charges[index].emplace_back(resource_index(budgets, charge.resource),
                                       charge.projected_total_charge_bytes());
  for (int pass = 0; pass < 4; ++pass) {
    for (auto &[_, group] : groups) {
      group.largest_selected_pages = -1;
      group.smallest_unselected_pages = std::numeric_limits<int>::max();
    }
    for (std::size_t index = 0; index < units.size(); ++index) {
      auto &entry = *group_for_unit[index];
      const auto pages = units[index].charge.ordering_page_count();
      if (selected[index])
        entry.largest_selected_pages =
            std::max(entry.largest_selected_pages, pages);
      else
        entry.smallest_unselected_pages =
            std::min(entry.smallest_unselected_pages, pages);
    }
    std::optional<std::pair<std::size_t, std::size_t>> best;
    std::size_t best_gain = 0;
    int best_page_gain = 0;
    for (std::size_t retired = 0; retired < units.size(); ++retired) {
      if (!selected[retired])
        continue;
      const auto &old_unit = units[retired];
      const auto *old_group = group_for_unit[retired];
      if (old_group->largest_selected_pages >
          old_unit.charge.ordering_page_count())
        continue;
      std::vector<std::uint64_t> used_after(budgets.size());
      for (std::size_t resource = 0; resource < budgets.size(); ++resource)
        used_after[resource] = budgets[resource].used;
      for (const auto &[resource, bytes] : unit_charges[retired]) {
        auto &used = used_after[resource];
        if (used < bytes)
          throw std::logic_error("GPU placement swap charge underflow");
        used -= bytes;
      }
      for (std::size_t promoted = 0; promoted < units.size(); ++promoted) {
        if (selected[promoted] || !eligible[promoted])
          continue;
        const auto &new_unit = units[promoted];
        const auto *new_group = group_for_unit[promoted];
        if (new_group->smallest_unselected_pages <
                new_unit.charge.ordering_page_count() ||
            (old_group == new_group &&
             old_unit.charge.ordering_page_count() <
                 new_unit.charge.ordering_page_count()))
          continue;
        const auto old_layers = old_unit.consuming_semantic_layers.size();
        const auto new_layers = new_unit.consuming_semantic_layers.size();
        const int page_gain = old_unit.charge.required_destination_pages() -
                              new_unit.charge.required_destination_pages();
        if (new_layers < old_layers ||
            (new_layers == old_layers && page_gain <= 0))
          continue;
        const auto gain = new_layers - old_layers;
        if (best && (gain < best_gain ||
                     (gain == best_gain && page_gain <= best_page_gain)))
          continue;
        bool fits = true;
        for (const auto &[resource, bytes] : unit_charges[promoted]) {
          if (bytes > budgets[resource].available - used_after[resource]) {
            fits = false;
            break;
          }
        }
        if (fits) {
          best = std::pair{retired, promoted};
          best_gain = gain;
          best_page_gain = page_gain;
        }
      }
    }
    if (!best)
      break;
    const auto [retired, promoted] = *best;
    selected[retired] = false;
    selected[promoted] = true;
    for (const auto &[resource, bytes] : unit_charges[retired])
      budgets[resource].used -= bytes;
    for (const auto &[resource, bytes] : unit_charges[promoted])
      budgets[resource].used += bytes;
  }

  std::vector<KvPhysicalPlacementDecision> placements;
  placements.reserve(units.size());
  for (std::size_t index = 0; index < units.size(); ++index)
    placements.push_back(
        {units[index].identity, selected[index] ? KvPageResidencyTier::Gpu
                                                : KvPageResidencyTier::Cpu});
  std::vector<KvPlacementResourceUsage> gpu_usage;
  for (const auto &budget : budgets)
    if (budget.used)
      gpu_usage.push_back({budget.resource, budget.used});
  return {std::move(placements), std::move(gpu_usage)};
}

} // namespace vulformer
