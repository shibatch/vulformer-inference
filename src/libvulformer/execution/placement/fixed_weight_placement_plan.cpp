#include "execution/placement/fixed_weight_placement_plan.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace vulformer {
namespace {

bool matches(const FixedWeightRule &rule, const FixedWeightUnit &unit) {
  switch (rule.kind) {
  case FixedWeightRuleKind::All:
    return true;
  case FixedWeightRuleKind::LayerRange:
    return unit.layer && *unit.layer >= rule.layer_begin &&
           *unit.layer < rule.layer_end;
  case FixedWeightRuleKind::TensorPrefix:
    return unit.tensor_name.starts_with(rule.tensor_prefix);
  case FixedWeightRuleKind::ExpertRange:
    return unit.layer && unit.expert &&
           *unit.layer >= rule.layer_begin &&
           *unit.layer < rule.layer_end &&
           *unit.expert >= rule.expert_begin &&
           *unit.expert < rule.expert_end;
  }
  throw std::invalid_argument("unknown fixed weight placement rule kind");
}

void validate_rules(std::span<const FixedWeightRule> rules) {
  for (const auto &rule : rules) {
    if (rule.kind != FixedWeightRuleKind::All &&
        rule.kind != FixedWeightRuleKind::LayerRange &&
        rule.kind != FixedWeightRuleKind::TensorPrefix &&
        rule.kind != FixedWeightRuleKind::ExpertRange)
      throw std::invalid_argument("unknown fixed weight placement rule kind");
    if (rule.kind == FixedWeightRuleKind::LayerRange &&
        rule.layer_begin >= rule.layer_end)
      throw std::invalid_argument("fixed weight layer range is empty");
    if (rule.kind == FixedWeightRuleKind::TensorPrefix &&
        rule.tensor_prefix.empty())
      throw std::invalid_argument("fixed weight tensor prefix is empty");
    if (rule.kind == FixedWeightRuleKind::ExpertRange &&
        (rule.layer_begin >= rule.layer_end ||
         rule.expert_begin >= rule.expert_end))
      throw std::invalid_argument("fixed weight expert range is empty");
  }
}

} // namespace

bool fixed_weight_rule_matches(const FixedWeightRule &rule,
                               const FixedWeightUnit &unit) {
  validate_rules(std::span(&rule, 1));
  return matches(rule, unit);
}

std::vector<FixedWeightResidentSourceLink> link_fixed_weight_resident_sources(
    std::span<const FixedWeightUnit> units,
    std::span<const FixedWeightResidentSourceRole> residents) {
  std::unordered_map<std::string_view, std::vector<std::size_t>> by_name;
  by_name.reserve(units.size());
  for (std::size_t index = 0; index < units.size(); ++index) {
    if (units[index].tensor_name.empty() || !units[index].source_owner)
      throw std::invalid_argument("fixed weight source identity is missing");
    by_name[units[index].tensor_name].push_back(index);
  }
  std::vector<FixedWeightResidentSourceLink> links;
  links.reserve(residents.size());
  for (std::size_t index = 0; index < residents.size(); ++index) {
    const auto &resident = residents[index];
    if (resident.resident_role.empty())
      throw std::invalid_argument("fixed weight resident role is empty");
    if (resident.generated) {
      if (!resident.source_name.empty() ||
          !resident.additional_source_names.empty())
        throw std::invalid_argument("generated resident has a model source: " +
                                    resident.resident_role);
      continue;
    }
    if (resident.source_name.empty())
      throw std::invalid_argument("resident role has no model source: " +
                                  resident.resident_role);
    const auto link_name = [&](std::string_view source_name) {
      const auto found = by_name.find(source_name);
      if (found == by_name.end())
        throw std::invalid_argument(
            "resident role has no model source: " + resident.resident_role +
            " -> " + std::string(source_name));
      std::optional<std::size_t> unsliced;
      std::vector<std::size_t> slices;
      for (const auto candidate : found->second) {
        if (resident.expert) {
          if (units[candidate].expert == resident.expert)
            slices.push_back(candidate);
        } else if (units[candidate].expert) {
          slices.push_back(candidate);
        } else if (unsliced) {
          throw std::invalid_argument("resident role source is ambiguous: " +
                                      resident.resident_role);
        } else {
          unsliced = candidate;
        }
      }
      if (resident.expert && slices.size() != 1)
        throw std::invalid_argument("resident expert has no source slice: " +
                                    resident.resident_role);
      if (!resident.expert && unsliced) {
        if (!slices.empty())
          throw std::invalid_argument("resident role mixes source slices: " +
                                      resident.resident_role);
        slices.push_back(*unsliced);
      }
      if (slices.empty())
        throw std::invalid_argument("resident role has no source slice: " +
                                    resident.resident_role);
      for (const auto selected : slices)
        links.push_back({index, selected, units[selected].source_owner});
    };
    link_name(resident.source_name);
    for (const auto &source_name : resident.additional_source_names) {
      if (source_name.empty() || source_name == resident.source_name)
        throw std::invalid_argument("resident extra source is invalid: " +
                                    resident.resident_role);
      link_name(source_name);
    }
  }
  return links;
}

FixedWeightSourceManifest::FixedWeightSourceManifest(
    std::vector<FixedWeightUnit> units,
    std::vector<FixedWeightResidentSourceRole> roles)
    : units_(std::move(units)), roles_(std::move(roles)) {
  links_ = link_fixed_weight_resident_sources(units_, roles_);
  for (std::size_t index = 0; index < roles_.size(); ++index)
    if (!resident_role_indices_.emplace(roles_[index].resident_role, index).second)
      throw std::invalid_argument("fixed weight resident role is duplicated");
}

std::optional<std::size_t>
FixedWeightSourceManifest::resident_index(std::string_view role) const noexcept {
  const auto found = resident_role_indices_.find(role);
  if (found == resident_role_indices_.end())
    return {};
  return found->second;
}

FixedWeightPlacementPlan::FixedWeightPlacementPlan(
    std::vector<FixedWeightPlace> places,
    FixedWeightResourceProjection projection,
    std::vector<FixedWeightResidentSourceLink> resident_links,
    std::vector<std::size_t> shared_expert_sources)
    : places_(std::move(places)), projection_(projection),
      resident_links_(std::move(resident_links)),
      shared_expert_sources_(std::move(shared_expert_sources)) {}

namespace {
void validate_fixed_weight_plan_identity(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan) {
  if (plan.places().size() != manifest.units().size())
    throw std::invalid_argument("fixed weight plan source count differs");
  const auto expected = manifest.links();
  const auto actual = plan.resident_links();
  if (actual.size() != expected.size())
    throw std::invalid_argument("fixed weight plan resident links differ");
  for (std::size_t index = 0; index < expected.size(); ++index)
    if (actual[index].resident_index != expected[index].resident_index ||
        actual[index].source_unit_index != expected[index].source_unit_index ||
        actual[index].source_owner != expected[index].source_owner)
      throw std::invalid_argument("fixed weight plan resident links differ");
}

std::unordered_map<std::size_t, FixedWeightPlace> dense_layer_places(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan) {
  std::unordered_map<std::size_t, FixedWeightPlace> result;
  const auto units = manifest.units();
  const auto places = plan.places();
  for (std::size_t index = 0; index < units.size(); ++index) {
    const auto &unit = units[index];
    if (!unit.layer || unit.expert ||
        std::find(plan.shared_expert_sources().begin(),
                  plan.shared_expert_sources().end(), index) !=
            plan.shared_expert_sources().end())
      continue;
    const auto place = places[index];
    if (auto [it, inserted] = result.emplace(*unit.layer, place);
        !inserted && it->second != place)
      throw std::invalid_argument("fixed weight dense layer spans places");
  }
  return result;
}
} // namespace

void validate_fixed_weight_whole_gpu_plan(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan) {
  validate_fixed_weight_plan_identity(manifest, plan);
  if (std::any_of(plan.places().begin(), plan.places().end(), [](auto place) {
        return place != FixedWeightPlace::Gpu;
      }))
    throw std::invalid_argument(
        "whole-GPU backend cannot consume mixed fixed weight placement");
}

std::vector<FixedWeightPlace> select_fixed_weight_dense_layer_places(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan, std::size_t layer_count) {
  validate_fixed_weight_plan_identity(manifest, plan);
  if (!layer_count)
    throw std::invalid_argument("fixed weight dense layer count is zero");
  const auto selected = dense_layer_places(manifest, plan);
  if (selected.size() != layer_count)
    throw std::invalid_argument("fixed weight dense layer is unplaced");
  std::vector<FixedWeightPlace> result;
  result.reserve(layer_count);
  for (std::size_t layer = 0; layer < layer_count; ++layer) {
    const auto found = selected.find(layer);
    if (found == selected.end())
      throw std::invalid_argument("fixed weight dense layer is unplaced");
    result.push_back(found->second);
  }
  return result;
}

std::vector<FixedWeightPlace> select_fixed_weight_expert_places(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan, std::size_t layer,
    std::size_t expert_count) {
  validate_fixed_weight_plan_identity(manifest, plan);
  if (!expert_count)
    throw std::invalid_argument("fixed weight expert count is zero");
  std::vector<std::optional<FixedWeightPlace>> selected(expert_count);
  const auto units = manifest.units();
  const auto places = plan.places();
  for (std::size_t index = 0; index < units.size(); ++index) {
    const auto &unit = units[index];
    if (unit.layer != layer || !unit.expert)
      continue;
    if (*unit.expert >= expert_count)
      throw std::invalid_argument("fixed weight expert index is out of range");
    auto &place = selected[*unit.expert];
    if (place && *place != places[index])
      throw std::invalid_argument("fixed weight expert spans places");
    place = places[index];
  }
  std::vector<FixedWeightPlace> result;
  result.reserve(expert_count);
  for (const auto place : selected) {
    if (!place)
      throw std::invalid_argument("fixed weight expert is unplaced");
    result.push_back(*place);
  }
  return result;
}

std::vector<FixedWeightPlace> select_fixed_weight_resident_places(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan) {
  validate_fixed_weight_plan_identity(manifest, plan);
  const auto dense_layers = dense_layer_places(manifest, plan);
  bool any_gpu_dense = false;
  const auto places = plan.places();
  for (const auto &[_, place] : dense_layers)
    any_gpu_dense |= place == FixedWeightPlace::Gpu;
  std::vector<std::optional<FixedWeightPlace>> sourced(manifest.roles().size());
  for (const auto &link : plan.resident_links()) {
    if (link.resident_index >= sourced.size())
      throw std::invalid_argument("fixed weight resident index is invalid");
    const auto place = places[link.source_unit_index];
    auto &selected = sourced[link.resident_index];
    if (selected && *selected != place)
      throw std::invalid_argument(
          "fixed weight aggregate resident spans places");
    selected = place;
  }
  std::vector<FixedWeightPlace> selected;
  selected.reserve(manifest.roles().size());
  const auto embedding_index = manifest.resident_index("token_embedding");
  const auto embedding_place =
      embedding_index ? sourced[*embedding_index] : std::nullopt;
  for (std::size_t index = 0; index < manifest.roles().size(); ++index) {
    const auto &role = manifest.roles()[index];
    if (!role.generated) {
      if (!sourced[index])
        throw std::invalid_argument("fixed weight resident is unplaced");
      const bool embedding_owned_ple =
          role.resident_role == "ple_token_embedding" ||
          role.resident_role == "ple_projection_norm";
      if (role.required_by_gpu_dense_layer && any_gpu_dense &&
          *sourced[index] != FixedWeightPlace::Gpu &&
          !(embedding_owned_ple && embedding_place &&
            *embedding_place == *sourced[index]))
        throw std::invalid_argument(
            "shared fixed weight resident is absent from GPU dense layer: " +
            role.resident_role);
      selected.push_back(*sourced[index]);
      continue;
    }
    if (role.layer) {
      const auto found = dense_layers.find(*role.layer);
      if (found == dense_layers.end())
        throw std::invalid_argument(
            "generated fixed weight layer has no dense place");
      selected.push_back(found->second);
    } else {
      selected.push_back(any_gpu_dense ? FixedWeightPlace::Gpu
                                       : FixedWeightPlace::Cpu);
    }
  }
  for (std::size_t index = 0; index < manifest.roles().size(); ++index) {
    const auto &role = manifest.roles()[index].resident_role;
    if (role.find(".packed_expert.") == std::string::npos ||
        !role.ends_with("_bias"))
      continue;
    const auto weight = manifest.resident_index(
        std::string_view(role).substr(0, role.size() - 5));
    if (weight && selected[index] != selected[*weight])
      throw std::invalid_argument(
          "packed expert weight and bias span fixed places");
  }
  return selected;
}

FixedWeightResidentSelection::FixedWeightResidentSelection(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan)
    : manifest_(manifest),
      places_(select_fixed_weight_resident_places(manifest, plan)) {}

FixedWeightPlace
FixedWeightResidentSelection::place_for(std::string_view role) const {
  const auto index = manifest_.resident_index(role);
  if (!index)
    throw std::invalid_argument("selected weight resident role is absent: " +
                                std::string(role));
  return places_[*index];
}

FixedWeightPlacementPlan resolve_fixed_weight_placement(
    std::span<const FixedWeightUnit> units,
    std::span<const FixedWeightRule> rules, FixedWeightPlace default_place,
    std::uint64_t usable_gpu_bytes, const FixedWeightProjector &project,
    std::span<const FixedWeightResidentSourceLink> resident_links) {
  if (!project)
    throw std::invalid_argument("fixed weight capacity projector is missing");
  if (units.empty())
    throw std::invalid_argument("fixed weight inventory is empty");
  validate_rules(rules);
  std::vector<FixedWeightPlace> places;
  places.reserve(units.size());
  std::unordered_map<std::uint64_t, FixedWeightPlace> owner_places;
  std::unordered_map<std::size_t, FixedWeightPlace> dense_layer_places;
  for (const auto &unit : units) {
    // Expert slices can share an original source tensor name while their
    // separately addressable physical ranges have distinct owner identities.
    if (unit.tensor_name.empty() || !unit.source_owner)
      throw std::invalid_argument("fixed weight source identity is missing");
    if (unit.expert && !unit.layer)
      throw std::invalid_argument("fixed weight expert has no layer");
    auto place = default_place;
    for (const auto &rule : rules)
      if (matches(rule, unit)) {
        place = rule.place;
        break;
      }
    if ((place == FixedWeightPlace::Cpu && !unit.cpu_supported) ||
        (place == FixedWeightPlace::Gpu && !unit.gpu_supported))
      throw std::invalid_argument("fixed weight provider is unavailable");
    if (auto [it, inserted] = owner_places.emplace(unit.source_owner, place);
        !inserted && it->second != place)
      throw std::invalid_argument("fixed weight shared source spans places");
    if (unit.layer && !unit.expert) {
      if (auto [it, inserted] = dense_layer_places.emplace(*unit.layer, place);
          !inserted && it->second != place)
        throw std::invalid_argument("fixed weight dense layer spans places");
    }
    places.push_back(place);
  }
  std::unordered_map<std::size_t, FixedWeightPlace> resident_places;
  for (const auto &link : resident_links) {
    if (link.source_unit_index >= units.size() ||
        units[link.source_unit_index].source_owner != link.source_owner)
      throw std::invalid_argument("fixed weight resident source link is stale");
    const auto place = places[link.source_unit_index];
    if (auto [it, inserted] =
            resident_places.emplace(link.resident_index, place);
        !inserted && it->second != place)
      throw std::invalid_argument(
          "fixed weight aggregate resident spans places");
  }
  const auto projection = project(places);
  if (projection.gpu_resident_weight_bytes > projection.execution_peak_bytes ||
      projection.gpu_resident_weight_bytes > projection.construction_peak_bytes)
    throw std::invalid_argument("fixed weight projection is inconsistent");
  if (projection.construction_peak_bytes > usable_gpu_bytes ||
      projection.execution_peak_bytes > usable_gpu_bytes)
    throw std::length_error("fixed weight placement exceeds usable GPU budget");
  return {std::move(places), projection,
          {resident_links.begin(), resident_links.end()}};
}

} // namespace vulformer
