#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer {

// A weight's execution place is fixed before resident storage is constructed.
// KV placement is independent and is not represented by this type.
enum class FixedWeightPlace { Cpu, Gpu };

enum class FixedWeightRuleKind { All, LayerRange, TensorPrefix, ExpertRange };

struct FixedWeightRule {
  FixedWeightRuleKind kind = FixedWeightRuleKind::All;
  std::size_t layer_begin = 0;
  std::size_t layer_end = 0;
  std::string tensor_prefix;
  FixedWeightPlace place = FixedWeightPlace::Cpu;
  std::size_t expert_begin = 0;
  std::size_t expert_end = 0;
};

// The caller derives these identities from the retained model inventory.
// tensor_name is the public source tensor name used by TENSOR_PREFIX, not an
// internal Vulkan resident role. Equal owner identities denote one shared
// physical source, including ties.
struct FixedWeightUnit {
  std::string tensor_name;
  std::uint64_t source_owner = 0;
  std::optional<std::size_t> layer;
  std::optional<std::size_t> expert;
  bool cpu_supported = false;
  bool gpu_supported = false;
  // Exact byte interval in the original mapped source, when source metadata
  // supplies one. This is not a Vulkan residency charge.
  std::optional<std::uint64_t> source_offset_bytes;
  std::optional<std::uint64_t> source_size_bytes;
  // Executable resident bytes may exceed the original source interval after
  // a lossless load-time import. Automatic placement charges this extent.
  std::optional<std::uint64_t> resident_size_bytes;
};

struct FixedWeightResidentSourceRole {
  std::string resident_role;
  // Empty only for an explicitly generated resident role. An unresolved role
  // is rejected by the source linker before a plan can be published.
  std::string source_name;
  std::optional<std::size_t> layer;
  std::optional<std::size_t> expert;
  bool generated = false;
  // A converted resident may depend on more than one original tensor, for
  // example GPT-OSS GGUF gate/up weights interleaved into one MXFP4 source.
  std::vector<std::string> additional_source_names;
  // A shared source-qualified table read inside every GPU dense layer must
  // stay resident there even though its original tensor has no layer index.
  bool required_by_gpu_dense_layer = false;
};

struct FixedWeightResidentSourceLink {
  std::size_t resident_index = 0;
  std::size_t source_unit_index = 0;
  // Canonical physical source owner, shared by aliased source names. This is
  // not the size or identity of a converted Vulkan resident allocation.
  std::uint64_t source_owner = 0;
};

// Bind source-qualified resident roles to the canonical source inventory.
// An aggregate resident spanning a packed expert source has one link per
// source slice; a converted resident has one link per original dependency;
// generated roles have no link. Unresolved roles reject.
std::vector<FixedWeightResidentSourceLink> link_fixed_weight_resident_sources(
    std::span<const FixedWeightUnit> units,
    std::span<const FixedWeightResidentSourceRole> residents);

// Retained once by native preparation, before GPU allocation. Keep the full
// source inventory, including sources used only by a CPU execution region.
// The source parser and common resident visitor each run once; later placement
// and selective construction consume this same checked identity map.
class FixedWeightSourceManifest final {
public:
  FixedWeightSourceManifest(std::vector<FixedWeightUnit> units,
                            std::vector<FixedWeightResidentSourceRole> roles);

  std::span<const FixedWeightUnit> units() const noexcept { return units_; }
  std::span<const FixedWeightResidentSourceRole> roles() const noexcept {
    return roles_;
  }
  std::span<const FixedWeightResidentSourceLink> links() const noexcept {
    return links_;
  }
  std::optional<std::size_t>
  resident_index(std::string_view role) const noexcept;

  template <typename PlaceForRole>
  auto finalization_place(PlaceForRole place_for) const {
    const auto output = place_for(resident_index("lm_head") ? "lm_head" : "token_embedding");
    constexpr std::array<std::string_view, 1> normalized_head{"final_norm"};
    constexpr std::array<std::string_view, 3> mixed_head{
        "head.mix.norm", "head.mix.down", "head.mix.up"};
    const std::span<const std::string_view> input_roles = resident_index("head.mix.norm")
        ? std::span<const std::string_view>(mixed_head)
        : std::span<const std::string_view>(normalized_head);
    for (const auto role : input_roles)
      if (place_for(role) != output)
        throw std::invalid_argument("finalization weights span execution places");
    return output;
  }

private:
  std::vector<FixedWeightUnit> units_;
  std::vector<FixedWeightResidentSourceRole> roles_;
  std::vector<FixedWeightResidentSourceLink> links_;
  // Own names so manifest copies/moves preserve lookup validity. Transparent
  // comparison permits allocation-free string_view lookup in O(log R), also
  // with checked standard-library iterators enabled.
  std::map<std::string, std::size_t, std::less<>> resident_role_indices_;
};

// The capacity owner projects the selected physical program. These are
// charged bytes, including alignment, arenas, construction staging, reusable
// workspaces, activation bridges, KV and configured headroom as applicable.
// The rule resolver does not recompute or approximate any of those charges.
struct FixedWeightResourceProjection {
  std::uint64_t gpu_resident_weight_bytes = 0;
  std::uint64_t construction_peak_bytes = 0;
  std::uint64_t execution_peak_bytes = 0;
};

using FixedWeightProjector = std::function<FixedWeightResourceProjection(
    std::span<const FixedWeightPlace>)>;

// The native planner uses the same predicate when resolving ordered rules.
bool fixed_weight_rule_matches(const FixedWeightRule &rule,
                               const FixedWeightUnit &unit);

class FixedWeightPlacementPlan final {
public:
  FixedWeightPlacementPlan(std::vector<FixedWeightPlace> places,
                           FixedWeightResourceProjection projection,
                           std::vector<FixedWeightResidentSourceLink>
                               resident_links,
                           std::vector<std::size_t> shared_expert_sources = {});

  std::span<const FixedWeightPlace> places() const noexcept { return places_; }
  std::span<const std::size_t> shared_expert_sources() const noexcept {
    return shared_expert_sources_;
  }
  const FixedWeightResourceProjection &projection() const noexcept {
    return projection_;
  }
  std::span<const FixedWeightResidentSourceLink> resident_links() const noexcept {
    return resident_links_;
  }

private:
  std::vector<FixedWeightPlace> places_;
  FixedWeightResourceProjection projection_;
  std::vector<FixedWeightResidentSourceLink> resident_links_;
  std::vector<std::size_t> shared_expert_sources_;
};

// The current whole-GPU constructor must not silently ignore a retained plan
// that requires CPU execution or belongs to a different source manifest.
void validate_fixed_weight_whole_gpu_plan(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan);

// Resolve each physical resident role once from its checked source links.
// Generated layer roles follow their dense layer; generated global tables are
// needed on GPU only if at least one dense layer executes there.
std::vector<FixedWeightPlace> select_fixed_weight_resident_places(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan);

// Freeze the provider of each complete dense layer before execution. Expert
// slices may choose a different provider and do not determine layer routing.
// Reject an incomplete or stale source plan rather than guessing at a unit.
std::vector<FixedWeightPlace> select_fixed_weight_dense_layer_places(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan, std::size_t layer_count);

// Freeze every source slice of one routed layer by logical expert index.
// Multiple original weights for an expert must choose the same provider;
// missing or out-of-range experts cannot reach physical dispatch.
std::vector<FixedWeightPlace> select_fixed_weight_expert_places(
    const FixedWeightSourceManifest &manifest,
    const FixedWeightPlacementPlan &plan, std::size_t layer,
    std::size_t expert_count);

// One checked role lookup shared by residency planning and upload. The
// manifest and plan must outlive this short-lived selection view.
class FixedWeightResidentSelection final {
public:
  FixedWeightResidentSelection(const FixedWeightSourceManifest &manifest,
                               const FixedWeightPlacementPlan &plan);
  FixedWeightPlace place_for(std::string_view role) const;
  bool on_gpu(std::string_view role) const {
    return place_for(role) == FixedWeightPlace::Gpu;
  }

private:
  const FixedWeightSourceManifest &manifest_;
  std::vector<FixedWeightPlace> places_;
};

// Resolve ordered native rules once, using the first matching rule per source.
// Dense non-expert weights in each layer share one place. CPU and GPU dense
// spans may alternate; experts may have explicit other places. The selected
// physical executor owns each exact activation transfer at a span boundary.
// A rejected plan publishes neither an incomplete assignment nor a backend.
FixedWeightPlacementPlan resolve_fixed_weight_placement(
    std::span<const FixedWeightUnit> units,
    std::span<const FixedWeightRule> rules, FixedWeightPlace default_place,
    std::uint64_t usable_gpu_bytes, const FixedWeightProjector &project,
    std::span<const FixedWeightResidentSourceLink> resident_links = {});

} // namespace vulformer
