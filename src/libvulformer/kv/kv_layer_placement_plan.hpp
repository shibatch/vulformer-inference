#pragma once

#include "kv/kv_residency_domains.hpp"
#include "request_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

inline constexpr std::size_t kDefaultKvDecodeHeadroomTokens = 256;

// Distinguishes ordinary paired K/V pages from compact MLA latent/rotary
// pages. Placement policy may move either complete representation but never
// reinterpret or expand it.
enum class KvPhysicalRepresentation {
  PagedKeyValue,
  CompactMla,
};

// Names one physical owner independently of an address or service lifetime.
// The generation prevents a later allocator reuse from satisfying an older
// plan identity.
struct KvPhysicalPlacementIdentity {
  RequestId request;
  std::uint64_t request_epoch = 0;
  std::uint64_t physical_owner = 0;
  std::uint64_t generation = 0;
  int storage_layer = -1;

  friend bool operator==(const KvPhysicalPlacementIdentity &,
                         const KvPhysicalPlacementIdentity &) = default;
};

// Names one capacity owner's target allocation resource without exposing a
// backend object or service lifetime. The opaque runtime/device identities and
// heap or fixed-pool layout keep independently constrained budgets distinct.
struct KvPlacementResourceIdentity {
  std::uint64_t target_runtime = 0;
  std::uint64_t target_device = 0;
  std::uint32_t physical_heap = std::numeric_limits<std::uint32_t>::max();
  // Fixed pages consume reusable slots rather than another driver allocation.
  // Their registry/layout identifies a compatibility constraint independently
  // of the heap that already retains the immutable buffer charge.
  std::uint64_t fixed_pool_identity = 0;
  std::uint32_t fixed_pool_layout = 0;
  bool is_fixed_pool() const noexcept { return fixed_pool_identity != 0; }

  friend bool operator==(const KvPlacementResourceIdentity &,
                         const KvPlacementResourceIdentity &) = default;
  friend bool operator<(const KvPlacementResourceIdentity &left,
                        const KvPlacementResourceIdentity &right) noexcept;
};

// Carries one capacity owner's resolved actual and growth charges. The plan
// preserves resource attribution and never derives either byte value.
struct KvPlacementResourceCharge {
  KvPlacementResourceIdentity resource;
  std::uint64_t actual_allocator_charge_bytes = 0;
  std::uint64_t projected_growth_charge_bytes = 0;

  // Returns this exact resource's target-residency charge.
  std::uint64_t projected_total_charge_bytes() const;

  friend bool operator==(const KvPlacementResourceCharge &,
                         const KvPlacementResourceCharge &) = default;
};

// One source-independent destination horizon, resolved by the capacity owner.
// These values describe a possible final allocation, never a live range grant.
struct KvPlacementHorizonDemand {
  int token_end = 0;
  int page_count = 0;
  std::vector<KvPlacementResourceCharge> resources;

  friend bool operator==(const KvPlacementHorizonDemand &,
                         const KvPlacementHorizonDemand &) = default;
};

// Required space selects the feasible resident set; optional runway may use
// remaining space without changing that set. Both are independent of the
// current CPU/GPU provider and its retained spare allocation.
struct KvPlacementDestinationDemand {
  KvPlacementHorizonDemand required;
  KvPlacementHorizonDemand preferred;

  friend bool operator==(const KvPlacementDestinationDemand &,
                         const KvPlacementDestinationDemand &) = default;
};

// Carries capacity-owner results without reproducing page, alignment,
// metadata, heap-selection, or representation arithmetic in placement policy.
struct KvPlacementChargeProjection {
  std::vector<KvPlacementResourceCharge> resources;
  int retained_page_count = 0;
  int projected_page_count = 0;
  int projected_token_count = 0;
  // Legacy abstract callers may provide a separate comparison price. Complete
  // destination demand supersedes both this price and source-retained resources
  // for required capacity/ranking; source charges describe only the transition.
  std::vector<KvPlacementResourceCharge> comparison_resources;
  // Physical token/page geometry, independent of retained spare slots and
  // allocator charges. Abstract non-storage callers retain exact-token order.
  int ordering_tokens_per_page = 1;
  // An announced unit end can differ from the allocation forecast, which may
  // include the next token or optional runway. Order at that announced end.
  // Providers with one horizon retain their projected token count.
  std::optional<int> ordering_token_count;
  // Complete-target planning consumes this resolved demand. Legacy source
  // projections above remain separate during the CKM1C3 caller migration.
  std::optional<KvPlacementDestinationDemand> destination_demand;
  // One interpretation shared by policy, selected usage and diagnostics.
  // Abstract callers without storage demand already supply resolved targets.
  const std::vector<KvPlacementResourceCharge> &
  required_destination_resources() const noexcept {
    return destination_demand ? destination_demand->required.resources : resources;
  }
  int required_destination_pages() const noexcept {
    return destination_demand ? destination_demand->required.page_count
                              : projected_page_count;
  }
  int required_destination_tokens() const noexcept {
    return destination_demand ? destination_demand->required.token_end
                              : projected_token_count;
  }
  int ordering_page_count() const;
};

// Supplies the currently available capacity for one exact target resource.
// Strategy validates and canonicalizes a borrowed budget vector per decision.
struct KvPlacementResourceBudget {
  KvPlacementResourceIdentity resource;
  std::uint64_t available_bytes = 0;
};

// Describes one indivisible physical KV owner and all semantic layers that
// consume it. This is construction input only; KvLayerPlacementPlan freezes a
// validated, canonical copy before it can be observed.
struct KvPhysicalPlacementUnitSpec {
  KvPhysicalPlacementIdentity identity;
  KvPageResidencyTier current_domain = KvPageResidencyTier::Cpu;
  KvPhysicalRepresentation representation =
      KvPhysicalRepresentation::PagedKeyValue;
  KvPlacementChargeProjection charge;
  std::vector<int> consuming_semantic_layers;
  // The target provider must also fit its initialized execution workspace;
  // free KV pages alone do not make a GPU destination executable.
  bool gpu_destination_compatible = true;
};

// Proposes one tier for an exact immutable physical identity; grants no storage.
struct KvPhysicalPlacementDecision {
  KvPhysicalPlacementIdentity identity;
  KvPageResidencyTier domain = KvPageResidencyTier::Cpu;

  friend bool operator==(const KvPhysicalPlacementDecision &,
                         const KvPhysicalPlacementDecision &) = default;
};

// Complete immutable identity-to-target correspondence. Reuse this index only
// while the invocation's identities/order stay fixed and only domains change.
std::vector<std::size_t> kv_placement_target_indices(
    std::span<const KvPhysicalPlacementUnitSpec> units,
    std::span<const KvPhysicalPlacementDecision> proposed);

// Retains one immutable backend-neutral inventory of complete physical KV
// units. Each unit charges one target device, while different units may
// belong to different devices in the same decision. It owns identities and
// alias membership, but no page, service, callback, provider, or mutable
// storage authority.
class KvLayerPlacementPlan final {
public:
  explicit KvLayerPlacementPlan(std::vector<KvPhysicalPlacementUnitSpec> units);

  // Project a service-wide inventory onto this plan's exact charge domains.
  // Missing and duplicate charges are still checked when the strategy runs.
  std::vector<KvPlacementResourceBudget> budgets_from_inventory(
      std::span<const KvPlacementResourceBudget> inventory) const;
  std::span<const KvPhysicalPlacementUnitSpec> units() const noexcept {
    return units_;
  }

  // After a caller pins a target on CPU, remove GPU selections above that
  // physical layer/pool's CPU page frontier. Equal-page owners do not impose
  // a token-level inversion. Preserve the proposed order/identities.
  std::vector<KvPhysicalPlacementDecision> enforce_gpu_page_order(
      std::span<const KvPhysicalPlacementDecision> proposed) const;

  // An immutable target refinement. The limiting index refers to this plan;
  // restrictions identify the peers changed by the same capacity decision.
  struct CapacityDemotion {
    std::size_t limiting_unit;
    std::vector<KvPhysicalPlacementDecision> placements;
    std::vector<KvPhysicalPlacementIdentity> restricted_units;
  };
  // One refinement invocation's ordered candidate chain. Borrow this immutable
  // plan only for the invocation; retained indices/frontiers contain no
  // physical observations, previous-call answer or reservation authority.
  class CapacityRefinement {
  public:
    CapacityRefinement(const KvLayerPlacementPlan &plan,
                       std::span<const KvPhysicalPlacementDecision> proposed);
    std::span<const KvPhysicalPlacementDecision> placements() const noexcept {
      return selected_;
    }
    // Remove exactly the next canonical victim and its same-layer frontier.
    // Every unit retires at most once; no capacity predicate is assumed
    // monotone.
    std::optional<std::size_t> demote(const KvPlacementResourceIdentity &owner);

  private:
    friend class KvLayerPlacementPlan;
    std::span<const KvPhysicalPlacementUnitSpec> units_;
    std::vector<KvPhysicalPlacementDecision> selected_;
    std::vector<std::size_t> indices_, group_for_unit_, frontier_next_;
    std::vector<std::vector<std::size_t>> groups_, candidates_;
    std::vector<KvPlacementResourceIdentity> owners_;
    std::vector<std::size_t> next_;
  };
  // Refine one fixed-pool layout miss using selected required destination
  // demand and logical owner order, independent of current source tier/size.
  // Keep the same page frontier; equal-page peers remain eligible. No candidate
  // remains when no proposed GPU unit belongs to that pool. This reserves or
  // moves no KV.
  std::optional<CapacityDemotion> demote_for_capacity(
      std::span<const KvPhysicalPlacementDecision> proposed,
      const KvPlacementResourceIdentity &owner) const;

  // Diagnostic-only verification at a stopped publication boundary. Targets
  // name the pre-move generation; the observed immutable plan names the new
  // one. Compare complete physical owners without conflating those generations,
  // then enforce the same page-order rule as ordinary target construction.
  // Throws with the first offending request/layer/generation; never moves KV.
  void validate_settled_placement(
      const KvLayerPlacementPlan &before,
      std::span<const KvPhysicalPlacementDecision> target) const;

private:
  std::vector<KvPhysicalPlacementUnitSpec> units_;
};

// Reports the aggregate selected charge for one exact resource without
// merging it with a separately constrained heap.
struct KvPlacementResourceUsage {
  KvPlacementResourceIdentity resource;
  std::uint64_t charged_bytes = 0;

  friend bool operator==(const KvPlacementResourceUsage &,
                         const KvPlacementResourceUsage &) = default;
};

// Owns one immutable strategy result. The coordinator grants the complete
// selected resources before dispatch; movement owners consume those grants
// and publish the resulting physical transition at its authorized boundary.
class KvLayerPlacementDecision final {
public:
  KvLayerPlacementDecision(std::vector<KvPhysicalPlacementDecision> placements,
                           std::vector<KvPlacementResourceUsage> gpu_usage);

  std::span<const KvPhysicalPlacementDecision> placements() const noexcept {
    return placements_;
  }
  std::span<const KvPlacementResourceUsage>
  selected_gpu_usage() const noexcept {
    return gpu_usage_;
  }

private:
  std::vector<KvPhysicalPlacementDecision> placements_;
  std::vector<KvPlacementResourceUsage> gpu_usage_;
};

// Separates resident-set policy from capacity byte derivation and future
// movement transactions. Implementations consume only resolved immutable
// charges and matching available budgets.
class KvLayerPlacementStrategy {
public:
  virtual ~KvLayerPlacementStrategy() = default;
  // Per-request entrance preflight. False permits trying its existing GPU
  // reservation; it does not promise that global decide() cannot change tiers.
  virtual bool requires_eager_demotion(int) const noexcept { return true; }
  // Explicit semantic promise for ordinary all-GPU/no-capacity-demand review:
  // only a declared eager threshold can change that resident target. Opaque
  // custom policies retain complete global review, even with a false entrance
  // preflight. This property grants no capacity and schedules nothing.
  virtual bool can_skip_resident_review() const noexcept { return false; }
  // Omission disables promotion for a demotion-only policy. The common
  // charged strategy supplies a tunable token horizon, not an admission cap.
  virtual std::optional<int> promotion_headroom_tokens() const noexcept {
    return std::nullopt;
  }
  virtual KvLayerPlacementDecision
  decide(const KvLayerPlacementPlan &plan,
         std::span<const KvPlacementResourceBudget> gpu_budgets) const = 0;
};

struct ReviewedKvPlacementTarget {
  std::uint64_t revision = 0;
  std::span<const KvPhysicalPlacementDecision> placements;
};

// Closing an execution entrance can retire transient readers and ranges
// without changing the active placement demand. Reuse its already selected
// tiers for that revision. The coordinator must still fund the stopped
// layout and can refine a required capacity miss.
std::vector<KvPhysicalPlacementDecision> stopped_kv_placement_target(
    const KvLayerPlacementPlan &plan, const KvLayerPlacementStrategy &strategy,
    std::span<const KvPlacementResourceBudget> budgets,
    std::uint64_t revision, ReviewedKvPlacementTarget reviewed);

// Selects smaller complete page demands first on each physical layer/pool.
// Equal-page requests may differ in token end without an inversion.
// Independent fixed pools retain independent page floors. Required destination
// demand selects the resident set before optional runway; source spare pages
// and current tier grant no priority. Prefer lower dominant required resource
// share per semantic consumer, then fewer required pages, more semantic
// consumers and stable logical request/layer identity. This deterministic
// greedy policy is not a proof of a globally optimal joint placement.
class SmallestChargedKvPlacementStrategy final
    : public KvLayerPlacementStrategy {
public:
  // Zero disables the optional long-context CPU preference. Positive values
  // exclude units at or beyond that projected token count from GPU selection;
  // capacity and movement safety remain with their physical owners.
  explicit SmallestChargedKvPlacementStrategy(
      int long_context_threshold_tokens = 0,
      int promotion_headroom_tokens =
          static_cast<int>(kDefaultKvDecodeHeadroomTokens));
  bool requires_eager_demotion(int projected_tokens) const noexcept override {
    return long_context_threshold_tokens_ > 0 &&
           projected_tokens >= long_context_threshold_tokens_;
  }
  bool can_skip_resident_review() const noexcept override { return true; }
  std::optional<int> promotion_headroom_tokens() const noexcept override {
    return promotion_headroom_tokens_;
  }
  KvLayerPlacementDecision
  decide(const KvLayerPlacementPlan &plan,
         std::span<const KvPlacementResourceBudget> gpu_budgets) const override;

private:
  int long_context_threshold_tokens_ = 0;
  int promotion_headroom_tokens_ =
      static_cast<int>(kDefaultKvDecodeHeadroomTokens);
};

} // namespace vulformer
