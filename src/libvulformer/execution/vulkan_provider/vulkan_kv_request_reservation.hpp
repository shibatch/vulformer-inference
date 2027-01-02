#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/service_runtime/quiescent_service_gate.hpp"
#include "execution/vulkan_provider/vulkan_kv_layer_movement.hpp"
#include "execution/vulkan_provider/vulkan_kv_page_storage.hpp"
#include "gemm_backend.hpp"
#include "vulkan_initialized_buffer_pool.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

namespace vulformer {

// Startup-only diagnostic selection. The check observes stopped publication,
// never placement policy or normal request availability; Release keeps it.
void set_kv_placement_checks_enabled(bool enabled) noexcept;
bool kv_placement_checks_enabled() noexcept;

class VulkanKvPlacementActiveSet;
class TensorStorage;
class VulkanInitializedBufferPool;

enum class VulkanRequestCapacityReservationStatus {
  Reserved,
  TransientCapacityExceeded,
  PermanentCapacityExceeded,
};

// One split decode records all members in a single command. Its two shader
// bindings address a contiguous cohort range, not independently leased
// request ranges. This plan is shared by startup charging and preparation.
struct VulkanAttentionSplitScratchLayout {
  static constexpr std::size_t maximum_partitions = 32;
  static constexpr std::size_t retained_generations = 2;
  struct LayerShape {
    std::size_t output_member_elements;
    std::size_t query_heads;
  };
  std::size_t partial_bytes = 0;
  std::size_t statistics_offset = 0;
  std::size_t statistics_bytes = 0;
  std::size_t total_bytes = 0;

  static VulkanAttentionSplitScratchLayout plan(
      std::size_t partitions, std::size_t members,
      std::size_t output_member_elements, std::size_t query_heads,
      std::size_t alignment);
  static std::size_t retained_layer_backing_bytes(
      std::span<const LayerShape> layers, std::size_t members,
      std::size_t alignment, std::size_t partitions = maximum_partitions);
};

// One bounded candidate vocabulary is shared by service-time scratch charging
// and generation-time selection. The service freezes it before the GPU KV pool.
struct VulkanAttentionSplitCandidateParameters {
  // -1 automatic, 0 unsplit, or a fixed supported partition count.
  int forced_partitions = -1;
  std::size_t minimum_visible_tokens = 512;
  std::size_t tokens_per_partition = 256;
  std::size_t maximum_partitions =
      VulkanAttentionSplitScratchLayout::maximum_partitions;
  std::size_t maximum_base_workgroups = 96;

  void validate() const;
};

// Pairs the existing request transaction with one request's logical page
// table and persistent GPU pages. It does not own candidate publication or a
// second request lifecycle; the caller must settle work before release.
class VulkanKvRequestReservation final
    : public RequestPagedKvReservationAuthority {
  struct ExecutionResources;

public:
  static constexpr std::size_t default_command_capacity_granularity_pages = 8;
  // Current physical inventory only. The service coordinator selects tiers;
  // this owner describes the same fixed-range/heap budgets used by movement.
  static std::vector<KvPlacementResourceBudget> available_placement_budgets(
      const std::shared_ptr<VulkanRuntime> &runtime,
      const std::shared_ptr<VulkanKvFixedBufferRegistry> &fixed_buffers);

  // Selects the initialized allocation authority, not a fallback policy.
  // Dedicated remains for callers not yet migrated to joint KV/workspace planning.
  enum class AttentionWorkspaceSource { Dedicated, SharedKvPages };

  // Direct low-level users freeze their baseline at reservation construction;
  // production services pass the baseline frozen at service construction.
  VulkanKvRequestReservation(std::shared_ptr<VulkanRuntime> runtime,
                             RequestPagedKvConfig config,
                             int maximum_request_pages);
  VulkanKvRequestReservation(
      std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
      int maximum_request_pages, VulkanRequestHeapCapacityBaseline baseline,
      std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers = {},
      std::shared_ptr<VulkanInitializedBufferPool> attention_pool = {},
      std::shared_ptr<VulkanKvMovementStagingPool> movement_pool = {},
      KvPhysicalRepresentation representation =
          KvPhysicalRepresentation::PagedKeyValue,
      std::shared_ptr<VulkanKvMovementStaging> idle_staging = {},
      std::span<const std::uint8_t> owned_physical_layers = {},
      std::shared_ptr<VulkanKvCpuDestinationBudget> cpu_destination_budget =
          {},
      VulkanAttentionSplitCandidateParameters split_parameters = {},
      std::shared_ptr<VulkanInitializedBufferPool> encoded_status_pool = {},
      std::size_t command_capacity_granularity_pages = 0,
      AttentionWorkspaceSource workspace_source = AttentionWorkspaceSource::Dedicated,
      std::span<const std::shared_ptr<VulkanInitializedBufferPool>>
          added_encoded_status_pools = {});
  // Covers the current logical extent with a rounded command bound only.
  // Padding never acquires KV pages or expands initialized reader storage.
  std::size_t attention_recording_capacity_pages(std::size_t required) const;
  const VulkanAttentionSplitCandidateParameters &split_parameters() const noexcept {
    return split_parameters_;
  }
  // Fixed storage retains the same logical reservation and candidate lifecycle.
  VulkanKvRequestReservation(
      std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
      int maximum_request_pages,
      std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers);

  ~VulkanKvRequestReservation();
  // An exclusive planning lease excludes peer placement projections without
  // blocking already-admitted attention or holding coordinator metadata.
  std::unique_lock<std::shared_mutex> try_lock_placement();
  std::shared_lock<std::shared_mutex> try_read_placement() const;
  // Physical page growth may run between quiescent placement publications.
  // An optional peer promotion takes this nonblocking read lease so its
  // resident snapshot cannot change before movement publication.
  std::shared_lock<std::shared_mutex> try_lock_growth_extent() const;
  // Terminal retirement has no in-flight work for this request, but a peer's
  // promotion can still hold a read lease while projecting the active set.
  // Its lease settles without coordinator work, so retirement may join it.
  std::unique_lock<std::shared_mutex> lock_placement();
  void
  note_planned_tokens(const RequestPagedKvState::PlacementBoundary &boundary,
                      KvPhysicalRepresentation representation, int token_end);
  bool can_rewind_retained_prefix(
      const RequestPagedKvState::PlacementBoundary &boundary,
      int prefix_tokens) const noexcept;
  void publish_retained_prefix_rewind(
      const RequestPagedKvState::PlacementBoundary &boundary,
      int prefix_tokens) noexcept;
  const RequestPagedKvConfig &config() const noexcept override;
  // Caller holds its stopped placement boundary. Compare published semantic
  // tiers with the reservation, lock-free tier summary and movement providers.
  // Metadata only: no payload readback, allocation of device storage or wait.
  void validate_settled_placement(const RequestPagedKvConfig &published) const;
  // A lock-free summary for a peer's placement-order decision while that
  // peer owns its exclusive movement/planning lock.
  bool observed_tier_exists(KvPageResidencyTier tier) const noexcept;
  bool observed_layer_tier(int physical_layer,
                           KvPageResidencyTier tier) const noexcept;
  int total_pages() const noexcept override;
  // Optional maintenance runway cannot consume pages beyond the lifetime
  // admitted with execution resources. Standalone owners use their table bound.
  int execution_page_limit() const noexcept;
  KvPageReservationStatus reserve_initial(RequestId request,
                                          int token_capacity) override;
  KvPageReservationStatus ensure_capacity(RequestId request,
                                          int logical_tokens, int committed_tokens) override;
  // The admission owner pins the source and private destination throughout
  // the copy. The caller must leave coordinator and admission monitors before
  // executing it, and publish the new logical prefix only after completion.
  std::size_t copy_committed_prefix_from(const VulkanKvRequestReservation &source,
                                         int tokens) const;
  bool permits_active_gpu_growth() const noexcept override;
  std::unique_ptr<RequestPagedKvActiveGrowthPreparation>
  prepare_active_gpu_growth(RequestId request,
                            int required_pages,
                            KvPageReservationStatus *refusal = nullptr) override;
  void release(RequestId request) override;
  void note_committed_tokens(int tokens) noexcept override {
    committed_observation_->store(tokens, std::memory_order_relaxed);
  }
  std::shared_ptr<const std::atomic<int>> committed_observation() const noexcept {
    return committed_observation_;
  }
  int request_page_count(RequestId request) const override;
  int request_token_capacity(RequestId request) const override;
  bool has_host_storage(int layer) const noexcept override;
  struct CpuStorage {
    std::size_t pages = 0;
    std::size_t bytes = 0;
  };
  CpuStorage resident_cpu_storage(int layer) const noexcept;
  std::optional<RequestPagedKvHostRange> host_token_range(
      int layer, int begin, int count) const override;

  VulkanKvLayerDemotionRequirements layer_demotion_requirements(
      const RequestPagedKvState::PlacementBoundary &boundary, int layer,
      KvPhysicalRepresentation representation);
  PreparedVulkanKvLayerMovement prepare_layer_demotion(
      const RequestPagedKvState::PlacementBoundary &boundary, int layer,
      KvPhysicalRepresentation representation, std::size_t cpu_capacity_bytes,
      std::uint64_t staging_capacity_bytes,
      PreallocatedVulkanKvCpuDestination *destination = nullptr,
      VulkanKvMovementStaging *maintenance_staging = nullptr);
  struct PreallocatedDemotionDestination {
    int layer = -1;
    PreallocatedVulkanKvCpuDestination destination;
  };
  // An exact funded host destination set, before allocating its large backing.
  // Only the reservation owner can construct it. Moving it to a worker carries
  // the existing budget credits, not permission to reconsider their capacity.
  class ReservedCpuDestinations final {
  public:
    ReservedCpuDestinations(ReservedCpuDestinations &&) noexcept;
    ReservedCpuDestinations &operator=(ReservedCpuDestinations &&) noexcept;
    ReservedCpuDestinations(const ReservedCpuDestinations &) = delete;
    ReservedCpuDestinations &operator=(const ReservedCpuDestinations &) = delete;

  private:
    friend class VulkanKvRequestReservation;
    ReservedCpuDestinations() = default;
    struct Unit {
      int layer;
      std::size_t bytes;
      KvPhysicalPlacementIdentity identity;
      VulkanKvCpuDestinationBudget::Lease credit;
    };
    VulkanKvRequestReservation *owner_ = nullptr;
    int committed_tokens_ = 0;
    KvPhysicalRepresentation representation_;
    std::vector<Unit> units_;
  };
  std::optional<ReservedCpuDestinations> reserve_selected_cpu_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::span<const int> physical_layers);
  std::optional<ReservedCpuDestinations> reserve_all_cpu_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      VulkanKvCpuDestinationBudget &budget);
  // Describe overflow staging for this exact funded source set. Null means
  // the admitted window already covers it (or there is no data to copy).
  std::shared_ptr<VulkanKvMovementStaging> plan_demotion_staging(
      const RequestPagedKvState::PlacementBoundary &boundary,
      const ReservedCpuDestinations &destinations);
  // Materialize only the already funded bytes. Identity/horizon checks do not
  // choose a replacement or perform another budget/admission decision.
  std::vector<PreallocatedDemotionDestination> materialize_cpu_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      ReservedCpuDestinations reserved);
  // Plan every GPU-owned physical unit and reserve their aggregate host
  // backing before the first transfer. Empty optional means budget pressure;
  // the caller can skip eviction without changing any placement.
  std::optional<std::vector<PreallocatedDemotionDestination>>
  prepare_all_cpu_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      VulkanKvCpuDestinationBudget &budget);
  std::optional<std::vector<PreallocatedDemotionDestination>>
  prepare_selected_cpu_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::span<const int> physical_layers,
      VulkanKvCpuDestinationBudget &budget);
  // Uses this reservation's existing aggregate host budget, when configured.
  // An uncapped owner still prepares every destination before any GPU copy.
  std::optional<std::vector<PreallocatedDemotionDestination>>
  prepare_selected_cpu_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::span<const int> physical_layers);
  void
  publish_layer_demotion(const RequestPagedKvState::PlacementBoundary &boundary,
                         int layer, SettledVulkanKvLayerMovement &&settled,
                         bool retain_settled_resources = false);
  // Moves every currently GPU-owned physical layer through the same settled
  // movement authority. The caller owns the quiescent placement boundary.
  std::size_t
  demote_gpu_layers(const RequestPagedKvState::PlacementBoundary &boundary,
                    KvPhysicalRepresentation representation,
                    const std::function<bool()> &cancelled = {},
                    const std::function<void()> &published = {},
                    std::span<const int> physical_layers = {},
                    VulkanKvMovementStaging *maintenance_staging = nullptr);
  // Idle path: the caller has the registry's exclusive maintenance right and
  // the retained history claim. All CPU destinations are reserved before any
  // transfer; a missing result is a pre-copy capacity skip.
  std::optional<std::size_t> demote_gpu_layers_preallocated(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      VulkanKvCpuDestinationBudget &budget,
      const QuiescentServiceGate::Exclusive &exclusive,
      const std::function<bool()> &cancelled = {},
      const std::function<void()> &published = {});
  // A composite idle owner prepares all device destinations first, then
  // invokes this settled copy for each reservation under their shared gate.
  std::size_t demote_gpu_layers_with_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::vector<PreallocatedDemotionDestination> destinations,
      const QuiescentServiceGate::Exclusive &exclusive,
      const std::function<bool()> &cancelled = {},
      const std::function<void()> &published = {});
  // Target-local movement excludes only this request. The publication callback
  // consumes each settlement before its protected staging is reused. Copies
  // and completion run without placement metadata locks; the callback owns
  // the short metadata publication (or returns false after withdrawal).
  std::size_t demote_gpu_layers_with_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::vector<PreallocatedDemotionDestination> destinations,
      const QuiescentServiceGate::Work &work,
      const std::function<bool()> &cancelled,
      const std::function<bool(int, SettledVulkanKvLayerMovement)> &publish,
      VulkanKvMovementStaging *maintenance_staging = nullptr);
  VulkanKvLayerPromotionRequirements layer_promotion_requirements(
      const RequestPagedKvState::PlacementBoundary &boundary, int layer,
      KvPhysicalRepresentation representation, int horizon_tokens,
      std::span<const VulkanKvResidentGrowthInput> resident_units,
      const std::shared_ptr<VulkanKvPageStorage> &destination = {});
  // Exact source payload only; preparing shared transfer backing must not
  // require the still-unfunded destination to fit today's GPU free ranges.
  std::size_t layer_movement_payload_bytes(
      const RequestPagedKvState::PlacementBoundary &boundary, int layer,
      KvPhysicalRepresentation representation);
  // Describe the canonical destination before claiming any K/V region.
  // The request boundary protects source identity and retained geometry.
  VulkanKvLayerMovementAuthority::PromotionDestinationPlan
  project_layer_promotion_destination(
      const RequestPagedKvState::PlacementBoundary &boundary, int layer,
      KvPhysicalRepresentation representation, int horizon_tokens,
      int required_token_end = 0);
  // Claim the same projected destination without submitting its transfer.
  std::shared_ptr<VulkanKvPageStorage> reserve_layer_promotion_destination(
      const RequestPagedKvState::PlacementBoundary &boundary, int layer,
      KvPhysicalRepresentation representation, int horizon_tokens,
      bool preserve_predecessor_growth = true);
  PreparedVulkanKvLayerMovement prepare_layer_promotion(
      const RequestPagedKvState::PlacementBoundary &boundary, int layer,
      KvPhysicalRepresentation representation, int horizon_tokens,
      std::span<const VulkanKvResidentGrowthInput> resident_units,
      std::uint64_t staging_capacity_bytes,
      bool preserve_predecessor_growth = true,
      VulkanKvMovementStaging *maintenance_staging = nullptr,
      std::shared_ptr<VulkanKvPageStorage> destination = {});
  void publish_layer_promotion(
      const RequestPagedKvState::PlacementBoundary &boundary, int layer,
      SettledVulkanKvLayerMovement &&settled,
      bool retain_settled_resources = false);
  std::uint64_t placement_generation(int layer) const;
  struct PlacementCandidates {
    std::vector<KvPhysicalPlacementUnitSpec> units;
    std::vector<KvPlacementResourceBudget> budgets;
  };
  PlacementCandidates demotion_candidates(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation, int next_token_capacity,
      const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &headroom = {},
      bool fixed_layout_blocked = false);
  // An unpublished resumed history projects only currently CPU-owned units
  // against free capacity. Existing GPU owners already retain their charges.
  // No destination is claimed or copied by this observation.
  PlacementCandidates promotion_candidates(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation, int next_token_capacity);
  struct EvacuationObservation {
    bool completed = false;
    std::size_t copied_bytes = 0;
    std::size_t demoted_layers = 0;
  };
  // Called under this request's placement boundary and exclusive placement
  // lock. Missing GPU destinations use the same complete-layer demotion owner.
  EvacuationObservation
  evacuate_fixed_buffer(const RequestPagedKvState::PlacementBoundary &boundary,
                        std::uint32_t buffer,
                        KvPhysicalRepresentation representation,
                        const std::function<bool()> &cancelled);
  // Project exact selected identities for stopped workspace sizing without
  // changing residency or exposing movement authority to the service.
  RequestPagedKvConfig projected_config(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::span<const KvPhysicalPlacementDecision> target);
  // A value-only counterfactual under a short read lease; existing physical
  // identities are inspected, never rebound or authorized for movement.
  RequestPagedKvConfig projected_config(
      const std::shared_lock<std::shared_mutex> &placement,
      std::span<const KvPhysicalPlacementDecision> target) const;
  VulkanKvGrowthAllocationPlan growth_allocation_plan(int logical_tokens) const;
  bool growth_capacity_available(int logical_tokens) const;
  bool uses_fixed_buffers() const noexcept { return bool(fixed_buffers_); }
  // Retain the initial physical horizon before compiling any decode command.
  // The service may then publish matching logical pages for an all-GPU
  // request; pages beyond that horizon still require a growth publication.
  void retain_initial_fixed_horizon(int required_pages,
                                    bool preserve_predecessor_growth = true);
  // Prepare a later chunk's physical fixed-pool pages without publishing its
  // logical page table. The caller must hold this request's planning owner;
  // no placement transition or step preparation may race this operation.
  // Failure leaves every existing horizon intact.
  bool try_retain_future_fixed_horizon(RequestId request, int required_pages);
  int fixed_horizon_pages(int semantic_layer) const;

  // Resolve the physical owner once while preparing an authorized invocation.
  // Only published references are accessible. A returned reference pins its
  // original allocation independently of subsequent movement.
  class PublishedLayer {
  public:
    std::shared_ptr<const VulkanKvPhysicalPage> at(std::size_t index) const;
    VulkanKvPageStorage::PublishedRun run_at(std::size_t index) const;
    VulkanKvPageStorage::PublishedRun pin_run(std::size_t index,
                                               std::size_t maximum_references) const;
    // Pin a logical prefix in one growth snapshot, including segments whose
    // physical addresses cannot be described by one contiguous interval.
    std::vector<VulkanKvPageStorage::PublishedRun>
    pin_prefix(std::size_t references) const;

  private:
    friend class VulkanKvRequestReservation;
    PublishedLayer(std::shared_ptr<const VulkanKvPageStorage> storage,
                   std::shared_ptr<std::shared_mutex> growth_extent,
                   int layer, std::size_t count)
        : storage_(std::move(storage)), growth_extent_(std::move(growth_extent)),
          layer_(layer), count_(count) {}
    std::shared_ptr<const VulkanKvPageStorage> storage_;
    std::shared_ptr<std::shared_mutex> growth_extent_;
    int layer_;
    std::size_t count_;
  };
  PublishedLayer published_layer(int semantic_layer) const;
  // Compiled attention requires one contiguous physical interval per plane.
  // Strides and capacity of the longest proven prefix, including retained
  // runway. published_tokens limits what the current request may address.
  struct StridedOwnerPrefix {
    std::shared_ptr<const VulkanKvPhysicalPage> origin;
    std::size_t references, key_stride, value_stride;
    int published_tokens;
  };
  std::optional<StridedOwnerPrefix> strided_owner_prefix(int semantic_layer) const;

  struct TokenPlaneBinding {
    VulkanBufferSlice keys, values;
    std::vector<std::shared_ptr<const VulkanKvPhysicalPage>> leases;
  };
  // Coordinates are logical tokens. The caller retains both backing planes
  // through submission completion, even if a later placement switches roots.
  std::optional<TokenPlaneBinding> bind_contiguous_tokens(
      int semantic_layer, int begin, int end) const;
  bool has_contiguous_layer_storage(int semantic_layer) const;
  // Returns physical K/V byte strides only for the same complete contiguous
  // interval accepted by the predicate. Padding remains reservation-owned.
  std::optional<std::pair<std::size_t, std::size_t>>
  contiguous_layer_page_strides(int semantic_layer) const;
  // Check the dense physical prefix before taking one-shot layer grants.
  // The consumer checks its own dispatch and addressing limits.
  bool has_contiguous_token_prefix(int semantic_layer,
                                  int required_token_end) const;
  std::size_t retained_allocation_bytes() const noexcept;
  // Freezes every non-KV allocation that this request will retain before any
  // physical page claim. Early KV or summary failures are then classified
  // against the same complete footprint as later backend admission failures.
  void bind_complete_request_allocation_requirements(
      std::size_t maximum_attention_buffer_bytes,
      const VulkanBufferAllocationRequirement &maximum_attention_requirement,
      std::span<const VulkanBufferAllocationRequirement> backend_requirements,
      int maximum_movable_tokens = 0, std::size_t maximum_attention_pages = 0);
  // Caller retires physical readers and holds this exact placement boundary.
  // Detachment preserves committed pages and returns temporary pool leases.
  void detach_execution_resources(
      const RequestPagedKvState::PlacementBoundary &boundary);
  void rebind_execution_resources(
      const RequestPagedKvState::PlacementBoundary &boundary,
      std::size_t maximum_attention_buffer_bytes,
      const VulkanBufferAllocationRequirement &maximum_attention_requirement,
      std::span<const VulkanBufferAllocationRequirement> backend_requirements,
      int maximum_movable_tokens = 0, std::size_t maximum_attention_pages = 0);
  class PreparedExecutionResources;
  // Metadata and physical claims remain private until the stopped owner's
  // publication. Caller retains the reservation and its placement boundary.
  PreparedExecutionResources prepare_execution_resources(
      const RequestPagedKvState::PlacementBoundary &boundary,
      std::size_t maximum_attention_buffer_bytes,
      const VulkanBufferAllocationRequirement &maximum_attention_requirement,
      std::span<const VulkanBufferAllocationRequirement> backend_requirements,
      int maximum_movable_tokens = 0, std::size_t maximum_attention_pages = 0);
  // Mutable admission pins copy capacity after initial KV classification and
  // before any execution; source KV can never consume this future credit.
  VulkanRequestCapacityReservationStatus reserve_movement_staging();
  // Eager callers claim and retain the bound attention-summary allocation.
  // Deferred initialized acquisition validates metadata, not a hypothetical
  // full-row shared extent: the coordinator claims the actual cohort shape
  // before execution. Dedicated pools still check their fixed backing size.
  // Nonpooled future heap reservations retain their existing eager contract.
  VulkanRequestCapacityReservationStatus reserve_attention_workspace(
      std::size_t maximum_buffer_bytes,
      const VulkanBufferAllocationRequirement &maximum_requirement,
      bool defer_initialized_acquisition = false);
  // End this prefill's ownership without releasing KV or waiting on readers.
  // Includes older generations replaced during two-chunk preparation.
  std::vector<std::weak_ptr<TensorStorage>> retire_prefill_attention_workspace();
  // Adaptive requests may resize the selected GPU workspace at a quiescent
  // planning boundary. A prepared successor can require a longer envelope;
  // its caller must retain that lease through every in-flight reader.
  bool try_resize_attention_workspace(
      std::size_t buffer_bytes,
      const VulkanBufferAllocationRequirement &requirement,
      std::size_t preferred_bytes = 0);
  struct AttentionWorkspaceResize {
    AttentionWorkspaceResize(
        VulkanKvRequestReservation *reservation = nullptr,
        std::size_t buffer_bytes = 0,
        VulkanBufferAllocationRequirement requirement = {},
        std::optional<VulkanKvFixedBufferRegistry::WorkspaceLease>
            funded_workspace = {},
        std::size_t preferred_bytes = 0)
        : reservation(reservation), buffer_bytes(buffer_bytes),
          requirement(requirement),
          funded_workspace(std::move(funded_workspace)),
          preferred_bytes(preferred_bytes) {}
    VulkanKvRequestReservation *reservation;
    std::size_t buffer_bytes;
    VulkanBufferAllocationRequirement requirement;
    // Owned by an exact joint layout. The layout must publish the lease
    // before the prepared attention binding publishes it to readers.
    std::optional<VulkanKvFixedBufferRegistry::WorkspaceLease> funded_workspace;
    bool needs_attention_range(std::size_t covered_bytes) const;
    // Canonical layout at the KV lookahead horizon; zero means no spare extent.
    std::size_t preferred_bytes = 0;

  private:
    friend class VulkanKvRequestReservation;
    friend class PreparedExecutionResources;
    std::shared_ptr<ExecutionResources> prepared_execution_;
    const VulkanKvRequestReservation *prepared_owner_ = nullptr;
  };
  class PreparedExecutionResources final {
  public:
    PreparedExecutionResources(PreparedExecutionResources &&) noexcept =
        default;
    PreparedExecutionResources &
    operator=(PreparedExecutionResources &&) noexcept = default;
    PreparedExecutionResources(const PreparedExecutionResources &) = delete;
    PreparedExecutionResources &
    operator=(const PreparedExecutionResources &) = delete;
    VulkanRequestCapacityReservationStatus reserve_movement_staging();
    VulkanRequestCapacityReservationStatus
    reserve_attention_workspace(bool defer_initialized_acquisition = false);
    VulkanRequestCapacityReservationStatus
    classify_failed_request_allocation() const noexcept;
    AttentionWorkspaceResize attention_workspace_plan(
        std::size_t bytes, const VulkanBufferAllocationRequirement &requirement,
        std::size_t preferred_bytes = 0) const;
    void
    publish(const RequestPagedKvState::PlacementBoundary &boundary) && noexcept;

  private:
    friend class VulkanKvRequestReservation;
    PreparedExecutionResources(VulkanKvRequestReservation &owner,
                               ExecutionResources resources);
    ExecutionResources &resources() const;
    VulkanKvRequestReservation *owner_;
    std::shared_ptr<ExecutionResources> resources_;
  };
  // Declared suballocation alignment of initialized attention/split storage;
  // projections and acquisition must use the same physical-owner result.
  std::size_t attention_workspace_alignment() const noexcept;
  static std::size_t attention_workspace_alignment(
      const VulkanRuntime &runtime) noexcept;
  static std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement>
  attention_workspace_requirements(std::span<const AttentionWorkspaceResize> plans,
                                   std::size_t stopped_live_plans = 0);
  // A private group retains actual ranges while parent bindings remain
  // unchanged. The caller keeps these reservations alive and serializes their
  // execution metadata until publication or abandonment. No GPU work starts.
  class PreparedInitializedAttentionWorkspaces final {
  public:
    PreparedInitializedAttentionWorkspaces(
        PreparedInitializedAttentionWorkspaces &&) noexcept = default;
    PreparedInitializedAttentionWorkspaces &operator=(
        PreparedInitializedAttentionWorkspaces &&) noexcept = default;
    PreparedInitializedAttentionWorkspaces(
        const PreparedInitializedAttentionWorkspaces &) = delete;
    PreparedInitializedAttentionWorkspaces &operator=(
        const PreparedInitializedAttentionWorkspaces &) = delete;
    // All allocation and generation-list preparation precedes this no-fail
    // publication. Retired storage stays held until this group is destroyed.
    void publish() && noexcept;

  private:
    friend class VulkanKvRequestReservation;
    struct Entry {
      AttentionWorkspaceResize plan;
      std::shared_ptr<TensorStorage> previous, candidate, execution_workspace;
      std::optional<VulkanInitializedBufferPool::Lease> dedicated;
      std::optional<VulkanKvFixedBufferRegistry::WorkspaceLease> shared;
      std::vector<std::weak_ptr<TensorStorage>> generations;
      bool track_prefill = false;
      bool replace_generations = false;
    };
    explicit PreparedInitializedAttentionWorkspaces(std::vector<Entry> entries)
        : entries_(std::move(entries)) {}
    std::vector<Entry> entries_;
    bool published_ = false;
  };
  static std::optional<PreparedInitializedAttentionWorkspaces>
  try_prepare_initialized_resources(
      std::span<const AttentionWorkspaceResize> plans,
      const AttentionWorkspaceResize **refused = nullptr,
      std::span<const VulkanKvCompactionDemand> new_kv = {});
  class ScopedAttentionRepair {
  public:
    ScopedAttentionRepair(ScopedAttentionRepair &&) noexcept = default;
    ScopedAttentionRepair(const ScopedAttentionRepair &) = delete;
    std::size_t copy_bytes() const noexcept { return movement_.copy_bytes(); }
    std::uint64_t runtime_identity() const noexcept {
      return owner_->runtime()->runtime_identity();
    }
    // The workspace may enter the normal binding publication only after
    // its physical destinations have been published.
    std::optional<PreparedInitializedAttentionWorkspaces> execute(
        const QuiescentServiceGate::Work &work,
        const RequestPagedKvState::PlacementBoundary &boundary,
        const std::function<bool()> &cancelled) &&;

  private:
    friend class VulkanKvRequestReservation;
    ScopedAttentionRepair(
        VulkanKvRequestReservation &owner,
        VulkanKvFixedBufferRegistry::CompactionMovement movement,
        PreparedInitializedAttentionWorkspaces attention)
        : owner_(&owner), movement_(std::move(movement)),
          attention_(std::move(attention)) {}
    VulkanKvRequestReservation *owner_;
    VulkanKvFixedBufferRegistry::CompactionMovement movement_;
    PreparedInitializedAttentionWorkspaces attention_;
  };
  // The coordinator has stopped this request and retired its device readers.
  // Exact space and bindings for the whole attention group are prepared while
  // other requests remain eligible for admission. Only the refused owner may
  // move its KV. Keep this boundary and gate Work until the movement retires.
  static std::optional<ScopedAttentionRepair> try_prepare_scoped_attention_repair(
      const QuiescentServiceGate::Work &work,
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::span<const AttentionWorkspaceResize> plans,
      const AttentionWorkspaceResize &selected, std::string &refusal,
      std::span<const int> retiring_layers = {});
  class ScopedKvGrowthRepair {
  public:
    ScopedKvGrowthRepair(ScopedKvGrowthRepair &&) noexcept = default;
    ScopedKvGrowthRepair(const ScopedKvGrowthRepair &) = delete;
    void prepare_copy(const QuiescentServiceGate::Work &work,
                      const RequestPagedKvState::PlacementBoundary &boundary);
    bool execute(const QuiescentServiceGate::Work &work,
                 const RequestPagedKvState::PlacementBoundary &boundary,
                 const std::function<bool()> &cancelled);
    std::optional<PreparedInitializedAttentionWorkspaces> take_attention() noexcept {
      return settled_ ? std::exchange(attention_, std::nullopt) : std::nullopt;
    }
    std::size_t copy_bytes() const noexcept { return movement_.copy_bytes(); }

  private:
    friend class VulkanKvRequestReservation;
    ScopedKvGrowthRepair(VulkanKvRequestReservation &owner,
                         VulkanKvFixedBufferRegistry::CompactionMovement movement,
                         std::optional<PreparedInitializedAttentionWorkspaces> attention)
        : owner_(&owner), movement_(std::move(movement)),
          attention_(std::move(attention)) {}
    VulkanKvRequestReservation *owner_;
    VulkanKvFixedBufferRegistry::CompactionMovement movement_;
    std::optional<PreparedInitializedAttentionWorkspaces> attention_;
    bool settled_ = false;
  };
  // Only this request's GPU KV can move. Grant the exact grown ranges before
  // retiring that request's existing numerical boundary. Work and boundary
  // stay live through the copy and its initialized physical horizon.
  std::optional<ScopedKvGrowthRepair> try_prepare_scoped_kv_growth_repair(
      const QuiescentServiceGate::Work &work,
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation, int required_tokens,
      std::string &refusal, const AttentionWorkspaceResize *attention = nullptr);
  // Read-only scoped fit: only this request may move; all peer KV and
  // workspaces stay fixed. This observes capacity without granting it.
  enum class ScopedKvGrowthFit { Fits, InsufficientCapacity, PlacementBusy };
  ScopedKvGrowthFit project_scoped_kv_growth(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation, int tokens);
  // Ordinary resize may return an insufficient idle range before retrying.
  // Startup preparation instead retains the original bindings on refusal.
  static bool try_resize_initialized_attention_workspaces(
      std::span<const AttentionWorkspaceResize> plans,
      const AttentionWorkspaceResize **refused = nullptr);
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
  attention_workspace_growth_requirement(
      const VulkanBufferAllocationRequirement &requirement) const;
  // Classifies a failed lazy backend allocation against the complete footprint
  // frozen before this request attempted its first physical allocation.
  VulkanRequestCapacityReservationStatus
  classify_failed_request_allocation() const noexcept;
  // Keeps the largest reachable attention-summary charge with the physical
  // request owner, including any prepared reader that outlives service Close.
  void retain_attention_workspace_reservation(
      VulkanFutureDeviceAllocationReservation future,
      std::size_t maximum_buffer_bytes,
      const VulkanBufferAllocationRequirement &maximum_requirement);
  VulkanFutureDeviceAllocationReservation *
  attention_workspace_reservation() noexcept;
  // Planning owns materialization. Execution only borrows this held buffer.
  void prepare_attention_workspace();
  VulkanDeviceBuffer
  prepared_attention_workspace(std::size_t logical_bytes) const;
  std::shared_ptr<TensorStorage>
  prepared_attention_workspace_storage(std::size_t logical_bytes) const;
  // Capacity planning can reuse initialized shared backing before this
  // request binds it. This observation is not an execution/reader grant.
  // Inspect request-private storage only while the caller owns its binding;
  // a live coordinator excludes outstanding planning/claim/placement writers.
  // Otherwise observe only the registry-published shared root.
  bool has_attention_workspace_capacity(std::size_t logical_bytes,
                                        bool request_binding_owned) const;
  // Optional decode optimizations can borrow only an already materialized
  // workspace. Insufficient capacity selects their unsplit implementation.
  std::shared_ptr<TensorStorage>
  try_prepared_attention_workspace_storage(std::size_t logical_bytes) const
      noexcept;
  // Compiled split reductions can interleave across a graph and retain a
  // request-local range. The shared summary buffer belongs to one queue.
  std::shared_ptr<TensorStorage>
  try_request_attention_workspace_storage(std::size_t logical_bytes) const noexcept;
  std::shared_ptr<TensorStorage> try_prepared_split_attention_workspace_storage(
      std::size_t logical_bytes, std::size_t preferred_bytes = 0) const;
  bool uses_shared_attention_workspace() const noexcept {
    return workspace_source_ == AttentionWorkspaceSource::SharedKvPages;
  }
  bool uses_initialized_attention_workspace() const noexcept {
    return bool(attention_pool_) ||
           workspace_source_ == AttentionWorkspaceSource::SharedKvPages;
  }
  // Shared KV ranges carry a logical extent. The registry owns their backing
  // charge and checks whether it can grant that extent as a contiguous range.
  VulkanBufferAllocationRequirement attention_allocation_requirement(
      std::size_t buffer_bytes) const;
  // Keeps a smaller summary on its own heap when possible; otherwise uses
  // the exact buffer shape whose heap was admitted with the retained claim.
  std::size_t attention_workspace_buffer_bytes(
      std::size_t logical_bytes,
      const VulkanBufferAllocationRequirement &actual_requirement) const;
  // Pins the selected physical runtime while this request's page reservation
  // exists; backend admission must not bind it to another device.
  const std::shared_ptr<VulkanRuntime> &runtime() const noexcept {
    return runtime_;
  }
  // One host-coherent status word per physical layer. Encoded candidate
  // dispatches reuse this request-owned inventory instead of allocating a
  // readback buffer at each token. Only the candidate owner resets its word.
  VulkanBufferSlice encoded_candidate_status(int physical_layer) const;
  const std::shared_ptr<VulkanKvFixedBufferRegistry> &
  fixed_buffers() const noexcept {
    return fixed_buffers_;
  }

  // Typed horizon geometry for the currently selected GPU providers. The
  // caller retains the reservation and its placement boundary/ownership.
  std::vector<VulkanKvCompactionDemand> describe_gpu_kv_horizon(int required_pages) const;
  void append_compaction_demands(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::vector<VulkanKvCompactionDemand> &demands, int required_pages = 0);
  void bind_compaction_source_prefixes(
      const RequestPagedKvState::PlacementBoundary &boundary,
      VulkanKvFixedBufferRegistry::CompactionLayout &layout) const;
  void attach_compaction_publication(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      VulkanKvFixedBufferRegistry::CompactionMovement &movement);

private:
  std::optional<VulkanKvFixedBufferRegistry::CompactionLayout>
  describe_scoped_kv_growth(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation, int tokens);
  // Called with this request's placement lock after a scoped move publishes.
  void refresh_compaction_observation() noexcept;
  RequestPagedKvConfig project_config_value(
      std::span<const KvPhysicalPlacementDecision> target) const;
  std::optional<std::vector<PreallocatedDemotionDestination>>
  prepare_cpu_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::span<const int> physical_layers,
      VulkanKvCpuDestinationBudget *budget);
  std::optional<ReservedCpuDestinations> reserve_cpu_destinations(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::span<const int> physical_layers,
      VulkanKvCpuDestinationBudget *budget);
  std::size_t demote_prepared_layers(
      const RequestPagedKvState::PlacementBoundary &boundary,
      KvPhysicalRepresentation representation,
      std::vector<PreallocatedDemotionDestination> destinations,
      const std::function<bool()> &cancelled,
      const std::function<bool(int, SettledVulkanKvLayerMovement)> &publish,
      VulkanKvMovementStaging *maintenance_staging = nullptr);
  KvPageReservationStatus ensure_capacity_impl(RequestId request,
                                               int logical_tokens, int committed_tokens);
  bool fixed_request_fits(int logical_tokens) const;
  std::optional<StridedOwnerPrefix> strided_owner_prefix_locked(int layer) const;

  mutable std::shared_mutex placement_mutex_;
  // Prepared horizons and published layer views can retain this guard after
  // the caller returns. The lock itself is held only during metadata access.
  std::shared_ptr<std::shared_mutex> growth_extent_mutex_ =
      std::make_shared<std::shared_mutex>();
  std::atomic<bool> released_{false};
  // Canonical active-set membership survives weak-owner expiry, so final
  // destruction can distinguish live-target retirement from idle capacity
  // return without locking the registry or resurrecting this reservation.
  std::atomic<bool> placement_active_{false};
  std::shared_ptr<VulkanKvPlacementActiveSet> active_set_;
  std::atomic<int> planned_token_end_{0};
  std::shared_ptr<VulkanRuntime> runtime_;
  std::shared_ptr<std::atomic<int>> committed_observation_ =
      std::make_shared<std::atomic<int>>(0);
  RequestPagedKvConfig config_;
  std::vector<std::uint8_t> owned_physical_layers_;
  int physical_layer_extent_ = 0; // Immutable after resolving semantic aliases.
  std::size_t owned_physical_layer_count_ = 0;
  std::atomic<std::size_t> observed_cpu_owned_layers_{0};
  std::unique_ptr<std::atomic<std::uint8_t>[]> observed_cpu_by_layer_;
  const int maximum_request_pages_;
  const int maximum_request_tokens_;
  static constexpr int unreserved_owner = -1;
  std::atomic<int> published_allocation_units_{unreserved_owner};
  std::shared_ptr<VulkanKvPageStorage> storage_;
  VulkanDeviceBuffer encoded_candidate_status_;
  VulkanInitializedBufferPool::Lease encoded_candidate_status_lease_;
  std::size_t encoded_candidate_status_base_offset_ = 0;
  std::size_t encoded_candidate_status_stride_ = 0;
  std::vector<std::unique_ptr<VulkanKvLayerMovementAuthority>> movements_;
  std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers_;
  std::shared_ptr<VulkanKvCpuDestinationBudget> cpu_destination_budget_;
  std::shared_ptr<VulkanInitializedBufferPool> attention_pool_;
  AttentionWorkspaceSource workspace_source_;
  VulkanAttentionSplitCandidateParameters split_parameters_;
  std::size_t command_capacity_granularity_pages_;
  std::shared_ptr<VulkanKvMovementStagingPool> movement_pool_;
  std::shared_ptr<VulkanKvMovementStaging> idle_staging_;
  VulkanRequestHeapCapacityBaseline capacity_baseline_;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> additional_fixed_charge_{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> encoded_status_charge_{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
      retained_allocation_bytes_by_heap_{};
  // Temporary execution inventory can be returned as one unit after provider
  // readers retire. Persistent pages, placement authorities and registry
  // remain.
  struct ExecutionResources {
    std::optional<VulkanFutureDeviceAllocationReservation>
        attention_workspace_reservation_;
    VulkanDeviceBuffer prepared_attention_workspace_;
    std::shared_ptr<TensorStorage> prepared_attention_workspace_storage_;
    // Private startup publication defers release notifications until the
    // containing execution inventory becomes visible to the coordinator.
    std::optional<VulkanInitializedBufferPool::Lease>
        private_attention_dedicated_;
    std::optional<VulkanKvFixedBufferRegistry::WorkspaceLease>
        private_attention_shared_;
    bool attention_workspace_materialized_ = false;
    bool track_prefill_attention_ = true;
    std::vector<std::weak_ptr<TensorStorage>> prefill_attention_generations_;
    std::size_t maximum_attention_workspace_buffer_bytes_ = 0;
    std::optional<VulkanBufferAllocationRequirement>
        maximum_attention_workspace_requirement_;
    std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
        complete_non_kv_bytes_by_heap_{};
    bool complete_request_requirements_bound_ = false;
    std::unique_ptr<VulkanKvMovementStaging> movement_staging_;
    std::size_t maximum_attention_pages_ = 0;
  } execution_;

  std::shared_ptr<TensorStorage>
  execution_attention_workspace(std::size_t logical_bytes) const;
  static void validate_initialized_attention_workspace_plans(
      std::span<const AttentionWorkspaceResize> plans);
  static std::optional<PreparedInitializedAttentionWorkspaces>
  prepare_initialized_resources(
      std::span<const AttentionWorkspaceResize> plans,
      const AttentionWorkspaceResize **refused,
      const AttentionWorkspaceResize *scoped_plan,
      const std::shared_ptr<TensorStorage> &scoped_workspace,
      std::span<const VulkanKvCompactionDemand> new_kv = {});

  static ExecutionResources &
  attention_workspace_execution(const AttentionWorkspaceResize &plan);
  bool valid_attention_allocation_requirement(
      std::size_t buffer_bytes,
      const VulkanBufferAllocationRequirement &requirement) const noexcept;
  ExecutionResources prepare_execution_requirements(
      std::size_t maximum_attention_buffer_bytes,
      const VulkanBufferAllocationRequirement &maximum_attention_requirement,
      std::span<const VulkanBufferAllocationRequirement> backend_requirements,
      int maximum_movable_tokens, std::size_t maximum_attention_pages);

  VulkanRequestCapacityReservationStatus
  reserve_movement_staging(ExecutionResources &resources);
  VulkanRequestCapacityReservationStatus reserve_attention_workspace(
      ExecutionResources &resources, std::size_t maximum_buffer_bytes,
      const VulkanBufferAllocationRequirement &maximum_requirement,
      bool defer_initialized_acquisition,
      const std::shared_ptr<ExecutionResources> &private_resources);
  void retain_attention_workspace_reservation(
      ExecutionResources &resources,
      VulkanFutureDeviceAllocationReservation future,
      std::size_t maximum_buffer_bytes,
      const VulkanBufferAllocationRequirement &maximum_requirement);
  void prepare_attention_workspace(ExecutionResources &resources);

  std::shared_ptr<VulkanKvPageStorage> layer_storage(int layer) const;
  bool owns_physical_layer(int layer) const noexcept {
    return layer >= 0 && layer < physical_layer_extent_ &&
           (owned_physical_layers_.empty() ||
            owned_physical_layers_[static_cast<std::size_t>(layer)] != 0);
  }
  std::vector<std::shared_ptr<VulkanKvPageStorage>> gpu_storages() const;
  VulkanKvLayerMovementAuthority &
  bind_movement_at_boundary(int layer, KvPhysicalRepresentation representation,
                            int committed_tokens);
  VulkanKvLayerMovementAuthority &
  bind_movement(const RequestPagedKvState::PlacementBoundary &boundary,
                int layer, KvPhysicalRepresentation representation);

  friend class VulkanKvPlacementActiveSet;
  friend class VulkanKvCompactor;
  friend class VulkanKvCompactionPublication;
  VulkanRequestCapacityReservationStatus classify_complete_requirement(
      const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &retained_kv_bytes)
      const noexcept;
  VulkanRequestCapacityReservationStatus classify_complete_requirement(
      const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &retained_kv_bytes,
      const ExecutionResources &resources) const noexcept;
};

// The registry transaction retains these exact prevalidated request updates
// and publishes them before releasing the covering maintenance authority.
class VulkanKvCompactionPublication final {
public:
  void validate() const;
  void publish(bool refresh_scoped_observation) noexcept;

private:
  friend class VulkanKvRequestReservation;
  VulkanKvRequestReservation *owner_ = nullptr;
  std::shared_ptr<VulkanKvPlacementActiveSet> active_set_;
  std::vector<VulkanKvLayerMovementAuthority::PreparedCompaction> layers_;
};

// One service's active-set inventory contains weak request owners. A promotion
// borrows peer placement read leases, leaving their current GPU/CPU arithmetic
// runnable; registration/retirement revisions validate the publication cutoff.
class VulkanKvPlacementActiveSet final
    : public std::enable_shared_from_this<VulkanKvPlacementActiveSet> {
public:
  struct LayoutInputs {
    std::shared_ptr<VulkanKvFixedBufferRegistry> registry;
    std::vector<VulkanKvCompactionDemand> pending_kv;
    std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement> pending_attention;
  };
  struct PreparingPlacementInput {
    std::shared_ptr<VulkanKvRequestReservation> request;
    int policy_token_end;
    // Already declared physical runway, separate from ordering progress.
    int required_pages = 0;
  };
  class PlacementSnapshot final {
  public:
    // Immutable physical input captured under the unit/charge observation's
    // placement and growth leases. It grants no destination or overwrite.
    struct SourceRegion {
      KvPhysicalPlacementIdentity identity;
      std::shared_ptr<VulkanKvFixedBufferRegistry> registry;
      VulkanKvFixedBufferRegistry::AllocationAccountingHandle family;
      VulkanKvFixedBufferRegistry::CompactionLayer region;
      std::size_t retained_pages = 0;
    };
    PlacementSnapshot(
        std::uint64_t revision,
        std::vector<KvPhysicalPlacementUnitSpec> units,
        std::vector<KvPlacementResourceBudget> budgets,
        std::optional<std::vector<SourceRegion>> regions = std::nullopt)
        : revision_(revision), units_(std::move(units)),
          budgets_(std::move(budgets)), regions_(std::move(regions)) {}
    std::uint64_t revision() const noexcept { return revision_; }
    std::span<const KvPhysicalPlacementUnitSpec> units() const noexcept {
      return units_;
    }
    std::span<const KvPlacementResourceBudget> budgets() const noexcept {
      return budgets_;
    }
    // Project this complete target from the same immutable source image.
    // Caller retains covering Work; physical publication remains separate.
    std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> projected_layout(
        const QuiescentServiceGate::Work &work,
        const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry,
        std::span<const KvPhysicalPlacementDecision> target,
        std::span<const std::size_t> target_indices = {},
        std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle>
            *families = nullptr) const;

    bool layout_fits(
        const QuiescentServiceGate::Work &work,
        const std::shared_ptr<VulkanKvFixedBufferRegistry> &registry,
        std::span<const KvPhysicalPlacementDecision> target,
        std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspaces,
        std::span<const std::size_t> target_indices = {},
        std::string *failure_diagnostic = nullptr) const;

  private:
    friend class VulkanKvPlacementActiveSet;
    struct RegistryLayout {
      std::shared_ptr<VulkanKvFixedBufferRegistry> registry;
      VulkanKvFixedBufferRegistry::LayoutProjection capacity;
      std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> pending;
    };
    void capture_layouts(std::span<const LayoutInputs> inputs,
                         const QuiescentServiceGate::Work *work,
                         const VulkanKvPlacementActiveSet &scope);
    std::vector<RegistryLayout> layouts_;
    std::uint64_t revision_;
    std::vector<KvPhysicalPlacementUnitSpec> units_;
    std::vector<KvPlacementResourceBudget> budgets_;
    std::optional<std::vector<SourceRegion>> regions_;
  };
  // Detached diagnostic metadata from one read-only collection attempt. The
  // caller owns this value; it grants no placement right or scheduling state.
  struct PlacementSnapshotObservation {
    const char *reason = "not_observed";
    std::uint64_t request = 0, runtime = 0;
    std::uint64_t captured_revision = 0, observed_revision = 0;
    std::size_t active_peers = 0, placement_units = 0;
  };
  // The service coordinator gathers published and explicitly preparing GPU
  // owners in one read-only inventory. Preparing inputs remain unpublished.
  // A busy peer returns no snapshot; no tier or page is changed.
  std::optional<PlacementSnapshot> snapshot_placement(
      int headroom_tokens,
      std::optional<int> comparison_headroom_tokens = std::nullopt,
      PlacementSnapshotObservation *observation = nullptr,
      const QuiescentServiceGate::Work *region_work = nullptr,
      std::span<const LayoutInputs> layout_inputs = {},
      std::span<const PreparingPlacementInput> preparing = {});
  bool has_active_placement_owner() noexcept;
  // Cheap current residency/horizon observation for the coordinator. False
  // establishes a nonempty active movable set on GPU with no policy-requested
  // eager demotion; it grants no capacity. Empty/busy/changed returns true.
  bool needs_residency_plan_review(const KvLayerPlacementStrategy &strategy);
  // The coordinator calls this only after its shared gate is exclusive.
  // At that boundary an unavailable placement snapshot is an invariant fault,
  // not an ordinary retry of an already selected maintenance demand.
  PlacementSnapshot snapshot_stopped_placement(
      const QuiescentServiceGate::Exclusive &exclusive, int headroom_tokens,
      std::optional<int> comparison_headroom_tokens = std::nullopt,
      std::span<const PreparingPlacementInput> preparing = {});
  bool snapshot_current(std::uint64_t revision) const noexcept {
    return revision_.load(std::memory_order_acquire) == revision;
  }
  void
  register_request(const std::shared_ptr<VulkanKvRequestReservation> &request,
                   const RequestPagedKvState::PlacementBoundary &boundary,
                   KvPhysicalRepresentation representation, int token_end,
                   int policy_token_end = 0, bool active = true);
  void set_request_policy_horizon(const VulkanKvRequestReservation &request,
                                  int policy_token_end);
  // Retained idle pages remain physically charged. Ordinary active collection
  // excludes them; a preparing input can explicitly describe reuse before
  // the same canonical reservation becomes active at admission publication.
  void set_request_active(const VulkanKvRequestReservation &request,
                          bool active) noexcept;
  // Invalidates a read-only inventory when its active/preparing membership, policy horizon,
  // physical tier or page location changes. A selected plan checks this
  // revision before its first move; its own publications advance it.
  void
  placement_facts_changed(vulformer::SourceLocation origin =
                              vulformer::SourceLocation::current()) noexcept;

private:
  std::optional<PlacementSnapshot>
  collect_placement(int headroom_tokens,
                    std::optional<int> comparison_headroom_tokens,
                    const QuiescentServiceGate::Exclusive *exclusive,
                    const QuiescentServiceGate::Work *region_work,
                    PlacementSnapshotObservation *observation = nullptr,
                    std::span<const LayoutInputs> layout_inputs = {},
                    std::span<const PreparingPlacementInput> preparing = {});
  struct Entry {
    std::weak_ptr<VulkanKvRequestReservation> request;
    int policy_token_end = 0;
  };
  std::mutex mutex_;
  std::vector<Entry> requests_;
  std::atomic<std::uint64_t> revision_{1};
  // Diagnostic hint only: simultaneous publications need not form an exact
  // origin/revision pair. SourceLocation names have static storage duration.
  std::atomic<const char *> last_revision_change_origin_{"none"};
};

} // namespace vulformer

#endif
