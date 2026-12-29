#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/source_location.hpp"
#include "execution/service_runtime/retained_continuation.hpp"
#include "execution/vulkan_provider/vulkan_kv_layer_movement.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "kv/kv_layer_placement_plan.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "vulkan_kv_page_storage.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace vulformer {
class VulkanKvFixedBufferRegistry;
class VulkanKvRequestReservation;
class RequestPagedKvState;
class VulkanKvCpuDestinationBudget;
class VulkanKvMovementStaging;
class VulkanKvPlacementActiveSet;

// One internal maintenance owner shared by all services using a fixed registry.
// Weak request registration does not prolong serving or completed KV lifetime.
class VulkanKvCompactor final {
  struct PlacementOwner {
    std::shared_ptr<VulkanKvRequestReservation> reservation;
    std::shared_ptr<RequestPagedKvState> paged;
    KvPhysicalRepresentation representation;
    int required_pages;
    std::size_t decode_headroom_tokens;
    bool allow_automatic_demotion;
    std::shared_ptr<const KvLayerPlacementStrategy> placement_strategy;
    bool idle;
    int ordering_tokens;
  };
  struct PlacementInventory {
    const VulkanKvPlacementActiveSet *scope = nullptr;
    std::vector<PlacementOwner> owners;
    std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle> protected_workspaces;
    bool capacity_pressure = false;
    bool protected_capacity_requested = false;
  };

public:
  enum class Outcome {
    Compacted,
    Demoted,
    Promoted,
    Contiguous,
    NoLayout,
    Busy,
    Cancelled
  };
  enum class PreflightFailure { None, GpuLayout, CpuDestination, Staging };
  struct Result {
    Outcome outcome = Outcome::Busy;
    std::size_t copied_bytes = 0;
    std::size_t scratch_stages = 0;
    std::size_t demoted_layers = 0;
    std::size_t promoted_layers = 0;
    std::uint64_t pause_us = 0;
    std::uint64_t move_publication_us = 0;
    // Occupancy before pure preflight. Projection-local final readers may
    // return these bytes before the caller interprets a NoLayout result.
    std::size_t workspace_bytes_at_preflight_start = 0;
    PreflightFailure preflight_failure = PreflightFailure::None;
    std::string layout_failure_diagnostic;
    // In input order, hold jointly published ranges until request adoption.
    // Preflight returns no workspace leases and never claims registry intervals.
    std::vector<VulkanKvFixedBufferRegistry::WorkspaceLease> workspaces;
    // True only after an existing workspace's relocation was published.
    bool workspace_relocation_completed = false;
    // Idle eviction holds Work independently of the service worker counts.
    bool idle_reader_busy = false;
  };
  struct PreparedStoppedDestination {
    std::shared_ptr<VulkanKvRequestReservation> reservation;
    int layer = -1;
    PreallocatedVulkanKvCpuDestination destination;
  };
  using PreparedStoppedDestinations =
      std::vector<PreparedStoppedDestination>;
  // A planning worker may publish its already granted decode runway while
  // the coordinator drains. Only token_end can advance sequence ordering.
  struct AuthorizedKvEnd {
    RequestId request;
    int token_end;
    int capacity_end = 0;
  };
  // A prefill offer which has not yet been authorized. It can extend an
  // existing owner's required KV horizon without changing residency policy.
  struct StoppedKvHorizon {
    const VulkanKvRequestReservation *owner;
    int token_end;
    bool operator==(const StoppedKvHorizon &) const = default;
  };
  class PlacementGroup;
  // Exact interval preflight carried to the existing stopped worker. It owns
  // projected GPU storage and source actors, but no thread-bound mutex. The
  // caller also retains the prepared CPU destinations/staging and Exclusive.
  class PreparedStoppedLayout {
  public:
    PreparedStoppedLayout(PreparedStoppedLayout &&) noexcept = default;
    PreparedStoppedLayout &operator=(PreparedStoppedLayout &&) noexcept = default;
    PreparedStoppedLayout(const PreparedStoppedLayout &) = delete;
    PreparedStoppedLayout &operator=(const PreparedStoppedLayout &) = delete;
    const VulkanKvFixedBufferRegistry::CompactionLayout &layout() const {
      return funded_movement_ ? funded_movement_->layout() : layout_.value();
    }
    bool matches(
        std::span<const KvPhysicalPlacementDecision> target, bool headroom,
        std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspaces,
        std::span<const VulkanKvCompactionDemand> future,
        std::optional<StoppedKvHorizon> horizon) const;

    bool preserves_workspace_lifetimes(
        std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> future_kv,
        std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> attention,
        std::span<const VulkanKvFixedBufferRegistry::AllocationAccountingHandle> sources) const {
      if (funded_movement_)
        return funded_movement_->preserves_workspace_lifetimes(
            std::move(future_kv), attention, sources);
      return layout_ && layout_->preserves_workspace_lifetimes(
          std::move(future_kv), attention, sources);
    }

  private:
    friend class VulkanKvCompactor;
    PreparedStoppedLayout() = default;
    const VulkanKvCompactor *owner_ = nullptr;
    const QuiescentServiceGate::Exclusive *exclusive_ = nullptr;
    const PlacementGroup *placement_group_ = nullptr;
    const VulkanKvPlacementActiveSet *source_scope_ = nullptr;
    bool reserve_headroom_ = false;
    bool needs_host_preparation_ = false;
    std::vector<KvPhysicalPlacementDecision> target_;
    std::vector<VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspaces_;
    std::optional<VulkanKvFixedBufferRegistry::CompactionLayout> layout_;
    std::unique_ptr<VulkanKvFixedBufferRegistry::CompactionMovement> funded_movement_;
    std::map<std::pair<const VulkanKvRequestReservation *, int>,
             std::shared_ptr<VulkanKvPageStorage>> promotions_;
    struct Source {
      std::shared_ptr<VulkanKvRequestReservation> reservation;
      std::shared_ptr<RequestPagedKvState> paged;
      int required_pages = 0, ordering_tokens = 0, immediate_pages = 0,
          committed_tokens = 0;
      std::size_t decode_headroom_tokens = 0;
      std::uint64_t placement_generation = 0;
      bool idle = false;
      std::vector<KvPhysicalPlacementIdentity> identities;
    };
    std::vector<Source> sources_;
    std::vector<VulkanKvCompactionDemand> future_destinations_;
    std::optional<StoppedKvHorizon> required_horizon_;
  };
  // One canonical borrow per logical history across all selected GPUs.
  // Keep this owner on the stopped coordinator until every device joins;
  // device-local reservation mutexes are acquired on their own workers.
  class PlacementGroup {
  public:
    // A before-pause plan retains the same semantic history boundaries through
    // its later exclusive publication, without retaining a gate Work or mutex.
    PlacementGroup() = default;
    explicit PlacementGroup(
        const QuiescentServiceGate::Exclusive &exclusive,
        std::span<const RequestPagedKvState *const> protected_histories = {})
        : exclusive_(&exclusive), protected_histories_(protected_histories) {}
    PlacementGroup(const PlacementGroup &) = delete;
    PlacementGroup &operator=(const PlacementGroup &) = delete;
    bool retains_idle_sources() const noexcept;

  private:
    friend class VulkanKvCompactor;
    const QuiescentServiceGate::Exclusive *exclusive_ = nullptr;
    const QuiescentServiceGate *planning_gate_ = nullptr;
    // The coordinator retains these exact executing histories through
    // publication. Their storage and existing workspace stay obstacles.
    std::span<const RequestPagedKvState *const> protected_histories_;
    bool protects(const RequestPagedKvState *history) const noexcept;
    // Snapshot device registrations together with their shared placement boundaries.
    // DELETE may retire an idle registration while the accepted movement is in flight.
    std::map<const VulkanKvCompactor *, PlacementInventory> inventories_;
    std::map<const RequestPagedKvState *,
             std::pair<std::shared_ptr<RequestPagedKvState>,
                       RequestPagedKvState::PlacementBoundary>>
        histories_;
  };
  bool
  borrow_stopped_placements(const QuiescentServiceGate::Exclusive &exclusive,
                            PlacementGroup &group,
                            const VulkanKvPlacementActiveSet *source_scope = nullptr);
  bool borrow_placements_before_pause(
      const QuiescentServiceGate::Work &work, PlacementGroup &group,
      const VulkanKvPlacementActiveSet *source_scope = nullptr,
      bool *idle_reader_busy = nullptr);
  struct Snapshot {
    std::uint64_t observations = 0, previews = 0, pauses = 0, compactions = 0;
    std::uint64_t token_step_pass_streak = 0, repeated_token_step_passes = 0;
    std::uint64_t copied_bytes = 0, pause_us = 0, move_publication_us = 0;
    std::uint64_t demoted_layers = 0;
    std::size_t gpu_pages = 0, cpu_pages = 0;
    std::size_t gpu_layers = 0, cpu_layers = 0;
    std::size_t cpu_model_layers = 0;
    std::size_t active_cpu_model_layers = 0;
    std::size_t active_gpu_model_layers = 0;
    std::size_t cpu_storage_bytes = 0;
    std::size_t active_cpu_storage_bytes = 0, active_gpu_storage_bytes = 0;
  };
  // The coordinator overlays declared active/new lifetimes on observed GPU
  // intervals. Idle owners retain their actual horizon. Returned source leases
  // pin immutable locations for projection; no mutable placement is read and
  // no movement decision happens here.
  std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> lifetime_layout(
      std::span<const std::pair<const VulkanKvRequestReservation *, int>>
          lifetimes,
      std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle>
          *source_families = nullptr) const;
  // Immutable required target geometry, including future CPU-to-GPU ranges.
  // Complete targets supply their exact unit demands and active-set scope;
  // foreign/inactive sources stay occupied obstacles. A missing/stale source
  // observation is unavailable, never a claim that the target fits. This
  // reserves no destination or transfer resource. Empty targets project only
  // current GPU growth for direct current-layout callers. GPU-only admission
  // can additionally price every movable active CPU layer as a GPU destination.
  // An authorization cutoff can supply sorted request/token-end pairs for
  // jobs whose final KV has not yet been published by their workers.
  std::optional<std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>>
  projected_layout(
      const QuiescentServiceGate::Work &work,
      std::span<const KvPhysicalPlacementDecision> target,
      std::span<const KvPhysicalPlacementUnitSpec> demand_units = {},
      const VulkanKvPlacementActiveSet *source_scope = nullptr,
      std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle>
          *source_families = nullptr,
      bool include_active_cpu_layers = false,
      std::span<const AuthorizedKvEnd> authorized_token_ends = {}) const;
  // Project every local GPU layer through the authorization cutoff.
  // A workspace change may drop a subset of those destinations. All
  // other layers retain their authorized horizon, including idle peers.
  std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>
  workspace_layout(
      const QuiescentServiceGate::Work &work,
      const VulkanKvPlacementActiveSet *scope,
      std::span<const KvPhysicalPlacementDecision> demotions,
      std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle> &families,
      std::span<const AuthorizedKvEnd> authorized_token_ends) const;
  ~VulkanKvCompactor();
  // The request owner calls at admission/unit boundaries, before releasing its
  // gate Work. This captures metadata, never waits for maintenance or readers.
  void observe(const std::shared_ptr<VulkanKvRequestReservation> &reservation,
               int next_token_end, int committed_tokens = -1,
               int ordering_token_end = -1);
  // Resumed admission already owns this exact placement lease. Borrow it
  // through capture instead of losing the observation on a recursive try-lock.
  // The caller retains its lease and covering gate Work through publication.
  void observe(const std::shared_ptr<VulkanKvRequestReservation> &reservation,
               const std::unique_lock<std::shared_mutex> &placement,
               int next_token_end, int committed_tokens = -1,
               int ordering_token_end = -1);
  // Caller holds the settled placement boundary and registry Work. Idle KV
  // remains movable but does not demand another token or speculative runway.
  void
  retain_idle(const std::shared_ptr<VulkanKvRequestReservation> &reservation,
              int committed_tokens);
  enum class IdleFundingOutcome { Funded, OwnerBusy, CapacityRefused, Withdrawn };
  // Preparation owns the exact continuation and request boundary. This is a
  // passive funding command: the service coordinator invokes try_reserve,
  // funds the immutable callbacks and decides whether to dispatch or defer.
  struct IdleFundingRequest {
    std::span<const std::shared_ptr<VulkanKvRequestReservation>> owners;
    const RequestPagedKvState::PlacementBoundary &boundary;
    KvPhysicalRepresentation representation;
    VulkanKvCpuDestinationBudget &budget;
    const RetainedContinuationStore::MaintenanceClaim &claim;
    std::vector<VulkanKvRequestReservation::ReservedCpuDestinations> destinations;
    std::vector<std::shared_ptr<VulkanKvMovementStaging>> staging;
    std::vector<std::function<void()>> device_tasks;
    std::function<void()> dispatch;
    // Discharge the placement grant after publications and task-owned storage retire.
    std::function<void()> settle_placement;
    IdleFundingOutcome try_reserve();
  };
  using IdleDestinationFunding =
      std::function<IdleFundingOutcome(IdleFundingRequest &)>;
  // Queues one settled retained cache in the existing registry worker. A
  // handle is weak and cannot prolong history after release or Close. Repeating
  // the same retained entry rearms its pending readiness without replacing the
  // original physical owners or exact last-execution reader cutoff.
  void schedule_idle_eviction(
      const std::shared_ptr<VulkanKvRequestReservation> &reservation,
      RetainedContinuationStore::Handle handle,
      std::shared_ptr<VulkanKvCpuDestinationBudget> budget,
      IdleDestinationFunding fund,
      std::function<void(RetainedKvMaterialization &)> published = {},
      std::function<bool()> retire_readers = {});
  void schedule_idle_eviction(
      std::vector<std::shared_ptr<VulkanKvRequestReservation>> reservations,
      RetainedContinuationStore::Handle handle,
      std::shared_ptr<VulkanKvCpuDestinationBudget> budget,
      IdleDestinationFunding fund,
      std::function<void(RetainedKvMaterialization &)> published = {},
      std::function<bool()> retire_readers = {},
      std::shared_ptr<const std::function<void()>> capacity_released = {});
  void unregister_request(const VulkanKvRequestReservation &reservation);
  struct MaintenanceObservation {
    std::chrono::steady_clock::time_point captured_at;
    std::uint64_t attempts = 0;
    std::uint64_t compactions = 0;
    std::uint64_t copied_bytes = 0;
    std::uint64_t elapsed_microseconds = 0;
    std::uint64_t move_publication_microseconds = 0;
    std::uint64_t demoted_layers = 0;
    std::uint64_t promoted_layers = 0;
    bool maintenance_requested = false;
    bool worker_active = false;
    std::size_t cpu_pages = 0, gpu_pages = 0;
    std::size_t cpu_layer_placements = 0, gpu_layer_placements = 0;
    std::size_t active_cpu_model_layers = 0;
    std::size_t active_gpu_model_layers = 0;
    std::size_t cpu_storage_bytes = 0;
    std::size_t active_cpu_storage_bytes = 0, active_gpu_storage_bytes = 0;
    std::uint64_t gpu_kv_token_layer_entries = 0;
    std::uint64_t cpu_kv_token_layer_entries = 0;
  };
  Snapshot snapshot() const;
  std::optional<MaintenanceObservation> try_maintenance_observation() const;
  std::uint64_t promotion_count() const;
  std::uint64_t settled_plan_generation() const noexcept {
    return settled_plan_generation_.load(std::memory_order_acquire);
  }
  // One ordering decision for GPU growth and optional promotion. An admitted
  // prompt retains its full end while prefill is still copying earlier chunks.
  // Compare required physical page buckets, not token differences within one.
  bool allows_gpu_at(const VulkanKvRequestReservation &request,
                     int next_token_end, int forward_tokens = 0) const;
  std::vector<int> gpu_ordering_violations_at(
      const VulkanKvRequestReservation &request, int next_token_end,
      int forward_tokens = 0, bool include_cpu_candidates = false) const;
  // The caller holds its placement lease and publishes an ordering horizon.
  // Scheduling posts the planner's owner-scoped wait in the same operation.
  // A coordinator may publish a whole ready set with scheduling disabled,
  // then request one reconciliation only if the complete target changes.
  void observe_ordering_horizon(
      VulkanKvRequestReservation &request,
      const std::unique_lock<std::shared_mutex> &placement_lock,
      int next_token_end, bool schedule_reconciliation = true,
      SourceLocation source = SourceLocation::current());
  // A failed fixed-pool growth publishes its exact next-unit horizon once.
  // True means the registry worker owns a pending reconciliation and the
  // request planner must park; false means this unchanged demand was already
  // settled and the caller should wait for actual capacity progress.
  bool observe_capacity_horizon(
      VulkanKvRequestReservation &request,
      const std::unique_lock<std::shared_mutex> &placement_lock,
      int next_token_end, int capacity_end = 0);
  // A serving planner publishes a local tier change while it still owns the
  // request's placement boundary; replace weak page observations immediately.
  // A target-local publication also accounts its settled tier without
  // inventing a global pause or counting an abandoned transfer.
  void refresh_placement(
      VulkanKvRequestReservation &request,
      std::optional<KvPageResidencyTier> target_publication = std::nullopt,
      std::size_t moved_layers = 1);
  struct PreparedPromotionDestination {
    int layer = -1;
    int horizon_tokens = 0;
    std::shared_ptr<VulkanKvPageStorage> storage;
  };
  // The caller excludes only this exact request. Reuse registered prompt and
  // decode horizons to precharge every selected fixed destination before H2D.
  // Failure drops all unpublished owners; no tier or payload is published.
  std::vector<PreparedPromotionDestination> reserve_promotion_destinations(
      VulkanKvRequestReservation &request,
      const RequestPagedKvState::PlacementBoundary &boundary,
      std::span<const int> physical_layers);
  void wait_idle();
  void test_only_hold_automatic(bool hold);
  void test_only_hold_idle_claim(bool hold);
  bool test_only_wait_idle_claim(std::chrono::milliseconds timeout);
  // Arrange removal of a deferred idle owner while its retry wait is armed.
  void test_only_hold_idle_retry(bool hold);
  bool test_only_wait_idle_retry(bool active, std::chrono::milliseconds timeout);
  void test_only_hold_idle_preclaim(bool hold);
  bool test_only_wait_idle_preclaim(std::chrono::milliseconds timeout);
  void test_only_hold_idle_submission(bool hold);
  bool test_only_wait_idle_submission(std::chrono::milliseconds timeout);
  explicit VulkanKvCompactor(
      std::shared_ptr<VulkanKvFixedBufferRegistry> registry);
  // Startup binds one protected transfer span to this registry's exclusive
  // maintenance owner. Active request windows remain reserved for nonexclusive
  // movement; a settled exclusive move reuses this span across layers.
  void bind_maintenance_staging(
      std::shared_ptr<VulkanKvMovementStaging> staging);
  void register_request(
      const std::shared_ptr<VulkanKvRequestReservation> &reservation,
      const std::shared_ptr<RequestPagedKvState> &paged,
      KvPhysicalRepresentation representation,
      std::size_t decode_headroom_tokens = kDefaultKvDecodeHeadroomTokens,
      bool allow_automatic_demotion = false);
  void register_request(
      const std::shared_ptr<VulkanKvRequestReservation> &reservation,
      const std::shared_ptr<RequestPagedKvState> &paged,
      KvPhysicalRepresentation representation,
      std::size_t decode_headroom_tokens, bool allow_automatic_demotion,
      std::shared_ptr<const KvLayerPlacementStrategy> placement_strategy);
  // Call outside serving workers and metadata monitors. The caller owns all
  // thread-bound placement borrows through copy and atomic publication.
  Result compact(const std::function<bool()> &cancelled = {});
  // Admission must not wait for peer Work that its own caller could control.
  // Try the same compaction only when the registry is already drained.
  Result compact_for_admission();
  // The service coordinator owns the pause and reader drain. The prepared
  // destinations were retained across every selected registry's preflight;
  // consume them here without a second host allocation or budget claim.
  // Workspace requirements share the KV layout and return published leases
  // in Result for adoption by the existing request reservation owner.
  Result compact_stopped(
      const QuiescentServiceGate::Exclusive &exclusive,
      std::span<const KvPhysicalPlacementDecision> target = {},
      bool reserve_headroom = true,
      PreparedStoppedDestinations *prepared_destinations = nullptr,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement>
          workspaces = {},
      const std::function<void()> &on_movement_prepared = {},
      const PlacementGroup *group = nullptr,
      VulkanKvMovementStaging *prepared_staging = nullptr,
      PreparedStoppedLayout *prepared_layout = nullptr,
      const VulkanKvPlacementActiveSet *source_scope = nullptr,
      std::span<const VulkanKvCompactionDemand> future_destinations = {});
  // Future destinations borrow producer-owned empty storage through both
  // preflight and execution. Joint publication funds its exact K/V intervals;
  // it does not promote or copy that producer's still-private CPU history.
  // Validate the selected stopped target before any selected device moves.
  // Optional output retains exact CPU destinations until the whole service
  // target has passed preflight, including registries on other GPUs.
  Result preflight_stopped(
      const QuiescentServiceGate::Exclusive &exclusive,
      std::span<const KvPhysicalPlacementDecision> target,
      bool reserve_headroom = true,
      PreparedStoppedDestinations *prepared_destinations = nullptr,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement>
          workspaces = {},
      const PlacementGroup *group = nullptr,
      std::shared_ptr<VulkanKvMovementStaging> *prepared_staging = nullptr,
      std::unique_ptr<PreparedStoppedLayout> *prepared_layout = nullptr,
      const VulkanKvPlacementActiveSet *source_scope = nullptr,
      std::span<const VulkanKvCompactionDemand> future_destinations = {},
      const std::shared_ptr<VulkanKvMovementStaging> &idle_transfer_staging = {},
      std::optional<StoppedKvHorizon> required_horizon = {});
  // Resolve addresses under Exclusive. Host destination and staging
  // preparation is deferred until the coordinator selects this exact layout.
  Result plan_stopped_geometry(
      const QuiescentServiceGate::Exclusive &exclusive,
      std::span<const KvPhysicalPlacementDecision> target, bool reserve_headroom,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspaces,
      const PlacementGroup *group,
      std::unique_ptr<PreparedStoppedLayout> &layout,
      const VulkanKvPlacementActiveSet *source_scope,
      std::span<const VulkanKvCompactionDemand> future_destinations,
      std::optional<StoppedKvHorizon> horizon);
  Result fund_stopped_geometry(
      const QuiescentServiceGate::Exclusive &exclusive, const PlacementGroup &group,
      PreparedStoppedLayout &layout, PreparedStoppedDestinations &destinations,
      std::shared_ptr<VulkanKvMovementStaging> &staging,
      const std::shared_ptr<VulkanKvMovementStaging> &idle_transfer_staging);
  // Retain each selected address and CPU/transit backing before closing the
  // service gate. Workers take exclusive authority only to apply the plan.
  Result preflight_before_pause(
      const QuiescentServiceGate::Work &work,
      std::span<const KvPhysicalPlacementDecision> target,
      bool reserve_headroom,
      PreparedStoppedDestinations *prepared_destinations,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspaces,
      std::shared_ptr<VulkanKvMovementStaging> *prepared_staging,
      std::unique_ptr<PreparedStoppedLayout> &prepared_layout,
      const VulkanKvPlacementActiveSet *source_scope,
      std::span<const VulkanKvCompactionDemand> future_destinations,
      std::optional<StoppedKvHorizon> required_horizon = {},
      const PlacementGroup *group = nullptr,
      const VulkanKvFixedBufferRegistry::CutoffLayout *cutoff = nullptr);
  // Check the inventory again before dispatching any device. An idle history
  // can detach between the Work preflight and exclusive entry.
  bool prepared_inventory_current(const QuiescentServiceGate::Exclusive &exclusive,
                                  const PreparedStoppedLayout &layout,
                                  const PlacementGroup &group) const;
  std::vector<std::shared_ptr<TensorStorage>> prepare_stopped_workspace_views(
      const QuiescentServiceGate::Exclusive &exclusive,
      PreparedStoppedLayout &layout, std::size_t count,
      std::span<VulkanKvFixedBufferRegistry::WorkspaceLease> attention = {});
  struct StoppedLayoutProjection {
    std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> destinations;
    VulkanKvFixedBufferRegistry::LayoutProjection availability;
  };
  // Capture exact sources and required horizons for coordinator trials.
  // The resulting projection grants no residency or capacity rights.
  std::optional<StoppedLayoutProjection> capture_stopped_layout_projection(
      const QuiescentServiceGate::Exclusive &exclusive,
      const VulkanKvPlacementActiveSet *source_scope);
  // Bind serving placement observations to their coordinator. There is no
  // autonomous placement worker; explicit primitive callers own their review.
  void bind_coordinator_placement() noexcept;
  // A changed external intent may renotify an existing pending generation;
  // an unchanged failed claim coalesces it until actual owner progress.
  void request_coordinator_reconciliation(
      bool force_notification = true, SourceLocation source = SourceLocation::current()) noexcept;
  // A planner wait or a failed promotion grant can lose its owner before
  // service reconciliation. Preserve the generation. Only live capacity,
  // attention, ordering or grant waiters can authorize a drain for it.
  void request_coordinator_capacity_reconciliation(
      bool force_notification = true, SourceLocation source = SourceLocation::current()) noexcept;
  // A failed attention claim owns a repair only until its exact range is
  // funded, its registration retires, or the coordinator settles the layout.
  void set_attention_workspace_demand(
      const std::shared_ptr<VulkanKvRequestReservation> &reservation, bool requested) noexcept;
  // Needing to apply a tier decision does not authorize a layout drain.
  void request_coordinator_policy_review(
      SourceLocation source = SourceLocation::current()) noexcept;
  enum class CoordinatorDemand { None, TierTarget, Capacity, Layout };
  CoordinatorDemand coordinator_placement_demand() const noexcept;
  bool coordinator_placement_pending() const noexcept;
  void trace_coordinator_demand(std::uint64_t pause,
                                const VulkanKvPlacementActiveSet *scope) const noexcept;
  // An admitted planner actually missed a required growth claim. Include
  // exact attention demands when selecting a mandatory repair cutoff. Full
  // settlement clears both, unlike a request's later planning-retry flag.
  // A null scope inspects all registrations; services supply their active set.
  bool capacity_reconciliation_pending(
      const VulkanKvPlacementActiveSet *source_scope = nullptr,
      bool include_attention = false) const noexcept;
  // Inspect layout/capacity facts for the service coordinator. The inspection
  // may update diagnostics but never starts maintenance itself.
  CoordinatorDemand coordinator_maintenance_demand();
  bool coordinator_maintenance_needed() {
    return coordinator_maintenance_demand() != CoordinatorDemand::None;
  }
  // A local tier copy supplies tier_target_only=true: it has not fulfilled
  // pending joint KV/workspace demands. A complete stopped layout may itself
  // report Demoted/Promoted; that caller retains the full settlement scope.
  void settle_coordinator_placement(const Result &result,
                                    bool tier_target_only = false) noexcept;

private:
  void observe_placement(
      const std::shared_ptr<VulkanKvRequestReservation> &reservation,
      int next_token_end, int committed_tokens, int ordering_token_end,
      const std::unique_lock<std::shared_mutex> *borrowed_placement);
  enum class IdleDeferral { None, OwnerBusy };
  struct Extent {
    const VulkanKvPageStorage *storage = nullptr;
    int pages = 0, horizon = 0;
    std::uint64_t placement_generation = 0;
    std::uint64_t address_revision = 0;
    std::uint64_t horizon_revision = 0;
    bool operator==(const Extent &) const = default;
  };
  std::optional<std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>>
  observed_layout(
      std::span<const std::pair<const VulkanKvRequestReservation *, int>> lifetimes,
      std::span<const KvPhysicalPlacementDecision> target,
      bool required_horizon,
      std::span<const KvPhysicalPlacementUnitSpec> demand_units,
      const VulkanKvPlacementActiveSet *source_scope,
      std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle>
          *source_families = nullptr,
      bool include_active_cpu_layers = false,
      std::span<const AuthorizedKvEnd> authorized_token_ends = {},
      std::span<const KvPhysicalPlacementDecision> demotions = {}) const;
  struct ObservedLayer {
    VulkanKvFixedBufferRegistry::CompactionLayer metadata;
    std::optional<KvPhysicalPlacementIdentity> identity;
    std::size_t retained_page_count = 0;
    bool fragmented = false;
  };
  struct Request {
    std::weak_ptr<VulkanKvRequestReservation> reservation;
    std::weak_ptr<RequestPagedKvState> paged;
    // The accounting identity survives retirement without retaining KV pages.
    VulkanKvFixedBufferRegistry::AllocationAccountingHandle allocation_family;
    RequestId logical_request;
    std::shared_ptr<const std::atomic<int>> committed_observation;
    KvPhysicalRepresentation representation;
    std::vector<Extent> extents;
    std::vector<ObservedLayer> layers;
    // No GPU sources: immutable destination shape for selected CPU owners.
    // Keep separate so ordinary fragmentation preview never promotes them.
    std::vector<ObservedLayer> future_cpu_layers;
    std::size_t cpu_pages = 0, cpu_layers = 0;
    std::size_t cpu_storage_bytes = 0;
    // Host backing managed by this owner's movement authority. Fixed CPU
    // layers serviced by the separate CPU manager can have no backing here.
    std::size_t cpu_backed_layers = 0;
    int required_pages = 0;
    int committed_tokens = 0;
    // Full admitted prompt during prefill, then the furthest next-unit end.
    // Protected by mutex_, independent of transient physical copy progress.
    int ordering_tokens = 0;
    // CPU owners eligible for promotion; cpu_layers still counts fixed ones.
    bool has_cpu_layer = false;
    bool has_gpu_layer = false;
    // Captured under the placement lease. Preview and ordering never read a
    // mutable request config from the maintenance worker without that lease.
    std::vector<std::optional<KvPageResidencyTier>> physical_layer_residency;
    std::size_t decode_headroom_tokens = 0;
    bool allow_automatic_demotion = false;
    std::shared_ptr<const KvLayerPlacementStrategy> placement_strategy;
    int last_capacity_target = 0;
    bool capacity_requested = false, attention_workspace_requested = false;
    // Scope of required KV/attention intent, never dereferenced. The live reservation
    // retains its active set; an expired weak registration is ignored.
    const VulkanKvPlacementActiveSet *repair_scope = nullptr;
    bool idle = false;
    RetainedContinuationStore::Handle idle_eviction;
    std::vector<std::weak_ptr<VulkanKvRequestReservation>> idle_owners;
    std::shared_ptr<VulkanKvCpuDestinationBudget> idle_cpu_budget;
    IdleDestinationFunding idle_funding;
    std::function<void(RetainedKvMaterialization &)> idle_publication;
    std::function<bool()> idle_retire_readers;
    std::shared_ptr<const std::function<void()>> idle_capacity_released;
    IdleDeferral idle_deferral = IdleDeferral::None;
  };
  std::shared_ptr<VulkanKvFixedBufferRegistry> registry_;
  std::shared_ptr<VulkanKvMovementStaging> maintenance_staging_;
  PlacementInventory capture_placement_inventory(
      const VulkanKvPlacementActiveSet *scope, const PlacementGroup *group) const;
  bool borrow_placements(PlacementGroup &group,
                         const VulkanKvPlacementActiveSet *source_scope,
                         bool *idle_reader_busy = nullptr);
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  void set_attention_workspace_demand_locked(Request &request, bool requested) noexcept;
  std::size_t attention_workspace_demands_ = 0;
  unsigned reconciliation_line_ = 0;
  const char *reconciliation_file_ = "";
  bool pending_ = false, pending_tier_target_only_ = false,
       pending_capacity_only_ = false,
       pending_ordering_reconciliation_ = false,
       pending_retirement_ = false,
       pending_idle_ = false,
       running_ = false, stopping_ = false,
       coordinator_placement_ = false,
       automatic_hold_ = false, idle_retry_hold_ = false,
       idle_retry_active_ = false, idle_preclaim_hold_ = false,
       idle_preclaim_active_ = false, idle_claim_hold_ = false,
       idle_claim_active_ = false, idle_submission_hold_ = false,
       idle_submission_active_ = false;
  Snapshot counters_;
  Snapshot snapshot_locked(MaintenanceObservation *observation = nullptr) const;
  // Diagnostic history of successive coordinator stopped passes, not a placement
  // gate. Weak owner identity prevents an address-reused request from matching.
  std::vector<std::pair<std::weak_ptr<VulkanKvRequestReservation>, int>>
      coordinator_pass_progress_;
  std::uint64_t promoted_layers_ = 0;
  std::atomic<std::uint64_t> settled_plan_generation_{0};
  void idle_preparer_main() noexcept;
  CoordinatorDemand preview();
  bool capacity_reconciliation_pending_locked(
      const VulkanKvPlacementActiveSet *source_scope = nullptr,
      bool include_attention = false) const noexcept;
  void schedule_retirement_compaction_locked();
  bool observe_locked(Request &request, VulkanKvRequestReservation &reservation,
                      int required_pages, bool schedule_automatic);
  void request_coordinator_reconciliation_locked(
      bool force_notification, bool capacity_only, SourceLocation source) noexcept;
  void request_reconciliation_locked(bool observation_changed,
                                     bool tier_target_only = false,
                                     bool capacity_only = false);
  Result compact_impl(
      const std::function<bool()> &cancelled, bool require_drained,
      const char *trigger,
      const QuiescentServiceGate::Exclusive *stopped = nullptr,
      std::span<const KvPhysicalPlacementDecision> target = {},
      bool preflight_only = false, bool reserve_headroom = true,
      PreparedStoppedDestinations *prepared_destinations = nullptr,
      std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement>
          workspaces = {},
      const std::function<void()> &on_movement_prepared = {},
      const PlacementGroup *group = nullptr,
      VulkanKvMovementStaging *prepared_staging = nullptr,
      std::shared_ptr<VulkanKvMovementStaging> *staging_output = nullptr,
      std::unique_ptr<PreparedStoppedLayout> *layout_output = nullptr,
      PreparedStoppedLayout *prepared_layout = nullptr,
      const VulkanKvPlacementActiveSet *source_scope = nullptr,
      std::span<const VulkanKvCompactionDemand> future_destinations = {},
      std::optional<StoppedLayoutProjection> *projection_output = nullptr,
      const std::shared_ptr<VulkanKvMovementStaging> &idle_transfer_staging = {},
      std::optional<StoppedKvHorizon> required_horizon = {},
      const QuiescentServiceGate::Work *planning_work = nullptr,
      const VulkanKvFixedBufferRegistry::CutoffLayout *cutoff = nullptr,
      bool geometry_only = false);
  std::vector<Request> requests_;
  std::thread worker_;
};
} // namespace vulformer
#endif
