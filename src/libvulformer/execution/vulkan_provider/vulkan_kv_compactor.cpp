#include "vulkan_kv_compactor.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "core/process_fatal.hpp"
#include "core/development_result.hpp"
#include "core/diagnostic_record.hpp"
#include "core/checked/checked.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "vulkan_kv_request_reservation.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <latch>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace vulformer {
namespace {
// A live history must fund its next candidate; an idle history has no next unit.
constexpr std::size_t kNextActiveKvToken = 1;

bool trace_kv_maintenance() noexcept {
  const bool value = execution_diagnostic_kv_trace_enabled();
  return value;
}

int projected_horizon_pages(int immediate_pages, int ordering_tokens,
                            std::size_t headroom_tokens, int tokens_per_page,
                            int maximum_pages) noexcept {
  const auto limit = std::uint64_t(maximum_pages) * tokens_per_page;
  const auto base = std::min<std::uint64_t>(
      static_cast<std::uint64_t>(std::max(0, ordering_tokens)), limit);
  const auto extra = std::min<std::uint64_t>(headroom_tokens, limit - base);
  const auto end = base + extra;
  const auto pages = end / tokens_per_page + (end % tokens_per_page != 0);
  return std::min(maximum_pages,
                  std::max(immediate_pages, static_cast<int>(pages)));
}

// Reuse the physical horizon owner for ordering too. A token advance inside
// the same required page cannot justify swapping a complete CPU/GPU layer.
int ordering_page_count(const VulkanKvRequestReservation &owner, int token_end,
                        std::size_t forward_tokens = 0) noexcept {
  return projected_horizon_pages(0, token_end, forward_tokens,
                                 owner.config().tokens_per_page,
                                 owner.total_pages());
}

const char *outcome_name(VulkanKvCompactor::Outcome outcome) noexcept {
  switch (outcome) {
  case VulkanKvCompactor::Outcome::Compacted:
    return "compacted";
  case VulkanKvCompactor::Outcome::Demoted:
    return "demoted";
  case VulkanKvCompactor::Outcome::Promoted:
    return "promoted";
  case VulkanKvCompactor::Outcome::Contiguous:
    return "already_contiguous";
  case VulkanKvCompactor::Outcome::NoLayout:
    return "no_layout";
  case VulkanKvCompactor::Outcome::Busy:
    return "busy";
  case VulkanKvCompactor::Outcome::Cancelled:
    return "cancelled";
  }
  return "unknown";
}
} // namespace

std::shared_ptr<VulkanKvCompactor> VulkanKvFixedBufferRegistry::compactor() {
  std::lock_guard lock(mutex_);
  auto result = compactor_.lock();
  if (!result) {
    result = std::make_shared<VulkanKvCompactor>(shared_from_this());
    compactor_ = result;
  }
  return result;
}

VulkanKvCompactor::VulkanKvCompactor(
    std::shared_ptr<VulkanKvFixedBufferRegistry> registry)
    : registry_(std::move(registry)) {
  if (!registry_ || !registry_->compaction_scratch())
    throw std::invalid_argument(
        "KV compactor needs initialized registry scratch");
  worker_ = std::thread([this] { idle_preparer_main(); });
}

VulkanKvCompactor::~VulkanKvCompactor() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
    changed_.notify_all();
  }
  registry_->maintenance_gate().notify_waiters();
  worker_.join();
}

std::vector<VulkanKvCompactor::PreparedPromotionDestination>
VulkanKvCompactor::reserve_promotion_destinations(
    VulkanKvRequestReservation &request,
    const RequestPagedKvState::PlacementBoundary &boundary,
    std::span<const int> physical_layers) {
  if (!boundary.binds_backend(request) || request.fixed_buffers_ != registry_)
    throw std::invalid_argument("KV promotion destination has another boundary");
  int immediate_pages = 0, ordering_tokens = 0;
  std::size_t headroom_tokens = 0;
  KvPhysicalRepresentation representation;
  std::vector<std::shared_ptr<VulkanKvRequestReservation>> keepalive;
  {
    // O(R) strong captures and scalar snapshot, including vector allocation
    // for R registrations. Last-owner destruction and physical claims happen
    // after dropping the monitor, as in observed_layout's ownership snapshot.
    std::lock_guard lock(mutex_);
    keepalive.reserve(requests_.size());
    const auto found = std::find_if(requests_.begin(), requests_.end(),
        [&](const auto &entry) {
          auto owner = entry.reservation.lock();
          const bool matches = owner.get() == &request;
          keepalive.push_back(std::move(owner));
          return matches;
        });
    if (found == requests_.end())
      throw std::invalid_argument("KV promotion destination is not registered");
    immediate_pages = found->required_pages;
    ordering_tokens = found->ordering_tokens;
    headroom_tokens = found->decode_headroom_tokens;
    representation = found->representation;
  }
  keepalive.clear();
  std::vector<PreparedPromotionDestination> destinations;
  destinations.reserve(physical_layers.size());
  for (const int layer : physical_layers) {
    if (layer < 0 || layer >= request.config().layer_count ||
        request.config().storage_layer(layer) != layer ||
        !request.owns_physical_layer(layer) ||
        request.config().residency_for_layer(layer) != KvPageResidencyTier::Cpu ||
        std::any_of(destinations.begin(), destinations.end(),
                    [&](const auto &entry) { return entry.layer == layer; }))
      throw std::invalid_argument("GPU KV destination selection is duplicate or foreign");
    auto &movement = request.bind_movement(boundary, layer, representation);
    const auto base = movement.growth_token_base();
    const auto pages = projected_horizon_pages(
        immediate_pages, std::max(ordering_tokens, base), headroom_tokens,
        request.config().tokens_per_page, request.execution_page_limit());
    const auto end = std::int64_t(pages) * request.config().tokens_per_page;
    const auto remaining = std::max<std::int64_t>(0, end - base);
    if (remaining > std::numeric_limits<int>::max())
      throw std::overflow_error("KV promotion destination horizon exceeds token range");
    const auto horizon = static_cast<int>(remaining);
    try {
      auto storage = request.reserve_layer_promotion_destination(
          boundary, layer, representation, horizon);
      destinations.push_back({layer, horizon, std::move(storage)});
    } catch (const VulkanKvFixedCapacityExceeded &error) {
      if (trace_kv_maintenance()) {
        const auto identity = movement.placement_identity();
        emit_diagnostic_printf(
            "KV promotion reservation: request=%llu epoch=%llu runtime=%llu "
            "layer=%d role=kv_destination required_pages=%d free_bytes=%zu "
            "detail=%s\n",
            static_cast<unsigned long long>(identity.request.value),
            static_cast<unsigned long long>(identity.request_epoch),
            static_cast<unsigned long long>(request.runtime()->runtime_identity()),
            layer, pages, registry_->diagnostic_free_bytes(), error.what());
      }
      throw;
    }
  }
  return destinations;
}

void VulkanKvCompactor::bind_maintenance_staging(
    std::shared_ptr<VulkanKvMovementStaging> staging) {
  std::lock_guard lock(mutex_);
  if (!staging)
    throw std::invalid_argument("KV maintenance staging is absent");
  // A second service can share the registry. The first startup binding is
  // sufficient for every request on that physical GPU and maintenance gate.
  if (maintenance_staging_)
    return;
  if (!requests_.empty() || running_)
    throw std::invalid_argument(
        "KV maintenance staging must be bound before requests");
  maintenance_staging_ = std::move(staging);
}

VulkanKvCompactor::Snapshot VulkanKvCompactor::snapshot() const {
  std::lock_guard lock(mutex_);
  return snapshot_locked();
}

// O(registered requests * model layers). Extents are already grouped by
// physical layer; the projection touches no backing pages or reader leases.
VulkanKvCompactor::Snapshot VulkanKvCompactor::snapshot_locked(
    MaintenanceObservation *observation) const {
  auto result = counters_;
  std::vector<bool> cpu_model_layers;
  std::vector<bool> active_cpu_model_layers;
  std::vector<bool> active_gpu_model_layers;
  for (const auto &request : requests_) {
    if (request.reservation.expired() || request.paged.expired())
      continue;
    result.cpu_pages += request.cpu_pages;
    result.cpu_storage_bytes += request.cpu_storage_bytes;
    if (!request.idle) {
      result.active_cpu_storage_bytes += request.cpu_storage_bytes;
      for (const auto &layer : request.layers)
        for (const auto &range : layer.metadata.source_ranges)
          result.active_gpu_storage_bytes += range.bytes;
    }
    result.cpu_layers += request.cpu_layers;
    result.gpu_layers += request.extents.size();
    if (cpu_model_layers.size() < request.physical_layer_residency.size())
      cpu_model_layers.resize(request.physical_layer_residency.size());
    if (active_cpu_model_layers.size() <
        request.physical_layer_residency.size())
      active_cpu_model_layers.resize(request.physical_layer_residency.size());
    if (active_gpu_model_layers.size() < request.physical_layer_residency.size())
      active_gpu_model_layers.resize(request.physical_layer_residency.size());
    for (std::size_t layer = 0; layer < request.physical_layer_residency.size();
         ++layer)
      if (request.physical_layer_residency[layer] == KvPageResidencyTier::Cpu) {
        cpu_model_layers[layer] = true;
        if (!request.idle)
          active_cpu_model_layers[layer] = true;
      } else if (!request.idle &&
                 request.physical_layer_residency[layer] == KvPageResidencyTier::Gpu)
        active_gpu_model_layers[layer] = true;
    for (const auto &extent : request.extents)
      result.gpu_pages += extent.pages;
    if (observation) {
      // Extents and host counts represent disjoint physical owners. The
      // all-layer commit counter excludes capacity reserved for future tokens.
      const auto tokens = static_cast<std::uint64_t>(
          request.committed_observation->load(std::memory_order_relaxed));
      observation->gpu_kv_token_layer_entries += tokens * request.extents.size();
      observation->cpu_kv_token_layer_entries += tokens * request.cpu_backed_layers;
    }
  }
  result.cpu_model_layers = std::count(cpu_model_layers.begin(),
                                       cpu_model_layers.end(), true);
  result.active_cpu_model_layers =
      std::count(active_cpu_model_layers.begin(),
                 active_cpu_model_layers.end(), true);
  result.active_gpu_model_layers =
      std::count(active_gpu_model_layers.begin(), active_gpu_model_layers.end(), true);
  return result;
}
void VulkanKvCompactor::bind_coordinator_placement() noexcept {
  {
    std::lock_guard lock(mutex_);
    if (running_)
      process_fatal_invariant("KV coordinator bound during worker movement");
    coordinator_placement_ = true;
    changed_.notify_all();
  }
  registry_->maintenance_gate().notify_participants();
}
// One pending generation already has a wake or an in-flight owner. Repeated
// unchanged capacity probes must not manufacture their own retry events.
// O(1) under the monitor; notification only enqueues the existing participant.
void VulkanKvCompactor::request_coordinator_reconciliation(
    bool force_notification, SourceLocation source) noexcept {
  std::lock_guard lock(mutex_);
  request_coordinator_reconciliation_locked(force_notification, false, source);
}

void VulkanKvCompactor::request_coordinator_capacity_reconciliation(
    bool force_notification, SourceLocation source) noexcept {
  std::lock_guard lock(mutex_);
  request_coordinator_reconciliation_locked(force_notification, true, source);
}

void VulkanKvCompactor::request_coordinator_reconciliation_locked(
    bool force_notification, bool capacity_only, SourceLocation source) noexcept {
  if (!coordinator_placement_)
    process_fatal_invariant("KV policy review has no coordinator owner");
  const bool supersedes = !pending_ || pending_tier_target_only_ ||
      (pending_capacity_only_ && !capacity_only);
  if (supersedes) {
    reconciliation_file_ = source.file_name();
    reconciliation_line_ = source.line();
  }
  if (!force_notification && !supersedes)
    return;
  request_reconciliation_locked(true, /*tier_target_only=*/false, capacity_only);
}
void VulkanKvCompactor::set_attention_workspace_demand(
    const std::shared_ptr<VulkanKvRequestReservation> &reservation, bool requested) noexcept {
  // O(R) lookup on a failed claim or its later successful grant. The existing
  // monitor protects each registration and the aggregate count. No resource
  // lease or GPU wait is taken here. Notification uses the existing gate.
  std::lock_guard lock(mutex_);
  if (!coordinator_placement_)
    process_fatal_invariant("attention workspace demand has no coordinator");
  for (auto &request : requests_) {
    if (request.reservation.owner_before(reservation) ||
        reservation.owner_before(request.reservation))
      continue;
    const bool new_request = requested && !request.attention_workspace_requested;
    if (requested)
      request.repair_scope = reservation->active_set_.get();
    set_attention_workspace_demand_locked(request, requested);
    if (new_request)
      registry_->maintenance_gate().notify_participants();
    return;
  }
  process_fatal_invariant("attention workspace demand has no KV registration");
}

void VulkanKvCompactor::set_attention_workspace_demand_locked(
    Request &request, bool requested) noexcept {
  if (request.attention_workspace_requested == requested)
    return;
  request.attention_workspace_requested = requested;
  if (requested)
    ++attention_workspace_demands_;
  else
    --attention_workspace_demands_;
}

void VulkanKvCompactor::request_coordinator_policy_review(SourceLocation source) noexcept {
  std::lock_guard lock(mutex_);
  if (!coordinator_placement_)
    process_fatal_invariant("KV tier target has no coordinator owner");
  if (!pending_) {
    reconciliation_file_ = source.file_name();
    reconciliation_line_ = source.line();
  }
  request_reconciliation_locked(true, /*tier_target_only=*/true);
}

void VulkanKvCompactor::trace_coordinator_demand(
    std::uint64_t pause, const VulkanKvPlacementActiveSet *scope) const noexcept {
  // One O(R) observation of R registered requests under the existing mutex.
  // No allocation, nested lock, diagnostic output or GPU wait in that scope.
  bool pending, tier_target, owner_scoped, ordering, retirement, idle;
  unsigned line;
  std::string_view file;
  std::size_t demands = 0, attention_demands = 0;
  std::uint64_t first = 0;
  int target = 0, committed = 0;
  {
    std::lock_guard lock(mutex_);
    attention_demands = attention_workspace_demands_;
    pending = pending_ || attention_demands;
    tier_target = pending_ && pending_tier_target_only_ && !pending_retirement_ &&
                  !attention_demands;
    owner_scoped = pending_ && pending_capacity_only_ && !pending_retirement_ &&
                   !attention_demands && !pending_ordering_reconciliation_;
    line = pending ? reconciliation_line_ : 0;
    file = line ? reconciliation_file_ : "none";
    ordering = pending_ordering_reconciliation_;
    retirement = pending_retirement_;
    idle = pending_idle_;
    for (const auto &request : requests_) {
      if (!request.capacity_requested || request.reservation.expired() ||
          request.paged.expired() || (scope && request.repair_scope != scope))
        continue;
      if (!demands++) {
        first = request.logical_request.value;
        target = request.last_capacity_target;
        committed = request.committed_tokens;
      }
    }
  }
  file.remove_prefix(file.find_last_of("/\\") + 1);
  if (!line && attention_demands)
    file = "attention_workspace";
  emit_diagnostic_printf(
      "KV maintenance phase=device_demand pause=%llu runtime=%llu pending=%d "
      "tier_target_only=%d ordering=%d retirement=%d idle=%d capacity_requests=%zu attention_waiters=%zu first_request=%llu "
      "last_capacity_target=%d observed_committed_tokens=%d owner_scoped=%d origin=%.*s:%u\n",
      static_cast<unsigned long long>(pause),
      static_cast<unsigned long long>(registry_->resource().target_runtime),
      int(pending), int(tier_target), int(ordering), int(retirement), int(idle), demands,
      attention_demands,
      static_cast<unsigned long long>(first), target, committed, int(owner_scoped),
      static_cast<int>(file.size()), file.data(), line);
}

VulkanKvCompactor::CoordinatorDemand
VulkanKvCompactor::coordinator_placement_demand() const noexcept {
  std::lock_guard lock(mutex_);
  if (!coordinator_placement_ || automatic_hold_)
    return CoordinatorDemand::None;
  if (pending_retirement_ || attention_workspace_demands_ ||
      pending_ordering_reconciliation_ ||
      (pending_ && !pending_tier_target_only_ && !pending_capacity_only_))
    return CoordinatorDemand::Layout;
  if (pending_ && pending_capacity_only_)
    return CoordinatorDemand::Capacity;
  return pending_ ? CoordinatorDemand::TierTarget : CoordinatorDemand::None;
}

bool VulkanKvCompactor::coordinator_placement_pending() const noexcept {
  return coordinator_placement_demand() != CoordinatorDemand::None;
}
VulkanKvCompactor::CoordinatorDemand VulkanKvCompactor::coordinator_maintenance_demand() {
  {
    std::lock_guard lock(mutex_);
    if (!coordinator_placement_ || automatic_hold_)
      return CoordinatorDemand::None;
  }
  return preview();
}

// O(R) weak-owner/intent metadata for R registrations. No storage scan,
// allocation, GPU work or notification occurs under the compactor monitor.
bool VulkanKvCompactor::capacity_reconciliation_pending(
    const VulkanKvPlacementActiveSet *source_scope, bool include_attention) const noexcept {
  std::lock_guard lock(mutex_);
  return capacity_reconciliation_pending_locked(source_scope, include_attention);
}

// The monitor protects these existing demands; expired owners need no repair.
bool VulkanKvCompactor::capacity_reconciliation_pending_locked(
    const VulkanKvPlacementActiveSet *source_scope, bool include_attention) const noexcept {
  return std::any_of(
      requests_.begin(), requests_.end(), [&](const Request &request) {
        return (request.capacity_requested ||
                (include_attention && request.attention_workspace_requested)) &&
               !request.reservation.expired() &&
               !request.paged.expired() &&
               (!source_scope || request.repair_scope == source_scope);
      });
}
void VulkanKvCompactor::settle_coordinator_placement(
    const Result &result, bool tier_target_only) noexcept {
  if (result.outcome == Outcome::Busy)
    return;
  bool notify = false;
  const bool tier_only = result.outcome == Outcome::Demoted ||
                         result.outcome == Outcome::Promoted;
  const bool refused_cpu_destination = result.outcome == Outcome::NoLayout &&
      result.preflight_failure == PreflightFailure::CpuDestination;
  {
    std::lock_guard lock(mutex_);
    if (tier_target_only &&
        (!pending_ || !pending_tier_target_only_ || pending_retirement_ ||
         attention_workspace_demands_))
      return;
    if (!coordinator_placement_ ||
        (!pending_ && !pending_retirement_ && !attention_workspace_demands_))
      process_fatal_invariant("KV coordinator placement settlement");
    notify = pending_ || attention_workspace_demands_;
    pending_ = false;
    pending_tier_target_only_ = false;
    pending_capacity_only_ = false;
    pending_ordering_reconciliation_ = false;
    pending_retirement_ = false;
    attention_workspace_demands_ = 0;
    for (auto &request : requests_) {
      request.capacity_requested = false;
      request.attention_workspace_requested = false;
      // A target copy can change occupancy without providing the pending joint
      // layout. Permit one new request for that same failed horizon; only
      // an actual layout repair may keep its no-progress suppression.
      // A refused incoming/growth demand can be withdrawn without a copy.
      // Report that refusal truthfully, while allowing an admitted horizon
      // to request its own reconciliation after private claims retire.
      if (tier_only || refused_cpu_destination)
        request.last_capacity_target = 0;
    }
    changed_.notify_all();
  }
  if (notify) {
    const auto previous =
        settled_plan_generation_.fetch_add(1, std::memory_order_acq_rel);
    if (previous == std::numeric_limits<std::uint64_t>::max())
      process_fatal_invariant("KV placement plan generation exhausted");
    registry_->maintenance_gate().notify_participants();
  }
  // Publish both the rearmed horizon and settled generation before waking
  // a planner that may have observed the earlier physical-page return.
  // No metadata lock spans this existing runtime ledger notification.
  if (tier_only && registry_->buffer_count())
    registry_->buffer(0).runtime()->notify_allocation_progress();
}
std::optional<VulkanKvCompactor::MaintenanceObservation>
VulkanKvCompactor::try_maintenance_observation() const {
  // The serving coordinator may sample while a maintenance worker runs.
  // Only a successful try-lock is used for the bounded layer projection,
  // without acquiring the maintenance or per-request placement lease.
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock())
    return std::nullopt;
  MaintenanceObservation result;
  const auto placement = snapshot_locked(&result);
  result.captured_at = std::chrono::steady_clock::now();
  result.attempts = placement.pauses;
  result.compactions = placement.compactions;
  result.copied_bytes = placement.copied_bytes;
  result.elapsed_microseconds = placement.pause_us;
  result.move_publication_microseconds = placement.move_publication_us;
  result.demoted_layers = placement.demoted_layers;
  result.promoted_layers = promoted_layers_;
  result.maintenance_requested = pending_ || pending_retirement_ || attention_workspace_demands_;
  result.worker_active = running_;
  result.cpu_pages = placement.cpu_pages;
  result.gpu_pages = placement.gpu_pages;
  result.cpu_layer_placements = placement.cpu_layers;
  result.gpu_layer_placements = placement.gpu_layers;
  result.active_cpu_model_layers = placement.active_cpu_model_layers;
  result.active_gpu_model_layers = placement.active_gpu_model_layers;
  result.cpu_storage_bytes = placement.cpu_storage_bytes;
  result.active_cpu_storage_bytes = placement.active_cpu_storage_bytes;
  result.active_gpu_storage_bytes = placement.active_gpu_storage_bytes;
  return result;
}

std::uint64_t VulkanKvCompactor::promotion_count() const {
  std::lock_guard lock(mutex_);
  return promoted_layers_;
}
bool VulkanKvCompactor::allows_gpu_at(const VulkanKvRequestReservation &owner,
                                      int next_token_end,
                                      int forward_tokens) const {
  return gpu_ordering_violations_at(owner, next_token_end, forward_tokens, true)
      .empty();
}
std::vector<int> VulkanKvCompactor::gpu_ordering_violations_at(
    const VulkanKvRequestReservation &owner, int next_token_end,
    int forward_tokens, bool include_cpu_candidates) const {
  if (next_token_end < 0 || forward_tokens < 0)
    throw std::invalid_argument("negative KV placement ordering end");
  std::lock_guard lock(mutex_);
  int ordering_end = next_token_end;
  const Request *owner_observation = nullptr;
  for (const auto &request : requests_) {
    auto reservation = request.reservation.lock();
    // Idle pages still occupy the pool, but their frozen length does not
    // constrain a serving request's next placement decision.
    if (!reservation || request.paged.expired() || request.idle ||
        !request.allow_automatic_demotion)
      continue;
    if (reservation.get() == &owner) {
      ordering_end = std::max(ordering_end, request.ordering_tokens);
      owner_observation = &request;
    }
  }
  // Capacity projection advances every active request by the same headroom.
  // A wholly CPU-resident candidate must compare current lengths here: a
  // one-sided headroom would let two nearby CPU requests block each other's
  // first promotion forever. Existing GPU layers retain the runway guard.
  std::vector<int> violations;
  if (!owner_observation)
    return violations;
  for (std::size_t layer = 0;
       layer < owner_observation->physical_layer_residency.size(); ++layer) {
    const auto tier = owner_observation->physical_layer_residency[layer];
    if (tier != KvPageResidencyTier::Gpu &&
        !(include_cpu_candidates && tier == KvPageResidencyTier::Cpu))
      continue;
    int cpu_page_floor = std::numeric_limits<int>::max();
    for (const auto &peer : requests_) {
      const auto reservation = peer.reservation.lock();
      if (&peer == owner_observation || !reservation || peer.paged.expired() ||
          peer.idle || !peer.allow_automatic_demotion ||
          layer >= peer.physical_layer_residency.size() ||
          peer.physical_layer_residency[layer] != KvPageResidencyTier::Cpu)
        continue;
      // A peer can announce its next chunk to the placement coordinator
      // before reaching that token. Use the same announced horizon here so
      // an in-flight peer does not cause a no-op maintenance loop.
      cpu_page_floor = std::min(
          cpu_page_floor,
          ordering_page_count(
              *reservation, std::max(peer.ordering_tokens,
                                     reservation->planned_token_end_.load())));
    }
    if (ordering_page_count(owner, ordering_end,
                            tier == KvPageResidencyTier::Gpu
                                ? forward_tokens
                                : 0) > cpu_page_floor)
      violations.push_back(static_cast<int>(layer));
  }
  return violations;
}
void VulkanKvCompactor::refresh_placement(
    VulkanKvRequestReservation &owner,
    std::optional<KvPageResidencyTier> target_publication,
    std::size_t moved_layers) {
  // O(registered requests + selected owner's extents), metadata only. Tier
  // publication already settled; this lock never covers a transfer or wait.
  std::lock_guard lock(mutex_);
  for (auto &request : requests_)
    if (request.reservation.lock().get() == &owner) {
      observe_locked(request, owner, request.required_pages, false);
      if (target_publication) {
        auto &count = *target_publication == KvPageResidencyTier::Cpu
                          ? counters_.demoted_layers : promoted_layers_;
        count += std::min<std::uint64_t>(
            moved_layers, std::numeric_limits<std::uint64_t>::max() - count);
      }
      return;
    }
}
void VulkanKvCompactor::observe_ordering_horizon(
    VulkanKvRequestReservation &owner,
    const std::unique_lock<std::shared_mutex> &placement_lock,
    int next_token_end, bool schedule_reconciliation, SourceLocation source) {
  if (!placement_lock.owns_lock() ||
      placement_lock.mutex() != &owner.placement_mutex_ || next_token_end < 0)
    throw std::invalid_argument(
        "KV reconciliation needs its request placement lease");
  std::lock_guard lock(mutex_);
  for (auto &request : requests_)
    if (request.reservation.lock().get() == &owner) {
      if (next_token_end > owner.planned_token_end_) {
        owner.planned_token_end_ = next_token_end;
        if (owner.active_set_)
          owner.active_set_->placement_facts_changed();
      }
      const bool new_demand = request.ordering_tokens < next_token_end;
      request.ordering_tokens =
          std::max(request.ordering_tokens, next_token_end);
      const auto page_tokens = owner.config().tokens_per_page;
      const auto required_pages = std::min(
          owner.total_pages(),
          next_token_end / page_tokens + (next_token_end % page_tokens != 0));
      const bool changed =
          observe_locked(request, owner, required_pages, false);
      if (!schedule_reconciliation)
        return;
      if (coordinator_placement_) {
        // This generation belongs to the waiting planner. Cancellation can
        // remove the last layout obligation while unrelated layers still run.
        // Publish with the horizon under this monitor, without a second scan.
        request_coordinator_reconciliation_locked(
            /*force_notification=*/true, /*capacity_only=*/true, source);
        return;
      }
      // A deferred pause must give the carried activation reader a chance to
      // finish its token. Repeated planning of the same demand is not new
      // maintenance progress and must not reacquire the pause in a loop.
      if (new_demand || changed || !pending_ordering_reconciliation_) {
        pending_ordering_reconciliation_ = true;
        request_reconciliation_locked(true);
      }
      return;
    }
  throw std::logic_error("KV reconciliation has no registered request");
}
bool VulkanKvCompactor::observe_capacity_horizon(
    VulkanKvRequestReservation &owner,
    const std::unique_lock<std::shared_mutex> &placement_lock,
    int next_token_end, int capacity_end) {
  // Only the physical demand includes decode runway. Ordering and placement
  // project from the actual next token, so the runway is charged once.
  capacity_end = std::max(capacity_end, next_token_end);
  if (!placement_lock.owns_lock() ||
      placement_lock.mutex() != &owner.placement_mutex_ || next_token_end < 0)
    throw std::invalid_argument(
        "KV capacity demand needs its request placement lease");
  std::lock_guard lock(mutex_);
  for (auto &request : requests_)
    if (request.reservation.lock().get() == &owner) {
      const auto publish_horizon = [&] {
        request.repair_scope = owner.active_set_.get();
        if (next_token_end > owner.planned_token_end_) {
          owner.planned_token_end_ = next_token_end;
          if (owner.active_set_)
            owner.active_set_->placement_facts_changed();
        }
        request.last_capacity_target = next_token_end;
        request.ordering_tokens =
            std::max(request.ordering_tokens, next_token_end);
        observe_locked(request, owner, ordering_page_count(owner, capacity_end), false);
        VULFORMER_DEVELOPMENT_RESULT(record_capacity_write, (void)0, owner);
      };
      if (request.capacity_requested) {
        // The same request can discover a farther horizon before the worker
        // borrows its placement. Keep one pending transaction, but let that
        // transaction see the newest demand under this placement lease.
        if (next_token_end > request.last_capacity_target)
          publish_horizon();
        return true;
      }
      if (request.last_capacity_target == next_token_end)
        return false;
      request.capacity_requested = true;
      publish_horizon();
      if (!coordinator_placement_)
        request_reconciliation_locked(true);
      return true;
    }
  throw std::logic_error("KV capacity demand has no registered request");
}
void VulkanKvCompactor::wait_idle() {
  std::unique_lock lock(mutex_);
  changed_.wait(lock, [&] {
    return !running_ && (!pending_idle_ || automatic_hold_);
  });
}
void VulkanKvCompactor::test_only_hold_automatic(bool hold) {
  bool notify_coordinator = false;
  {
    std::lock_guard lock(mutex_);
    automatic_hold_ = hold;
    changed_.notify_all();
    notify_coordinator = coordinator_placement_ && !hold;
  }
  if (notify_coordinator)
    registry_->maintenance_gate().notify_participants();
}
void VulkanKvCompactor::test_only_hold_idle_claim(bool hold) {
  std::lock_guard lock(mutex_);
  idle_claim_hold_ = hold;
  changed_.notify_all();
}
bool VulkanKvCompactor::test_only_wait_idle_claim(
    std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  return changed_.wait_for(lock, timeout,
                           [&] { return idle_claim_active_ || stopping_; }) &&
         idle_claim_active_;
}
void VulkanKvCompactor::test_only_hold_idle_retry(bool hold) {
  std::lock_guard lock(mutex_);
  idle_retry_hold_ = hold;
  changed_.notify_all();
}
bool VulkanKvCompactor::test_only_wait_idle_retry(
    bool active, std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  return changed_.wait_for(lock, timeout, [&] {
    return idle_retry_active_ == active || stopping_;
  }) && idle_retry_active_ == active;
}
void VulkanKvCompactor::test_only_hold_idle_preclaim(bool hold) {
  std::lock_guard lock(mutex_);
  idle_preclaim_hold_ = hold;
  changed_.notify_all();
}
bool VulkanKvCompactor::test_only_wait_idle_preclaim(
    std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  return changed_.wait_for(
             lock, timeout,
             [&] { return idle_preclaim_active_ || stopping_; }) &&
         idle_preclaim_active_;
}
void VulkanKvCompactor::test_only_hold_idle_submission(bool hold) {
  std::lock_guard lock(mutex_);
  idle_submission_hold_ = hold;
  changed_.notify_all();
}
bool VulkanKvCompactor::test_only_wait_idle_submission(
    std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  return changed_.wait_for(
             lock, timeout,
             [&] { return idle_submission_active_ || stopping_; }) &&
         idle_submission_active_;
}

void VulkanKvCompactor::request_reconciliation_locked(
    bool observation_changed, bool tier_target_only, bool capacity_only) {
  if (!observation_changed)
    return;
  if (!pending_ || !tier_target_only) {
    pending_capacity_only_ = capacity_only &&
        (!pending_ || pending_tier_target_only_ || pending_capacity_only_);
    pending_tier_target_only_ = tier_target_only;
  }
  pending_ = true;
  if (coordinator_placement_)
    registry_->maintenance_gate().notify_participants();
}

bool VulkanKvCompactor::observe_locked(Request &request,
                                       VulkanKvRequestReservation &reservation,
                                       int required_pages,
                                       bool schedule_automatic) {
  const auto &config = reservation.config();
  const auto extent_for = [&](int layer) {
    auto storage = reservation.layer_storage(layer);
    return Extent{storage.get(), storage->page_count(),
                  storage->fixed_horizon_pages(layer),
                  reservation.placement_generation(layer),
                  storage->published_extent(layer).address_revision,
                  storage->fixed_horizon_revision(layer)};
  };
  const auto residency = [&](int layer) -> std::optional<KvPageResidencyTier> {
    if (config.storage_layer(layer) != layer ||
        !reservation.owns_physical_layer(layer))
      return std::nullopt;
    return config.residency_for_layer(layer);
  };
  const auto physical_layers = reservation.physical_layer_extent_;
  const auto has_movement = [&](int layer) {
    return static_cast<std::size_t>(layer) < reservation.movements_.size() &&
           bool(reservation.movements_[layer]);
  };
  request.has_cpu_layer = false;
  request.has_gpu_layer = false;
  request.cpu_pages = 0;
  request.cpu_storage_bytes = 0;
  request.cpu_layers = 0;
  request.cpu_backed_layers = 0;
  bool changed = request.physical_layer_residency.size() !=
                 static_cast<std::size_t>(physical_layers);
  std::size_t gpu_index = 0;
  std::size_t cpu_index = 0;
  for (int layer = 0; layer < physical_layers; ++layer) {
    const auto tier = residency(layer);
    changed = changed || request.physical_layer_residency[layer] != tier;
    if (tier == KvPageResidencyTier::Gpu) {
      request.has_gpu_layer = true;
      changed = changed || gpu_index >= request.extents.size() ||
                request.extents[gpu_index] != extent_for(layer) ||
                gpu_index >= request.layers.size() ||
                request.layers[gpu_index].identity.has_value() != has_movement(layer);
      ++gpu_index;
    } else if (tier == KvPageResidencyTier::Cpu) {
      ++request.cpu_layers;
      const auto storage = reservation.resident_cpu_storage(layer);
      request.cpu_pages += storage.pages;
      request.cpu_storage_bytes += storage.bytes;
      request.cpu_backed_layers += storage.bytes != 0;
      if (config.is_fixed_cpu_layer(layer))
        continue;
      request.has_cpu_layer = true;
      const bool bound = has_movement(layer);
      changed = changed || cpu_index >= request.future_cpu_layers.size() ||
                request.future_cpu_layers[cpu_index].metadata.storage_layer != layer ||
                request.future_cpu_layers[cpu_index].retained_page_count != storage.pages ||
                request.future_cpu_layers[cpu_index].identity.has_value() != bound ||
                (bound && request.future_cpu_layers[cpu_index].identity->generation !=
                              reservation.placement_generation(layer));
      ++cpu_index;
    }
  }
  if (!changed && gpu_index == request.extents.size() &&
      cpu_index == request.future_cpu_layers.size()) {
    if (request.required_pages == required_pages)
      return false;
    // A demand-only change reuses the observed byte ranges. Destination
    // capacity still includes the complete reserved horizon of each owner.
    request.required_pages = required_pages;
    ++counters_.observations;
    if (schedule_automatic && !coordinator_placement_)
      request_reconciliation_locked(true);
    return true;
  }
  std::vector<Extent> extents;
  std::vector<VulkanKvCompactionDemand> demands;
  extents.reserve(gpu_index);
  demands.reserve(gpu_index);
  std::vector<std::optional<KvPageResidencyTier>> tiers(physical_layers);
  for (int layer = 0; layer < physical_layers; ++layer) {
    tiers[layer] = residency(layer);
    if (tiers[layer] != KvPageResidencyTier::Gpu)
      continue;
    extents.push_back(extent_for(layer));
    demands.push_back(
        {reservation.layer_storage(layer).get(), layer, 0});
  }
  auto captured = registry_->capture_compaction_layers(
      demands);
  request.layers.clear();
  for (auto &layer : captured) {
    ObservedLayer observation;
    const auto owner = layer.storage_layer;
    observation.fragmented = !layer.storage->fixed_horizon_is_dense(owner);
    if (static_cast<std::size_t>(owner) < reservation.movements_.size() &&
        reservation.movements_[owner])
      observation.identity = reservation.movements_[owner]->placement_unit().identity;
    layer.storage = nullptr;
    observation.metadata = std::move(layer);
    request.layers.push_back(std::move(observation));
  }
  request.future_cpu_layers.clear();
  for (int layer = 0; layer < physical_layers; ++layer) {
    if (tiers[layer] != KvPageResidencyTier::Cpu ||
        config.is_fixed_cpu_layer(layer))
      continue;
    ObservedLayer observation;
    observation.metadata.storage_layer = layer;
    observation.metadata.logical_request = config.request;
    observation.metadata.geometry = reservation.storage_->fixed_page_geometry(layer);
    const auto cpu = reservation.resident_cpu_storage(layer);
    observation.retained_page_count = cpu.pages;
    if (static_cast<std::size_t>(layer) < reservation.movements_.size() &&
        reservation.movements_[layer])
      observation.identity = reservation.movements_[layer]->placement_unit().identity;
    request.future_cpu_layers.push_back(std::move(observation));
  }
  request.extents = std::move(extents);
  request.physical_layer_residency = std::move(tiers);
  request.required_pages = required_pages;
  ++counters_.observations;
  if (schedule_automatic && !coordinator_placement_)
    request_reconciliation_locked(true);
  return true;
}

std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>
VulkanKvCompactor::lifetime_layout(
    std::span<const std::pair<const VulkanKvRequestReservation *, int>>
        lifetimes,
    std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle>
        *source_families) const {
  return observed_layout(lifetimes, {}, false, {}, nullptr, source_families).value();
}

std::optional<std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>>
VulkanKvCompactor::projected_layout(
    const QuiescentServiceGate::Work &work,
    std::span<const KvPhysicalPlacementDecision> target,
    std::span<const KvPhysicalPlacementUnitSpec> demand_units,
    const VulkanKvPlacementActiveSet *source_scope,
    std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle>
        *source_families,
    bool include_active_cpu_layers,
    std::span<const AuthorizedKvEnd> authorized_token_ends) const {
  if (!work.binds(registry_->maintenance_gate()))
    throw std::invalid_argument("KV layout projection needs covering registry Work");
  if (!target.empty() && (!source_scope || demand_units.size() != target.size()))
    throw std::invalid_argument("KV target projection needs complete demand and source scope");
  if (source_families)
    source_families->clear();
  return observed_layout({}, target, true, demand_units, source_scope,
                         source_families, include_active_cpu_layers, authorized_token_ends);
}

std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>
VulkanKvCompactor::workspace_layout(
    const QuiescentServiceGate::Work &work,
    const VulkanKvPlacementActiveSet *scope,
    std::span<const KvPhysicalPlacementDecision> demotions,
    std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle> &families,
    std::span<const AuthorizedKvEnd> authorized_token_ends) const {
  if (!work.binds(registry_->maintenance_gate()) ||
      (!demotions.empty() && !scope) ||
      std::ranges::any_of(demotions, [](const auto &decision) {
        return decision.domain != KvPageResidencyTier::Cpu;
      }))
    throw std::invalid_argument("workspace projection requires scoped CPU demotions");
  families.clear();
  return observed_layout({}, {}, true, {}, scope, &families, false,
                         authorized_token_ends, demotions).value();
}

// O(U*T + R*H + L*(U+D) + P) for D demotions, U demand units, T decisions, R
// requests, H explicit lifetimes, L observed layers and P source byte ranges.
// Registry resource identities are sampled before this monitor; no mutable
// storage dereference or GPU work occurs during the observation scan. An
// authorization cutoff adds a binary search in its sorted token ends per owner.
// Strong temporary owners retire after the monitor, including a last owner.
std::optional<std::vector<VulkanKvFixedBufferRegistry::CompactionLayer>>
VulkanKvCompactor::observed_layout(
    std::span<const std::pair<const VulkanKvRequestReservation *, int>> lifetimes,
    std::span<const KvPhysicalPlacementDecision> target, bool required_horizon,
    std::span<const KvPhysicalPlacementUnitSpec> demand_units,
    const VulkanKvPlacementActiveSet *source_scope,
    std::vector<VulkanKvFixedBufferRegistry::AllocationAccountingHandle>
        *source_families,
    bool include_active_cpu_layers,
    std::span<const AuthorizedKvEnd> authorized_token_ends,
    std::span<const KvPhysicalPlacementDecision> demotions) const {
  struct Selected {
    const KvPhysicalPlacementUnitSpec *unit;
    KvPageResidencyTier domain;
    bool observed = false;
  };
  std::vector<Selected> selected;
  if (!target.empty()) {
    const auto resources = registry_->placement_budgets();
    for (const auto &unit : demand_units) {
      const auto &resource = unit.charge.resources.front().resource;
      if (std::none_of(resources.begin(), resources.end(), [&](const auto &budget) {
            return budget.resource.target_runtime == resource.target_runtime &&
                   budget.resource.target_device == resource.target_device &&
                   budget.resource.fixed_pool_identity == resource.fixed_pool_identity;
          }))
        continue;
      const auto decision = std::find_if(target.begin(), target.end(),
          [&](const auto &entry) { return entry.identity == unit.identity; });
      if (decision == target.end())
        throw std::invalid_argument("KV target projection omits a demand owner");
      selected.push_back({&unit, decision->domain});
    }
  }
  std::vector<std::shared_ptr<VulkanKvRequestReservation>> keepalive;
  std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> result;
  std::lock_guard lock(mutex_);
  for (const auto &request : requests_) {
    auto reservation = request.reservation.lock();
    if (!reservation || request.paged.expired() ||
        reservation->released_.load(std::memory_order_acquire))
      continue;
    keepalive.push_back(reservation);
    if (source_scope && reservation->active_set_.get() != source_scope)
      continue; // Other services' allocations remain occupied obstacles.
    bool selected_request = false;
    const auto target_for = [&](const ObservedLayer &observed) -> Selected * {
      if (!observed.identity)
        return nullptr;
      for (auto &entry : selected)
        if (entry.unit->identity == *observed.identity) {
          entry.observed = true;
          selected_request = true;
          return &entry;
        }
      return nullptr;
    };
    const auto lifetime = std::find_if(
        lifetimes.begin(), lifetimes.end(), [&](const auto &entry) {
          return entry.first == reservation.get();
        });
    const auto &config = reservation->config();
    const auto required_pages = [&] {
      if (!required_horizon)
        return static_cast<std::size_t>(request.required_pages);
      const auto authorized = std::ranges::lower_bound(
          authorized_token_ends, config.request, std::less<RequestId>{},
          &AuthorizedKvEnd::request);
      // At cutoff the final authorized job may commit its entire range.
      // The stopped owner then needs one further active token, even when
      // that token opens a new allocation unit.
      const bool matched = authorized != authorized_token_ends.end() &&
                           authorized->request == config.request;
      const int end = matched ? authorized->token_end : 0;
      // Mirror observe_capacity_horizon when its publication is still in
      // flight. Do not add the next active token to reserved capacity.
      const int required = matched
          ? std::max(request.required_pages, ordering_page_count(
                *reservation, authorized->capacity_end))
          : request.required_pages;
      VULFORMER_DEVELOPMENT_RESULT(observe_authorized_capacity,
          (void)0, *reservation, matched && authorized->capacity_end > 0,
          request.required_pages, required);
      const auto immediate = projected_horizon_pages(
          required, std::max(request.committed_tokens, end),
          request.idle ? 0 : kNextActiveKvToken, config.tokens_per_page,
          reservation->total_pages());
      const int ordering = std::max(request.ordering_tokens, end);
      return static_cast<std::size_t>(std::max(required,
          projected_horizon_pages(immediate, ordering, 0, config.tokens_per_page,
                                  reservation->execution_page_limit())));
    }();
    for (const auto &observed : request.layers) {
      // The family below credits the live source even when no GPU
      // destination survives. Match the stopped placement by identity.
      if (!request.idle && observed.identity &&
          std::ranges::find(demotions, *observed.identity,
                            &KvPhysicalPlacementDecision::identity) != demotions.end())
        continue;
      auto *entry = target_for(observed);
      if (!target.empty() && !entry)
        continue; // Unselected retained/fixed owners are obstacles as well.
      auto layer = observed.metadata;
      if (entry) {
        const auto pages = entry->domain == KvPageResidencyTier::Gpu
            ? std::max(layer.published_pages,
                       entry->unit->charge.required_destination_pages()) : 0;
        layer.destination_extents = layer.geometry.byte_extents(pages);
      } else {
        // A declared future lifetime contributes two byte extents regardless
        // of its token horizon. The sources describe only live allocations.
        auto pages = std::max(layer.source_reference_count(),
                              required_pages);
        if (lifetime != lifetimes.end()) {
          if (lifetime->second <= 0)
            throw std::invalid_argument("invalid fixed GPU KV lifetime");
          pages = std::max(pages, static_cast<std::size_t>(lifetime->second));
        }
        layer.destination_extents = layer.geometry.byte_extents(pages);
        layer.keys = {};
        layer.values = {};
      }
      if (target.empty() && source_families)
        layer = layer.destination_region();
      result.push_back(std::move(layer));
    }
    const bool project_active_cpu = include_active_cpu_layers && !request.idle;
    if (!target.empty() || project_active_cpu)
      for (const auto &observed : request.future_cpu_layers) {
        auto *entry = target_for(observed);
        if (!project_active_cpu && (!entry || entry->domain != KvPageResidencyTier::Gpu))
          continue;
        auto layer = observed.metadata;
        const auto projected_pages = project_active_cpu
            ? required_pages
            : static_cast<std::size_t>(entry->unit->charge.required_destination_pages());
        const auto pages = std::max(observed.retained_page_count, projected_pages);
        layer.destination_extents = layer.geometry.byte_extents(pages);
        result.push_back(std::move(layer));
      }
    if (source_families &&
        (selected_request || (target.empty() && !request.layers.empty())))
      source_families->push_back(request.allocation_family);
  }
  if (std::any_of(selected.begin(), selected.end(),
                  [](const auto &entry) { return !entry.observed; }))
    return std::nullopt;
  return result;
}

void VulkanKvCompactor::observe(
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    int next_token_end, int committed_tokens, int ordering_token_end) {
  observe_placement(reservation, next_token_end, committed_tokens,
                    ordering_token_end, nullptr);
}

void VulkanKvCompactor::observe(
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    const std::unique_lock<std::shared_mutex> &placement, int next_token_end,
    int committed_tokens, int ordering_token_end) {
  observe_placement(reservation, next_token_end, committed_tokens,
                    ordering_token_end, &placement);
}

void VulkanKvCompactor::observe_placement(
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    int next_token_end, int committed_tokens, int ordering_token_end,
    const std::unique_lock<std::shared_mutex> *borrowed_placement) {
  if (!reservation || next_token_end < 0 || committed_tokens < -1 ||
      committed_tokens > next_token_end || ordering_token_end < -1)
    throw std::invalid_argument("invalid KV layout observation");
  std::unique_lock<std::shared_mutex> placement;
  if (borrowed_placement) {
    if (!borrowed_placement->owns_lock() ||
        borrowed_placement->mutex() != &reservation->placement_mutex_)
      throw std::invalid_argument(
          "KV layout observation requires its request placement lease");
  } else {
    placement = reservation->try_lock_placement();
    if (!placement.owns_lock())
      return;
  }
  const auto tokens_per_page = reservation->config().tokens_per_page;
  const int required_pages = std::min(
      reservation->total_pages(), next_token_end / tokens_per_page +
                                      (next_token_end % tokens_per_page != 0));
  // O(R + L) metadata for stable physical layout with R registered owners and
  // L physical layers. Geometry changes also search for duplicate layers
  // (O(L^2)) and capture the allocation ranges; fragmented owners may require
  // a compatibility page scan. No transfer or explicit
  // completion wait occurs. Capacity-owner callees retain their metadata locks.
  // Clearing idle owners can invoke their existing final-reference cleanup;
  // that destruction has no claimed wall-time bound.
  std::lock_guard lock(mutex_);
  for (auto &request : requests_)
    if (request.reservation.lock() == reservation) {
      // An active child took the retained cache. Retire any queued idle move
      // before publishing its serving horizon through this same observation.
      request.idle = false;
      request.idle_eviction = {};
      request.idle_owners.clear();
      request.idle_cpu_budget.reset();
      request.idle_funding = {};
      request.idle_publication = {};
      request.idle_retire_readers = {};
      request.idle_capacity_released = {};
      // A real serving observation makes another reader-retirement boundary
      // reachable. Re-arm deferred idle work here, never in a pause/retry loop.
      const bool idle_rearmed = std::any_of(
          requests_.begin(), requests_.end(), [](const Request &candidate) {
            return candidate.idle_eviction &&
                   candidate.idle_deferral != IdleDeferral::None;
          });
      for (auto &candidate : requests_)
        candidate.idle_deferral = IdleDeferral::None;
      pending_idle_ = std::any_of(requests_.begin(), requests_.end(),
                                  [](const Request &candidate) {
                                    return bool(candidate.idle_eviction);
                                  });
      if (idle_rearmed)
        changed_.notify_all();
      const auto ordering_tokens = std::max(
          {request.ordering_tokens, next_token_end, ordering_token_end});
      // The active-set projection and the compactor must plan from the same
      // announced ordering end. A finished decode can announce its next unit
      // here before note_planned_tokens() reaches the movement authority.
      if (ordering_tokens > reservation->planned_token_end_) {
        reservation->planned_token_end_ = ordering_tokens;
        if (reservation->active_set_)
          reservation->active_set_->placement_facts_changed();
      }
      if (request.ordering_tokens != ordering_tokens ||
          (committed_tokens >= 0 &&
           request.committed_tokens != committed_tokens)) {
        if (committed_tokens >= 0)
          request.committed_tokens = committed_tokens;
        request.ordering_tokens = ordering_tokens;
      }
      const bool changed =
          observe_locked(request, *reservation, required_pages, false);
      if (changed && !request.capacity_requested)
        request.last_capacity_target = 0;
      // Ordinary observation releases its own lease before dispatch. A
      // borrowed admission lease stays with its caller and covering Work;
      // maintenance cannot enter that history before publication retires it.
      if (placement.owns_lock())
        placement.unlock();
      // A successfully settled token is a new reader-retirement boundary.
      // Reconsider a deferred ordering demand then, even when the page count
      // and physical layout did not change at this token.
      if (!coordinator_placement_)
        request_reconciliation_locked(changed || pending_ordering_reconciliation_);
      return;
    }
}

// Publish settled activity and its page observations under the same monitor.
void VulkanKvCompactor::retain_idle(
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    int committed_tokens) {
  if (!reservation || committed_tokens < 0)
    throw std::invalid_argument("invalid idle KV observation");
  const auto tokens = reservation->config().tokens_per_page;
  std::lock_guard lock(mutex_);
  for (auto &request : requests_)
    if (request.reservation.lock() == reservation) {
      set_attention_workspace_demand_locked(request, false);
      request.idle = true;
      request.committed_tokens = committed_tokens;
      request.ordering_tokens = committed_tokens;
      request.extents.clear();
      observe_locked(
          request, *reservation,
          committed_tokens / tokens + (committed_tokens % tokens != 0), true);
      return;
    }
  throw std::logic_error("retained KV has no maintenance registration");
}

VulkanKvCompactor::IdleFundingOutcome
VulkanKvCompactor::IdleFundingRequest::try_reserve() {
  if (!destinations.empty() || !staging.empty() || dispatch || owners.empty())
    throw std::logic_error("idle funding command is consumed or has no owner");
  if (claim.withdrawn())
    return IdleFundingOutcome::Withdrawn;
  // G owner placement leases; O(sum_i L_i*(P_i+L_i)) source metadata for
  // L_i physical layers and P_i logical pages (binding copies IDs and scans
  // aliases), plus staging requirement queries and aggregate CPU credits.
  // No payload backing construction or GPU wait occurs under these locks;
  // the operation count does not imply a wall-clock bound.
  std::vector<std::unique_lock<std::shared_mutex>> placements;
  placements.reserve(owners.size());
  for (const auto &owner : owners) {
    placements.push_back(owner->try_lock_placement());
    if (!placements.back().owns_lock())
      return IdleFundingOutcome::OwnerBusy;
  }
  std::vector<VulkanKvRequestReservation::ReservedCpuDestinations> grants;
  std::vector<std::shared_ptr<VulkanKvMovementStaging>> backings;
  grants.reserve(owners.size());
  backings.reserve(owners.size());
  try {
    for (const auto &owner : owners) {
      auto next = owner->reserve_all_cpu_destinations(
          boundary, representation, budget);
      if (!next)
        return IdleFundingOutcome::CapacityRefused;
      auto backing = owner->plan_demotion_staging(boundary, *next);
      if (backing && !backing->try_reserve())
        return IdleFundingOutcome::CapacityRefused;
      grants.push_back(std::move(*next));
      backings.push_back(std::move(backing));
    }
  } catch (const VulkanAllocationCapacityExceeded &) {
    return IdleFundingOutcome::CapacityRefused;
  } catch (const std::bad_alloc &) {
    return IdleFundingOutcome::CapacityRefused;
  }
  if (claim.withdrawn())
    return IdleFundingOutcome::Withdrawn;
  destinations = std::move(grants);
  staging = std::move(backings);
  return IdleFundingOutcome::Funded;
}

void VulkanKvCompactor::schedule_idle_eviction(
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    RetainedContinuationStore::Handle handle,
    std::shared_ptr<VulkanKvCpuDestinationBudget> budget,
    IdleDestinationFunding fund,
    std::function<void(RetainedKvMaterialization &)> published,
    std::function<bool()> retire_readers) {
  schedule_idle_eviction(
      std::vector<std::shared_ptr<VulkanKvRequestReservation>>{reservation},
      std::move(handle), std::move(budget), std::move(fund), std::move(published),
      std::move(retire_readers));
}

void VulkanKvCompactor::schedule_idle_eviction(
    std::vector<std::shared_ptr<VulkanKvRequestReservation>> reservations,
    RetainedContinuationStore::Handle handle,
    std::shared_ptr<VulkanKvCpuDestinationBudget> budget,
    IdleDestinationFunding fund,
    std::function<void(RetainedKvMaterialization &)> published,
    std::function<bool()> retire_readers,
    std::shared_ptr<const std::function<void()>> capacity_released) {
  if (reservations.empty() || !reservations.front() || !handle || !budget || !fund ||
      reservations.front()->fixed_buffers() != registry_)
    throw std::invalid_argument("idle eviction has foreign owners");
  std::vector<std::weak_ptr<VulkanKvRequestReservation>> owners;
  owners.reserve(reservations.size());
  for (const auto &reservation : reservations) {
    if (!reservation || !reservation->fixed_buffers() ||
        &reservation->fixed_buffers()->maintenance_gate() !=
            &registry_->maintenance_gate())
      throw std::invalid_argument("idle eviction owners need one gate");
    owners.push_back(reservation);
  }
  std::lock_guard lock(mutex_);
  if (stopping_)
    return;
  for (auto &request : requests_)
    if (request.reservation.lock() == reservations.front() && request.idle) {
      // A failed, unpublished child returns the same history before any
      // active-unit observation cancels its older queued idle intent. Refresh
      // that exact entry's pending work; another history must never replace it.
      if (request.idle_eviction && request.idle_eviction != handle)
        throw std::logic_error("idle KV eviction has a different retained history");
      const auto paged = request.paged.lock();
      if (!paged || std::any_of(reservations.begin(), reservations.end(),
                                [&](const auto &owner) {
                                  return !paged->binds_reservation(*owner);
                                }))
        throw std::invalid_argument("idle eviction has foreign KV state");
      request.idle_deferral = IdleDeferral::None;
      if (!request.idle_eviction) {
        request.idle_eviction = std::move(handle);
        request.idle_owners = std::move(owners);
        request.idle_cpu_budget = std::move(budget);
        request.idle_funding = std::move(fund);
        request.idle_publication = std::move(published);
        request.idle_retire_readers = std::move(retire_readers);
        request.idle_capacity_released = std::move(capacity_released);
      }
      // No child executed during failed admission. The queued task's original
      // physical owners and last-execution reader cutoff remain authoritative;
      // rearm readiness, never replace that dependency with the unstarted child.
      pending_idle_ = true;
      changed_.notify_all();
      return;
    }
  throw std::logic_error("idle KV eviction has no retained observation");
}

void VulkanKvCompactor::unregister_request(
    const VulkanKvRequestReservation &reservation) {
  // The caller can free the ranges once this observation is withdrawn.
  // Let a projection that already copied it finish registry validation first.
  auto inventory = registry_->lock_compaction_source_inventory();
  std::lock_guard lock(mutex_);
  bool released_gpu_pages = false;
  std::erase_if(requests_, [&](const auto &request) {
    const auto owner = request.reservation.lock();
    if (owner && owner.get() == &reservation && request.has_gpu_layer)
      released_gpu_pages |=
          std::any_of(request.extents.begin(), request.extents.end(),
                      [](const Extent &extent) {
                        return extent.pages > 0 || extent.horizon > 0;
                      });
    if (owner && owner.get() != &reservation)
      return false;
    attention_workspace_demands_ -= request.attention_workspace_requested;
    return true;
  });
  if (released_gpu_pages && !coordinator_placement_) {
    schedule_retirement_compaction_locked();
    pending_ = true;
    changed_.notify_all();
    if (coordinator_placement_)
      registry_->maintenance_gate().notify_participants();
  }
}

void VulkanKvCompactor::schedule_retirement_compaction_locked() {
  // Retirement can leave holes even when each surviving stream is contiguous.
  // Pack those streams and reconsider CPU layers even if no GPU stream
  // survived. The retired GPU owner may have been the last one.
  bool has_cpu_candidate = false;
  for (const auto &request : requests_) {
    if (request.idle || !request.allow_automatic_demotion ||
        request.reservation.expired() || request.paged.expired())
      continue;
    has_cpu_candidate |= request.has_cpu_layer;
  }
  if (coordinator_placement_) {
    // Capacity released by idle eviction may enable a promotion. The
    // coordinator must first select a target or prove an independent
    // layout deficit. An idle eviction alone cannot close active entrances.
    if (has_cpu_candidate) {
      if (!pending_) {
        const auto source = SourceLocation::current();
        reconciliation_file_ = source.file_name();
        reconciliation_line_ = source.line();
      }
      request_reconciliation_locked(true, /*tier_target_only=*/true);
    }
    return;
  }
  pending_retirement_ |= has_cpu_candidate;
  if (pending_retirement_)
    changed_.notify_all();
}

VulkanKvCompactor::CoordinatorDemand VulkanKvCompactor::preview() {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::KvMaintenancePreview);
  std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> layers;
  bool fragmented = false;
  bool can_demote = false;
  std::vector<int> smallest_cpu_pages;
  std::vector<int> largest_gpu_pages;
  bool page_inversion = false;
  {
    std::lock_guard lock(mutex_);
    // Capacity is an explicit planner demand. A stale weak page observation
    // must not suppress it before the exclusive owner recaptures the current
    // pages under each request's placement lease.
    const bool capacity_pressure = capacity_reconciliation_pending_locked();
    if (capacity_pressure) {
      ++counters_.previews;
      return CoordinatorDemand::Capacity;
    }
    for (const auto &request : requests_) {
      auto reservation = request.reservation.lock();
      if (!reservation || request.paged.expired())
        continue;
      // The service coordinator owns active page order. Its stopped target
      // can include a full prompt horizon that this page observer has not yet
      // seen; a second local order decision can request an empty defrag loop.
      if (!coordinator_placement_ && request.allow_automatic_demotion &&
          !request.idle) {
        smallest_cpu_pages.resize(
            std::max(smallest_cpu_pages.size(),
                     request.physical_layer_residency.size()),
            std::numeric_limits<int>::max());
        largest_gpu_pages.resize(smallest_cpu_pages.size());
        for (std::size_t layer = 0;
             layer < request.physical_layer_residency.size(); ++layer) {
          if (reservation->config().is_fixed_cpu_layer(static_cast<int>(layer)))
            continue;
          if (request.committed_tokens > 0 &&
              request.physical_layer_residency[layer] ==
                  KvPageResidencyTier::Cpu)
            smallest_cpu_pages[layer] = std::min(
                smallest_cpu_pages[layer],
                ordering_page_count(*reservation, request.ordering_tokens));
          else if (request.physical_layer_residency[layer] ==
                   KvPageResidencyTier::Gpu)
            largest_gpu_pages[layer] = std::max(
                largest_gpu_pages[layer],
                ordering_page_count(*reservation, request.ordering_tokens));
        }
      }
      can_demote |= request.allow_automatic_demotion && request.has_gpu_layer;
      for (const auto &observed : request.layers)
        fragmented |= observed.fragmented;
    }
    for (std::size_t layer = 0; layer < smallest_cpu_pages.size(); ++layer)
      page_inversion |= largest_gpu_pages[layer] > smallest_cpu_pages[layer];
    if (!page_inversion)
      pending_ordering_reconciliation_ = false;
    if (!fragmented && !page_inversion)
      return CoordinatorDemand::None;
    // Most token boundaries need no movement. Materialize the complete plan
    // only after the read-only scan proves it is needed, under the same lock.
    for (const auto &request : requests_) {
      const auto reservation = request.reservation.lock();
      if (!reservation || request.paged.expired())
        continue;
      for (const auto &observed : request.layers) {
        auto layer = observed.metadata;
        const auto target = static_cast<std::size_t>(projected_horizon_pages(
            request.required_pages, request.ordering_tokens,
            request.idle ? 0 : request.decode_headroom_tokens,
            reservation->config().tokens_per_page, reservation->total_pages()));
        layer.destination_extents = layer.geometry.byte_extents(
            std::max(layer.source_reference_count(), target));
        layers.push_back(std::move(layer));
      }
    }
    ++counters_.previews;
  }
  // A complete layout may become possible after a long adaptive layer is
  // demoted. The exclusive transaction selects and settles those layers before
  // copying or reserving the surviving streams.
  const auto layer_count = layers.size();
  const bool preview_eligible =
      can_demote || registry_->compaction_layout_available(std::move(layers));
  static std::atomic<std::uint64_t> preview_occurrences{0};
  const auto preview_count =
      preview_occurrences.fetch_add(1, std::memory_order_relaxed) + 1;
  if (trace_kv_maintenance() && (preview_count & (preview_count - 1)) == 0)
    emit_diagnostic_printf(
                 "KVDF preview: count=%llu fragmented=%d page_inversion=%d "
                 "largest_gpu_pages=%d smallest_cpu_pages=%d "
                 "demotion_eligible=%d layers=%zu preview_eligible=%d\n",
                 static_cast<unsigned long long>(preview_count), fragmented,
                 page_inversion,
                 largest_gpu_pages.empty()
                     ? 0
                     : *std::max_element(largest_gpu_pages.begin(),
                                         largest_gpu_pages.end()),
                 smallest_cpu_pages.empty() ||
                         *std::min_element(smallest_cpu_pages.begin(),
                                           smallest_cpu_pages.end()) ==
                             std::numeric_limits<int>::max()
                     ? -1
                     : *std::min_element(smallest_cpu_pages.begin(),
                                         smallest_cpu_pages.end()),
                 can_demote, layer_count, preview_eligible);
  return preview_eligible ? CoordinatorDemand::Layout : CoordinatorDemand::None;
}

void VulkanKvCompactor::idle_preparer_main() noexcept {
  try {
    for (;;) {
      struct IdleTask {
        // Destroy this last: Close must outlive the dequeued task's physical
        // reservation and page owners, including its pre-claim gate wait.
        RetainedContinuationStore::MaintenanceTaskLease drain;
        // Cover final physical teardown even after release/Close withdraws the
        // retained claim. Shared Work excludes defrag, not unrelated serving.
        QuiescentServiceGate::Work work;
        std::vector<std::shared_ptr<VulkanKvRequestReservation>> reservations;
        std::shared_ptr<RequestPagedKvState> paged;
        std::shared_ptr<VulkanKvCpuDestinationBudget> budget;
        IdleDestinationFunding funding;
        RetainedContinuationStore::Handle handle;
        KvPhysicalRepresentation representation;
        std::function<void(RetainedKvMaterialization &)> publication;
        std::function<bool()> retire_readers;
        std::shared_ptr<const std::function<void()>> capacity_released;
      };
      std::optional<IdleTask> idle;
      {
        std::unique_lock lock(mutex_);
        const auto ready = [&] {
          return stopping_ || (pending_idle_ && !automatic_hold_);
        };
        const bool deferred_idle =
            !automatic_hold_ &&
            std::any_of(
                requests_.begin(), requests_.end(), [](const Request &request) {
                  return request.idle_eviction &&
                         request.idle_deferral == IdleDeferral::OwnerBusy;
                });
        if (deferred_idle) {
          const bool held_retry = idle_retry_hold_;
          if (held_retry) {
            idle_retry_active_ = true;
            changed_.notify_all();
            changed_.wait(lock, [&] { return !idle_retry_hold_ || stopping_; });
          }
          if (!changed_.wait_for(lock, std::chrono::milliseconds(100), ready)) {
            for (auto &request : requests_)
              if (request.idle_deferral == IdleDeferral::OwnerBusy)
                request.idle_deferral = IdleDeferral::None;
            pending_idle_ = std::any_of(
                requests_.begin(), requests_.end(), [](const Request &request) {
                  return request.idle_eviction &&
                         request.idle_deferral == IdleDeferral::None;
                });
          }
          if (held_retry) {
            idle_retry_active_ = false;
            changed_.notify_all();
          }
        } else {
          changed_.wait(lock, ready);
        }
        // A timed retry may outlive its deferred idle owner. Recheck the
        // authoritative predicate before taking any task: coordinator-only
        // placement must never become worker work through this timeout.
        if (!ready())
          continue;
        if (stopping_)
          return;
        if (pending_idle_ && !automatic_hold_) {
          for (auto &request : requests_) {
            if (!request.idle_eviction ||
                request.idle_deferral != IdleDeferral::None)
              continue;
            // O(1) gate admission under the task mutex; no callback or wait.
            // Acquire before locking weak page owners so their eventual last
            // release cannot race another registry's stopped inventory.
            auto work = registry_->maintenance_gate().try_enter();
            if (!work) {
              request.idle_deferral = IdleDeferral::OwnerBusy;
              continue;
            }
            auto drain = RetainedContinuationStore::try_maintenance_task_handle(
                request.idle_eviction);
            auto paged = drain ? request.paged.lock() : nullptr;
            std::vector<std::shared_ptr<VulkanKvRequestReservation>> owners;
            if (paged) {
              owners.reserve(request.idle_owners.size());
              for (const auto &weak : request.idle_owners) {
                auto owner = weak.lock();
                if (!owner) {
                  owners.clear();
                  break;
                }
                owners.push_back(std::move(owner));
              }
            }
            if (!owners.empty())
              idle.emplace(IdleTask{
                  std::move(drain), std::move(*work), std::move(owners),
                  std::move(paged), std::move(request.idle_cpu_budget),
                  std::move(request.idle_funding),
                  std::move(request.idle_eviction), request.representation,
                  std::move(request.idle_publication),
                  std::move(request.idle_retire_readers),
                  std::move(request.idle_capacity_released)});
            request.idle_eviction = {};
            request.idle_owners.clear();
            request.idle_cpu_budget.reset();
            request.idle_funding = {};
            request.idle_publication = {};
            request.idle_retire_readers = {};
            request.idle_capacity_released = {};
            if (idle)
              break;
          }
          pending_idle_ = std::any_of(
              requests_.begin(), requests_.end(), [](const Request &request) {
                return bool(request.idle_eviction) &&
                       request.idle_deferral == IdleDeferral::None;
              });
          // Failed target/gate acquisition selected no task. Do not turn this
          // idle retry into an unrequested automatic compaction attempt.
          if (!idle)
            continue;
        }
        running_ = true;
      }
      if (idle) {
        {
          std::unique_lock lock(mutex_);
          if (idle_preclaim_hold_) {
            idle_preclaim_active_ = true;
            changed_.notify_all();
            changed_.wait(lock,
                          [&] { return !idle_preclaim_hold_ || stopping_; });
            idle_preclaim_active_ = false;
            changed_.notify_all();
          }
        }
        const auto stopping = [&] {
          std::lock_guard lock(mutex_);
          return stopping_;
        };
        const auto idle_started = std::chrono::steady_clock::now();
        const auto idle_request_id =
            idle->reservations.front()->config().request.value;
        bool retry = false;
        bool any_moved = false;
        std::function<void()> settle_placement;
        {
          auto claim =
              RetainedContinuationStore::try_maintenance_handle(idle->handle);
          if (claim.status == RetainedContinuationStore::Status::Ready &&
              claim.claim.materialization() &&
              claim.claim.materialization()->processed_tokens() ==
                  static_cast<std::size_t>(idle->paged->committed_tokens())) {
            {
              std::unique_lock lock(mutex_);
              if (idle_claim_hold_) {
                idle_claim_active_ = true;
                changed_.notify_all();
                changed_.wait(lock,
                              [&] { return !idle_claim_hold_ || stopping_; });
                idle_claim_active_ = false;
                changed_.notify_all();
              }
            }
            const bool readers_retired =
                !idle->retire_readers || idle->retire_readers();
            std::vector<std::unique_lock<std::shared_mutex>> placements;
            placements.reserve(idle->reservations.size());
            for (const auto &reservation : idle->reservations) {
              placements.push_back(reservation->try_lock_placement());
              if (!placements.back().owns_lock())
                break;
            }
            auto boundary = readers_retired
                                ? idle->paged->try_borrow_placement()
                                : RequestPagedKvState::PlacementBoundary{};
            if (boundary && placements.size() == idle->reservations.size() &&
                std::all_of(
                    placements.begin(), placements.end(),
                    [](const auto &lock) { return lock.owns_lock(); })) {
              // The preparer retains the semantic boundary, not thread-bound
              // placement locks, across the coordinator's funding ACK.
              placements.clear();
              using Destinations = std::vector<
                  VulkanKvRequestReservation::PreallocatedDemotionDestination>;
              std::vector<Destinations> prepared(idle->reservations.size());
              std::vector<std::size_t> moved(idle->reservations.size());
              std::vector<std::size_t> cancellation_checks(idle->reservations.size());
              std::optional<std::size_t> submission_hook_owner;
              std::map<std::uint64_t, std::vector<std::size_t>> jobs;
              for (std::size_t index = 0; index < idle->reservations.size(); ++index)
                jobs[idle->reservations[index]->runtime()->runtime_identity()]
                    .push_back(index);
              const auto job_count = checked::try_narrow<std::ptrdiff_t>(jobs.size());
              if (!job_count || !job_count.value())
                process_fatal_invariant("idle eviction has invalid device jobs");
              std::latch completed(job_count.value());
              std::vector<std::exception_ptr> failures(jobs.size());
              IdleFundingRequest funding{idle->reservations, boundary,
                  idle->representation, *idle->budget, claim.claim,
                  {}, {}, {}, {}, {}};
              funding.device_tasks.reserve(jobs.size());
              std::size_t job_index = 0;
              for (auto &[runtime, indices] : jobs) {
                const auto failure_index = job_index++;
                funding.device_tasks.emplace_back(
                    [&, indices = std::move(indices), failure_index] {
                      try {
                        CpuAsyncExecutionRuntime::blocking_wait_current(
                            [] { return false; }, [&] {
                          for (const auto index : indices) {
                            const auto cancelled = [&] {
                              // Hold at one real owner's post-submit check.
                              // Another GPU's pre-copy check is not this event.
                              if (++cancellation_checks[index] == 2 &&
                                  submission_hook_owner == index) {
                                std::unique_lock lock(mutex_);
                                if (idle_submission_hold_) {
                                  idle_submission_active_ = true;
                                  changed_.notify_all();
                                  changed_.wait(lock, [&] {
                                    return !idle_submission_hold_ || stopping_;
                                  });
                                  idle_submission_active_ = false;
                                  changed_.notify_all();
                                }
                              }
                              return claim.claim.withdrawn() || stopping();
                            };
                            auto &reservation = idle->reservations[index];
                            moved[index] =
                                reservation->demote_gpu_layers_with_destinations(
                                    boundary, idle->representation,
                                    std::move(prepared[index]), idle->work,
                                    cancelled,
                                    [&](int layer, SettledVulkanKvLayerMovement settled) {
                                      if (cancelled())
                                        return false;
                                      // One layer's provider switch followed by
                                      // O(L*(P+L)) observation refresh for this
                                      // owner's L layers/P pages; no fence wait.
                                      auto placement = reservation->lock_placement();
                                      auto inventory = reservation->fixed_buffers()
                                                           ->lock_compaction_source_inventory();
                                      reservation->publish_layer_demotion(
                                          boundary, layer, std::move(settled), true);
                                      reservation->fixed_buffers()->compactor()
                                          ->refresh_placement(
                                              *reservation, KvPageResidencyTier::Cpu);
                                      return true;
                                    }, funding.staging[index].get());
                            if (claim.claim.withdrawn() || stopping())
                              break;
                          }
                        });
                      } catch (...) {
                        failures[failure_index] = std::current_exception();
                      }
                      completed.count_down();
                    });
              }
              bool ready = false;
              auto outcome = IdleFundingOutcome::CapacityRefused;
              try {
                outcome = idle->funding(funding);
                settle_placement = std::move(funding.settle_placement);
                retry = outcome == IdleFundingOutcome::OwnerBusy;
                ready = outcome == IdleFundingOutcome::Funded &&
                        !claim.claim.withdrawn() && !stopping();
                if (ready) {
                  if (funding.destinations.size() != idle->reservations.size() ||
                      funding.staging.size() != idle->reservations.size() ||
                      !funding.dispatch)
                    process_fatal_invariant("idle eviction has incomplete grants");
                  // All credits and callbacks exist already. Construct every
                  // backing on this preparer before publishing any copy job.
                  for (auto &staging : funding.staging)
                    if (staging)
                      staging->materialize_bulk();
                  for (std::size_t index = 0; index < prepared.size(); ++index)
                    prepared[index] = idle->reservations[index]
                        ->materialize_cpu_destinations(
                            boundary, std::move(funding.destinations[index]));
                  for (std::size_t index = 0; index < prepared.size(); ++index)
                    if (!prepared[index].empty()) {
                      submission_hook_owner = index;
                      break;
                    }
                }
              } catch (const std::bad_alloc &) {
                ready = false;
              } catch (const VulkanAllocationCapacityExceeded &) {
                ready = false;
              }
              if (!ready)
                prepared.clear();
              if (trace_kv_maintenance())
                emit_diagnostic_printf(
                    "KVDF idle_maintenance: phase=destinations "
                    "request_id=%llu ready=%d funding_outcome=%u elapsed_us=%llu\n",
                    static_cast<unsigned long long>(idle_request_id), ready,
                    static_cast<unsigned>(outcome),
                    static_cast<unsigned long long>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - idle_started)
                            .count()));
              if (ready) {
                funding.dispatch();
                CpuAsyncExecutionRuntime::blocking_wait_current(
                    [&] { return completed.try_wait(); },
                    [&] { completed.wait(); });
                for (const auto &failure : failures)
                  if (failure)
                    std::rethrow_exception(failure);
                any_moved = std::any_of(moved.begin(), moved.end(),
                    [](const auto count) { return count != 0; });
              }
              if (idle->publication)
                idle->publication(*claim.claim.materialization());
              if (any_moved) {
                std::lock_guard lock(mutex_);
                schedule_retirement_compaction_locked();
              }
            } else {
              retry = true;
            }
          }
        }
        if (retry) {
          // Optional idle work cannot monopolize the single maintenance
          // worker while active work or reader retirement is outstanding.
          // Recheck on later observations or the bounded timer; admission
          // relief can run first in the meantime.
          std::lock_guard lock(mutex_);
          for (auto &request : requests_)
            if (request.idle && !request.idle_eviction &&
                request.reservation.lock() == idle->reservations.front()) {
              request.idle_eviction = std::move(idle->handle);
              request.idle_cpu_budget = std::move(idle->budget);
              request.idle_funding = std::move(idle->funding);
              request.idle_publication = std::move(idle->publication);
              request.idle_retire_readers = std::move(idle->retire_readers);
              request.idle_capacity_released = std::move(idle->capacity_released);
              for (const auto &owner : idle->reservations)
                request.idle_owners.push_back(owner);
              request.idle_deferral = IdleDeferral::OwnerBusy;
              break;
            }
        } else if (trace_kv_maintenance()) {
          emit_diagnostic_printf(
              "KVDF idle_maintenance: phase=finished request_id=%llu "
              "elapsed_us=%llu\n",
              static_cast<unsigned long long>(idle_request_id),
              static_cast<unsigned long long>(
                  std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - idle_started)
                      .count()));
        }
        // A withdrawn history can leave this dequeued task as the last
        // physical owner. Retire its pages and active-set revision before
        // releasing its covering Work, so a stopped inventory cannot race
        // teardown from the preceding idle move. Close's drain lease is last.
        auto notify_capacity = std::move(idle->capacity_released);
        // A settlement can wake the owning service. Keep its task-drain
        // lease alive through that wake, after dropping physical owners.
        auto drain = std::move(idle->drain);
        idle.reset();
        if (settle_placement)
          settle_placement();
        // The provider ranges, retained charge and task owners are settled
        // before waking a host that may immediately attempt another admission.
        if (any_moved && notify_capacity)
          (*notify_capacity)();
      }
      // Claim settlement alone is earlier than destruction of the worker's
      // copied strong owners. Release them before publishing idle/drain.
      idle.reset();
      {
        std::lock_guard lock(mutex_);
        running_ = false;
        changed_.notify_all();
      }
    }
  } catch (...) {
    process_fatal_current_exception("retained idle KV preparer", {});
  }
}

void VulkanKvCompactor::register_request(
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    const std::shared_ptr<RequestPagedKvState> &paged,
    KvPhysicalRepresentation representation,
    std::size_t decode_headroom_tokens, bool allow_automatic_demotion) {
  register_request(reservation, paged, representation, decode_headroom_tokens,
                   allow_automatic_demotion, {});
}

void VulkanKvCompactor::register_request(
    const std::shared_ptr<VulkanKvRequestReservation> &reservation,
    const std::shared_ptr<RequestPagedKvState> &paged,
    KvPhysicalRepresentation representation,
    std::size_t decode_headroom_tokens, bool allow_automatic_demotion,
    std::shared_ptr<const KvLayerPlacementStrategy> placement_strategy) {
  if (!reservation || !paged || reservation->fixed_buffers() != registry_ ||
      !paged->binds_reservation(*reservation))
    throw std::invalid_argument("KV compactor registration has foreign owners");
  std::lock_guard lock(mutex_);
  std::erase_if(requests_, [&](const auto &request) {
    if (!request.reservation.expired() && !request.paged.expired())
      return false;
    attention_workspace_demands_ -= request.attention_workspace_requested;
    return true;
  });
  for (const auto &request : requests_)
    if (request.reservation.lock() == reservation)
      throw std::logic_error("duplicate KV compactor registration");
  Request request{};
  request.reservation = reservation;
  request.paged = paged;
  // A concurrent discard can reset storage_ even while the reservation lives.
  // Capture the stable identity before publishing the request to readers.
  request.allocation_family = reservation->storage_->allocation_accounting();
  request.logical_request = reservation->config().request;
  request.committed_observation = reservation->committed_observation();
  request.representation = representation;
  request.decode_headroom_tokens = decode_headroom_tokens;
  request.allow_automatic_demotion = allow_automatic_demotion;
  request.placement_strategy = std::move(placement_strategy);
  requests_.push_back(std::move(request));
}

VulkanKvCompactor::Result
VulkanKvCompactor::compact(const std::function<bool()> &cancelled) {
  return compact_impl(cancelled, false, "explicit");
}

VulkanKvCompactor::Result VulkanKvCompactor::compact_for_admission() {
  return compact_impl({}, true, "admission");
}

bool VulkanKvCompactor::PlacementGroup::protects(
    const RequestPagedKvState *history) const noexcept {
  return std::ranges::find(protected_histories_, history) != protected_histories_.end();
}

bool VulkanKvCompactor::PlacementGroup::retains_idle_sources() const noexcept {
  // Coordinator-owned snapshots; no registry locks or mutable peer reads.
  for (const auto &[_, inventory] : inventories_)
    if (std::ranges::any_of(inventory.owners, [](const auto &owner) { return owner.idle; }))
      return true;
  return false;
}

VulkanKvCompactor::PlacementInventory VulkanKvCompactor::capture_placement_inventory(
    const VulkanKvPlacementActiveSet *scope, const PlacementGroup *group) const {
  PlacementInventory inventory;
  inventory.scope = scope;
  // Keep even excluded owners alive until the inventory mutex is released.
  std::vector<std::pair<std::shared_ptr<VulkanKvRequestReservation>,
                        std::shared_ptr<RequestPagedKvState>>> excluded;
  std::lock_guard lock(mutex_);
  for (const auto &request : requests_) {
    auto reservation = request.reservation.lock();
    auto paged = request.paged.lock();
    const bool protected_history = group && paged && group->protects(paged.get());
    const bool foreign = scope && reservation && reservation->active_set_.get() != scope;
    if (protected_history && reservation) {
      inventory.protected_workspaces.push_back(request.allocation_family);
      inventory.protected_capacity_requested |= !foreign && !paged->discarded() && request.capacity_requested;
    }
    if (!reservation || !paged || protected_history || foreign || paged->discarded()) {
      excluded.emplace_back(std::move(reservation), std::move(paged));
      continue;
    }
    inventory.capacity_pressure |= request.capacity_requested;
    inventory.owners.push_back({std::move(reservation), std::move(paged), request.representation,
                                request.required_pages, request.idle ? 0 : request.decode_headroom_tokens,
                                request.allow_automatic_demotion, request.placement_strategy,
                                request.idle, request.ordering_tokens});
  }
  return inventory;
}

bool VulkanKvCompactor::borrow_stopped_placements(
    const QuiescentServiceGate::Exclusive &exclusive,
    PlacementGroup &group,
    const VulkanKvPlacementActiveSet *source_scope) {
  if (!group.exclusive_ &&
      group.planning_gate_ == &registry_->maintenance_gate() &&
      exclusive.binds(registry_->maintenance_gate()))
    group.exclusive_ = &exclusive;
  if (group.exclusive_ != &exclusive ||
      !exclusive.binds(registry_->maintenance_gate()))
    throw std::invalid_argument(
        "stopped placement group has another authority");
  return borrow_placements(group, source_scope);
}

bool VulkanKvCompactor::borrow_placements_before_pause(
    const QuiescentServiceGate::Work &work, PlacementGroup &group,
    const VulkanKvPlacementActiveSet *source_scope, bool *idle_reader_busy) {
  if (group.exclusive_ || !work.binds(registry_->maintenance_gate()) ||
      (group.planning_gate_ &&
       group.planning_gate_ != &registry_->maintenance_gate()))
    throw std::invalid_argument("KV placement plan has another work authority");
  group.planning_gate_ = &registry_->maintenance_gate();
  return borrow_placements(group, source_scope, idle_reader_busy);
}

bool VulkanKvCompactor::borrow_placements(
    PlacementGroup &group,
    const VulkanKvPlacementActiveSet *source_scope, bool *idle_reader_busy) {
  if (idle_reader_busy)
    *idle_reader_busy = false;
  if (const auto found = group.inventories_.find(this);
      found != group.inventories_.end()) {
    if (!group.planning_gate_)
      throw std::logic_error("stopped device inventory borrowed twice");
    if (found->second.scope != source_scope)
      throw std::invalid_argument("KV placement inventory changed its scope");
    return true;
  }
  auto inventory = capture_placement_inventory(source_scope, &group);
  if (inventory.protected_capacity_requested)
    return false;
  for (const auto &owner : inventory.owners) {
    const auto &history = owner.paged;
    if (group.histories_.contains(history.get()))
      continue;
    auto boundary = history->try_borrow_placement();
    if (!boundary) {
      if (idle_reader_busy)
        *idle_reader_busy = owner.idle;
      return false;
    }
    const auto *key = history.get();
    group.histories_.emplace(
        key, std::pair{history, std::move(boundary)});
  }
  if (!group.inventories_.try_emplace(this, std::move(inventory)).second)
    throw std::logic_error("stopped device inventory borrowed twice");
  return true;
}

VulkanKvCompactor::Result VulkanKvCompactor::compact_stopped(
    const QuiescentServiceGate::Exclusive &exclusive,
    std::span<const KvPhysicalPlacementDecision> target, bool reserve_headroom,
    PreparedStoppedDestinations *prepared_destinations,
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement>
        workspaces,
    const std::function<void()> &on_movement_prepared,
    const PlacementGroup *group,
    VulkanKvMovementStaging *prepared_staging,
    PreparedStoppedLayout *prepared_layout,
    const VulkanKvPlacementActiveSet *source_scope,
    std::span<const VulkanKvCompactionDemand> future_destinations) {
  if (!exclusive.binds(registry_->maintenance_gate()) ||
      (group && group->exclusive_ != &exclusive))
    throw std::invalid_argument(
        "KV compaction requires this registry's exclusive gate");
  if (prepared_layout &&
      (prepared_layout->owner_ != this ||
       (prepared_layout->exclusive_ &&
        (prepared_layout->exclusive_ != &exclusive ||
         prepared_layout->placement_group_ != group)) ||
       prepared_layout->source_scope_ != source_scope ||
       prepared_layout->needs_host_preparation_ ||
       (!prepared_layout->layout_ && !prepared_layout->funded_movement_) ||
       prepared_layout->reserve_headroom_ != reserve_headroom ||
       !std::equal(target.begin(), target.end(),
                   prepared_layout->target_.begin(),
                   prepared_layout->target_.end()) ||
       !std::equal(workspaces.begin(), workspaces.end(),
                   prepared_layout->workspaces_.begin(),
                   prepared_layout->workspaces_.end()) ||
       !std::equal(future_destinations.begin(), future_destinations.end(),
                   prepared_layout->future_destinations_.begin(),
                   prepared_layout->future_destinations_.end())))
    throw std::invalid_argument("stopped KV prepared layout input changed or consumed");
  return compact_impl({}, false, "coordinator", &exclusive, target, false,
                      reserve_headroom, prepared_destinations, workspaces,
                      on_movement_prepared, group, prepared_staging, nullptr,
                      nullptr, prepared_layout, source_scope,
                      future_destinations, nullptr, {},
                      prepared_layout ? prepared_layout->required_horizon_
                                      : std::nullopt);
}

VulkanKvCompactor::Result VulkanKvCompactor::preflight_stopped(
    const QuiescentServiceGate::Exclusive &exclusive,
    std::span<const KvPhysicalPlacementDecision> target, bool reserve_headroom,
    PreparedStoppedDestinations *prepared_destinations,
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement>
        workspaces,
    const PlacementGroup *group,
    std::shared_ptr<VulkanKvMovementStaging> *prepared_staging,
    std::unique_ptr<PreparedStoppedLayout> *prepared_layout,
    const VulkanKvPlacementActiveSet *source_scope,
    std::span<const VulkanKvCompactionDemand> future_destinations,
    const std::shared_ptr<VulkanKvMovementStaging> &idle_transfer_staging,
    std::optional<StoppedKvHorizon> required_horizon) {
  if (!exclusive.binds(registry_->maintenance_gate()) ||
      (group && group->exclusive_ != &exclusive))
    throw std::invalid_argument(
        "KV compaction preflight requires this registry's exclusive gate");
  if (prepared_layout)
    prepared_layout->reset();
  if (prepared_destinations)
    prepared_destinations->clear();
  if (prepared_staging)
    prepared_staging->reset();
  // The stopped boundary excludes new claims, but final workspace readers
  // can retire during projection. Preserve the earlier occupancy so a later
  // zero count cannot reclassify transient pressure as an impossible layout.
  // This O(1) metadata snapshot releases its registry lock before projection.
  const auto workspace_bytes = registry_->workspace_usage().current_bytes;
  auto result = compact_impl(
      {}, false, "preflight", &exclusive, target, true, reserve_headroom,
      prepared_destinations, workspaces, {}, group, nullptr, prepared_staging,
      prepared_layout, nullptr, source_scope, future_destinations, nullptr,
      idle_transfer_staging, required_horizon);
  result.workspace_bytes_at_preflight_start = workspace_bytes;
  return result;
}

bool VulkanKvCompactor::PreparedStoppedLayout::matches(
    std::span<const KvPhysicalPlacementDecision> target, bool headroom,
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspaces,
    std::span<const VulkanKvCompactionDemand> future,
    std::optional<StoppedKvHorizon> horizon) const {
  return (layout_ || funded_movement_) && reserve_headroom_ == headroom &&
         required_horizon_ == horizon &&
         std::ranges::equal(target, target_) &&
         std::ranges::equal(workspaces, workspaces_) &&
         std::ranges::equal(future, future_destinations_);
}

VulkanKvCompactor::Result VulkanKvCompactor::plan_stopped_geometry(
    const QuiescentServiceGate::Exclusive &exclusive,
    std::span<const KvPhysicalPlacementDecision> target, bool reserve_headroom,
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspaces,
    const PlacementGroup *group, std::unique_ptr<PreparedStoppedLayout> &layout,
    const VulkanKvPlacementActiveSet *source_scope,
    std::span<const VulkanKvCompactionDemand> future_destinations,
    std::optional<StoppedKvHorizon> horizon) {
  if (!exclusive.binds(registry_->maintenance_gate()) ||
      (group && group->exclusive_ != &exclusive))
    process_fatal_invariant("stopped KV geometry requires this registry's exclusive gate");
  layout.reset();
  const auto workspace_bytes = registry_->workspace_usage().current_bytes;
  auto result = compact_impl(
      {}, false, "stopped_geometry", &exclusive, target, true, reserve_headroom,
      nullptr, workspaces, {}, group, nullptr, nullptr, &layout, nullptr,
      source_scope, future_destinations, nullptr, {}, horizon, nullptr, nullptr,
      /*geometry_only=*/true);
  result.workspace_bytes_at_preflight_start = workspace_bytes;
  return result;
}

VulkanKvCompactor::Result VulkanKvCompactor::fund_stopped_geometry(
    const QuiescentServiceGate::Exclusive &exclusive, const PlacementGroup &group,
    PreparedStoppedLayout &layout, PreparedStoppedDestinations &destinations,
    std::shared_ptr<VulkanKvMovementStaging> &staging,
    const std::shared_ptr<VulkanKvMovementStaging> &idle_transfer_staging) {
  if (!exclusive.binds(registry_->maintenance_gate()) ||
      group.exclusive_ != &exclusive || layout.exclusive_ != &exclusive ||
      layout.owner_ != this || !layout.needs_host_preparation_ ||
      !layout.layout_ || layout.funded_movement_ ||
      (layout.placement_group_ && layout.placement_group_ != &group))
    process_fatal_invariant("stopped KV funding requires its resolved geometry");
  layout.placement_group_ = &group;
  auto result = compact_impl(
      {}, false, "stopped_funding", &exclusive, layout.target_, true,
      layout.reserve_headroom_, &destinations, layout.workspaces_, {},
      &group, nullptr, &staging, nullptr, &layout, layout.source_scope_,
      layout.future_destinations_, nullptr, idle_transfer_staging,
      layout.required_horizon_);
  if (result.outcome == Outcome::Contiguous)
    layout.needs_host_preparation_ = false;
  return result;
}

VulkanKvCompactor::Result VulkanKvCompactor::preflight_before_pause(
    const QuiescentServiceGate::Work &work,
    std::span<const KvPhysicalPlacementDecision> target, bool reserve_headroom,
    PreparedStoppedDestinations *prepared_destinations,
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement> workspaces,
    std::shared_ptr<VulkanKvMovementStaging> *prepared_staging,
    std::unique_ptr<PreparedStoppedLayout> &prepared_layout,
    const VulkanKvPlacementActiveSet *source_scope,
    std::span<const VulkanKvCompactionDemand> future_destinations,
    std::optional<StoppedKvHorizon> required_horizon,
    const PlacementGroup *group,
    const VulkanKvFixedBufferRegistry::CutoffLayout *cutoff) {
  if (!work.binds(registry_->maintenance_gate()))
    throw std::invalid_argument("KV layout preflight requires this registry's work right");
  if (group && (group->exclusive_ ||
                group->planning_gate_ != &registry_->maintenance_gate()))
    throw std::invalid_argument("KV layout preflight has another placement group");
  prepared_layout.reset();
  if (prepared_destinations)
    prepared_destinations->clear();
  if (prepared_staging)
    prepared_staging->reset();
  return compact_impl({}, false, "preflight_before_pause", nullptr, target, true,
                      reserve_headroom, prepared_destinations, workspaces, {},
                      group, nullptr, prepared_staging, &prepared_layout,
                      nullptr, source_scope, future_destinations, nullptr, {},
                      required_horizon, &work, cutoff);
}

bool VulkanKvCompactor::prepared_inventory_current(
    const QuiescentServiceGate::Exclusive &exclusive,
    const PreparedStoppedLayout &layout, const PlacementGroup &group) const {
  if (!exclusive.binds(registry_->maintenance_gate()) || layout.owner_ != this ||
      group.exclusive_ != &exclusive)
    throw std::invalid_argument("KV inventory validation needs its registry authority");
  const auto device = group.inventories_.find(this);
  if (device == group.inventories_.end() || device->second.scope != layout.source_scope_)
    return false;
  auto expected = layout.sources_.begin();
  for (const auto &owner : device->second.owners) {
    if (expected == layout.sources_.end() || expected->reservation != owner.reservation ||
        expected->paged != owner.paged || expected->idle != owner.idle ||
        expected->required_pages != owner.required_pages ||
        expected->ordering_tokens != owner.ordering_tokens ||
        expected->committed_tokens != owner.paged->committed_tokens() ||
        expected->placement_generation != owner.paged->placement_generation() ||
        expected->decode_headroom_tokens != owner.decode_headroom_tokens)
      return false;
    ++expected;
  }
  return expected == layout.sources_.end();
}

std::vector<std::shared_ptr<TensorStorage>>
VulkanKvCompactor::prepare_stopped_workspace_views(
    const QuiescentServiceGate::Exclusive &exclusive,
    PreparedStoppedLayout &layout, std::size_t count,
    std::span<VulkanKvFixedBufferRegistry::WorkspaceLease> attention) {
  if (layout.owner_ != this || !layout.funded_movement_)
    throw std::logic_error("stopped workspace views have no reserved owner");
  return layout.funded_movement_->prepare_stable_workspace_views(exclusive, count, attention);
}

std::optional<VulkanKvCompactor::StoppedLayoutProjection>
VulkanKvCompactor::capture_stopped_layout_projection(
    const QuiescentServiceGate::Exclusive &exclusive,
    const VulkanKvPlacementActiveSet *source_scope) {
  if (!exclusive.binds(registry_->maintenance_gate()))
    throw std::invalid_argument("stopped layout projection needs its registry gate");
  std::optional<StoppedLayoutProjection> projection;
  (void)compact_impl({}, false, "layout_projection", &exclusive, {},
                    true, false, nullptr, {}, {}, nullptr, nullptr,
                    nullptr, nullptr, nullptr, source_scope, {}, &projection);
  return projection;
}

VulkanKvCompactor::Result VulkanKvCompactor::compact_impl(
    const std::function<bool()> &cancelled, bool require_drained,
    const char *trigger, const QuiescentServiceGate::Exclusive *stopped,
    std::span<const KvPhysicalPlacementDecision> target, bool preflight_only,
    bool reserve_headroom, PreparedStoppedDestinations *prepared_destinations,
    std::span<const VulkanKvFixedBufferRegistry::WorkspaceRequirement>
        workspaces,
    const std::function<void()> &on_movement_prepared,
    const PlacementGroup *group,
    VulkanKvMovementStaging *prepared_staging,
    std::shared_ptr<VulkanKvMovementStaging> *staging_output,
    std::unique_ptr<PreparedStoppedLayout> *layout_output,
    PreparedStoppedLayout *prepared_layout,
    const VulkanKvPlacementActiveSet *source_scope,
    std::span<const VulkanKvCompactionDemand> future_destinations,
    std::optional<StoppedLayoutProjection> *projection_output,
    const std::shared_ptr<VulkanKvMovementStaging> &idle_transfer_staging,
    std::optional<StoppedKvHorizon> required_horizon,
    const QuiescentServiceGate::Work *planning_work,
    const VulkanKvFixedBufferRegistry::CutoffLayout *cutoff, bool geometry_only) {
  if (required_horizon &&
      ((!stopped && !planning_work) || !required_horizon->owner ||
       required_horizon->token_end <= 0))
    throw std::invalid_argument("KV compaction requires an exact stopped horizon");
  // A future producer supplies empty storage only. Published GPU payload needs
  // its normal source boundary and compaction-publication authority instead.
  for (const auto &future : future_destinations)
    if (!future.storage || future.storage->fixed_buffers() != registry_ ||
        future.storage->page_count() != 0)
      throw std::invalid_argument(
          "future KV destination is foreign or already published");
  const bool scoped_layout = group && !group->protected_histories_.empty();
  const bool scoped_promotion = scoped_layout && !target.empty();
  if (scoped_promotion && !preflight_only && !prepared_layout)
    throw std::invalid_argument("scoped GPU return requires a funded layout");
  const bool joint_target =
      planning_work || scoped_layout || !target.empty() || !future_destinations.empty() ||
      required_horizon.has_value();
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  Result result;
  auto *staging =
      prepared_staging ? prepared_staging : maintenance_staging_.get();
  // Price the same whole-layer payload the movement owner will prepare.
  // Its protected window is only one possible backing; a larger layer uses
  // the canonical temporary host allocation, not that window's smaller cap.
  const auto staging_capacity = [&](const auto &required) {
    return staging
               ? staging->allocation_requirement(required.staging_payload_bytes)
                     .bytes
               : required.staging_allocation_bytes;
  };
  const auto run = [&]() -> Outcome {
    const auto busy = [&](const char *reason) {
      static std::atomic<std::uint64_t> occurrences{0};
      const auto count =
          occurrences.fetch_add(1, std::memory_order_relaxed) + 1;
      if (trace_kv_maintenance() && (count & (count - 1)) == 0)
        emit_diagnostic_printf(
                     "KVDF maintenance_busy: trigger=%s reason=%s count=%llu\n",
                     trigger, reason, static_cast<unsigned long long>(count));
      return Outcome::Busy;
    };
    std::optional<QuiescentServiceGate::Pause> pause;
    std::optional<QuiescentServiceGate::Exclusive> owned_exclusive;
    const auto *exclusive = stopped;
    if (!exclusive && !planning_work) {
      auto &gate = registry_->maintenance_gate();
      if (auto acquired = gate.try_pause())
        pause.emplace(std::move(*acquired));
      if (pause && require_drained && !pause->drained())
        pause.reset();
      if (!pause)
        return busy("pause_unavailable");
      if (trace_kv_maintenance())
        emit_diagnostic_printf(
                     "KVDF compaction_pause: phase=acquired trigger=%s "
                     "drained=%d\n",
                     trigger, pause->drained());
      if (auto acquired = pause->wait_exclusive_or_deferred())
        owned_exclusive.emplace(std::move(*acquired));
      if (!owned_exclusive)
        return busy("exclusive_deferred");
      exclusive = &*owned_exclusive;
    }
    if (cancelled && cancelled())
      return Outcome::Cancelled;
    struct Borrow : PlacementOwner {
      int immediate_pages = 0;
      std::unique_lock<std::shared_mutex> placement;
      RequestPagedKvState::PlacementBoundary owned_boundary;
      const RequestPagedKvState::PlacementBoundary *shared_boundary = nullptr;
      const RequestPagedKvState::PlacementBoundary &boundary() const {
        return shared_boundary ? *shared_boundary : owned_boundary;
      }
    };
    // Borrow owners retire before exclusive and Pause, even on preparation
    // failure. Never hold the inventory monitor while draining or copying.
    PlacementInventory live;
    const PlacementInventory *inventory = nullptr;
    if (group) {
      const auto device = group->inventories_.find(this);
      if (device == group->inventories_.end() || device->second.scope != source_scope)
        return busy("stopped_group_inventory_missing");
      inventory = &device->second;
    } else {
      live = capture_placement_inventory(source_scope, nullptr);
      inventory = &live;
    }
    const auto &protected_workspaces = inventory->protected_workspaces;
    const bool capacity_pressure = inventory->capacity_pressure;
    std::vector<Borrow> owners;
    owners.reserve(inventory->owners.size());
    for (const auto &owner : inventory->owners)
      owners.push_back({owner, 0, {}, {}, {}});
    if (required_horizon && std::ranges::none_of(owners, [&](const auto &owner) {
          return owner.reservation.get() == required_horizon->owner;
        }))
      return busy("required_horizon_owner_unavailable");
    for (auto &owner : owners) {
      owner.placement = owner.reservation->try_lock_placement();
      if (!owner.placement.owns_lock()) {
        result.idle_reader_busy = owner.idle;
        return busy("placement_busy");
      }
      if (group) {
        const auto found = group->histories_.find(owner.paged.get());
        if (found == group->histories_.end())
          return busy("stopped_group_history_missing");
        owner.shared_boundary = &found->second.second;
      } else {
        owner.owned_boundary = owner.paged->try_borrow_placement();
      }
      if (!owner.boundary()) {
        result.idle_reader_busy = owner.idle;
        if (trace_kv_maintenance())
          emit_diagnostic_printf(
              "KVDF boundary_busy request=%llu %s\n",
              static_cast<unsigned long long>(owner.reservation->config().request.value),
              owner.paged->placement_diagnostics().c_str());
        return busy("boundary_busy");
      }
      // Include the immediate next-token growth without reserving the complete
      // service context. Existing larger retained horizons remain in the plan.
      const auto &config = owner.reservation->config();
      owner.immediate_pages = projected_horizon_pages(
          owner.required_pages, owner.boundary().committed_tokens(),
          owner.idle ? 0 : kNextActiveKvToken, config.tokens_per_page,
          owner.reservation->total_pages());
    }
    if (scoped_promotion && preflight_only && !prepared_layout) {
      // The stopped coordinator supplies only this registry's required GPU
      // returns. Every source must be present, have the same generation and
      // still satisfy the CPU ordering frontier, including protected peers.
      // No layout or staging is funded until this proof holds.
      for (const auto &selected : target) {
        const auto layer = selected.identity.storage_layer;
        const auto owner = std::ranges::find_if(owners, [&](const auto &entry) {
          return entry.reservation->config().request == selected.identity.request &&
                 entry.reservation->owns_physical_layer(layer);
        });
        if (selected.domain != KvPageResidencyTier::Gpu ||
            owner == owners.end() || owner->idle ||
            !owner->allow_automatic_demotion || layer < 0 ||
            owner->reservation->config().storage_layer(layer) != layer ||
            owner->reservation->config().is_fixed_cpu_layer(layer) ||
            owner->reservation->config().residency_for_layer(layer) !=
                KvPageResidencyTier::Cpu ||
            owner->reservation
                    ->bind_movement(owner->boundary(), layer, owner->representation)
                    .placement_identity() != selected.identity)
          return busy("scoped_gpu_return_source_changed");
        const auto blocked = gpu_ordering_violations_at(
            *owner->reservation, owner->boundary().committed_tokens(), 0, true);
        if (std::ranges::find(blocked, layer) != blocked.end())
          return busy("scoped_gpu_return_order_changed");
      }
    }
    if (prepared_layout) {
      // Reacquire thread-local locks above, then verify the exact preflight
      // actors and horizons before any tier publication or GPU command.
      if (prepared_layout->sources_.size() != owners.size()) {
        std::string detail = "stopped KV prepared layout inventory changed: planned=";
        for (const auto &source : prepared_layout->sources_)
          detail += std::to_string(source.reservation->config().request.value) + ",";
        detail += " observed=";
        for (const auto &owner : owners)
          detail += std::to_string(owner.reservation->config().request.value) + ",";
        detail += prepared_layout->exclusive_ ? " planning=stopped" : " planning=before_pause";
        throw std::invalid_argument(detail);
      }
      for (auto &owner : owners) {
        const auto source = std::find_if(
            prepared_layout->sources_.begin(), prepared_layout->sources_.end(),
            [&](const auto &entry) { return entry.reservation == owner.reservation; });
        if (source == prepared_layout->sources_.end() ||
            source->paged != owner.paged ||
            source->required_pages != owner.required_pages ||
            source->ordering_tokens != owner.ordering_tokens ||
            source->immediate_pages != owner.immediate_pages ||
            source->committed_tokens != owner.boundary().committed_tokens() ||
            source->decode_headroom_tokens != owner.decode_headroom_tokens ||
            source->idle != owner.idle)
          throw std::invalid_argument("stopped KV prepared layout horizon changed");
        for (const auto &identity : source->identities)
          if (owner.reservation
                  ->bind_movement(owner.boundary(), identity.storage_layer,
                                  owner.representation)
                  .placement_unit().identity != identity)
            throw std::invalid_argument("stopped KV prepared layout source changed");
      }
    }
    if (!preflight_only && std::string_view(trigger) == "coordinator") {
      const bool trace = trace_kv_maintenance() ||
                         execution_diagnostic_warnings_enabled();
      std::vector<int> previous_tokens;
      if (trace)
        previous_tokens.resize(owners.size(), -1);
      std::uint64_t streak;
      int maximum_advance = 0;
      {
        // O(R) weak/scalar metadata for R stopped owners, with at most O(R)
        // vector growth. No I/O, GPU API, callback or completion wait here.
        std::lock_guard lock(mutex_);
        bool token_step = !owners.empty() &&
                          coordinator_pass_progress_.size() == owners.size();
        for (std::size_t index = 0; index < owners.size() && token_step; ++index) {
          const auto &[previous, tokens] = coordinator_pass_progress_[index];
          const auto current = owners[index].boundary().committed_tokens();
          token_step = previous.lock() == owners[index].reservation &&
                       current >= tokens && current - tokens <= 1;
          if (trace)
            previous_tokens[index] = tokens;
          maximum_advance = std::max(maximum_advance, current - tokens);
        }
        streak = token_step ? counters_.token_step_pass_streak + 1 : 1;
        counters_.token_step_pass_streak = streak;
        if (token_step)
          ++counters_.repeated_token_step_passes;
        coordinator_pass_progress_.clear();
        for (const auto &owner : owners)
          coordinator_pass_progress_.emplace_back(
              owner.reservation, owner.boundary().committed_tokens());
      }
      // Report the first repetition and powers of two, so the diagnostic does
      // not itself add per-token log spam. It never suppresses maintenance.
      if (trace && streak >= 2 && (streak & (streak - 1)) == 0) {
        const auto pool = static_cast<unsigned long long>(
            registry_->resource().fixed_pool_identity);
        emit_diagnostic_printf(
                     "KVDF repeated_token_maintenance: severity=warning pool=%llu consecutive_passes=%llu "
                     "max_token_advance=%d owners=%zu capacity_demand=%d "
                     "target_units=%zu reserve_headroom=%d free_bytes=%zu\n",
                     pool,
                     static_cast<unsigned long long>(streak), maximum_advance,
                     owners.size(), int(capacity_pressure), target.size(),
                     int(reserve_headroom), registry_->diagnostic_free_bytes());
        for (std::size_t index = 0; index < owners.size(); ++index) {
          const auto &owner = owners[index];
          const auto &config = owner.reservation->config();
          std::size_t gpu_layers = 0, cpu_layers = 0;
          for (int layer = 0; layer < config.physical_layer_count(); ++layer)
            if (config.storage_layer(layer) == layer &&
                owner.reservation->owns_physical_layer(layer)) {
              gpu_layers += config.residency_for_layer(layer) == KvPageResidencyTier::Gpu;
              cpu_layers += config.residency_for_layer(layer) == KvPageResidencyTier::Cpu;
            }
          emit_diagnostic_printf(
                       "KVDF repeated_token_owner: pool=%llu request_id=%llu "
                       "previous_committed=%d committed=%d ordering_tokens=%d "
                       "required_pages=%d headroom_tokens=%zu gpu_layers=%zu "
                       "cpu_layers=%zu\n",
                       pool,
                       static_cast<unsigned long long>(config.request.value),
                       previous_tokens[index],
                       owner.boundary().committed_tokens(),
                       owner.ordering_tokens, owner.required_pages,
                       owner.decode_headroom_tokens, gpu_layers, cpu_layers);
        }
      }
    }
    const auto owner_horizon_pages = [&](Borrow &owner,
                                         bool include_headroom) {
      const auto &config = owner.reservation->config();
      auto growth_base = owner.ordering_tokens;
      if (required_horizon && owner.reservation.get() == required_horizon->owner)
        growth_base = std::max(growth_base, required_horizon->token_end);
      if ((stopped || planning_work) && !target.empty())
        for (int layer = 0; layer < config.physical_layer_count(); ++layer) {
          if (config.storage_layer(layer) != layer ||
              !owner.reservation->owns_physical_layer(layer))
            continue;
          growth_base =
              std::max(growth_base, owner.reservation
                                        ->bind_movement(owner.boundary(), layer,
                                                        owner.representation)
                                        .growth_token_base());
        }
      return projected_horizon_pages(
          owner.immediate_pages, growth_base,
          include_headroom ? owner.decode_headroom_tokens : 0,
          config.tokens_per_page, owner.reservation->execution_page_limit());
    };
    // Pure GPU placement has no tier-change target, but still needs the same
    // complete geometric preflight. Keep headroom selection in the stopped
    // coordinator rather than discovering NoLayout after a promised repair.
    const auto prepare_movement = [&](VulkanKvFixedBufferRegistry::CompactionLayout layout) {
      for (const auto &owner : owners)
        owner.reservation->bind_compaction_source_prefixes(owner.boundary(), layout);
      return registry_->prepare_compaction_movement(*exclusive, std::move(layout));
    };
    const auto demands_for = [&](bool include_headroom) {
      std::vector<VulkanKvCompactionDemand> demands;
      for (auto &owner : owners) {
        const auto pages = owner_horizon_pages(owner, include_headroom);
        owner.reservation->append_compaction_demands(
            owner.boundary(), owner.representation, demands, pages);
      }
      return demands;
    };
    if (projection_output) {
      auto regions = registry_->capture_compaction_layers(demands_for(false));
      std::vector<VulkanKvFixedBufferRegistry::CompactionLayer> destinations;
      destinations.reserve(regions.size());
      for (const auto &region : regions)
        destinations.push_back(region.destination_region());
      auto availability = registry_->require_layout_projection(std::move(regions));
      projection_output->emplace(StoppedLayoutProjection{
          std::move(destinations), std::move(availability)});
      return Outcome::Contiguous;
    }
    using Destinations = std::vector<
        VulkanKvRequestReservation::PreallocatedDemotionDestination>;
    std::vector<Destinations> selected_cpu_destinations(owners.size());
    std::vector<std::vector<std::optional<KvPageResidencyTier>>> selected_tiers(
        owners.size());
    // These empty GPU owners participate in the same joint layout as the
    // survivors. Its publication reserves their exact destinations; promotion
    // later fills them without a second allocator decision.
    std::map<std::pair<const VulkanKvRequestReservation *, int>,
             std::shared_ptr<VulkanKvPageStorage>>
        promotion_destinations;
    std::vector<VulkanKvCompactionDemand> selected_gpu_demands;
    std::optional<VulkanKvFixedBufferRegistry::CompactionLayout> selected_layout;
    std::unique_ptr<VulkanKvFixedBufferRegistry::CompactionMovement> funded_movement;
    bool selected_layout_published = false;
    if (prepared_layout) {
      selected_layout = std::move(prepared_layout->layout_);
      prepared_layout->layout_.reset();
      promotion_destinations = std::move(prepared_layout->promotions_);
      funded_movement = std::move(prepared_layout->funded_movement_);
    } else if (preflight_only && !joint_target) {
      const auto demands = demands_for(reserve_headroom);
      selected_layout = registry_->plan_compaction(
          *exclusive, demands, workspaces,
          &result.layout_failure_diagnostic);
      if (!selected_layout) {
        if (trace_kv_maintenance())
          for (const auto &demand : demands)
            emit_diagnostic_printf(
                "KVDF preflight layout demand: layer=%d published=%d horizon=%d "
                "required=%d headroom=%d\n",
                demand.semantic_layer, demand.storage->page_count(),
                demand.storage->fixed_horizon_pages(demand.semantic_layer),
                demand.required_pages, int(reserve_headroom));
        result.preflight_failure = PreflightFailure::GpuLayout;
        return Outcome::NoLayout;
      }
    }
    if (joint_target) {
      if (!selected_layout && !funded_movement) {
        auto &surviving = selected_gpu_demands;
        std::vector<VulkanKvCompactionDemand> retiring;
        for (auto &owner : owners) {
          const auto &config = owner.reservation->config();
          const auto required_pages =
              owner_horizon_pages(owner, reserve_headroom);
          for (int layer = 0; layer < config.physical_layer_count(); ++layer) {
            if (config.storage_layer(layer) != layer ||
                !owner.reservation->owns_physical_layer(layer))
              continue;
            const auto identity =
                owner.reservation
                    ->bind_movement(owner.boundary(), layer, owner.representation)
                    .placement_unit()
                    .identity;
            const auto selected = std::find_if(
                target.begin(), target.end(), [&](const auto &entry) {
                  return entry.identity == identity;
                });
            const auto desired = selected == target.end()
                                     ? config.residency_for_layer(layer)
                                     : selected->domain;
            if (config.residency_for_layer(layer) == KvPageResidencyTier::Gpu) {
              auto &demands = desired == KvPageResidencyTier::Cpu
                                  ? retiring
                                  : surviving;
              demands.push_back({owner.reservation->layer_storage(layer).get(),
                                 layer, required_pages,
                                 selected == target.end()
                                     ? VulkanKvCompactionSparePages::Preserve
                                     : VulkanKvCompactionSparePages::ReleaseExcess});
            } else if (desired == KvPageResidencyTier::Gpu) {
              // A CPU layer has no GPU source pages. Give the same packer its
              // target geometry and required interval without allocating pages.
              const auto decode_horizon = static_cast<int>(
                  std::min<std::size_t>(owner.decode_headroom_tokens,
                                        std::numeric_limits<int>::max()));
              const auto horizon =
                  !reserve_headroom ? 0 : owner.placement_strategy
                      ? owner.placement_strategy->promotion_headroom_tokens()
                            .value_or(decode_horizon)
                      : decode_horizon;
              const auto &movement = owner.reservation->bind_movement(
                  owner.boundary(), layer, owner.representation);
              const auto growth_base =
                  std::max(owner.ordering_tokens, movement.growth_token_base());
              // Share source validation and destination construction with
              // ordinary promotion. A zero-page CPU owner is valid before
              // its first write. Only the joint packer prices free space.
              const auto plan = movement.project_fixed_promotion_destination(
                  identity, owner.boundary().committed_tokens(), 0);
              auto demand = plan.compaction_demand();
              demand.required_pages = std::max(
                  required_pages, projected_horizon_pages(
                      demand.required_pages, growth_base,
                      static_cast<std::size_t>(horizon), config.tokens_per_page,
                      owner.reservation->execution_page_limit()));
              promotion_destinations.emplace(
                  std::pair{owner.reservation.get(), layer}, plan.storage());
              surviving.push_back(demand);
            }
          }
        }
        // A preparing request now contributes ordinary placement units.
        // Merge its future runway into the selected provider, and never
        // resurrect a GPU destination already selected for CPU retirement.
        // O((S+R+F) log L) metadata, one final demand per physical layer.
        std::map<VulkanKvPageStorage *, std::map<int, std::size_t>> survivor_index;
        std::map<VulkanKvPageStorage *, std::set<int>> retired_layers;
        for (std::size_t index = 0; index < surviving.size(); ++index) {
          const auto &need = surviving[index];
          survivor_index[need.storage].emplace(
              need.storage->config().storage_layer(need.semantic_layer), index);
        }
        for (const auto &need : retiring)
          retired_layers[need.storage].insert(
              need.storage->config().storage_layer(need.semantic_layer));
        for (const auto &need : future_destinations) {
          const auto layer = need.storage->config().storage_layer(need.semantic_layer);
          const auto retired = retired_layers.find(need.storage);
          if (retired != retired_layers.end() && retired->second.contains(layer))
            continue;
          auto &index = survivor_index[need.storage];
          const auto found = index.find(layer);
          if (found == index.end()) {
            index.emplace(layer, surviving.size());
            surviving.push_back(need);
          } else {
            auto &selected = surviving[found->second];
            selected.required_pages = std::max(selected.required_pages, need.required_pages);
          }
        }
        auto *failure = execution_diagnostic_kv_trace_enabled()
            ? &result.layout_failure_diagnostic : nullptr;
        if (planning_work) {
          auto movement = registry_->try_reserve_compaction(
              *planning_work, surviving, workspaces, failure, retiring,
              VulkanKvFixedBufferRegistry::ExistingWorkspaces::Relocatable, cutoff);
          if (movement)
            funded_movement = std::make_unique<
                VulkanKvFixedBufferRegistry::CompactionMovement>(std::move(*movement));
        } else {
          selected_layout = registry_->plan_compaction_after_retirement(
              *exclusive, surviving, retiring, workspaces, failure, {},
              protected_workspaces);
        }
        if (!selected_layout && !funded_movement) {
          result.preflight_failure = PreflightFailure::GpuLayout;
          return Outcome::NoLayout;
        }
      }
      // The coordinator's decision covers all selected devices. Resolve it
      // against this registry's exact physical identities before the first
      // tier change, and reserve every selected CPU destination as a group.
      for (std::size_t index = 0; index < owners.size(); ++index) {
        auto &owner = owners[index];
        if (owner.idle)
          continue;
        const auto &config = owner.reservation->config();
        auto &tiers = selected_tiers[index];
        tiers.resize(config.physical_layer_count());
        std::vector<int> demotions;
        for (int layer = 0; layer < config.physical_layer_count(); ++layer) {
          if (config.storage_layer(layer) != layer ||
              !owner.reservation->owns_physical_layer(layer))
            continue;
          const auto identity =
              owner.reservation
                  ->bind_movement(owner.boundary(), layer, owner.representation)
                  .placement_unit()
                  .identity;
          const auto selected = std::find_if(
              target.begin(), target.end(), [&](const auto &entry) {
                return entry.identity == identity;
              });
          if (selected == target.end())
            // Another service can share this fixed registry and maintenance
            // gate. Its tier is outside this coordinator's target; compaction
            // still preserves its complete retained interval below.
            continue;
          tiers[layer] = selected->domain;
          if (selected->domain != config.residency_for_layer(layer) &&
              !owner.allow_automatic_demotion)
            process_fatal_invariant("stopped KV target moves fixed placement");
          if (selected->domain == KvPageResidencyTier::Cpu &&
              config.residency_for_layer(layer) == KvPageResidencyTier::Gpu)
            demotions.push_back(layer);
        }
        if (demotions.empty() || geometry_only)
          continue;
        if (!preflight_only && prepared_destinations) {
          auto &destinations = selected_cpu_destinations[index];
          destinations.reserve(demotions.size());
          for (const int layer : demotions) {
            const auto prepared = std::find_if(
                prepared_destinations->begin(), prepared_destinations->end(),
                [&](const PreparedStoppedDestination &entry) {
                  return entry.reservation == owner.reservation &&
                         entry.layer == layer && bool(entry.destination);
                });
            if (prepared == prepared_destinations->end())
              process_fatal_invariant(
                  "stopped KV destination missing from joint preflight");
            destinations.push_back({layer, std::move(prepared->destination)});
          }
          continue;
        }
        auto prepared = owner.reservation->prepare_selected_cpu_destinations(
            owner.boundary(), owner.representation, demotions);
        if (!prepared) {
          result.preflight_failure = PreflightFailure::CpuDestination;
          return Outcome::NoLayout;
        }
        selected_cpu_destinations[index] = std::move(*prepared);
      }
    }
    if (preflight_only) {
      if (staging_output && (!scoped_layout || scoped_promotion)) {
        std::size_t payload = 0;
        std::shared_ptr<VulkanRuntime> runtime;
        for (auto &owner : owners) {
          if (!owner.allow_automatic_demotion || owner.idle)
            continue;
          const auto &config = owner.reservation->config();
          for (int layer = 0; layer < config.physical_layer_count(); ++layer) {
            if (config.storage_layer(layer) != layer ||
                !owner.reservation->owns_physical_layer(layer))
              continue;
            auto &movement = owner.reservation->bind_movement(
                owner.boundary(), layer, owner.representation);
            const auto unit = movement.placement_unit();
            if (!target.empty()) {
              const auto selected = std::find_if(
                  target.begin(), target.end(), [&](const auto &entry) {
                    return entry.identity == unit.identity;
                  });
              if (selected == target.end() ||
                  selected->domain == unit.current_domain)
                continue;
            }
            const auto bytes = movement.staging_payload_bytes(
                owner.boundary().committed_tokens());
            payload = std::max(payload, bytes);
            runtime = owner.reservation->runtime_;
          }
        }
        if (payload) {
          // Keep each prepared copy on one backing through settlement. The
          // full stopped service may also supply its idle attention staging.
          auto prepared = maintenance_staging_;
          if (!prepared || prepared->allocation_requirement(payload).bytes)
            prepared = idle_transfer_staging;
          if (!prepared || prepared->allocation_requirement(payload).bytes)
            prepared = VulkanKvMovementStaging::try_prepare_bulk(runtime, payload);
          else if (prepared == idle_transfer_staging &&
                   execution_diagnostic_kv_trace_enabled())
            emit_diagnostic_printf(
                "KV maintenance phase=reused_attention_staging runtime=%llu bytes=%zu\n",
                static_cast<unsigned long long>(runtime->runtime_identity()), payload);
          if (!prepared) {
            result.preflight_failure = PreflightFailure::Staging;
            return Outcome::NoLayout;
          }
          *staging_output = std::move(prepared);
        }
      }
      if (prepared_destinations)
        for (std::size_t index = 0; index < owners.size(); ++index)
          for (auto &unit : selected_cpu_destinations[index])
            prepared_destinations->push_back(
                {owners[index].reservation, unit.layer,
                 std::move(unit.destination)});
      if (prepared_layout) {
        // Funding consumes the selected geometry once and gives it back to
        // the same owner for movement. Only host allocations changed.
        prepared_layout->layout_ = std::move(selected_layout);
        prepared_layout->funded_movement_ = std::move(funded_movement);
        prepared_layout->promotions_ = std::move(promotion_destinations);
      } else if (layout_output && (selected_layout || funded_movement)) {
        auto prepared = std::unique_ptr<PreparedStoppedLayout>(
            new PreparedStoppedLayout);
        prepared->owner_ = this;
        prepared->exclusive_ = stopped;
        prepared->placement_group_ = group;
        prepared->source_scope_ = source_scope;
        prepared->reserve_headroom_ = reserve_headroom;
        prepared->needs_host_preparation_ = geometry_only;
        prepared->target_.assign(target.begin(), target.end());
        prepared->workspaces_.assign(workspaces.begin(), workspaces.end());
        prepared->future_destinations_.assign(future_destinations.begin(),
                                              future_destinations.end());
        prepared->required_horizon_ = required_horizon;
        prepared->layout_ = std::move(selected_layout);
        prepared->funded_movement_ = std::move(funded_movement);
        prepared->promotions_ = std::move(promotion_destinations);
        for (auto &owner : owners) {
          PreparedStoppedLayout::Source source{
              owner.reservation, owner.paged, owner.required_pages,
              owner.ordering_tokens, owner.immediate_pages,
              owner.boundary().committed_tokens(),
              owner.decode_headroom_tokens, owner.paged->placement_generation(),
              owner.idle, {}};
          const auto &config = owner.reservation->config();
          for (int layer = 0; layer < config.physical_layer_count(); ++layer)
            if (config.storage_layer(layer) == layer &&
                owner.reservation->owns_physical_layer(layer))
              source.identities.push_back(
                  owner.reservation
                      ->bind_movement(owner.boundary(), layer,
                                      owner.representation)
                      .placement_unit().identity);
          prepared->sources_.push_back(std::move(source));
        }
        *layout_output = std::move(prepared);
      }
      return Outcome::Contiguous;
    }
    const auto refresh_observations = [&] {
      if (kv_placement_checks_enabled())
        for (const auto &owner : owners)
          owner.reservation->validate_settled_placement(owner.paged->config());
      // Protect stopped-owner observations and the optional ordering report.
      // R stopped owners, Q registered requests, L_i layers and P_i captured
      // pages: O(R*Q + sum_i(L_i^2 + P_i) + sum_q L_q) host work, including
      // observe_locked/capture_compaction_layers and their vectors. No GPU
      // submission or fence wait; warning formatting/stdio still runs here
      // and may block on the log destination. Operation count is not latency.
      std::lock_guard lock(mutex_);
      for (const auto &owner : owners)
        for (auto &request : requests_)
          if (request.reservation.lock() == owner.reservation) {
            request.extents.clear();
            // Internal publication does not by itself warrant another pause.
            observe_locked(request, *owner.reservation, owner.required_pages,
                           false);
          }
    };
    result.workspaces.reserve(workspaces.size());
    try {
      for (std::size_t index = 0; index < owners.size(); ++index) {
        auto &owner = owners[index];
        for (auto &unit : selected_cpu_destinations[index]) {
          const auto required = owner.reservation->layer_demotion_requirements(
              owner.boundary(), unit.layer, owner.representation);
          auto settled =
              owner.reservation
                  ->prepare_layer_demotion(
                      owner.boundary(), unit.layer, owner.representation,
                      required.cpu_destination_bytes,
                      staging_capacity(required), &unit.destination, staging)
                  .submit()
                  .settle();
          if (settled.cancelled())
            process_fatal_invariant("stopped KV selected demotion cancelled");
          owner.reservation->publish_layer_demotion(
              owner.boundary(), unit.layer, std::move(settled));
          ++result.demoted_layers;
        }
      }
      if (stopped && (joint_target || prepared_layout)) {
        // Consume the exact pre-D2H target, including every selected survivor,
        // CPU-to-GPU destination and workspace. Its retirement-only sources no
        // longer pin GPU ranges; normal validation requires actual retirement
        // before the first copy. Do not pack again from our own partial moves.
        if (!selected_layout && !funded_movement)
          process_fatal_invariant("stopped KV movement lost its resolved layout");
        const auto &layout = funded_movement ? funded_movement->layout()
                                             : *selected_layout;
        if (!layout.requires_publication()) {
          refresh_observations();
          return result.demoted_layers ? Outcome::Demoted : Outcome::Contiguous;
        }
        auto activate = [&] {
          if (!funded_movement)
            return prepare_movement(std::move(*selected_layout));
          for (const auto &owner : owners)
            owner.reservation->bind_compaction_source_prefixes(
                owner.boundary(), funded_movement->layout_);
          registry_->prepare_reserved_compaction(*exclusive, *funded_movement);
          return std::move(*funded_movement);
        };
        auto movement = activate();
        for (auto &owner : owners)
          owner.reservation->attach_compaction_publication(
              owner.boundary(), owner.representation, movement);
        if (scoped_layout)
          movement.reserve_destinations(*exclusive);
        if (on_movement_prepared)
          on_movement_prepared();
        const auto copy_started = Clock::now();
        if (!movement.execute_and_publish(*exclusive, cancelled))
          process_fatal_invariant(
              "stopped KV joint promotion layout was cancelled");
        result.workspace_relocation_completed |=
            movement.layout().relocates_workspaces();
        for (std::size_t index = 0; index < workspaces.size(); ++index)
          result.workspaces.push_back(movement.workspace_allocation(index));
        result.copied_bytes += movement.copy_bytes();
        result.scratch_stages += movement.scratch_copies();
        result.move_publication_us +=
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() -
                                                                  copy_started)
                .count();
        selected_layout_published = true;
      }
      if (!target.empty()) {
        // Reconsider shorter CPU owners before an ordering repair, and after
        // retirement frees GPU pages. A token planner may have deferred an
        // optional promotion while a peer held its placement lock; that
        // contention alone must not force the peer to CPU.
        std::vector<Borrow *> cpu_candidates;
        for (auto &owner : owners)
          if (owner.allow_automatic_demotion && !owner.idle &&
              (!owner.placement_strategy ||
               !target.empty() ||
               (owner.placement_strategy->promotion_headroom_tokens() &&
                !owner.placement_strategy->requires_eager_demotion(
                    owner.ordering_tokens))))
            cpu_candidates.push_back(&owner);
        std::sort(cpu_candidates.begin(), cpu_candidates.end(),
                  [](const Borrow *left, const Borrow *right) {
                    if (left->ordering_tokens != right->ordering_tokens)
                      return left->ordering_tokens < right->ordering_tokens;
                    return left->reservation->config().request.value <
                           right->reservation->config().request.value;
                  });
        for (auto *candidate : cpu_candidates) {
          const auto candidate_index =
              static_cast<std::size_t>(candidate - owners.data());
          // An explicit stopped target also selects unwritten prefixes.
          // An explicit primitive operation with no tier target preserves
          // unwritten CPU prefixes instead of inventing a promotion.
          if (!candidate->boundary().committed_tokens() && target.empty())
            continue;
          const auto &config = candidate->reservation->config();
          for (int layer = 0; layer < config.physical_layer_count(); ++layer) {
            if (config.storage_layer(layer) != layer ||
                !candidate->reservation->owns_physical_layer(layer) ||
                config.is_fixed_cpu_layer(layer) ||
                config.residency_for_layer(layer) != KvPageResidencyTier::Cpu)
              continue;
            if (!target.empty() &&
                (static_cast<std::size_t>(layer) >=
                     selected_tiers[candidate_index].size() ||
                 selected_tiers[candidate_index][layer] !=
                     KvPageResidencyTier::Gpu))
              continue;
            const bool selected_stopped = stopped && !target.empty();
            std::vector<VulkanKvResidentGrowthInput> residents;
            int horizon;
            const auto &movement = candidate->reservation->bind_movement(
                candidate->boundary(), layer, candidate->representation);
            if (selected_stopped) {
              // Preflight owns all surviving horizons and this destination.
              // An unpublished peer can have no resident range yet. Only
              // independent promotion needs a growth input from each peer.
              const auto target_end =
                  std::int64_t(owner_horizon_pages(*candidate, reserve_headroom)) *
                  config.tokens_per_page;
              const auto remaining =
                  std::max<std::int64_t>(0, target_end - movement.growth_token_base());
              if (remaining > std::numeric_limits<int>::max())
                process_fatal_invariant(
                    "selected stopped KV horizon exceeds token range");
              horizon = static_cast<int>(remaining);
            } else {
              const bool smaller_cpu_peer = std::any_of(
                  owners.begin(), owners.end(), [&](const Borrow &peer) {
                    const auto &peer_config = peer.reservation->config();
                    return &peer != candidate && peer.allow_automatic_demotion &&
                           !peer.idle &&
                           ordering_page_count(*peer.reservation,
                                               peer.ordering_tokens) <
                               ordering_page_count(*candidate->reservation,
                                                   candidate->ordering_tokens) &&
                           layer < peer_config.physical_layer_count() &&
                           peer_config.storage_layer(layer) == layer &&
                           peer.reservation->owns_physical_layer(layer) &&
                           peer_config.residency_for_layer(layer) ==
                               KvPageResidencyTier::Cpu;
                  });
              if (smaller_cpu_peer)
                continue;
              bool current = true;
              for (auto &peer : owners) {
                const auto &peer_config = peer.reservation->config();
                if (peer.reservation->runtime_ !=
                        candidate->reservation->runtime_ ||
                    peer.reservation->fixed_buffers_ != registry_ ||
                    layer >= peer_config.layer_count ||
                    peer_config.storage_layer(layer) != layer ||
                    !peer.reservation->owns_physical_layer(layer) ||
                    peer_config.residency_for_layer(layer) !=
                        KvPageResidencyTier::Gpu)
                  continue;
                auto &movement = peer.reservation->bind_movement(
                    peer.boundary(), layer, peer.representation);
                auto resident = movement.try_current_resident_growth_input();
                if (!resident) {
                  current = false;
                  break;
                }
                residents.push_back(std::move(*resident));
              }
              if (!current)
                continue;
              const auto decode_horizon = static_cast<int>(
                  std::min<std::size_t>(candidate->decode_headroom_tokens,
                                        std::numeric_limits<int>::max()));
              const auto configured_horizon =
                  !reserve_headroom ? 0 : candidate->placement_strategy
                      ? candidate->placement_strategy->promotion_headroom_tokens()
                            .value_or(decode_horizon)
                      : decode_horizon;
              if (configured_horizon < 0)
                process_fatal_invariant("negative stopped KV promotion horizon");
              // The placement preflight caps its page demand at the request's
              // declared context. Use that same bound for physical preparation;
              // otherwise a short-context request can ask the fixed pool for a
              // full default decode runway beyond its own maximum.
              const auto maximum_tokens =
                  std::uint64_t(candidate->reservation->execution_page_limit()) *
                  config.tokens_per_page;
              const auto policy_end = std::min<std::uint64_t>(
                  maximum_tokens, static_cast<std::uint64_t>(std::max(
                                      {candidate->ordering_tokens,
                                       candidate->boundary().committed_tokens(),
                                       movement.growth_token_base()})));
              horizon = static_cast<int>(std::min<std::uint64_t>(
                  configured_horizon, maximum_tokens - policy_end));
              for (const auto &peer : owners) {
                const auto &peer_config = peer.reservation->config();
                if (&peer == candidate || peer.reservation->runtime_ !=
                                              candidate->reservation->runtime_ ||
                    peer.reservation->fixed_buffers_ != registry_ ||
                    layer >= peer_config.layer_count ||
                    peer_config.storage_layer(layer) != layer ||
                    !peer.reservation->owns_physical_layer(layer) ||
                    peer_config.residency_for_layer(layer) !=
                        KvPageResidencyTier::Gpu)
                  continue;
                const auto peer_maximum =
                    std::uint64_t(peer.reservation->execution_page_limit()) *
                    peer_config.tokens_per_page;
                const auto &peer_movement = peer.reservation->bind_movement(
                    peer.boundary(), layer, peer.representation);
                const auto peer_end = std::min<std::uint64_t>(
                    peer_maximum,
                    static_cast<std::uint64_t>(std::max(
                        {peer.ordering_tokens, peer.boundary().committed_tokens(),
                         peer_movement.growth_token_base()})));
                horizon = static_cast<int>(std::min<std::uint64_t>(
                    horizon, peer_maximum - peer_end));
              }
            }
            const auto promotion_residents =
                std::span<const VulkanKvResidentGrowthInput>(residents);
            const auto destination =
                selected_stopped ? promotion_destinations.at(
                                       {candidate->reservation.get(), layer})
                                 : std::shared_ptr<VulkanKvPageStorage>{};
            std::optional<PreparedVulkanKvLayerMovement> prepared;
            try {
              const auto required =
                  candidate->reservation->layer_promotion_requirements(
                      candidate->boundary(), layer, candidate->representation,
                      horizon, promotion_residents, destination);
              prepared.emplace(candidate->reservation->prepare_layer_promotion(
                  candidate->boundary(), layer, candidate->representation,
                  horizon, promotion_residents, staging_capacity(required),
                  // A stopped target already packs every survivor's runway.
                  // Midpoint placement for a selected promotion can split
                  // the remaining exact-fit interval and invalidate that
                  // target's geometric preflight.
                  !(stopped && !target.empty()), staging, destination));
            } catch (const VulkanKvFixedCapacityExceeded &) {
              if (stopped && !target.empty()) {
                emit_diagnostic_printf(
                    "KVDF selected promotion failed: request=%llu "
                    "layer=%d committed=%d ordering=%d horizon=%d "
                    "resident_units=%zu target_units=%zu\n",
                    static_cast<unsigned long long>(
                        candidate->reservation->config().request.value),
                    layer, candidate->boundary().committed_tokens(),
                    candidate->ordering_tokens, horizon, residents.size(),
                    target.size());
                process_fatal_invariant(
                    "stopped KV promotion capacity changed after preflight");
              }
              // The compatible page layout cannot retain this candidate.
            } catch (const VulkanAllocationCapacityExceeded &) {
              if (stopped && !target.empty())
                process_fatal_invariant(
                    "stopped KV promotion allocation changed after preflight");
              // Promotion is optional; the ordering fallback may demote.
            } catch (const vk::OutOfDeviceMemoryError &) {
              if (stopped && !target.empty())
                process_fatal_invariant(
                    "stopped KV promotion device allocation failed");
              // No move was submitted if destination preparation failed.
            }
            if (!prepared)
              continue;
            auto submitted = prepared->submit();
            auto settled = submitted.settle();
            if (settled.cancelled()) {
              if (result.promoted_layers)
                refresh_observations();
              return Outcome::Cancelled;
            }
            candidate->reservation->publish_layer_promotion(
                candidate->boundary(), layer, std::move(settled));
            ++result.promoted_layers;
          }
        }
      }
      if (selected_layout_published) {
        // The final workspace and every survivor/promotion runway are already
        // published. Replanning here would duplicate workspace requirements
        // and discard the exact-placement guarantee.
        refresh_observations();
        return Outcome::Compacted;
      }
      std::string layout_failure;
      auto layout = registry_->plan_compaction(
          *exclusive,
          demands_for(reserve_headroom),
          workspaces, stopped && !target.empty() ? &layout_failure : nullptr);
      // Compaction may publish only a complete contiguous layout for every
      // selected K/V stream. An immediate-only substitute leaves retained
      // future pages fragmented and makes the same request re-enter this
      // transaction at its next growth boundary. No layout means no
      // compaction publication; admission/growth policy handles that result.
      if (!layout) {
        if (stopped && !target.empty()) {
          const auto demands = demands_for(reserve_headroom);
          emit_diagnostic_printf(
                       "KVDF selected layout failed: demoted=%zu promoted=%zu "
                       "demands=%zu free_bytes=%zu reserve_headroom=%d\n",
                       result.demoted_layers, result.promoted_layers,
                       demands.size(), registry_->diagnostic_free_bytes(),
                       int(reserve_headroom));
          const auto workspace_usage = registry_->workspace_usage();
          emit_diagnostic_printf(
              "KVDF selected layout failure detail: runtime=%llu "
              "workspace_bytes=%zu new_workspace_claims=%zu reason=%s\n",
              static_cast<unsigned long long>(
                  owners.empty()
                      ? 0
                      : owners.front()
                            .reservation->runtime_->runtime_identity()),
              workspace_usage.current_bytes, workspaces.size(),
              layout_failure.c_str());
          for (const auto &demand : demands)
            emit_diagnostic_printf(
                         "KVDF selected layout demand: layer=%d "
                         "published=%d horizon=%d required=%d\n",
                         demand.semantic_layer, demand.storage->page_count(),
                         demand.storage->fixed_horizon_pages(
                             demand.semantic_layer),
                         demand.required_pages);
          process_fatal_invariant(
              "selected stopped KV layout changed after successful preflight");
        }
        if (result.demoted_layers || result.promoted_layers)
          refresh_observations();
        return result.demoted_layers
                   ? Outcome::Demoted
                   : result.promoted_layers ? Outcome::Promoted
                                            : Outcome::NoLayout;
      }
      if (!layout->requires_publication()) {
        // Preview used a lock-free snapshot of page locations and placement.
        // If the exclusive plan finds nothing to move, reconcile that
        // snapshot now. Otherwise a stale fragmentation or page-order
        // observation can request the same stop-the-world pause on every
        // subsequent token without changing the physical layout.
        refresh_observations();
        return result.demoted_layers
                   ? Outcome::Demoted
                   : result.promoted_layers ? Outcome::Promoted
                                            : Outcome::Contiguous;
      }
      auto movement = prepare_movement(std::move(*layout));
      for (auto &owner : owners)
        owner.reservation->attach_compaction_publication(
            owner.boundary(), owner.representation, movement);
      if (on_movement_prepared)
        on_movement_prepared();
      const auto copy_started = Clock::now();
      const bool completed = movement.execute_and_publish(*exclusive, cancelled);
      result.move_publication_us +=
          std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() -
                                                                copy_started)
              .count();
      if (completed) {
        result.workspace_relocation_completed |=
            movement.layout().relocates_workspaces();
        for (std::size_t index = 0; index < workspaces.size(); ++index)
          result.workspaces.push_back(movement.workspace_allocation(index));
        result.copied_bytes += movement.copy_bytes();
        result.scratch_stages += movement.scratch_copies();
      }
      if (completed || result.demoted_layers || result.promoted_layers)
        refresh_observations();
      return completed ? Outcome::Compacted : Outcome::Cancelled;
    } catch (...) {
      if (result.demoted_layers || result.promoted_layers)
        refresh_observations();
      throw;
    }
  };
  result.outcome = run();
  result.pause_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        Clock::now() - started)
                        .count();
  if (!preflight_only && result.outcome != Outcome::Busy) {
    // O(1) accounting after the real attempt. The worker, stopped coordinator
    // and explicit callers all use this same result, including workspace-only
    // compaction with no pending placement reconciliation.
    std::lock_guard lock(mutex_);
    const auto accumulate = [](std::uint64_t &counter, std::uint64_t value) {
      const auto remaining = std::numeric_limits<std::uint64_t>::max() - counter;
      counter += std::min(value, remaining);
    };
    accumulate(counters_.pauses, 1);
    accumulate(counters_.compactions, result.outcome == Outcome::Compacted);
    accumulate(counters_.copied_bytes, result.copied_bytes);
    accumulate(counters_.demoted_layers, result.demoted_layers);
    accumulate(promoted_layers_, result.promoted_layers);
    accumulate(counters_.pause_us, result.pause_us);
    accumulate(counters_.move_publication_us, result.move_publication_us);
  }
  // Busy retirement attempts perform no movement. Progress can notify this
  // optional pass on every token, so logging each unsuccessful try obscures
  // the actual demotion and compaction events.
  if (!preflight_only && trace_kv_maintenance() &&
      result.outcome != Outcome::Busy)
    emit_diagnostic_printf(
                 "KVDF defrag: trigger=%s outcome=%s copied_bytes=%zu "
                 "scratch_stages=%zu demoted_layers=%zu promoted_layers=%zu pause_us=%llu "
                 "move_publication_us=%llu\n",
                 trigger, outcome_name(result.outcome), result.copied_bytes,
                 result.scratch_stages, result.demoted_layers,
                 result.promoted_layers,
                 static_cast<unsigned long long>(result.pause_us),
                 static_cast<unsigned long long>(result.move_publication_us));
  return result;
}
} // namespace vulformer
#endif
