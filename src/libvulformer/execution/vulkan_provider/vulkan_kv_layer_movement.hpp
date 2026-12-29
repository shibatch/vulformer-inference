#pragma once

#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/vulkan_reusable_buffer_reservation.hpp"
#include "vulkan_initialized_buffer_pool.hpp"

#include "execution/vulkan_provider/vulkan_kv_page_storage.hpp"
#include "kv/kv_layer_placement_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

// Reports the two independently bounded allocations needed before a demotion
// can submit. Payload bytes exclude unused rows in the final retained page.
struct VulkanKvLayerDemotionRequirements {
  std::size_t cpu_destination_bytes = 0;
  std::size_t staging_payload_bytes = 0;
  std::uint64_t staging_allocation_bytes = 0;
};

// Reports exact storage-owner projections for one CPU-to-GPU transaction.
// Existing per-unit resident credit is separated from the additional bytes
// this transaction must reserve, so a proposed set is never charged twice.
struct VulkanKvLayerPromotionRequirements {
  int destination_page_count = 0;
  int projected_page_count = 0;
  VulkanKvGrowthAllocationPlan destination;
  VulkanKvGrowthAllocationPlan candidate_growth;
  VulkanKvGrowthAllocationPlan resident_growth;
  VulkanKvGrowthAllocationPlan resident_growth_credit;
  VulkanKvGrowthAllocationPlan resident_growth_reservation;
  std::size_t staging_payload_bytes = 0;
  std::uint64_t staging_allocation_bytes = 0;
};

class TensorStorage;

// One service's retained CPU-KV destination budget. A batch reserves all
// physical units atomically before allocating host backing; individual credits
// follow their CPU providers and return when their last view retires.
class VulkanKvCpuDestinationBudget final {
  struct Core;

public:
  class Lease final {
  public:
    Lease() = default;
    explicit operator bool() const noexcept { return bool(credit_); }
    std::size_t bytes() const noexcept;

  private:
    struct Credit;
    friend class VulkanKvCpuDestinationBudget;
    explicit Lease(std::shared_ptr<Credit> credit)
        : credit_(std::move(credit)) {}
    std::shared_ptr<Credit> credit_;
  };
  struct Snapshot {
    std::size_t capacity_bytes = 0;
    std::size_t reserved_bytes = 0;
  };
  explicit VulkanKvCpuDestinationBudget(std::size_t capacity_bytes);
  VulkanKvCpuDestinationBudget(
      std::size_t capacity_bytes,
      std::shared_ptr<VulkanKvCpuDestinationBudget> parent);
  std::optional<std::vector<Lease>>
  try_reserve_many(std::span<const std::size_t> unit_bytes);
  Snapshot snapshot() const noexcept;

private:
  std::shared_ptr<Core> core_;
  std::shared_ptr<VulkanKvCpuDestinationBudget> parent_;
};

// Host backing prepared before an idle movement starts. A set of these can be
// acquired for every physical unit before the first GPU copy. The movement
// owner consumes one exactly once; abandonment leaves GPU placement intact.
class PreallocatedVulkanKvCpuDestination final {
public:
  PreallocatedVulkanKvCpuDestination() = default;
  PreallocatedVulkanKvCpuDestination(
      PreallocatedVulkanKvCpuDestination &&) noexcept = default;
  PreallocatedVulkanKvCpuDestination &
  operator=(PreallocatedVulkanKvCpuDestination &&) noexcept = default;
  PreallocatedVulkanKvCpuDestination(
      const PreallocatedVulkanKvCpuDestination &) = delete;
  PreallocatedVulkanKvCpuDestination &
  operator=(const PreallocatedVulkanKvCpuDestination &) = delete;
  explicit operator bool() const noexcept { return bool(storage_); }
  std::size_t bytes() const noexcept { return bytes_; }

private:
  friend class VulkanKvLayerMovementAuthority;
  KvPhysicalPlacementIdentity identity_;
  int committed_tokens_ = 0;
  std::size_t bytes_ = 0;
  std::shared_ptr<TensorStorage> storage_;
};

// Plans and retains protected, host-coherent windows before mutable KV can
// fill the heap. Each active request borrows one exact range through all of
// its sequential layer movements.
class VulkanKvMovementStagingPool final {
public:
  static constexpr int default_window_tokens = 256;
  static constexpr std::size_t maintenance_window_count = 4;
  // Movement leases and each request window share the same transfer alignment.
  static constexpr std::size_t window_alignment_bytes = 256;
  static constexpr auto backing_usage = vk::BufferUsageFlagBits::eTransferSrc |
                                        vk::BufferUsageFlagBits::eTransferDst;
  static constexpr auto backing_properties =
      vk::MemoryPropertyFlagBits::eHostVisible |
      vk::MemoryPropertyFlagBits::eHostCoherent;
  struct Plan {
    std::size_t window_bytes = 0;
    std::size_t backing_bytes = 0;
    VulkanBufferAllocationRequirement allocation;
    std::shared_ptr<VulkanRuntime> runtime;
  };
  static Plan plan(const std::shared_ptr<VulkanRuntime> &runtime,
                   const RequestPagedKvConfig &config, int window_tokens,
                   std::size_t maximum_requests,
                   std::size_t minimum_window_bytes = 0,
                   std::span<const std::uint8_t> owned_physical_layers = {});
  static std::shared_ptr<VulkanKvMovementStagingPool>
  create(std::shared_ptr<VulkanRuntime> runtime,
         const RequestPagedKvConfig &config, int window_tokens,
         std::size_t maximum_requests, std::size_t minimum_window_bytes = 0,
         std::span<const std::uint8_t> owned_physical_layers = {});
  // Plans retain the allocating runtime and exact backing/window extents.
  static std::shared_ptr<VulkanKvMovementStagingPool> create(const Plan &selected);
  static std::pair<std::shared_ptr<VulkanKvMovementStagingPool>,
                   std::shared_ptr<VulkanKvMovementStagingPool>>
  create_shared(const Plan &first, const Plan &second);
  std::size_t window_bytes() const noexcept { return window_bytes_; }
  const std::shared_ptr<VulkanInitializedBufferPool> &transfer_arena() const noexcept {
    return pool_;
  }
  bool shares_backing(const VulkanKvMovementStagingPool &other) const noexcept {
    return pool_ == other.pool_;
  }
  using AddedWindows = std::list<std::shared_ptr<VulkanInitializedBufferPool>>;
  AddedWindows prepare_windows(std::size_t count) const;
  void publish_windows(AddedWindows windows) noexcept;
  VulkanInitializedBufferPool::Snapshot snapshot() const;
  const VulkanDeviceBuffer &backing() const { return pool_->backing(preferred_backing_); }
  std::optional<VulkanInitializedBufferPool::Lease> try_acquire();

private:
  VulkanKvMovementStagingPool(std::shared_ptr<VulkanInitializedBufferPool> pool,
                              std::size_t window_bytes, std::size_t preferred_backing = 0)
      : pool_(std::move(pool)), window_bytes_(window_bytes),
        preferred_backing_(preferred_backing) {}
  std::shared_ptr<VulkanInitializedBufferPool> pool_;
  std::size_t window_bytes_ = 0;
  std::size_t preferred_backing_ = 0;
  mutable std::mutex groups_mutex_;
  AddedWindows added_windows_;
};

// One mutable request's staging reservation. Ordinary serving retains an
// initialized span from admission through request retirement. Whole layers that
// exceed it use a charged temporary host-visible allocation. Direct callers
// without a pool retain their maximum-prefix allocation contract.
class VulkanKvMovementStaging final {
public:
  VulkanKvMovementStaging(
      std::shared_ptr<VulkanRuntime> runtime,
      const RequestPagedKvConfig &config, int maximum_tokens,
      std::shared_ptr<VulkanKvMovementStagingPool> pool = {});
  // One known widest transfer backing for a per-GPU restoration batch.
  // Materialize before any copy; reuse across requests only after each reader
  // settles. The batch, rather than a request lifetime, retains this owner.
  static std::shared_ptr<VulkanKvMovementStaging>
  try_prepare_bulk(std::shared_ptr<VulkanRuntime> runtime,
                   std::size_t maximum_payload_bytes);
  // Description, coordinator funding and backing construction are separate.
  // materialize_bulk consumes try_reserve's exact credit without new policy.
  static std::shared_ptr<VulkanKvMovementStaging>
  plan_bulk(std::shared_ptr<VulkanRuntime> runtime,
            std::size_t maximum_payload_bytes);
  // Caller owns the stopped boundary and keeps the existing backing
  // unavailable to its ordinary transfers through movement settlement.
  static std::shared_ptr<VulkanKvMovementStaging>
  borrow_stopped_backing(std::shared_ptr<TensorStorage> backing);
  void materialize_bulk();
  const VulkanBufferAllocationRequirement &allocation_requirement() const {
    return buffer_ ? buffer_->allocation_requirement() : initialized_requirement_;
  }
  VulkanBufferAllocationRequirement
  allocation_requirement(std::size_t payload_bytes) const;
  bool try_reserve();

private:
  VulkanKvMovementStaging(std::shared_ptr<VulkanRuntime> runtime,
                          std::size_t maximum_payload_bytes);
  explicit VulkanKvMovementStaging(std::shared_ptr<TensorStorage> backing);
  void initialize_buffer_plan();
  std::shared_ptr<TensorStorage>
  allocate(const std::shared_ptr<VulkanRuntime> &runtime,
           std::size_t payload_bytes);
  std::shared_ptr<VulkanRuntime> runtime_;
  std::size_t maximum_payload_bytes_ = 0;
  std::unique_ptr<VulkanReusableBufferReservation> buffer_;
  VulkanDeviceBuffer prepared_bulk_buffer_;
  std::shared_ptr<VulkanInitializedBufferPool> borrowed_bulk_;
  std::shared_ptr<VulkanKvMovementStagingPool> pool_;
  std::optional<VulkanInitializedBufferPool::Lease> protected_window_;
  VulkanBufferAllocationRequirement initialized_requirement_;
  std::mutex active_mutex_;
  std::weak_ptr<TensorStorage> active_staging_;
  friend class VulkanKvLayerMovementAuthority;
};

struct VulkanKvLayerMovementAuthorityState;

// Retains the authoritative state of one already-resident physical unit.
// Callers cannot substitute a token extent independently of that authority.
struct VulkanKvResidentGrowthInput {
  std::shared_ptr<VulkanKvLayerMovementAuthorityState> authority;
};

// One complete CPU replacement for a physical K/V owner. Semantic
// aliases share these pages and therefore never duplicate the copied bytes.
class CpuKvLayerProvider final {
public:
  struct State;
  const KvPhysicalPlacementIdentity &identity() const noexcept;
  std::span<const int> semantic_layers() const noexcept;
  std::size_t page_count() const noexcept;
  std::size_t committed_bytes() const;
  HostKvTokenRangeView page_view(std::size_t index) const;
  std::size_t allocation_bytes() const noexcept;

private:
  explicit CpuKvLayerProvider(std::shared_ptr<State> state) noexcept;
  std::shared_ptr<State> state_;
  RequestPagedKvHostRange host_token_range(int begin, int count) const;
  friend class VulkanKvLayerMovementAuthority;
  friend class SettledVulkanKvLayerMovement;
  friend class VulkanKvRequestReservation;
};

class PreparedVulkanKvLayerMovement;
class SubmittedVulkanKvLayerMovement;
class SettledVulkanKvLayerMovement;

// Owns the exact quiescence and single-publication boundary for one physical
// layer. Later service integration must acquire all readers through this
// owner; this direct mechanism does not select a victim or schedule a move.
class VulkanKvLayerMovementAuthority final {
public:
  using State = VulkanKvLayerMovementAuthorityState;
  class SourceRead final {
  public:
    SourceRead() noexcept = default;
    SourceRead(const SourceRead &) = delete;
    SourceRead &operator=(const SourceRead &) = delete;
    SourceRead(SourceRead &&) noexcept;
    SourceRead &operator=(SourceRead &&) noexcept;
    ~SourceRead();
    explicit operator bool() const noexcept;

  private:
    explicit SourceRead(std::shared_ptr<State> state) noexcept;
    std::shared_ptr<State> state_;
    friend class VulkanKvLayerMovementAuthority;
  };

  VulkanKvLayerMovementAuthority(std::shared_ptr<VulkanKvPageStorage> source,
                                 KvPhysicalPlacementUnitSpec unit,
                                 int token_capacity, int committed_tokens);
  // An unpublished physical layer can start unwritten on either tier. No
  // payload, GPU page or transfer is required to establish its placement owner;
  // the complete request plan funds later capacity through the reservation.
  VulkanKvLayerMovementAuthority(std::shared_ptr<VulkanKvPageStorage> source,
                                 std::shared_ptr<VulkanRuntime> runtime,
                                 KvPhysicalPlacementUnitSpec initial_unit);

  SourceRead acquire_source_read();
  // Freezes this authority as one resident-set input; projection reads the
  // retained identity and token extent instead of accepting caller scalars.
  VulkanKvResidentGrowthInput resident_growth_input() const;
  // An appended physical runway can precede movement extent synchronization.
  // Optional promotion must defer until the exact resident page view is ready.
  std::optional<VulkanKvResidentGrowthInput>
  try_current_resident_growth_input() const;
  // Records monotonic in-page token progress at a quiescent GPU boundary and
  // invalidates the previous horizon claim before another projection.
  void advance_committed_tokens(int committed_tokens);
  // Quiescent idle retention drops speculative promotion credit while keeping
  // the settled GPU payload and its physical placement identity unchanged.
  void release_growth_projection();
  static std::size_t cpu_destination_bytes_for(
      const RequestPagedKvConfig &config, int physical_layer,
      std::size_t page_count);
  VulkanKvLayerDemotionRequirements requirements(int committed_tokens) const;
  // Actual source bytes only. This does not project or claim a GPU destination;
  // stopped packing can prepare staging before fragmented addresses relocate.
  std::size_t staging_payload_bytes(int committed_tokens) const;
  PreallocatedVulkanKvCpuDestination prepare_cpu_destination(
      const KvPhysicalPlacementIdentity &identity, int committed_tokens,
      std::size_t cpu_capacity_bytes,
      VulkanKvCpuDestinationBudget::Lease budget = {}) const;
  // A stopped joint plan can supply its already reserved empty GPU owner.
  // Preparation consumes those exact slots instead of searching for a new fit.
  VulkanKvLayerPromotionRequirements promotion_requirements(
      int committed_tokens, int promotion_horizon_tokens,
      std::span<const VulkanKvResidentGrowthInput> resident_units,
      const std::shared_ptr<VulkanKvPageStorage> &destination = {}) const;
  // Construction describes an empty destination and claims no physical range.
  // The same storage retains its later direct or stopped grant. Keep this
  // owner alive while a joint layout borrows its compaction demand.
  // Actual slot publication still belongs to the registry; no CPU data or
  // provider identity changes when the empty destination receives its ranges.
  class PromotionDestinationPlan {
  public:
    VulkanKvCompactionDemand compaction_demand() const noexcept;
    const std::shared_ptr<VulkanKvPageStorage> &storage() const noexcept {
      return storage_;
    }
    // Ordinary nonrelocating callers use the same destination and horizon.
    // A joint stopped layout instead publishes these ranges directly.
    void reserve(bool preserve_predecessor_growth = true) const;

  private:
    friend class VulkanKvLayerMovementAuthority;
    PromotionDestinationPlan(std::shared_ptr<VulkanKvPageStorage> storage,
                             int layer, int required_pages)
        : storage_(std::move(storage)), layer_(layer),
          required_pages_(required_pages) {}
    std::shared_ptr<VulkanKvPageStorage> storage_;
    int layer_, required_pages_;
  };
  PromotionDestinationPlan project_fixed_promotion_destination(
      const KvPhysicalPlacementIdentity &identity, int committed_tokens,
      int promotion_horizon_tokens, int required_token_end = 0) const;
  // Caller excludes this exact request through its placement boundary. Reserve
  // a fixed-pool runway without copying or publishing GPU pages. Dropping the
  // empty owner returns the reservation; prepare_cpu_to_gpu consumes it through
  // the same supplied-destination contract as a stopped joint layout.
  std::shared_ptr<VulkanKvPageStorage> reserve_fixed_promotion_destination(
      const KvPhysicalPlacementIdentity &identity, int committed_tokens,
      int promotion_horizon_tokens, bool preserve_predecessor_growth = true) const;
  PreparedVulkanKvLayerMovement
  prepare_gpu_to_cpu(const KvPhysicalPlacementIdentity &identity,
                     int committed_tokens, std::size_t cpu_capacity_bytes,
                     std::uint64_t staging_capacity_bytes,
                     VulkanKvMovementStaging *staging = nullptr,
                     PreallocatedVulkanKvCpuDestination *destination = nullptr);
  PreparedVulkanKvLayerMovement prepare_cpu_to_gpu(
      const KvPhysicalPlacementIdentity &identity, int committed_tokens,
      int promotion_horizon_tokens,
      std::span<const VulkanKvResidentGrowthInput> resident_units,
      std::uint64_t staging_capacity_bytes,
      VulkanKvMovementStaging *staging = nullptr,
      bool preserve_predecessor_growth = true,
      std::shared_ptr<VulkanKvPageStorage> destination = {});

  bool gpu_resident() const noexcept;
  std::uint64_t generation() const noexcept;
  // Last planned token end; a promotion runway starts here, which can lead
  // the committed extent while another request finishes its current unit.
  int growth_token_base() const noexcept;
  // Returns the authority's current KVR2.1 capacity view under its mutex.
  KvPlacementChargeProjection placement_charge() const;
  KvPhysicalPlacementIdentity placement_identity() const;
  KvPhysicalPlacementUnitSpec placement_unit() const;
  std::shared_ptr<const CpuKvLayerProvider> cpu_provider() const noexcept;
  std::shared_ptr<VulkanKvPageStorage> gpu_provider() const noexcept;

  // Prebuild the exact placement metadata for an exclusive in-registry move.
  // Publication swaps this metadata after the canonical page storage changes.
  class PreparedCompaction {
  public:
    PreparedCompaction(PreparedCompaction &&) noexcept = default;
    PreparedCompaction(const PreparedCompaction &) = delete;
    PreparedCompaction &operator=(const PreparedCompaction &) = delete;
    void validate() const;
    void publish() noexcept;

  private:
    PreparedCompaction() = default;
    friend class VulkanKvLayerMovementAuthority;
    std::shared_ptr<State> state_;
    KvPhysicalPlacementIdentity identity_;
    VulkanKvPageStorage::PublishedExtent source_extent_;
    std::vector<KvPlacementResourceCharge> charges_;
  };
  PreparedCompaction prepare_compaction(const VulkanKvFixedBufferRegistry::CompactionLayer &layer);

private:
  // The stopped request supplies its published prefix. The source and
  // replacement planes coexist until growth commits or unwinds.
  std::shared_ptr<const CpuKvLayerProvider>
  prepare_cpu_growth(int page_count, int committed_tokens, int maximum_pages,
                     VulkanKvCpuDestinationBudget *budget = nullptr) const;
  void commit_cpu_growth(std::shared_ptr<const CpuKvLayerProvider> provider,
                         int token_capacity) noexcept;
  void note_planned_tokens(int token_end);
  void synchronize_extent(int token_capacity, int committed_tokens);
  bool can_rewind_retained_prefix(int old_tokens,
                                  int prefix_tokens) const noexcept;
  void publish_retained_prefix_rewind(int old_tokens,
                                      int prefix_tokens) noexcept;
  std::shared_ptr<State> state_;
  friend class VulkanKvRequestReservation;
  friend class PreparedVulkanKvLayerMovement;
  friend class SubmittedVulkanKvLayerMovement;
  friend class SettledVulkanKvLayerMovement;
};

// Preparation owns one complete destination, shared staging allocation,
// transfer commands, heap credit, and pinned source in either direction.
// Destruction/cancel before submit leaves the current provider authoritative.
class PreparedVulkanKvLayerMovement final {
public:
  struct State;
  PreparedVulkanKvLayerMovement() noexcept;
  PreparedVulkanKvLayerMovement(const PreparedVulkanKvLayerMovement &) = delete;
  PreparedVulkanKvLayerMovement &
  operator=(const PreparedVulkanKvLayerMovement &) = delete;
  PreparedVulkanKvLayerMovement(PreparedVulkanKvLayerMovement &&) noexcept;
  PreparedVulkanKvLayerMovement &
  operator=(PreparedVulkanKvLayerMovement &&) noexcept;
  ~PreparedVulkanKvLayerMovement();

  explicit operator bool() const noexcept;
  void cancel() noexcept;
  SubmittedVulkanKvLayerMovement submit();

private:
  explicit PreparedVulkanKvLayerMovement(std::unique_ptr<State> state) noexcept;
  std::unique_ptr<State> state_;
  friend class VulkanKvLayerMovementAuthority;
};

// A submitted copy must settle its fence. Cancellation changes only the final
// disposition; it cannot drop the in-flight command or publish a destination.
class SubmittedVulkanKvLayerMovement final {
public:
  SubmittedVulkanKvLayerMovement() noexcept;
  SubmittedVulkanKvLayerMovement(const SubmittedVulkanKvLayerMovement &) =
      delete;
  SubmittedVulkanKvLayerMovement &
  operator=(const SubmittedVulkanKvLayerMovement &) = delete;
  SubmittedVulkanKvLayerMovement(SubmittedVulkanKvLayerMovement &&) noexcept;
  SubmittedVulkanKvLayerMovement &
  operator=(SubmittedVulkanKvLayerMovement &&) noexcept;
  ~SubmittedVulkanKvLayerMovement();

  explicit operator bool() const noexcept;
  void request_cancel() noexcept;
  SettledVulkanKvLayerMovement settle();

private:
  explicit SubmittedVulkanKvLayerMovement(
      std::unique_ptr<PreparedVulkanKvLayerMovement::State> state) noexcept;
  std::unique_ptr<PreparedVulkanKvLayerMovement::State> state_;
  friend class PreparedVulkanKvLayerMovement;
};

// Physical work and separately counted CPU page-layout copies for a submitted
// tier move. Host accesses can use a persistent mapping without a driver map.
struct VulkanKvMovementTransferStatistics {
  std::size_t copy_commands = 0;
  std::size_t copy_regions = 0;
  std::size_t compute_to_transfer_barriers = 0;
  std::size_t queue_submissions = 0;
  std::size_t staging_host_accesses = 0;
  std::size_t staging_maps = 0;
  std::size_t transfer_bytes = 0;
  std::size_t host_layout_copy_bytes = 0;
};

// Settlement has drained every submitted copy. Only a successful settlement
// may consume the one-shot switch authority and release the current source.
class SettledVulkanKvLayerMovement final {
public:
  SettledVulkanKvLayerMovement() noexcept;
  SettledVulkanKvLayerMovement(const SettledVulkanKvLayerMovement &) = delete;
  SettledVulkanKvLayerMovement &
  operator=(const SettledVulkanKvLayerMovement &) = delete;
  SettledVulkanKvLayerMovement(SettledVulkanKvLayerMovement &&) noexcept;
  SettledVulkanKvLayerMovement &
  operator=(SettledVulkanKvLayerMovement &&) noexcept;
  ~SettledVulkanKvLayerMovement();

  explicit operator bool() const noexcept;
  bool cancelled() const;
  bool binds(const VulkanKvLayerMovementAuthority &authority) const noexcept;
  // A nonempty layer uses one fence-delimited batch of contiguous-run copies.
  // These counters describe submitted work even when publication is cancelled.
  VulkanKvMovementTransferStatistics transfer_statistics() const;
  std::size_t transfer_batch_count() const;
  std::uint64_t settlement_microseconds() const;
  // A group can settle several transfers with the same staging window while
  // each source and destination provider awaits joint publication.
  void release_transfer_backing();
  // Publication consumes logical authority. A coordinator may leave the
  // already settled physical resources in this worker-owned object until its
  // destruction, so driver/large-source cleanup occurs outside its monitor.
  // Ordinary callers retain immediate release and may reuse staging at once.
  std::shared_ptr<const CpuKvLayerProvider>
  publish_cpu(bool retain_settled_resources = false);
  std::shared_ptr<VulkanKvPageStorage>
  publish_gpu(bool retain_settled_resources = false);

private:
  SettledVulkanKvLayerMovement(
      std::unique_ptr<PreparedVulkanKvLayerMovement::State> state,
      bool cancelled) noexcept;
  std::unique_ptr<PreparedVulkanKvLayerMovement::State> state_;
  bool cancelled_ = false;
  friend class SubmittedVulkanKvLayerMovement;
};

} // namespace vulformer

#endif
