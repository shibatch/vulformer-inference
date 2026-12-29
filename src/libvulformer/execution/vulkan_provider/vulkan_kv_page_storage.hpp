#pragma once

#include "execution/protocol/kv_buffer_byte_usage.hpp"

#include "execution/protocol/attention_workspace_usage.hpp"
#include "core/bytes/byte_range.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/service_runtime/quiescent_service_gate.hpp"
#include "kv/kv_byte_range_inventory.hpp"
#include "kv/kv_defrag_scratch_size.hpp"
#include "kv/kv_layer_placement_plan.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "vulkan_initialized_buffer_pool.hpp"
#include "vulkan_runtime.hpp"
#include <functional>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <tuple>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>

namespace vulformer {
class PreparedSingleGpuFloat32CopyBatch;
struct VulkanBufferSlice;
struct VulkanKvRangeCopyPlan;
struct CompressedRelocation;
struct CompressedRelocationPartition;
struct VulkanKvRangeRelocation;
class TensorStorage;
class VulkanKvCompactionPublication;
class VulkanKvCompactor;

enum class VulkanKvRegisteredBufferRole { Weight, Kv };
enum class VulkanKvRegisteredPageState {
  Unavailable,
  Free,
  Reserved,
  Occupied,
  Workspace,
  RetirementPending,
  SlotWorkspace,
};

// Range records keep the generation assigned when the bytes were acquired.
// The low generation bits retain the existing diagnostic representation.
class VulkanKvRegisteredPageSlot {
public:
  explicit VulkanKvRegisteredPageSlot(
      VulkanKvRegisteredPageState state = VulkanKvRegisteredPageState::Unavailable)
      noexcept : bits_(static_cast<std::uint32_t>(state)) {}

  VulkanKvRegisteredPageState state() const noexcept {
    return static_cast<VulkanKvRegisteredPageState>(bits_ & state_mask);
  }
  operator VulkanKvRegisteredPageState() const noexcept { return state(); }
  std::uint32_t generation() const noexcept {
    return static_cast<std::uint32_t>(allocation_generation() & diagnostic_generation_mask);
  }
  std::uint64_t allocation_generation() const noexcept { return bits_ >> state_bits; }
  bool operator==(const VulkanKvRegisteredPageSlot &) const = default;

private:
  static constexpr unsigned state_bits = 3;
  static constexpr std::uint32_t state_mask = (1u << state_bits) - 1;
  static_assert(static_cast<std::uint32_t>(
                    VulkanKvRegisteredPageState::SlotWorkspace) <= state_mask);
  static constexpr unsigned diagnostic_generation_bits = 32 - state_bits;
  static constexpr std::uint32_t diagnostic_generation_mask = UINT32_MAX >> state_bits;
  static constexpr std::uint64_t maximum_epoch =
      (UINT64_MAX >> state_bits) >> diagnostic_generation_bits;
  std::uint64_t bits_;
  friend class VulkanKvFixedBufferRegistry;
};
static_assert(sizeof(VulkanKvRegisteredPageSlot) == sizeof(std::uint64_t));

// A fixed buffer has one descriptor covering its complete VkBuffer. The page
// area can begin after immutable non-KV contents; only full strides in that
// area may later become KV pages. The initial role never changes this geometry.
struct VulkanKvRegisteredBufferSpec {
  vk::DeviceSize size_bytes = 0;
  std::size_t page_area_origin_bytes = 0;
  std::size_t page_area_bytes = 0;
  std::size_t page_stride_bytes = 0;
  std::size_t page_payload_bytes = 0;
  VulkanKvRegisteredBufferRole initial_role = VulkanKvRegisteredBufferRole::Kv;
};

// Exact byte occupancy and legacy reference-slot estimates are separate from
// the registry's physical driver allocation charge.
struct VulkanKvFixedBufferSnapshot {
  VulkanKvRegisteredBufferRole role = VulkanKvRegisteredBufferRole::Kv;
  bool draining = false;
  std::uint64_t role_generation = 1;
  std::size_t weight_readers = 0;
  std::size_t unavailable_pages = 0;
  std::size_t free_pages = 0;
  std::size_t reserved_pages = 0;
  std::size_t occupied_pages = 0;
  std::size_t workspace_pages = 0;
  std::size_t retirement_pending_pages = 0;
  std::size_t slot_workspace_pages = 0;
  KvBufferByteUsage usage;
};

// Byte extents refer to one detached capture. Logical KV pages can have
// different widths in the same backing; aliases do not multiply physical bytes.
struct VulkanKvRegistryLayoutSnapshot {
  struct Range {
    std::size_t byte_offset = 0, bytes = 0;
    VulkanKvRegisteredPageSlot state;
  };
  struct Buffer {
    VulkanKvRegisteredBufferSpec spec;
    VulkanKvFixedBufferSnapshot summary;
    std::uint64_t generation_epoch = 1;
    std::size_t capacity_bytes = 0;
    std::size_t free_suffix_bytes = 0;
    std::size_t retained_begin = 0;
    std::size_t retained_count = 0;
  };
  std::uint64_t identity = 0;
  std::chrono::steady_clock::time_point captured_at;
  std::vector<Buffer> buffers;
  // Each retained prefix starts at byte zero of its own backing.
  std::vector<Range> retained_ranges;
  struct SlotWorkspaceRange {
    VulkanKvPageLocation first;
    std::size_t bytes = 0;
  };
  std::vector<SlotWorkspaceRange> slot_workspace_ranges;
  std::size_t slot_workspace_pending_bytes = 0;
};

// The two contiguous physical extents selected by a residency layout.
struct VulkanKvPlaneByteExtents {
  std::size_t key_bytes = 0, value_bytes = 0;
  bool operator==(const VulkanKvPlaneByteExtents &) const = default;
};

// Geometry already resolved by the page storage owner, shared by the pool's
// read-only fit projection and atomic reservation of an entire growth set.
struct VulkanKvFixedPagePairRequirement {
  std::size_t key_payload = 0;
  std::size_t key_stride = 0;
  std::size_t value_payload = 0;
  std::size_t value_stride = 0;
  bool operator==(const VulkanKvFixedPagePairRequirement &) const = default;
  VulkanKvPlaneByteExtents byte_extents(std::size_t reference_pages) const;
  // Only the existing attention/reference-publication adapter needs this
  // reverse mapping; placement itself uses the complete byte extents.
  std::size_t reference_pages(VulkanKvPlaneByteExtents extents) const;
};

// A compatible fixed-page inventory is temporarily or intrinsically too small.
// Request admission owns that classification; this allocator reports the
// domain.
class VulkanKvFixedCapacityExceeded final : public std::length_error {
public:
  using std::length_error::length_error;
};

class VulkanKvFixedBufferRegistry;
class VulkanKvPageStorage;

// One reusable device-local page breaks move cycles. Resolve and allocate it
// before distributing the remaining heap budget to the fixed KV inventory.
class VulkanKvCompactionScratch final {
public:
  struct Plan {
    std::size_t payload_bytes = 0;
    VulkanBufferAllocationRequirement allocation;
    std::shared_ptr<VulkanRuntime> runtime;
    std::uint32_t mode = 0, amplification = 2000;
  };
  static Plan plan(const std::shared_ptr<VulkanRuntime> &runtime,
                   RequestPagedKvConfig config,
                   std::size_t minimum_bytes = kDefaultKvDefragScratchBytes);
  static std::shared_ptr<VulkanKvCompactionScratch>
  create(const std::shared_ptr<VulkanRuntime> &runtime,
         RequestPagedKvConfig config);
  // Construct from the selected scratch size without traversing geometry again.
  static std::shared_ptr<VulkanKvCompactionScratch> create(const Plan &selected);
  const VulkanDeviceBuffer &buffer() const noexcept { return buffer_; }

  const std::uint32_t mode, amplification;
private:
  VulkanKvCompactionScratch(VulkanDeviceBuffer buffer, const Plan &plan)
      : mode(plan.mode), amplification(plan.amplification), buffer_(std::move(buffer)) {}
  VulkanDeviceBuffer buffer_;
};

enum class VulkanKvCompactionSparePages { Preserve, ReleaseExcess };

struct VulkanKvCompactionDemand {
  VulkanKvPageStorage *storage = nullptr;
  int semantic_layer = 0;
  int required_pages = 0;
  // Complete target planning may discard unused reserved runway beyond the
  // declared demand. Published pages always remain part of the target.
  VulkanKvCompactionSparePages spare_pages =
      VulkanKvCompactionSparePages::Preserve;
  friend bool operator==(const VulkanKvCompactionDemand &,
                         const VulkanKvCompactionDemand &) = default;
};

enum class VulkanKvWorkspacePurpose {
  Unspecified,
  Attention,
  SplitAttention,
  RequestSlot,
  RequestSlotAuxiliary,
  ModelWeight,
  PrefillInputConversion,
  SharedExecution,
  ExecutionAttention,
  RecurrentHistory,
  MtpProjection,
  MtpSeed,
  MtpRecurrentHistory,
};

// Logical allocation role, independent of source address or creation order.
// Identical scratch roles/shapes name interchangeable slots in the target.
struct VulkanKvWorkspaceIdentity {
  RequestId request;
  VulkanKvWorkspacePurpose purpose = VulkanKvWorkspacePurpose::Unspecified;
  std::uint64_t logical_offset = 0;
  friend bool operator==(const VulkanKvWorkspaceIdentity &,
                         const VulkanKvWorkspaceIdentity &) = default;
};

// One admitted weight-reading lifetime may cover several shared physical
// buffers. Copies of its shared owner keep every range unavailable for reuse.
class VulkanKvWeightReadLease final {
public:
  ~VulkanKvWeightReadLease();
  VulkanKvWeightReadLease(const VulkanKvWeightReadLease &) = delete;
  VulkanKvWeightReadLease &operator=(const VulkanKvWeightReadLease &) = delete;

private:
  VulkanKvWeightReadLease(std::shared_ptr<VulkanKvFixedBufferRegistry> owner,
                          std::vector<std::uint32_t> buffers);
  std::shared_ptr<VulkanKvFixedBufferRegistry> owner_;
  std::vector<std::uint32_t> buffers_;
  bool active_ = false;
  friend class VulkanKvFixedBufferRegistry;
};

// Exclusive role change for one or more buffers in a registry. Preparation
// stops new source-role acquisitions for the entire group. Readiness and
// publication cover every retained reader and page. Abandonment reopens all
// sources. For KV-to-weight publication, the caller settles every reload first.
class VulkanKvBufferRoleChange final {
public:
  VulkanKvBufferRoleChange() = default;
  ~VulkanKvBufferRoleChange();
  VulkanKvBufferRoleChange(const VulkanKvBufferRoleChange &) = delete;
  VulkanKvBufferRoleChange &
  operator=(const VulkanKvBufferRoleChange &) = delete;
  VulkanKvBufferRoleChange(VulkanKvBufferRoleChange &&) noexcept;
  VulkanKvBufferRoleChange &operator=(VulkanKvBufferRoleChange &&) noexcept;
  explicit operator bool() const noexcept { return bool(owner_); }
  bool ready() const;
  bool belongs_to(const VulkanKvFixedBufferRegistry *owner) const noexcept {
    return owner_.get() == owner;
  }
  void publish();
  std::uint32_t buffer_id() const;
  std::size_t buffer_count() const noexcept { return buffers_.size(); }
  std::uint32_t buffer_id_at(std::size_t index) const {
    return buffers_.at(index).id;
  }

private:
  friend class VulkanKvFixedBufferRegistry;
  struct BufferAuthority {
    std::uint32_t id;
    std::uint64_t generation;
  };
  VulkanKvBufferRoleChange(
      std::shared_ptr<VulkanKvFixedBufferRegistry> owner,
      std::vector<BufferAuthority> buffers);
  void abandon() noexcept;
  std::shared_ptr<VulkanKvFixedBufferRegistry> owner_;
  std::vector<BufferAuthority> buffers_;
};

// One independently retained allocation for a consecutive range of pages in
// one physical layer. Later growth adds a block without copying committed KV.
struct VulkanKvPhysicalBlock {
  RequestId request;
  int storage_layer = -1;
  int first_page = -1;
  int page_count = 0;
  std::size_t key_page_stride_bytes = 0;
  std::size_t value_page_stride_bytes = 0;
  std::uint64_t runtime_identity = 0;
  std::uint64_t device_identity = 0;
  VulkanDeviceBuffer keys;
  VulkanDeviceBuffer values;
  // Fixed registrations carry their physical charge at registry construction.
  bool fixed_registration = false;

  // Counts block-owned incremental allocations. A fixed block's physical
  // allocation is already counted once by its shared registry.
  std::size_t allocation_bytes() const;
};

// One logical page view of a physical block. Holding this view pins both K/V
// allocations through the last GPU reader even if the request owner retires.
struct VulkanKvPhysicalPage {
  VulkanKvPhysicalPage() = default;
  VulkanKvPhysicalPage(std::shared_ptr<const VulkanKvPhysicalBlock> owner,
                       int index, std::uint64_t generation,
                       std::size_t key_offset, std::size_t value_offset,
                       std::size_t key_bytes, std::size_t value_bytes)
      : block(std::move(owner)), page_index(index), generation(generation),
        key_offset_bytes(key_offset), value_offset_bytes(value_offset),
        key_size_bytes(key_bytes), value_size_bytes(value_bytes) {}
  VulkanKvPhysicalPage(VulkanKvPhysicalPage &&) noexcept = default;
  VulkanKvPhysicalPage &operator=(VulkanKvPhysicalPage &&) noexcept = default;

  std::shared_ptr<const VulkanKvPhysicalBlock> block;
  int page_index = -1;
  std::uint64_t generation = 0;
  std::size_t key_offset_bytes = 0;
  std::size_t value_offset_bytes = 0;
  std::size_t key_size_bytes = 0;
  std::size_t value_size_bytes = 0;
  std::optional<VulkanKvPageLocation> key_location;
  std::optional<VulkanKvPageLocation> value_location;
  bool matches_strided_address(const VulkanKvPhysicalPage &origin,
                               std::size_t distance, std::size_t key_stride,
                               std::size_t value_stride) const noexcept;

};

// Shared construction-time storage for fixed K/V and future weight/KV buffers.
// IDs, VkBuffers, descriptor ranges and per-heap charges do not change as
// requests acquire/release pages. Only this owner allocates fixed page slots.
class VulkanKvFixedBufferRegistry final
    : public std::enable_shared_from_this<VulkanKvFixedBufferRegistry> {
  class FixedRun;
  class PublishedRange;
public:
  // A storage family's live KV-byte accounting, shared by old and replacement
  // providers. Its live byte intervals report occupied source ranges and
  // retain no physical lease.
  struct AllocationAccounting;
  using AllocationAccountingHandle = std::shared_ptr<AllocationAccounting>;
  ~VulkanKvFixedBufferRegistry();
  QuiescentServiceGate &maintenance_gate() noexcept {
    return *maintenance_gate_;
  }
  // Local backends bind their registries to the service-wide gate before any
  // request or compactor exists. A pause then covers every physical GPU owner.
  void bind_shared_maintenance_gate(std::shared_ptr<QuiescentServiceGate> gate);
  std::shared_ptr<VulkanKvCompactor> compactor();
  // Set before publishing the registry to a no-relocation serving experiment.
  void forbid_relocation() noexcept { relocation_disabled_ = true; }

  static std::shared_ptr<VulkanKvFixedBufferRegistry>
  create(std::shared_ptr<VulkanRuntime> runtime,
         std::span<const VulkanKvRegisteredBufferSpec> specs,
         const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &budget_by_heap,
         std::uint32_t other_descriptor_slots = 0,
         std::span<const VulkanDeviceBuffer> existing_buffers = {});

  enum class KvBackingLayout { SeparateStreams, SharedByteRanges };

  // Construction-time capacity from the canonical physical layer geometry.
  // Shared byte ranges allow large workspace leases across unused K/V stream
  // capacity. K/V operands still occupy independent contiguous intervals.
  static std::shared_ptr<VulkanKvFixedBufferRegistry>
  create_for_kv(std::shared_ptr<VulkanRuntime> runtime,
                RequestPagedKvConfig config, int pages_per_physical_layer,
                std::span<const VulkanDeviceBuffer> weight_buffers = {},
                std::shared_ptr<VulkanKvCompactionScratch> scratch = {},
                std::optional<std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>>
                    allocation_budget = std::nullopt,
                KvBackingLayout backing_layout = KvBackingLayout::SeparateStreams,
                std::span<const std::shared_ptr<TensorStorage>> workspace_roots = {},
                bool anv_copy_workaround = true);

  enum class WorkspaceAddress { Relocatable, Stable };
  // Copies retain one allocation. A relocatable range can move only during
  // exclusive maintenance. Stable ranges retain addresses for recorded commands.
  class WorkspaceLease {
  public:
    WorkspaceLease() = default;
    friend bool operator==(const WorkspaceLease &, const WorkspaceLease &) = default;
    explicit operator bool() const noexcept { return bool(record_); }
    bool belongs_to(const VulkanKvFixedBufferRegistry &owner) const noexcept;
    // Also accepts an unpublished lease from the same exact layout grant.
    bool matches_attention_owner(const VulkanKvFixedBufferRegistry &owner,
                                 RequestId request) const noexcept;
    std::size_t size() const noexcept;
    std::size_t offset() const noexcept;
    std::size_t charged_bytes() const noexcept;
    VulkanKvPageLocation location() const noexcept;
    const VulkanDeviceBuffer &buffer() const;
    // Called by the serialized reservation owner, never during GPU execution
    // or relocation. All extant views share one logical storage identity.
    std::shared_ptr<TensorStorage> storage() const;
    // A retained initialized pool can split a stable range into request
    // leases. It keeps this registry owner until its last request retires.
    VulkanInitializedBufferPool::RetainedBackingSpec retained_backing() const;
    void enable_release_notification() noexcept;

  private:
    struct Record;
    std::shared_ptr<Record> record_;
    friend class VulkanKvFixedBufferRegistry;
  };
  // Resolve exact retained roots once while describing a replacement. Owners
  // may be tensor roots or initialized-pool backing owners. No byte/address
  // heuristic or purpose-wide retirement is used.
  std::vector<WorkspaceLease> retain_workspace_sources(
      std::span<const std::shared_ptr<const void>> owners);
  // Runtime suballocation only: no Vulkan allocation or driver call. A missing
  // lease is unadmitted capacity pressure for the owning coordinator.
  std::optional<WorkspaceLease> try_acquire_workspace(
      std::size_t bytes, std::size_t alignment,
      bool notify_release = true,
      WorkspaceAddress address = WorkspaceAddress::Relocatable,
      VulkanKvWorkspaceIdentity identity = {},
      AllocationAccountingHandle allocation_accounting = {});

  // The physical-row layout owns this storage. The registry publishes a
  // view for providers without retaining its own lease through service Close.
  void publish_execution_attention_workspace(
      const QuiescentServiceGate::Exclusive &exclusive,
      const std::shared_ptr<TensorStorage> &storage) noexcept;
  std::shared_ptr<TensorStorage> execution_attention_workspace() const;

  using WorkspaceUsage = AttentionWorkspaceUsage;
  // All buffers in this registry share one simultaneous usage counter.
  WorkspaceUsage workspace_usage() const;
  // Only the periodic reporter consumes the interval; persistent allocations
  // seed the next interval even when no allocation event follows this call.
  WorkspaceUsage take_workspace_usage();

  // Geometry-only projection; ignores current claims, not buffer boundaries
  // or alignment. Does not reserve anything or authorize execution.
  bool workspace_fits_empty(
      std::size_t bytes, std::size_t alignment,
      WorkspaceAddress address = WorkspaceAddress::Relocatable) const;
  // Startup projection for bounded host-backed Vulkan: extend complete KV
  // capacity by shared workspace bytes using the same physical stream layout.
  static std::size_t bounded_shared_pages(
      const VulkanComputeCapabilitySnapshot &capability,
      RequestPagedKvConfig geometry, std::size_t kv_pages,
      std::size_t workspace_bytes);

  struct PlanePlacement {
    VulkanKvPageLocation origin;
    std::size_t stride = 0;
    std::size_t references = 0;
    VulkanKvPageLocation at(std::size_t index) const;
    VulkanKvPageLocation operator[](std::size_t index) const { return at(index); }
    std::size_t size() const noexcept { return references; }
    bool empty() const noexcept { return references == 0; }
    VulkanKvPageLocation front() const { return at(0); }
    bool operator==(const PlanePlacement &) const = default;
  };
  struct CompactionLayer {
    struct SourceRange {
      VulkanKvPageLocation first;
      std::size_t bytes;
      std::size_t first_page;
      std::uint64_t first_page_generation;
      std::uint64_t allocation_generation;
      VulkanKvRegisteredPageState state;
      bool value;
    };
    VulkanKvPageStorage *storage = nullptr;
    int storage_layer = 0;
    int published_pages = 0;
    std::optional<KvPlaneExtents> committed_bytes;
    // Source identity is validated against registered state and allocation
    // generations. Actual movement also holds exclusive placement authority.
    std::vector<SourceRange> source_ranges;
    AllocationAccountingHandle source_owner;
    std::size_t source_references = 0;
    std::uint64_t source_address_revision = 0, source_horizon_revision = 0;
    std::size_t source_reference_count() const noexcept {
      return source_references;
    }
    // Projection and stopped execution use identical byte demands. Packing
    // assigns one physical origin per plane, independent of its token count.
    VulkanKvPlaneByteExtents destination_extents{};
    PlanePlacement keys, values;
    // Expected at execution, including this target's declared peer-layer
    // retirements. Range identities and extents validate independently.
    std::uint64_t storage_generation = 0;
    VulkanKvFixedPagePairRequirement geometry;
    RequestId logical_request;
    VulkanKvCompactionSparePages spare_pages =
        VulkanKvCompactionSparePages::Preserve;
    // Geometry-only trial data; source observations remain with the capture.
    CompactionLayer destination_region() const;
  };
  enum class ExistingWorkspaces { Relocatable, FixedInPlace };
  struct WorkspaceRequirement {
    std::size_t bytes, alignment;
    WorkspaceAddress address = WorkspaceAddress::Relocatable;
    VulkanKvWorkspaceIdentity identity;
    AllocationAccountingHandle allocation_accounting;
    // Exact old scratch named by this replacement, held by the caller until
    // publication. Its contents are disposable only after readers retire.
    std::vector<WorkspaceLease> superseded_sources;
    friend bool operator==(const WorkspaceRequirement &,
                           const WorkspaceRequirement &) = default;
  };
  // Scalar destinations survive reader retirement without retaining a
  // snapshot of source leases or promising access to uncommitted payload.
  class CutoffLayout {
    friend class VulkanKvFixedBufferRegistry;
    using Key = std::tuple<std::array<std::uint64_t, 4>, std::size_t,
                           std::size_t, std::size_t, bool>;
    struct Slot {
      VulkanKvPageLocation first;
      std::size_t bytes;
    };
    struct SplitCutoff {};
    std::shared_ptr<const SplitCutoff> split_cutoff_;
    unsigned packing_count_ = 0;
    const VulkanKvFixedBufferRegistry *owner_ = nullptr;
    std::map<Key, std::vector<Slot>> slots_;
  };

  // Close optional split scratch before capturing the immutable inventory.
  // Destruction of the last plan releases this restriction automatically.
  bool begin_workspace_cutoff(CutoffLayout &cutoff);

  class CompactionLayout {
  public:
    CompactionLayout(CompactionLayout &&) noexcept = default;
    CompactionLayout &operator=(CompactionLayout &&) noexcept = default;
    CompactionLayout(const CompactionLayout &) = delete;
    CompactionLayout &operator=(const CompactionLayout &) = delete;
    std::span<const CompactionLayer> layers() const noexcept { return layers_; }
    struct DestinationRange {
      VulkanKvPageLocation first;
      std::size_t bytes;
    };
    // A stopped plan has selected addresses but has not claimed the free
    // intersections yet. A funded plan passes its own intersections back.
    bool preserves_workspace_lifetimes(
        std::vector<CompactionLayer> future_kv,
        std::span<const WorkspaceRequirement> future_attention,
        std::span<const AllocationAccountingHandle> sources,
        std::span<const DestinationRange> held = {}) const;
    bool moves_pages() const noexcept;
    // Address changes or newly reserved pages/workspaces need publication.
    bool requires_publication() const noexcept;
    // Existing live allocations only; a newly granted workspace is not a move.
    bool relocates_workspaces() const noexcept;
    // Prepare host tensor views over an unpublished replacement under this
    // layout's exclusive generation. Do not submit or write through them
    // until movement publication. Failed preparation leaves old views live.
    std::vector<std::shared_ptr<TensorStorage>>
    prepare_replacement_workspace_storages(
        const QuiescentServiceGate::Exclusive &exclusive,
        std::span<WorkspaceLease> attention = {}) const;

  private:
    CompactionLayout() = default;
    friend class VulkanKvRequestReservation;
    friend class VulkanKvFixedBufferRegistry;
    std::vector<std::shared_ptr<TensorStorage>> prepare_workspace_handoff(
        std::size_t stable_count, std::span<WorkspaceLease> attention) const;
    std::shared_ptr<VulkanKvFixedBufferRegistry> owner_;
    std::vector<CompactionLayer> layers_;
    struct WorkspaceMove {
      WorkspaceLease lease;
      VulkanKvPageLocation source, destination;
      std::size_t destination_bytes = 0;
      std::vector<WorkspaceLease> superseded_sources;
      bool has_source = false;
    };
    std::vector<WorkspaceMove> workspaces_;
    std::vector<WorkspaceMove> superseded_workspaces_;
    // Immutable source-to-replacement identity index, built with the demand.
    std::unordered_map<const WorkspaceLease::Record *, const WorkspaceLease::Record *>
        superseded_sources_;
    std::vector<WorkspaceLease> stable_workspaces_;
    std::size_t new_workspace_count_ = 0;
    // Pure target projection only: these selected logical families may still
    // retain obsolete sources after their current provider changes tier.
    std::vector<AllocationAccountingHandle> projected_source_families_;
    // KV source credit alone does not retire that owner's attention scratch.
    // Only explicitly declared replacement requirements supply this list.
    std::vector<AllocationAccountingHandle> projected_workspace_replacements_;
    void record_projected_workspace_replacements(
        std::span<const WorkspaceRequirement> requirements);
    std::vector<WorkspaceMove> projected_workspace_sources_;
    std::vector<std::uint32_t> restoring_weight_roots_;
    std::uint64_t maintenance_generation_ = 0;
  };
  class AllocationGrant;
  class CompactionMovement {
  public:
    ~CompactionMovement();
    CompactionMovement(CompactionMovement &&) noexcept;
    CompactionMovement(const CompactionMovement &) = delete;
    CompactionMovement &operator=(const CompactionMovement &) = delete;
    // Published leases follow the input requirement order. No caller may
    // use a planned address before the joint move has completed.
    WorkspaceLease workspace_allocation(std::size_t index) const;
    // Prepare views for the stable prefix and optional request attention
    // grants that follow it. Use their bytes only after layout publication.
    std::vector<std::shared_ptr<TensorStorage>> prepare_stable_workspace_views(
        const QuiescentServiceGate::Exclusive &exclusive, std::size_t count,
        std::span<WorkspaceLease> attention = {});
    std::size_t copy_bytes() const noexcept { return copy_bytes_; }
    std::size_t scratch_copies() const noexcept { return scratch_copies_; }
    const CompactionLayout &layout() const noexcept { return layout_; }
    // Check later storage lifetimes around the stable destinations this
    // movement already owns, without changing those destinations.
    bool preserves_workspace_lifetimes(
        std::vector<CompactionLayer> future_kv,
        std::span<const WorkspaceRequirement> future_attention,
        std::span<const AllocationAccountingHandle> sources) const;
    // Retain exact free destination extents until publication or cancellation.
    // The caller keeps the stopped source owners and this Exclusive alive.
    void reserve_destinations(const QuiescentServiceGate::Exclusive &exclusive);
    bool execute_and_publish(const QuiescentServiceGate::Exclusive &exclusive,
                             const std::function<bool()> &cancelled);

  private:
    friend class VulkanKvFixedBufferRegistry;
    friend class AllocationGrant;
    friend class VulkanKvCompactor;
    friend class VulkanKvRequestReservation;
    explicit CompactionMovement(CompactionLayout layout);
    void validate_exclusive(const QuiescentServiceGate::Exclusive &exclusive) const;
    bool execute_reserved(const std::function<bool()> &cancelled);
    void prepare_scoped(const QuiescentServiceGate::Work &work);
    void validate_scoped(const QuiescentServiceGate::Work &work) const;
    bool execute_scoped(const QuiescentServiceGate::Work &work,
                        const std::function<bool()> &cancelled);
    std::shared_ptr<TensorStorage> prepare_scoped_workspace_storage();
    CompactionLayout layout_;
    struct PendingSlotWorkspace;
    std::unique_ptr<PendingSlotWorkspace> pending_slot_workspace_;
    struct ReservedDestinations;
    std::unique_ptr<ReservedDestinations> reserved_destinations_;
    std::unique_ptr<ReservedDestinations> borrowed_scratch_;
    std::vector<VulkanKvRangeRelocation> relocations_;
    std::vector<VulkanBufferSlice> scratch_regions_;
    std::vector<std::size_t> scratch_region_bytes_;
    std::vector<VulkanKvRangeRelocation> replay_extents_;
    std::string reuse_replay_;
    std::unique_ptr<VulkanKvRangeCopyPlan> movement_program_;
    std::unique_ptr<CompressedRelocation> compressed_program_;
    std::unique_ptr<CompressedRelocationPartition> compressed_partition_;
    VulkanDeviceBuffer host_scratch_;
    std::unique_ptr<PreparedSingleGpuFloat32CopyBatch> copies_;
    std::size_t copy_bytes_ = 0, scratch_copies_ = 0;
    bool executed_ = false;
    bool scoped_prepared_ = false;
    struct Replacement {
      std::vector<std::shared_ptr<PublishedRange>> published;
      std::vector<std::shared_ptr<FixedRun>> runway;
    };
    std::vector<Replacement> replacements_;
    std::vector<std::unique_ptr<VulkanKvCompactionPublication>> publications_;
  };
  // Exact source-free allocation, equivalent to ordinary pool suballocation.
  // The caller owns the unpublished KV providers through publication. It
  // moves no existing allocation, so it does not require a maintenance drain.
  class AllocationGrant {
  public:
    AllocationGrant(AllocationGrant &&) noexcept = default;
    AllocationGrant(const AllocationGrant &) = delete;
    AllocationGrant &operator=(const AllocationGrant &) = delete;
    std::vector<WorkspaceLease> publish() &&;
  private:
    friend class VulkanKvFixedBufferRegistry;
    explicit AllocationGrant(CompactionMovement movement);
    std::optional<CompactionMovement> movement_;
  };
  std::optional<AllocationGrant> try_reserve_allocations(
      std::span<const VulkanKvCompactionDemand> new_kv,
      std::span<const WorkspaceRequirement> workspaces);

  CompactionMovement
  prepare_compaction_movement(const QuiescentServiceGate::Exclusive &exclusive,
                              CompactionLayout layout);
  // Select the complete layout under the ordinary gate authority. The caller
  // excludes mutation of the named KV owners. Reserve free intersections
  // before closing admission. Retiring source bytes remain charged until the
  // planned CPU transfers and all old readers settle.
  std::optional<CompactionMovement> try_reserve_compaction(
      const QuiescentServiceGate::Work &work,
      std::span<const VulkanKvCompactionDemand> demands,
      std::span<const WorkspaceRequirement> workspaces,
      std::string *failure_diagnostic,
      std::span<const VulkanKvCompactionDemand> retiring = {},
      ExistingWorkspaces existing_workspaces = ExistingWorkspaces::Relocatable,
      const CutoffLayout *binding = nullptr);
  void prepare_reserved_compaction(
      const QuiescentServiceGate::Exclusive &exclusive,
      CompactionMovement &movement);
  // The caller keeps storage owners and their placement boundaries alive.
  // Unknown occupied/reserved slots remain obstacles, never spare capacity.
  std::optional<CompactionLayout>
  plan_compaction(const QuiescentServiceGate::Exclusive &exclusive,
                  std::span<const VulkanKvCompactionDemand> demands,
                  std::span<const WorkspaceRequirement> workspaces = {},
                  std::string *failure_diagnostic = nullptr,
                  std::span<const std::uint32_t> restoring_weight_roots = {});
  // Workspace-only use of the common packer: keep unnamed owners fixed,
  // retain the exact superseded sources and retire them at publication.
  // Required next attention windows belong to this same complete layout.
  std::optional<CompactionLayout> plan_execution_workspace_replacement(
      const QuiescentServiceGate::Exclusive &exclusive,
      std::span<const WorkspaceRequirement> workspaces,
      std::span<const WorkspaceRequirement> next_attention = {});
  bool execution_workspace_replacement_fits(
      std::span<const WorkspaceRequirement> workspaces,
      std::vector<CompactionLayer> future_kv,
      std::span<const WorkspaceRequirement> future_attention,
      std::span<const WorkspaceRequirement> next_attention = {},
      std::span<const AllocationAccountingHandle> sources = {},
      ExistingWorkspaces existing_workspaces = ExistingWorkspaces::Relocatable);
  // Optimistic capacity bounds with movable KV and retiring execution backing
  // credited together. The exact replacement or compaction still needs a grant.
  bool execution_workspace_replacement_satisfies_capacity_bounds(
      std::span<const WorkspaceRequirement> workspaces,
      std::span<const WorkspaceRequirement> next_attention,
      std::vector<CompactionLayer> future_kv,
      std::span<const AllocationAccountingHandle> source_families);
  // With local execution readers retired, a direct grant may recycle only
  // the stable workspace it already owns. It cannot move KV or other leases.
  std::vector<std::shared_ptr<TensorStorage>> prepare_local_execution_workspace(
      const QuiescentServiceGate::Work &work, CompactionMovement &movement,
      std::span<WorkspaceLease> attention);
  void publish_local_execution_workspace(
      const QuiescentServiceGate::Work &work, CompactionMovement &movement,
      const std::shared_ptr<TensorStorage> &attention);
  // Lock the exact target and retain its old backing before closing the
  // execution gate. Closing the gate is still the coordinator's decision.
  std::optional<CompactionMovement> try_reserve_execution_workspace_replacement(
      const QuiescentServiceGate::Work &work,
      std::span<const WorkspaceRequirement> workspaces,
      std::span<const WorkspaceRequirement> next_attention = {});
  void prepare_reserved_execution_workspace_replacement(
      const QuiescentServiceGate::Exclusive &exclusive,
      CompactionMovement &movement);
  bool publish_reserved_execution_workspace_replacement(
      const QuiescentServiceGate::Exclusive &exclusive,
      CompactionMovement &movement);
  // Resolve the exact complete target while treating selected GPU sources as
  // retired. Planning claims nothing. Retain this Exclusive generation through
  // D2H and prepare the returned layout only after those sources' last readers
  // release; normal destination validation checks that handoff before copying.
  std::optional<CompactionLayout> plan_compaction_after_retirement(
      const QuiescentServiceGate::Exclusive &exclusive,
      std::span<const VulkanKvCompactionDemand> surviving,
      std::span<const VulkanKvCompactionDemand> retiring,
      std::span<const WorkspaceRequirement> workspaces = {},
      std::string *failure_diagnostic = nullptr,
      std::span<const std::uint32_t> restoring_weight_roots = {},
      std::span<const AllocationAccountingHandle> protected_workspaces = {});
  // Capture only while the caller excludes mutation of these request owners.
  // Preview consumes immutable observations and never dereferences storage.
  std::vector<CompactionLayer> capture_compaction_layers(
      std::span<const VulkanKvCompactionDemand> demands) const;
  bool compaction_layout_available(std::vector<CompactionLayer> layers);
  const std::shared_ptr<VulkanKvCompactionScratch> &compaction_scratch() const {
    return compaction_scratch_;
  }

  // Largest KV-only default that fits split stream descriptors, leaving the
  // fixed attention operation's other bindings available. Does not allocate.
  static int
  descriptor_limited_kv_pages(const VulkanComputeCapabilitySnapshot &capability,
                              RequestPagedKvConfig config,
                              int maximum_pages_per_physical_layer,
                              std::span<const std::size_t> weight_root_bytes = {},
                              KvBackingLayout backing_layout = KvBackingLayout::SeparateStreams,
                              std::size_t workspace_roots = 0);

  // Same physical growth/alignment and descriptor bounds for startup preview
  // and allocation. Budgets already exclude weights and other service owners.
  static int page_capacity_for_budget(
      const std::shared_ptr<VulkanRuntime> &runtime,
      const RequestPagedKvConfig &geometry,
      const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &available,
      int maximum_pages_per_physical_layer,
      std::span<const std::size_t> weight_root_bytes = {},
      KvBackingLayout backing_layout = KvBackingLayout::SeparateStreams,
      std::size_t workspace_roots = 0);

  // Exact new backing charge for an explicit separate-stream KV pool.
  // Fixed resources such as compaction scratch are priced by their own plans.
  static std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
  project_separate_kv_bytes_by_heap(const std::shared_ptr<VulkanRuntime> &runtime,
                                   const RequestPagedKvConfig &geometry,
                                   int pages_per_physical_layer);

  // Returns no lease when one selected buffer cannot supply weights.
  std::shared_ptr<VulkanKvWeightReadLease>
  try_borrow_weights(std::span<const std::uint32_t> buffers);
  VulkanKvBufferRoleChange
  prepare_role_change(std::uint32_t buffer,
                      VulkanKvRegisteredBufferRole destination);
  VulkanKvBufferRoleChange
  try_prepare_role_change(std::uint32_t buffer,
                          VulkanKvRegisteredBufferRole destination);
  // The placement owner supplies a nonempty set of strictly increasing IDs.
  // An unavailable member leaves the entire source available as before.
  VulkanKvBufferRoleChange
  try_prepare_role_change(std::span<const std::uint32_t> buffers,
                          VulkanKvRegisteredBufferRole destination);
  std::size_t buffer_count() const noexcept;
  // Geometry-only admission projection, using the same interval packer as
  // stopped movement. Ignore occupancy, not initialized buffer boundaries.
  bool fits_empty_contiguous_horizons(RequestPagedKvConfig config,
                                      std::span<const int> request_pages,
                                      std::span<const WorkspaceRequirement> workspaces = {});
  // A startup projection uses current backing, including stable slot ranges.
  // It describes new KV intervals without claiming or moving any live data.
  std::vector<CompactionLayer> contiguous_horizon_regions(
      RequestPagedKvConfig config, std::span<const int> request_pages) const;
  bool fits_contiguous_horizons(RequestPagedKvConfig config,
                                std::span<const int> request_pages,
                                std::span<const WorkspaceRequirement> workspaces,
                                bool empty_inventory);
  // Known source pages may be relocated; omitted owners remain obstacles.
  bool contiguous_layout_fits(std::vector<CompactionLayer> layers,
                              bool empty_inventory = false,
                              std::span<const WorkspaceRequirement> workspaces = {});
  struct ProjectionSourceObservation {
    const char *reason = nullptr;
    RequestId request;
    int storage_layer = -1;
    int page = -1;
    std::uint64_t page_generation = 0;
    VulkanKvPageLocation location;
    std::size_t bytes = 0;
    std::optional<VulkanKvRegisteredPageState> expected_state;
    std::optional<VulkanKvRegisteredPageState> observed_state;
  };
  struct WorkspaceLifetime {
    std::vector<CompactionLayer> layers;
    std::vector<WorkspaceRequirement> attention;
    std::vector<AllocationAccountingHandle> sources;
    bool active = false;
  };
  // One read-only invocation's validated source/free-range observation. Fits
  // may vary destination geometry and desired workspace without rescanning
  // physical leases. This is not a grant and must not be cached across reviews;
  // actual destination acquisition retains its ordinary live validation.
  class LayoutProjection {
  public:
    // A supplied active lifetime consumes its projected layers. Refusal
    // discards this candidate, including any packed address selection.
    bool plan_cutoff(CutoffLayout &cutoff,
                     std::span<const WorkspaceRequirement> workspaces = {},
                     std::string *failure_diagnostic = nullptr,
                     WorkspaceLifetime *future = nullptr) const;
    bool fits(std::span<const WorkspaceRequirement> workspaces = {}) const;
    bool fits(std::vector<CompactionLayer> destinations,
              std::span<const WorkspaceRequirement> workspaces = {},
              std::span<const std::uint32_t> released_weight_roots = {},
              std::span<const WorkspaceLease> released_weight_ranges = {},
              std::string *failure_diagnostic = nullptr) const;

  private:
    bool check(std::vector<CompactionLayer> destinations,
               std::span<const WorkspaceRequirement> workspaces,
               std::span<const std::uint32_t> released_weight_roots,
               std::span<const WorkspaceLease> released_weight_ranges,
               std::string *failure_diagnostic, bool capacity_bounds,
               CutoffLayout *cutoff = nullptr, WorkspaceLifetime *future = nullptr) const;
    struct State;
    explicit LayoutProjection(std::shared_ptr<const State> state)
        : state_(std::move(state)) {}
    std::shared_ptr<const State> state_;
    friend class VulkanKvFixedBufferRegistry;
  };
  // Keep cached KV sources coherent through registry validation. Writers take
  // this around metadata publication or withdrawal, outside GPU waits.
  std::unique_lock<std::mutex> lock_compaction_source_inventory() {
    return std::unique_lock(compaction_source_inventory_mutex_);
  }
  LayoutProjection require_layout_projection(
      std::vector<CompactionLayer> sources, bool empty_inventory = false,
      std::span<const WorkspaceRequirement> workspaces = {},
      std::span<const AllocationAccountingHandle> source_families = {},
      ExistingWorkspaces existing_workspaces = ExistingWorkspaces::Relocatable,
      RequestId incoming_request = {});
  std::optional<LayoutProjection> capture_layout_projection(
      std::vector<CompactionLayer> sources, bool empty_inventory = false,
      std::span<const WorkspaceRequirement> workspaces = {},
      std::span<const AllocationAccountingHandle> source_families = {},
      ProjectionSourceObservation *observation = nullptr,
      ExistingWorkspaces existing_workspaces = ExistingWorkspaces::Relocatable);
  // The diagnostic path preserves a rejected observation for inspection.
  // Required decisions use require_layout_projection. A complete target
  // supplies its selected source families, including held old providers.
  // Omitted families remain fixed obstacles, and a projection grants no bytes.
  std::optional<bool> project_contiguous_layout(
      std::vector<CompactionLayer> layers, bool empty_inventory = false,
      std::span<const WorkspaceRequirement> workspaces = {},
      std::span<const AllocationAccountingHandle> source_families = {},
      ProjectionSourceObservation *observation = nullptr,
      ExistingWorkspaces existing_workspaces = ExistingWorkspaces::Relocatable);
  int initialized_pages_per_physical_layer() const noexcept {
    return initialized_pages_per_physical_layer_;
  }
  const VulkanDeviceBuffer &buffer(std::uint32_t id) const;
  // Immutable physical-buffer metadata; page location and reader leases remain
  // request-owned and must still be validated at every attention invocation.
  const std::shared_ptr<TensorStorage> &buffer_storage(std::uint32_t id) const;
  const VulkanKvRegisteredBufferSpec &spec(std::uint32_t id) const;
  // Resolve a registered physical location independently of its caller's
  // logical KV geometry. Shared workspace uses this same address authority.
  std::size_t offset_bytes(VulkanKvPageLocation location) const;
  vk::DescriptorBufferInfo descriptor(std::uint32_t id) const;
  std::size_t capacity_bytes(std::uint32_t id) const;
  std::size_t free_bytes(std::uint32_t id) const;
  std::size_t diagnostic_free_bytes() const;
  std::uint64_t completed_defragmentations() const noexcept {
    return completed_defragmentations_.load(std::memory_order_relaxed);
  }
  struct PrefillHeapPressure {
    std::uint64_t charged_data_bytes;
    std::uint64_t shared_execution_bytes;
    std::uint64_t free_pool_bytes;
    bool attention_ranges_fit;
  };
  // Observe the heap and plan the required attention extents against the same
  // free intervals. No range is granted and no live allocation moves.
  std::optional<PrefillHeapPressure> try_prefill_heap_pressure(
      std::span<const VulkanKvByteRangeGeometry> attention = {}) const;
  // Mandatory admission reads the same registry inventory under its metadata lock.
  PrefillHeapPressure prefill_heap_pressure() const;
  std::size_t page_capacity(std::uint32_t id) const;
  std::size_t free_pages(std::uint32_t id) const;
  // Legacy reference-slot diagnostic only. Mixed-size placement uses aligned
  // free byte ranges and the requested geometry, never this rounded count.
  std::size_t diagnostic_free_reference_slots() const;
  VulkanKvFixedBufferSnapshot snapshot(std::uint32_t id) const;
  std::optional<VulkanKvRegistryLayoutSnapshot>
  try_observe_layout(std::size_t range_budget) const;
  // One pooled byte resource across eligible backing geometries. Free/total
  // budgets differ in reusable occupancy, not reference-page format classes.
  KvPlacementResourceIdentity resource() const;
  std::vector<KvPlacementResourceBudget>
  placement_budgets(bool free_only = true) const;
  // Sample free bytes plus these exact movable owners atomically with release.
  // Include these owners' relocatable attention scratch as source capacity;
  // foreign allocations and stable workspace remain charged.
  std::vector<KvPlacementResourceBudget> placement_budgets_for_movable_allocations(
      std::span<const AllocationAccountingHandle> owners) const;
  std::vector<KvPlacementResourceCharge>
  growth_charges(const VulkanKvFixedPagePairRequirement &geometry,
                 int page_count) const;
  std::vector<KvPlacementResourceCharge> compaction_charges(const CompactionLayer &layer) const;
  VulkanKvRegisteredPageState page_state(VulkanKvPageLocation location) const;
  const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &
  charge_by_heap() const noexcept {
    return charge_by_heap_;
  }

  // Imports share existing allocation identity; only unaccounted allocations
  // add to a request's immutable backend heap baseline.
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> additional_charge_by_heap(
      const VulkanRequestHeapCapacityBaseline &baseline) const;

private:
  friend class VulkanKvPageStorage;
  friend class VulkanKvRequestReservation;
  friend class VulkanKvWeightReadLease;
  friend class VulkanKvBufferRoleChange;
  bool role_change_ready(
      std::span<const VulkanKvBufferRoleChange::BufferAuthority> buffers) const;
  void finish_role_change(
      std::span<const VulkanKvBufferRoleChange::BufferAuthority> buffers,
      bool publish);
  void release_weight_readers(std::span<const std::uint32_t> buffers) noexcept;
  struct Entry;

  struct Pair {
    VulkanKvPageLocation key;
    VulkanKvPageLocation value;
  };

  std::shared_ptr<QuiescentServiceGate> maintenance_gate_ =
      std::make_shared<QuiescentServiceGate>();
  explicit VulkanKvFixedBufferRegistry(std::shared_ptr<VulkanRuntime> runtime);
  struct GrowthInterval {
    VulkanKvFixedPagePairRequirement geometry;
    std::size_t count;
    std::optional<Pair> adjacent_origin;
    Pair at(const Pair &origin, std::size_t index) const;
    VulkanKvByteRangeGeometry plane_extent(bool value) const;
  };
  std::vector<Pair> select_origins(std::span<const GrowthInterval> intervals,
                                   bool contiguous, bool preserve_predecessor_growth) const;
  std::vector<std::shared_ptr<FixedRun>> acquire_runs(
      const AllocationAccountingHandle &owner, std::span<const GrowthInterval> intervals,
      bool contiguous, bool preserve_predecessor_growth);
  std::vector<KvPlacementResourceCharge> owner_range_charges(
      const VulkanKvFixedPagePairRequirement &geometry, std::size_t published,
      std::size_t runway) const;
  void ensure_growth_capacity(std::span<const GrowthInterval> intervals) const;
  void release_unassigned_run(const FixedRun &run, std::size_t begin) noexcept;
  PrefillHeapPressure prefill_heap_pressure_locked(
      std::span<const VulkanKvByteRangeGeometry> attention) const;
  std::uint64_t placement_capacity_bytes_locked(
      bool free_only, std::optional<std::uint32_t> heap = {}) const;
  void validate_accounting_owner(const AllocationAccountingHandle &owner) const;
  void update_owner_live_range_locked(const AllocationAccountingHandle &owner,
                                      VulkanKvPageLocation first,
                                      std::size_t bytes, bool active) noexcept;
  void capture_compaction_source_ranges(CompactionLayer &layer,
                                        const VulkanKvPageStorage &storage) const;
  // Add inactive demands to the private layout; publication alone claims pages.
  bool append_workspace_requirements(
      CompactionLayout &layout,
      std::span<const WorkspaceRequirement> requirements);
  void track_planned_workspaces(const CompactionLayout &layout);
  std::shared_ptr<TensorStorage> workspace_storage(
      const std::shared_ptr<WorkspaceLease::Record> &record);
  // Construction consumes these existing whole-buffer views in the listed
  // consecutive registry slots, before any free ranges become visible.
  static std::shared_ptr<VulkanKvFixedBufferRegistry> create_registered_buffers(
      std::shared_ptr<VulkanRuntime> runtime,
      std::span<const VulkanKvRegisteredBufferSpec> specs,
      const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &budget_by_heap,
      std::uint32_t other_descriptor_slots,
      std::span<const VulkanDeviceBuffer> existing_buffers,
      std::size_t first_workspace,
      std::span<const std::shared_ptr<TensorStorage>> workspace_roots);
  void adopt_startup_workspace_roots(
      std::size_t first,
      std::span<const std::shared_ptr<TensorStorage>> workspace_roots);
  void release_workspace(const WorkspaceLease::Record &record) noexcept;
  void release_workspace_locked(const WorkspaceLease::Record &record) noexcept;
  void publish_workspace_range_locked(WorkspaceLease::Record &record) noexcept;
  void add_legacy_workspace_slots_locked(std::size_t pages) noexcept;
  WorkspaceUsage workspace_usage_;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> shared_execution_bytes_by_heap_{};
  std::optional<VulkanKvPageLocation> select_workspace_range_locked(
      const VulkanKvByteRangeGeometry &geometry,
      bool empty_inventory, WorkspaceAddress address) const;
  void validate_compaction(
      const CompactionLayout &layout,
      const CompactionMovement::ReservedDestinations *reserved = nullptr) const;
  void validate_compaction_locked(
      const CompactionLayout &layout,
      const CompactionMovement::ReservedDestinations *reserved,
      CompactionMovement::ReservedDestinations *collect_free_destinations,
      std::vector<VulkanKvByteRanges> *unassigned = nullptr) const;
  // Coalesced validated byte ranges reusable after preserving their sources.
  // Omitted owners remain obstacles; no physical page state changes here.
  using CompactionSourceRanges =
      std::vector<std::vector<bytes::SizeByteRange>>;
  enum class CompactionSources { ExistingOrNew, NewOnly };
  std::optional<CompactionLayout> select_compaction_layout(
      std::span<const VulkanKvCompactionDemand> surviving,
      std::span<const VulkanKvCompactionDemand> retiring,
      std::span<const WorkspaceRequirement> workspaces,
      std::string *failure_diagnostic,
      std::span<const std::uint32_t> restoring_weight_roots,
      std::span<const AllocationAccountingHandle> protected_workspaces,
      CompactionMovement::ReservedDestinations *grant = nullptr,
      ExistingWorkspaces existing_workspaces = ExistingWorkspaces::Relocatable,
      CompactionSources sources = CompactionSources::ExistingOrNew,
      const CutoffLayout *binding = nullptr);
  std::optional<CompactionSourceRanges>
  compaction_source_ranges_locked(const CompactionLayout &layout,
                                 bool verify_storage = true,
                                 ProjectionSourceObservation *observation = nullptr) const;
  bool pack_compaction(CompactionLayout &layout, bool verify_storage,
                       bool empty_inventory = false,
                       std::string *failure_diagnostic = nullptr,
                       bool *sources_current = nullptr,
                       ProjectionSourceObservation *source_observation = nullptr,
                       std::span<const AllocationAccountingHandle>
                           protected_workspaces = {},
                       CompactionMovement::ReservedDestinations *grant = nullptr,
                       ExistingWorkspaces existing_workspaces = ExistingWorkspaces::Relocatable,
                       const CutoffLayout *binding = nullptr);
  void claim_packed_compaction_locked(
      const CompactionLayout &layout,
      CompactionMovement::ReservedDestinations &grant);
  struct PackingInventory;
  bool supersedes_workspace(
      const CompactionLayout &layout, const WorkspaceLease::Record &record) const noexcept;
  std::optional<PackingInventory>
  capture_packing_inventory_locked(CompactionLayout &layout,
                                   bool verify_storage, bool empty_inventory,
                                   ProjectionSourceObservation *observation,
                                   std::shared_ptr<WorkspaceLease::Record> &capture_guard,
                                   ExistingWorkspaces existing_workspaces,
                                   std::span<const AllocationAccountingHandle>
                                       protected_workspaces = {});
  enum class PackingMode { Place, CheckFit, CapacityBounds };
  bool pack_compaction_regions(CompactionLayout &layout,
                               const PackingInventory &inventory,
                               PackingMode mode,
                               std::string *failure_diagnostic = nullptr,
                               CutoffLayout *capture = nullptr,
                               const CutoffLayout *binding = nullptr);
  // Only the semantic owner may prepare a live move. All other allocations,
  // including old workspaces of the selected request, remain fixed.
  std::optional<CompactionMovement> try_reserve_scoped_compaction(
      const QuiescentServiceGate::Work &work, CompactionLayout layout,
      const WorkspaceRequirement *workspace, std::string &refusal,
      std::vector<CompactionLayer> retiring_layers);
  std::vector<VulkanKvRangeRelocation>
  compaction_relocations(const CompactionLayout &layout) const;
  void plan_compaction_scratch(CompactionMovement &movement);
  void plan_compaction_copy_program(CompactionMovement &movement);
  void initialize_compaction_movement(CompactionMovement &movement);
  void publish_compaction(CompactionMovement &movement) noexcept;
  std::shared_ptr<VulkanRuntime> runtime_;
  std::shared_ptr<VulkanKvCompactionScratch> compaction_scratch_;
  std::weak_ptr<VulkanKvCompactor> compactor_;
  std::mutex compaction_source_inventory_mutex_;
  bool relocation_disabled_ = false;
  bool split_anv_compaction_copies_ = false;
  std::vector<Entry> buffers_;
  std::vector<std::weak_ptr<WorkspaceLease::Record>> workspaces_;
  mutable std::mutex execution_attention_workspace_mutex_;
  std::weak_ptr<TensorStorage> execution_attention_workspace_;
  std::list<VulkanKvRegistryLayoutSnapshot::SlotWorkspaceRange> slot_workspace_ranges_;
  std::size_t slot_workspace_pending_bytes_ = 0;
  int initialized_pages_per_physical_layer_ = 0;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> charge_by_heap_{};
  std::vector<KvPlacementResourceCharge>
  resource_charges(std::uint64_t bytes, bool growth) const;
  std::weak_ptr<const CutoffLayout::SplitCutoff> split_cutoff_;
  std::size_t split_publications_ = 0;
  mutable std::mutex mutex_;
  std::atomic<std::uint64_t> completed_defragmentations_{0};
};

// Groups one growth transaction's exact driver charges by physical heap.
struct VulkanKvGrowthAllocationPlan {
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> bytes_by_heap{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> capacity_by_heap{};
  std::uint64_t total_bytes = 0;
  void add(const VulkanKvGrowthAllocationPlan &source);
};

// Binds a caller-supplied token horizon to the exact page count and physical
// heap charges derived by the storage owner.
struct VulkanKvTokenHorizonProjection {
  int required_page_count = 0;
  VulkanKvGrowthAllocationPlan growth;
};

// Prepares device-local K/V backing without publishing request visibility.
// The request controller still owns candidate commit/discard and may transfer
// a complete physical layer to a later placement owner only after last use.
class VulkanKvPageStorage {
  class DedicatedRange;
  using DedicatedGrant = std::shared_ptr<const DedicatedRange>;
  using PublishedFixedRange = VulkanKvFixedBufferRegistry::PublishedRange;
public:
  // Owns prepared backing before the request publishes its new token extent.
  // Dropping the preparation leaves all existing planes intact.
  class PreparedGrowth {
  public:
    PreparedGrowth() noexcept = default;
    PreparedGrowth(const PreparedGrowth &) = delete;
    PreparedGrowth &operator=(const PreparedGrowth &) = delete;
    PreparedGrowth(PreparedGrowth &&other) noexcept;
    PreparedGrowth &operator=(PreparedGrowth &&other) noexcept;

    std::size_t added_allocation_bytes() const noexcept {
      return added_allocation_bytes_;
    }
    int target_page_count() const noexcept { return target_page_count_; }

  private:
    friend class VulkanKvPageStorage;
    friend class VulkanKvRequestReservation;
    VulkanKvPageStorage *owner_ = nullptr;
    int base_page_count_ = 0;
    int target_page_count_ = 0;
    std::uint64_t transfer_generation_ = 0;
    std::size_t added_allocation_bytes_ = 0;
    int selected_layer_ = -1;
    bool replaces_dedicated_ = false;
    struct FixedPublication {
      std::shared_ptr<VulkanKvFixedBufferRegistry::FixedRun> reservation;
      std::shared_ptr<PublishedFixedRange> destination;
      std::size_t start;
      std::size_t count;
      bool extends_destination;
    };
    std::vector<std::vector<FixedPublication>> fixed_publications_;
    std::vector<std::uint64_t> horizon_revisions_;
    std::vector<DedicatedGrant> dedicated_;
    std::vector<std::vector<std::shared_ptr<VulkanKvFixedBufferRegistry::FixedRun>>> reserved_runs_;
  };

  // Caller retains the canonical request placement boundary throughout this
  // operation. Existing immutable readers may survive publication; writers may
  // not. The shared copy owner supplies all physical submission/fence behavior.
  class PreparedRelocation {
  public:
    PreparedRelocation();
    ~PreparedRelocation();
    PreparedRelocation(const PreparedRelocation &) = delete;
    PreparedRelocation &operator=(const PreparedRelocation &) = delete;
    PreparedRelocation(PreparedRelocation &&) noexcept;
    PreparedRelocation &operator=(PreparedRelocation &&) noexcept;
    std::size_t copy_bytes() const noexcept;
    bool execute_and_publish(const std::function<bool()> &cancelled);

  private:
    friend class VulkanKvPageStorage;
    struct Replacement {
      int layer;
      std::size_t published;
      std::size_t reserved;
      std::uint64_t horizon_revision;
      std::vector<std::shared_ptr<PublishedFixedRange>> destination;
      std::vector<std::shared_ptr<VulkanKvFixedBufferRegistry::FixedRun>> runway;
    };
    VulkanKvPageStorage *owner_ = nullptr;
    std::uint32_t source_buffer_ = 0;
    std::uint64_t role_generation_ = 0;
    std::uint64_t generation_ = 0;
    std::vector<Replacement> replacements_;
    std::unique_ptr<PreparedSingleGpuFloat32CopyBatch> copies_;
  };
  PreparedRelocation prepare_relocation(std::uint32_t draining_buffer,
                                          std::optional<int> committed_tokens = {});
  bool layer_uses_buffer(int storage_layer, std::uint32_t buffer) const;

  VulkanKvPageStorage(std::shared_ptr<VulkanRuntime> runtime,
                      RequestPagedKvConfig config);
  VulkanKvPageStorage(
      std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
      int retained_storage_layer,
      std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers = {},
      VulkanKvFixedBufferRegistry::AllocationAccountingHandle allocation_accounting = {});
  VulkanKvPageStorage(
      std::shared_ptr<VulkanRuntime> runtime, RequestPagedKvConfig config,
      std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers);

  const RequestPagedKvConfig &config() const noexcept { return config_; }
  const std::shared_ptr<VulkanRuntime> &runtime() const noexcept {
    return runtime_;
  }
  // Bound to this storage and physical owner. Growth extends the visible
  // prefix. Relocation changes its revision, even at an unchanged length.
  struct PublishedExtent {
    int references = 0;
    std::uint64_t address_revision = 0;
    bool operator==(const PublishedExtent &) const = default;
  };
  PublishedExtent published_extent(int semantic_layer) const {
    const int storage_layer = config_.storage_layer(semantic_layer);
    return {transferred_layers_.at(storage_layer) ? 0 : page_count_,
            address_revisions_.at(storage_layer)};
  }
  int page_count() const noexcept { return page_count_; }
  std::size_t retained_allocation_bytes() const noexcept {
    return retained_allocation_bytes_;
  }

  // Allocates all new physical owners before extending any visible page list.
  // Failure leaves the previously published page count and bindings intact.
  void reserve_pages(int required_page_count);

  // Projects the exact selected-device allocation requirements for the next
  // layer-local growth blocks before any physical buffer is allocated.
  std::uint64_t project_growth_allocation_bytes(int required_page_count) const;
  VulkanKvGrowthAllocationPlan
  project_growth_allocation_plan(int required_page_count) const;
  VulkanKvGrowthAllocationPlan
  project_growth_allocation_plan_from(int base_page_count,
                                      int required_page_count) const;
  // A horizon can be consumed one page at a time. Charge the larger of one
  // bulk growth and that incremental sequence on every selected heap.
  VulkanKvGrowthAllocationPlan
  project_horizon_growth_allocation_plan_from(int base_page_count,
                                              int required_page_count) const;
  int token_horizon_page_count(int committed_tokens, int horizon_tokens) const;
  VulkanKvTokenHorizonProjection
  project_token_horizon(int committed_tokens, int horizon_tokens) const;

  // Separates fallible physical preparation from non-throwing publication so
  // a later logical reservation can commit the same growth atomically.
  PreparedGrowth prepare_growth(
      int required_page_count,
      std::span<VulkanFutureDeviceAllocationReservation> futures = {},
      std::optional<int> settled_prefix = {});
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> retained_allocations_by_heap() const;
  void commit_growth(PreparedGrowth growth) noexcept;
  // Planning retains future compatible slots without publishing logical pages.
  // The same PreparedGrowth value pins new and already-reserved pages; failure
  // or abandonment cannot release another request's or an old reader's slots.
  // A strict horizon uses one initial run, then only its adjacent tail.
  PreparedGrowth prepare_fixed_horizon(int storage_layer, int required_pages,
                                       bool preserve_predecessor_growth = true);
  void retain_fixed_horizon(PreparedGrowth growth) noexcept;
  void clear_fixed_horizon(int storage_layer);
  int fixed_horizon_pages(int storage_layer) const;
  std::uint64_t fixed_horizon_revision(int storage_layer) const;
  bool fixed_horizon_is_dense(int storage_layer) const;
  std::vector<KvPlacementResourceCharge>
  layer_placement_charges(int storage_layer) const;
  // Independent of currently free slots: the strategy compares this resolved
  // demand with budgets, while preparation performs the atomic acquisition.
  std::vector<KvPlacementResourceCharge>
  placement_growth_charges(int storage_layer, int base_pages,
                           int required_pages) const;
  // Canonical destination demand starts from zero allocation. Old page count,
  // retained runway and free ranges do not change either desired horizon.
  // One physical destination shape, independent of source tier/allocation.
  VulkanKvFixedPagePairRequirement fixed_page_geometry(int storage_layer) const;
  KvPlacementDestinationDemand placement_destination_demand(
      int storage_layer, std::int64_t required_token_end,
      std::int64_t preferred_token_end, int maximum_pages) const;
  std::vector<KvPlacementResourceCharge>
  retained_placement_charges(int storage_layer,
                             const PreparedGrowth *horizon = nullptr) const;

  std::vector<KvPlacementResourceCharge>
  fixed_growth_charges(int storage_layer, int additional_pages) const;
  const std::shared_ptr<VulkanKvFixedBufferRegistry> &fixed_buffers() const {
    return fixed_buffers_;
  }

  const VulkanKvFixedBufferRegistry::AllocationAccountingHandle &allocation_accounting()
      const noexcept { return allocation_accounting_; }

  // Resolves aliases through the immutable semantic-to-storage layer map.
  std::shared_ptr<const VulkanKvPhysicalPage> page(int semantic_layer,
                                                   int page_index) const;
  struct PublishedRun {
    std::shared_ptr<const VulkanKvPhysicalPage> first;
    int references = 0;
  };
  PublishedRun published_run(int semantic_layer, int first_reference) const;
  // Retains a contiguous run, bounded by the caller's visible reference count.
  // The first view describes both planes and owns every slice in this result.
  PublishedRun pin_published_run(int semantic_layer, int first_reference,
                                 int maximum_references) const;
  // Actual independent allocations, deduplicated by physical block. Fixed
  // registry allocations stay charged to their existing shared owner.
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
  layer_allocation_bytes_by_heap(int storage_layer) const;

  class RetiredLayer {
  public:
    RetiredLayer() = default;
    RetiredLayer(RetiredLayer &&) noexcept = default;
    RetiredLayer &operator=(RetiredLayer &&) noexcept = default;

  private:
    friend class VulkanKvPageStorage;
    std::vector<std::shared_ptr<PublishedFixedRange>> fixed_ranges_;
    std::vector<DedicatedGrant> dedicated_grants_;
  };
  RetiredLayer retire_layer(int storage_layer, PublishedExtent expected);

private:
  friend class VulkanKvRequestReservation;
  friend class VulkanKvFixedBufferRegistry;
  void ensure_allocation_accounting();
  std::size_t published_fixed_reference_count(int layer) const noexcept;
  const PublishedFixedRange &published_fixed_range_at(int layer, std::size_t index) const;
  std::size_t published_fixed_run_end(int layer, std::size_t index) const;
  VulkanKvPhysicalPage describe_published_fixed_reference(int layer, std::size_t index) const;
  RetiredLayer detach_layer(int storage_layer, PublishedExtent expected);
  friend PreparedGrowth prepare_fragmented_gpu_horizon(
      VulkanKvPageStorage &storage, int storage_layer, int required_pages);
  PreparedGrowth prepare_fixed_run_horizon(int required_pages, int selected_layer,
                                           bool preserve_predecessor_growth,
                                           bool contiguous = true);
  void trim_reserved_horizon(int layer, std::size_t keep) noexcept;
  PreparedGrowth prepare_fixed_publication(int required_pages);
  void publish_fixed_growth(PreparedGrowth &growth) noexcept;
  void validate_growth(const PreparedGrowth &growth) const noexcept;
  struct StridedPrefix {
    std::size_t references = 0;
    std::size_t key_stride = 0, value_stride = 0;
    void include(const VulkanKvPhysicalPage &origin, const VulkanKvPhysicalPage &view) noexcept;
  };
  std::vector<StridedPrefix> strided_prefixes_;
  std::vector<std::uint64_t> address_revisions_;
  std::vector<std::uint64_t> horizon_revisions_;
  void append_reserved_run(int layer,
      std::shared_ptr<VulkanKvFixedBufferRegistry::FixedRun> run) noexcept;
  // Append one storage's missing physical pages and tail locations. Both
  // dry-run capacity and acquisition consume this same description; multiple
  // storages can append before the registry takes its single snapshot.
  void append_fixed_growth_requirements(
      int required_pages,
      std::vector<VulkanKvFixedBufferRegistry::GrowthInterval> &intervals,
      int selected_layer = -1) const;
  std::shared_ptr<VulkanRuntime> runtime_;
  RequestPagedKvConfig config_;
  // Each backing grant owns contiguous K/V byte ranges. Logical addressing
  // indexes grants, including disjoint runs kept by fragmented fixtures.
  std::vector<std::vector<std::shared_ptr<PublishedFixedRange>>> fixed_published_ranges_;
  std::vector<std::vector<DedicatedGrant>> dedicated_grants_;
  // The unpublished suffix consists only of paired byte ranges. A run starts
  // at its first unused logical coordinate, independent of earlier readers.
  struct ReservedHorizon {
    using Run = VulkanKvFixedBufferRegistry::FixedRun;
    std::vector<std::shared_ptr<Run>> runs;
    std::size_t references = 0;
    std::size_t size() const noexcept { return references; }
    bool empty() const noexcept { return !references; }
    VulkanKvPhysicalPage describe(std::size_t index) const;
    bool uses_buffer(std::uint32_t buffer) const noexcept;
    void clear() noexcept {
      runs.clear();
      references = 0;
    }
  };
  std::vector<ReservedHorizon> fixed_horizons_;
  std::vector<bool> transferred_layers_;
  int page_count_ = 0;
  std::size_t retained_allocation_bytes_ = 0;
  std::uint64_t transfer_generation_ = 0;
  std::shared_ptr<VulkanKvFixedBufferRegistry> fixed_buffers_;
  VulkanKvFixedBufferRegistry::AllocationAccountingHandle allocation_accounting_;
};

} // namespace vulformer

#endif
