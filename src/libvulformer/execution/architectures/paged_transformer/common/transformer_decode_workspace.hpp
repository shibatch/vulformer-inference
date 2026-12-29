#pragma once

#include "transformer_decode_workspace_layout.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/source_location.hpp"
#include "execution/physical_operation/compiled_program_contract.hpp"
#include "execution/physical_operation/retained_row_interval.hpp"
#include "execution/protocol/transformer_output_demand.hpp"
#include "execution/vulkan_provider/physical_attention_bridge.hpp"
#include "transformer_vulkan_execution_profile.hpp"
#include "transformer_workspace_slot_inventory.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace vulformer {
class VulkanRuntime;
struct VulkanBufferSlice;
class TransformerCohortRowPlan;

// Vulkan realization of the shared selected inventory. Current mapped
// publication, physical views and allocation remain native responsibilities.
class TransformerDecodeWorkspacePlan : public TransformerDecodeWorkspaceLayout {
public:
  using TransformerDecodeWorkspaceLayout::TransformerDecodeWorkspaceLayout;
  // Borrow the exact tail already charged in a compiled parameter tensor.
  // Decode uses one end per physical row; singleton prefill banks declare
  // their query-row capacity in rotary_words_per_row. No storage is acquired.
  static TensorHandle
  compiled_rotary_sequence_ends(const TensorHandle &parameters,
                                std::size_t metadata_layers,
                                std::size_t rotary_words_per_row = 1);
  // Publish only the useful physical query rows of this exact request step.
  // The existing parameter lease excludes concurrent readers while publishing.
  static void publish_compiled_rotary_sequence_end(
      const TensorHandle &parameters, std::size_t metadata_layers,
      std::size_t row_begin, std::size_t rows, std::size_t step_end,
      std::size_t rotary_words_per_row = 1);
  static VulkanBufferSlice
  embedding_argument_storage(const TransformerDecodeWorkspace &workspace);
  static VulkanBufferSlice
  embedding_argument_frame(const TransformerDecodeWorkspace &workspace,
                           EmbeddingArgumentRole role);
  // Semantic operation roles are distinct from converted-input scratch IDs.
  // Consumers may share ordered data, but never live argument payloads.
  VulkanBufferSlice
  layer_argument_storage(const TransformerDecodeWorkspace &workspace,
                         std::size_t layer, LayerArgumentRole role,
                         std::size_t rows) const;
  // A physical stage may retain one frame per member/tile. The plan owns its
  // alignment and verifies it lies inside the same current useful-row lease.
  VulkanBufferSlice
  layer_argument_frame(const TransformerDecodeWorkspace &workspace,
                       std::size_t layer, LayerArgumentRole role,
                       std::size_t rows, std::size_t frame) const;
  static VulkanBufferSlice
  epilogue_argument_storage(const TransformerDecodeWorkspace &workspace);
  static VulkanBufferSlice
  final_norm_argument_storage(const TransformerDecodeWorkspace &workspace);
  static VulkanBufferSlice
  final_softcap_argument_storage(const TransformerDecodeWorkspace &workspace);
  static VulkanBufferSlice
  argmax_argument_storage(const TransformerDecodeWorkspace &workspace);
  static VulkanBufferSlice
  layer_input_norm_argument_slice(const TransformerDecodeWorkspace &workspace,
                                  std::size_t layer);
  static VulkanBufferSlice ingress_argument_slice(
      const TransformerDecodeWorkspace &workspace, std::size_t member);

  std::size_t
  selected_device_heap_mapped_bytes(
      const VulkanRuntime &runtime, TransformerDecodeWorkspace *mapped_source = nullptr,
      const TensorHandle *embedding_source = nullptr,
      std::vector<std::size_t> *ranges = nullptr) const;
  TransformerDecodeWorkspace allocate_pool(TensorArena &arena,
                                           VulkanRuntime &runtime,
                                           TransformerDecodeWorkspace *mapped_source = nullptr) const;
  TensorHandle allocate_embedding(TensorArena &arena) const;
  TensorHandle allocate_embedding_tokens(
      VulkanRuntime &runtime, const TensorHandle *previous = nullptr) const;
  // Cold gather owns its slot's existing token region through predecessor
  // consumption. Its argument frame shares that backing and lifetime.
  VulkanBufferSlice
  cold_embedding_argument_frame(const TensorHandle &tokens,
                                std::size_t request_slot) const;

private:
  friend class TransformerDecodeWorkspacePool;
  VulkanBufferSlice
  layer_argument_storage(const TransformerDecodeWorkspace &workspace,
                         const LayerArgumentRegion &region,
                         std::size_t rows) const;
};
// Owns one aligned row budget shared by every live compiled program. Backend
// metadata serialization protects lease acquisition and retirement. A program
// must retire its descriptors and commands before relinquishing its row lease.
class TransformerDecodeWorkspacePool {
public:
  class LayerClaim;
  class Lease {
  public:
    Lease() = default;
    Lease(Lease &&other) noexcept;
    Lease &operator=(Lease &&other) noexcept;
    ~Lease();
    const TransformerDecodeWorkspace &workspace() const noexcept {
      return workspace_;
    }
    explicit operator bool() const noexcept { return owner_ != nullptr; }
    std::size_t first_row_slot() const noexcept { return first_; }
    std::size_t slot_count() const noexcept { return count_; }
    // Compact row views borrow this lease. They are transfer/subrange operands;
    // aggregate shader bindings retain the aligned enclosing workspace.
    TransformerDecodeWorkspace member_view(std::size_t row_begin,
                                           std::size_t rows,
                                           std::size_t member) const;

  private:
    friend class TransformerDecodeWorkspacePool;
    friend class LayerClaim;
    Lease(TransformerDecodeWorkspacePool &owner,
          TransformerWorkspaceSlotInventory::Lease slots,
          std::size_t rows_per_request, TransformerDecodeWorkspace workspace);
    void reset() noexcept;
    TransformerDecodeWorkspacePool *owner_ = nullptr;
    std::size_t first_ = 0;
    std::size_t count_ = 0;
    std::size_t token_rows_ = 0;
    std::size_t member_capacity_ = 0;
    TransformerDecodeWorkspace workspace_;
    TransformerWorkspaceSlotInventory::Lease slots_;
  };

  // A claim counts against the fixed pool without naming a physical bank.
  // It may be split into member claims, then exchanged for a post lease.
  class LayerClaim {
  public:
    LayerClaim() = default;
    LayerClaim(LayerClaim &&other) noexcept;
    LayerClaim &operator=(LayerClaim &&other) noexcept;
    LayerClaim(const LayerClaim &) = delete;
    LayerClaim &operator=(const LayerClaim &) = delete;
    ~LayerClaim();
    explicit operator bool() const noexcept { return owner_ != nullptr; }
    std::uint64_t cohort_serial() const noexcept {
      return claim_.cohort_serial();
    }
    std::size_t layer() const noexcept { return claim_.layer(); }
    std::size_t slots() const noexcept { return claim_.slots(); }
    std::size_t rows() const noexcept { return claim_.rows(); }
    LayerClaim split_one(std::size_t rows);
    std::optional<Lease> try_acquire(std::size_t rows_per_request,
                                    LayerClaim *credit = nullptr);
    // Lend reserved capacity to an earlier finite physical interval. The
    // lease restores the virtual charge at its exact last-reader retirement,
    // unless this same claim has already been consumed or withdrawn.
    bool can_lend(std::size_t first, std::size_t count,
                  std::size_t rows_per_request) const;
    std::optional<Lease> try_lend(std::size_t first, std::size_t count,
                                 std::size_t rows_per_request);
    // The pre lease and this claim charge the same slot until D2H settles.
    void retire_pre_overlap() noexcept;

  private:
    friend class TransformerDecodeWorkspacePool;
    friend class TransformerCyclicGpuInterval;
    LayerClaim(TransformerDecodeWorkspacePool &owner,
               TransformerWorkspaceSlotInventory::LayerClaim claim) noexcept;
    void reset() noexcept;
    TransformerDecodeWorkspacePool *owner_ = nullptr;
    TransformerWorkspaceSlotInventory::LayerClaim claim_;
  };

  TransformerDecodeWorkspacePool(
      std::shared_ptr<const TransformerDecodeWorkspacePlan> plan,
      TensorArena &arena, VulkanRuntime &runtime,
      TransformerDecodeWorkspacePool *mapped_source = nullptr);
  // The caller holds the backend exclusive gate across the replacement.
  TransformerDecodeWorkspacePool *segment_at(std::size_t first) noexcept;
  std::size_t mapped_replacement_heap_bytes(
      const TransformerDecodeWorkspacePlan &replacement, const VulkanRuntime &runtime,
      const TensorHandle &embedding_tokens, std::vector<std::size_t> *ranges = nullptr);
  ~TransformerDecodeWorkspacePool();
  TransformerDecodeWorkspacePool(const TransformerDecodeWorkspacePool &) =
      delete;
  TransformerDecodeWorkspacePool &
  operator=(const TransformerDecodeWorkspacePool &) = delete;
  // Validate and reserve host append metadata without making the segment
  // available to claims. The caller serializes preparation and publication;
  // ordinary live leases may retire between them.
  std::size_t
  prepare_segment_append(const TransformerDecodeWorkspacePool &segment);
  // Add prepared storage at the stopped publication boundary without moving
  // an existing tensor or lease. One physical view stays within one segment;
  // all segments share this owner's CPU-return capacity accounting.
  void
  append_segment(std::unique_ptr<TransformerDecodeWorkspacePool> &&segment);
  bool can_remove_last_segment() const noexcept;
  // The caller destroys returned backing outside its metadata lock. This is
  // also the rollback operation for an unpublished, unborrowed slot group.
  std::unique_ptr<TransformerDecodeWorkspacePool> remove_last_segment();
  // Nonmutating admission check; caller holds the same metadata lock through
  // acquisition, as for all workspace pool operations.
  bool can_acquire(std::size_t first, std::size_t count,
                   std::size_t rows_per_request = 1) const;
  std::optional<Lease> try_acquire(std::size_t first, std::size_t count,
                                   std::size_t rows_per_request = 1);
  // Select a dense interval independently of stable request-control slots.
  // An occupied pool is an ordinary miss; the caller retains its current work.
  std::optional<Lease> try_acquire_contiguous(std::size_t count,
                                              std::size_t rows_per_request = 1,
                                              LayerClaim *credit = nullptr);
  std::optional<Lease>
  try_acquire_contiguous(const TransformerCohortRowPlan &rows,
                         LayerClaim *credit = nullptr);
  // Charge CPU-return post capacity before the layer's pre phase is submitted.
  // pre_overlap counts return slots covered by the retiring pre lease, bounded
  // by both its physical slots and the returning member count. It is zero
  // when that shared lease must remain live for another member. The claim
  // names no physical bank.
  bool can_claim_cpu_return(std::span<const std::size_t> member_rows,
                            std::size_t pre_overlap) const;
  std::optional<LayerClaim>
  try_claim_cpu_return(std::span<const std::size_t> member_rows,
                       std::uint64_t cohort_serial, std::size_t layer,
                       std::size_t pre_overlap);
  std::size_t settlement_capacity_for(std::size_t rows) const {
    return plan_->settlement_capacity_for(rows);
  }
  std::size_t program_capacity() const noexcept {
    return inventory_.program_capacity();
  }
  std::size_t compact_slot_count(std::size_t token_rows,
                                 std::size_t members) const;
  std::size_t largest_contiguous_segment() const noexcept {
    return inventory_.largest_segment();
  }
  std::size_t token_row_capacity() const noexcept {
    return program_capacity() * plan_->maximum_rows_per_request();
  }
  // The backend's metadata lock guards this observation, as for acquisition.
  std::size_t leased_request_slots() const noexcept {
    return inventory_.leased_slots();
  }
  using UsageSnapshot = TransformerWorkspaceSlotInventory::UsageSnapshot;
  // Observed under the same backend metadata serialization as acquisition.
  // O(S) for S physical slots; claims are the pool's authoritative counters.
  UsageSnapshot usage_snapshot() const noexcept {
    return inventory_.usage_snapshot();
  }
  std::size_t peak_leased_request_slots() const noexcept {
    return inventory_.peak_leased_slots();
  }
  // Start a measurement interval at current usage, without changing any lease.
  void reset_peak_leased_request_slots() noexcept {
    inventory_.reset_peak_leased_slots();
  }

private:
  friend class TransformerCyclicGpuInterval;
  std::optional<Lease> try_acquire_compact(std::size_t first,
                                           std::size_t token_rows,
                                           std::size_t members,
                                           LayerClaim *credit);
  TransformerDecodeWorkspace
  make_view(std::size_t first, std::size_t token_rows, std::size_t members);
  std::shared_ptr<const TransformerDecodeWorkspacePlan> plan_;
  TransformerDecodeWorkspace tensors_;
  struct Segment {
    std::size_t first;
    std::unique_ptr<TransformerDecodeWorkspacePool> storage;
  };
  // Segment indices are stable until unborrowed tail retirement. Physical
  // leases and virtual claims always name the outer pool, never a child.
  std::vector<Segment> segments_;
  TransformerWorkspaceSlotInventory inventory_;
};

// One cyclic GPU interval composes existing workspace and bridge leases. Its
// member ranges may retire and rejoin independently; a covering reader keeps
// every selected range pinned until GPU work completes. Metadata operations
// use the enclosing backend's serialization, just like the workspace pool.
// No scheduling, CPU result ownership, or GPU allocation lives here.
class TransformerCyclicGpuInterval {
  // Keep the already granted bundle inside the shared row state, without an
  // extra allocation or an independently shared physical-resource owner.
  struct Backing {
    TransformerDecodeWorkspacePool::Lease workspace;
    PhysicalAttentionBridgeProgramLease bridge;
    bool output_only_bridge = false;
    Backing(TransformerDecodeWorkspacePool::Lease workspace,
            PhysicalAttentionBridgeProgramLease bridge,
            bool output_only = false)
        : workspace(std::move(workspace)), bridge(std::move(bridge)),
          output_only_bridge(output_only) {}
  };
  using RowInterval = RetainedRowInterval<Backing, TransformerDecodeWorkspace>;

public:
  class Member {
  public:
    Member() = default;
    Member(Member &&) noexcept = default;
    Member &operator=(Member &&) noexcept = default;
    Member(const Member &) = delete;
    Member &operator=(const Member &) = delete;
    explicit operator bool() const noexcept { return bool(rows_); }
    std::size_t row_begin() const noexcept;
    std::size_t rows() const noexcept;
    const TransformerDecodeWorkspace &workspace() const noexcept;
    TensorHandle bridge_device_slice(PhysicalAttentionBridgeSemantic semantic,
                                     std::size_t width) const;
    TensorHandle bridge_staging_slice(PhysicalAttentionBridgeSemantic semantic,
                                      std::size_t width) const;

  private:
    friend class TransformerCyclicGpuInterval;
    explicit Member(RowInterval::Member rows) : rows_(std::move(rows)) {}
    RowInterval::Member rows_;
  };

  // Keep this borrow with the command/fence owner, including during
  // cancellation. Dropping a logical Member cannot release its physical rows
  // through it.
  class Reader {
  public:
    Reader() = default;
    Reader(Reader &&) noexcept = default;
    Reader &operator=(Reader &&) noexcept = default;
    Reader(const Reader &) = delete;
    Reader &operator=(const Reader &) = delete;
    explicit operator bool() const noexcept { return bool(rows_); }
    const TransformerDecodeWorkspace &workspace() const noexcept;
    TensorHandle bridge_device_slice(PhysicalAttentionBridgeSemantic semantic,
                                     std::size_t width) const;
    TensorHandle bridge_staging_slice(PhysicalAttentionBridgeSemantic semantic,
                                      std::size_t width) const;
    // Pre and D2H have settled. Release the physical workspace while keeping
    // its capacity charged for this layer's CPU-return post.
    void release_workspace_after_cpu_pre();
    std::size_t workspace_slots() const noexcept;
    // This frozen borrow pins every live input member, including peers not
    // selected for a singleton phase. Only a covering phase may release
    // their shared workspace.
    std::size_t member_count() const noexcept;

  private:
    friend class TransformerCyclicGpuInterval;
    explicit Reader(RowInterval::Reader rows) : rows_(std::move(rows)) {}
    RowInterval::Reader rows_;
  };

  TransformerCyclicGpuInterval() = default;
  TransformerCyclicGpuInterval(TransformerCyclicGpuInterval &&) noexcept = default;
  TransformerCyclicGpuInterval &operator=(TransformerCyclicGpuInterval &&) noexcept = default;
  TransformerCyclicGpuInterval(const TransformerCyclicGpuInterval &) = delete;
  TransformerCyclicGpuInterval &operator=(const TransformerCyclicGpuInterval &) = delete;

  // Reserve the complete bundle before exposing any member. Occupancy is a
  // normal admission miss; invalid geometry and inadequate plans remain errors.
  static std::optional<TransformerCyclicGpuInterval> try_reserve(
      TransformerDecodeWorkspacePool &workspace,
      PhysicalAttentionBridgeCohortPool &bridge, std::size_t first,
      std::size_t members, std::size_t rows_per_member,
      PhysicalAttentionBridgeWidths widths);
  static std::optional<TransformerCyclicGpuInterval>
  try_reserve(TransformerDecodeWorkspacePool &workspace,
              PhysicalAttentionBridgeCohortPool &bridge, std::size_t first,
              std::span<const std::size_t> member_rows,
              PhysicalAttentionBridgeWidths widths,
              TransformerDecodeWorkspacePool::LayerClaim *credit = nullptr);
  static std::optional<TransformerCyclicGpuInterval> try_reserve_cpu_return(
      TransformerDecodeWorkspacePool::LayerClaim &claim,
      PhysicalAttentionBridgeProgramLease &output_bridge, std::size_t rows,
      TransformerDecodeWorkspacePool::LayerClaim *credit = nullptr);
  // A CPU-return post may carry the next layer's activation, but its compact
  // Context-only bridge cannot serve the next pre Q/K/V writes.
  bool prepare_input_bridge(PhysicalAttentionBridgeCohortPool &pool,
                            PhysicalAttentionBridgeWidths widths);
  std::optional<Member> try_claim(std::size_t rows);
  bool output_only_bridge() const noexcept;
  std::size_t member_capacity() const noexcept;
  // Physical pool slots can be fewer than members when compact rows share one
  // slot.
  std::size_t workspace_slots() const noexcept;
  bool reader_available() const noexcept;
  Reader pin(const vulformer::SourceLocation location =
                 vulformer::SourceLocation::current());
  // Relabel a covering multi-member group for the next phase's input copy.
  // Singleton pre already binds its stable member view and keeps its offset.
  // No bytes move here. Call under serialization before pinning; retain old
  // input views until the canonical copy fence completes.
  bool can_compact_members(std::span<Member *> members) const;
  bool compact_members(std::span<Member *> members);

private:
  TransformerCyclicGpuInterval(Backing backing, std::size_t members,
                               std::size_t maximum_rows, std::size_t total_rows)
      : rows_(std::move(backing), members, maximum_rows, total_rows) {}
  RowInterval rows_;
};

} // namespace vulformer
#endif
