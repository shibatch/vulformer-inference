#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/source_location.hpp"
#include "execution/physical_operation/physical_attention_bridge_inventory.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

class VulkanRuntime;
struct VulkanBufferAllocationRequirement;

// Selects one actual contiguous transfer block without changing its semantic
// row-major subranges or exposing bridge storage to the CPU provider.
enum class PhysicalAttentionBridgeTransferBlock {
  Query,
  QueryKeyValue,
  Context,
};

// Selects the immutable Context-H2D placement policy before pool publication.
enum class PhysicalAttentionBridgeH2DMode {
  Staging,
  Auto,
  DirectRequired,
};

// Reports the one Context-H2D path retained for the pool lifetime.
enum class PhysicalAttentionBridgeH2DPath {
  Staging,
  MappedDeviceLocal,
};

class PhysicalAttentionBridgeCohortPool;

// Storage lifetime for a compiled program. Its command/descriptor owner must
// retire all CPU/GPU consumers before releasing this lease. Logical transfer
// cancellation/publication belongs to the existing per-invocation owners.
class PhysicalAttentionBridgeProgramLease {
public:
  PhysicalAttentionBridgeProgramLease() = default;
  PhysicalAttentionBridgeProgramLease(
      PhysicalAttentionBridgeProgramLease &&) noexcept;
  PhysicalAttentionBridgeProgramLease &
  operator=(PhysicalAttentionBridgeProgramLease &&) noexcept;
  PhysicalAttentionBridgeProgramLease(
      const PhysicalAttentionBridgeProgramLease &) = delete;
  PhysicalAttentionBridgeProgramLease &
  operator=(const PhysicalAttentionBridgeProgramLease &) = delete;
  ~PhysicalAttentionBridgeProgramLease();
  explicit operator bool() const noexcept { return pool_ != nullptr; }
  // Identifies the already claimed storage bank for shared physical scratch.
  std::size_t bank_index() const noexcept;
  TensorHandle device_slice(PhysicalAttentionBridgeSemantic semantic,
                            std::size_t row_width, std::size_t row_begin,
                            std::size_t row_count) const;
  TensorHandle staging_slice(PhysicalAttentionBridgeSemantic semantic,
                             std::size_t row_width, std::size_t row_begin,
                             std::size_t row_count) const;

private:
  friend class PhysicalAttentionBridgeCohortPool;
  PhysicalAttentionBridgeProgramLease(
      PhysicalAttentionBridgeCohortPool *pool,
      PhysicalAttentionBridgeBankInventory::ProgramLease lease) noexcept;
  void release() noexcept;
  PhysicalAttentionBridgeCohortPool *pool_ = nullptr;
  PhysicalAttentionBridgeBankInventory::ProgramLease lease_;
};

// Owns one claimed bank generation until every fixed member row range has
// relinquished post-attention or cancellation authority.
class PhysicalAttentionBridgeCohortAuthority {
public:
  PhysicalAttentionBridgeCohortAuthority() = default;
  PhysicalAttentionBridgeCohortAuthority(
      const PhysicalAttentionBridgeCohortAuthority &) = delete;
  PhysicalAttentionBridgeCohortAuthority &
  operator=(const PhysicalAttentionBridgeCohortAuthority &) = delete;
  PhysicalAttentionBridgeCohortAuthority(
      PhysicalAttentionBridgeCohortAuthority &&other) noexcept;
  PhysicalAttentionBridgeCohortAuthority &
  operator=(PhysicalAttentionBridgeCohortAuthority &&other) noexcept;
  ~PhysicalAttentionBridgeCohortAuthority();

  explicit operator bool() const noexcept;
  PhysicalAttentionBridgeBankToken token() const noexcept;
  PhysicalAttentionBridgeBankSnapshot snapshot() const noexcept;
  std::span<const PhysicalAttentionBridgeMemberToken> members() const noexcept;
  std::span<const int> positions() const noexcept;

  TensorHandle device_slice(PhysicalAttentionBridgeSemantic semantic,
                            std::size_t row_begin, std::size_t row_count) const;
  // Rebinds a semantic bank as a dense prefix with a narrower row width. The
  // compiled all-layer GPU path uses this when one retained bank serves model
  // layers with different head geometry; no CPU transfer may use this view.
  TensorHandle device_compact_slice(PhysicalAttentionBridgeSemantic semantic,
                                    std::size_t row_width,
                                    std::size_t row_begin,
                                    std::size_t row_count) const;
  TensorHandle staging_slice(PhysicalAttentionBridgeSemantic semantic,
                             std::size_t row_begin,
                             std::size_t row_count) const;

  TensorHandle
  device_transfer_block(PhysicalAttentionBridgeTransferBlock block) const;
  TensorHandle
  staging_transfer_block(PhysicalAttentionBridgeTransferBlock block) const;

  void mark_d2h_pending() noexcept;
  void mark_cpu_attention() noexcept;
  void mark_member_cpu_settled(const PhysicalAttentionBridgeMemberToken &member,
                               bool survives_attention) noexcept;
  bool cpu_settled() const noexcept;
  // Advances one settled survivor without coupling it to peer CPU completion.
  void mark_member_h2d_pending(
      const PhysicalAttentionBridgeMemberToken &member) noexcept;
  // Records that the exact member's context upload is safe to consume.
  void mark_member_post_consuming(
      const PhysicalAttentionBridgeMemberToken &member) noexcept;
  void mark_h2d_pending() noexcept;
  void mark_post_consuming() noexcept;
  void
  relinquish_member(const PhysicalAttentionBridgeMemberToken &member) noexcept;
  void abandon_before_execution() noexcept;
  bool drained() const noexcept;
  void release() noexcept;

private:
  friend class PhysicalAttentionBridgeCohortPool;
  PhysicalAttentionBridgeCohortAuthority(
      PhysicalAttentionBridgeCohortPool *pool,
      PhysicalAttentionBridgeBankToken token) noexcept;

  PhysicalAttentionBridgeCohortPool *pool_ = nullptr;
  PhysicalAttentionBridgeBankToken token_;
};

// Preallocates the final device/staging banks and fixed row/member metadata;
// callers serialize claims with their existing backend coordination mutex.
class PhysicalAttentionBridgeCohortPool {
public:
  // Probe the fixed Staging-mode device buffer allocated by this owner.
  static VulkanBufferAllocationRequirement
  staging_device_allocation_requirement(
      const PhysicalAttentionBridgePoolLimits &limits,
      const VulkanRuntime &runtime);
  // Bound the selected-heap charge for the device arena in every H2D mode.
  // Mapped modes may try another compatible device-local memory type before
  // Auto falls back to staging, so their preallocation charge is a peak bound.
  static std::size_t selected_device_heap_device_bytes(
      const PhysicalAttentionBridgePoolLimits &limits,
      const VulkanRuntime &runtime, PhysicalAttentionBridgeH2DMode mode);
  // Resolve the completed allocation rather than its provisional candidate
  // bound for the constructed backend's live-memory diagnostic.
  std::size_t actual_selected_device_heap_device_bytes() const;
  // Probe the same coherent transfer buffer that this owner allocates.
  static VulkanBufferAllocationRequirement staging_allocation_requirement(
      const PhysicalAttentionBridgePoolLimits &limits,
      const VulkanRuntime &runtime);
  PhysicalAttentionBridgeCohortPool(
      PhysicalAttentionBridgePoolGeometry geometry,
      PhysicalAttentionBridgePoolLimits limits,
      std::shared_ptr<VulkanRuntime> runtime,
      PhysicalAttentionBridgeH2DMode h2d_mode =
          PhysicalAttentionBridgeH2DMode::Staging,
      std::shared_ptr<TensorStorage> device_backing = {},
      std::shared_ptr<TensorStorage> transfer_staging = {});
  PhysicalAttentionBridgeCohortPool(const PhysicalAttentionBridgeCohortPool &) =
      delete;
  PhysicalAttentionBridgeCohortPool &
  operator=(const PhysicalAttentionBridgeCohortPool &) = delete;
  ~PhysicalAttentionBridgeCohortPool();

  std::optional<PhysicalAttentionBridgeCohortAuthority>
  try_acquire(PhysicalAttentionBridgeWidths widths,
              std::span<const PhysicalAttentionBridgeMemberSpec> members);
  PhysicalAttentionBridgeCohortAuthority
  acquire(PhysicalAttentionBridgeWidths widths,
          std::span<const PhysicalAttentionBridgeMemberSpec> members,
          SourceLocation caller = SourceLocation::current());
  PhysicalAttentionBridgeCohortAuthority
  acquire(std::size_t query_width, std::size_t kv_width,
          std::span<const PhysicalAttentionBridgeMemberSpec> members,
          SourceLocation caller = SourceLocation::current());
  PhysicalAttentionBridgeProgramLease
  acquire_program(PhysicalAttentionBridgeWidths widths, std::size_t rows,
                  SourceLocation caller = SourceLocation::current());
  // Retained programs carry their exact pool owner in the lease. Additional
  // prepared segments can therefore serve programs without renumbering the
  // original cohort/member tokens or moving any live backing.
  // Reserve append metadata without publishing additional program capacity.
  // The existing backend metadata owner serializes prepare/append operations.
  void prepare_program_segment_append(
      const PhysicalAttentionBridgeCohortPool &segment);
  void append_program_segment(
      std::unique_ptr<PhysicalAttentionBridgeCohortPool> &&segment);
  bool can_remove_last_program_segment() const noexcept;
  std::unique_ptr<PhysicalAttentionBridgeCohortPool>
  remove_last_program_segment();
  std::size_t program_capacity() const noexcept;
  // Indexed cohort borrowers also consume program-eligible original banks.
  std::size_t program_capacity_in_use() const noexcept;
  std::size_t program_high_water_banks() const noexcept;
  bool can_reserve_evaluation(bool publication, bool program) const noexcept;
  // Cohort authorities retain the original indexed inventory. Program
  // capacity additionally includes the appended, separately owned segments.
  std::size_t capacity() const noexcept;
  std::size_t live_banks() const noexcept;
  std::size_t high_water_banks() const noexcept;
  std::size_t capacity_waits() const noexcept;
  std::size_t
  state_count(PhysicalAttentionBridgeBankState state) const noexcept;
  std::uint64_t device_storage_identity() const noexcept;
  std::uint64_t staging_storage_identity() const noexcept;
  // Caller holds the full stopped boundary until all copies using this
  // backing settle. Cached bridge leases still count as live readers.
  std::shared_ptr<TensorStorage> idle_staging_backing() const;
  void bind_startup_transfer_arena(std::shared_ptr<VulkanInitializedBufferPool> arena);
  void release_transfer_arena() noexcept;
  bool uses_shared_transfer_arena() const noexcept;
  // An imported standalone bridge can be replaced from a caller's initialized
  // transfer arena before that arena is installed on the old generation.
  std::shared_ptr<TensorStorage> try_plan_transfer_staging(
      std::size_t bytes, const std::shared_ptr<VulkanInitializedBufferPool> &arena = {}) const;
  // Reuse covering transfer backing and standalone device backing at quiescence.
  // An explicitly granted device range takes precedence. The stopped backend
  // keeps every old reader retired until publication.
  std::unique_ptr<PhysicalAttentionBridgeCohortPool> prepare_replacement(
      PhysicalAttentionBridgePoolGeometry geometry,
      PhysicalAttentionBridgePoolLimits limits,
      PhysicalAttentionBridgeH2DMode h2d_mode,
      std::shared_ptr<TensorStorage> device_backing,
      std::shared_ptr<TensorStorage> transfer_staging = {}) const;
  const VulkanDeviceBuffer &device_buffer() const noexcept;
  // Startup range registration retains this view with all bridge borrowers.
  const std::shared_ptr<TensorStorage> &device_backing() const noexcept;
  const PhysicalAttentionBridgePoolLimits &limits() const noexcept;
  // Reports the immutable Context-H2D placement and its flush authority.
  PhysicalAttentionBridgeH2DPath h2d_path() const noexcept;
  std::uint32_t device_memory_property_flags() const noexcept;
  std::size_t mapped_device_bytes() const noexcept;
  std::size_t non_coherent_atom_size() const noexcept;
  // Compact retained rows must preserve the selected mapping's flush isolation.
  bool supports_compact_context_rows(std::size_t width) const;

private:
  friend class PhysicalAttentionBridgeCohortAuthority;
  friend class PhysicalAttentionBridgeProgramLease;
  [[noreturn]] void throw_bank_occupied(std::size_t rows, SourceLocation caller) const;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer

#endif
