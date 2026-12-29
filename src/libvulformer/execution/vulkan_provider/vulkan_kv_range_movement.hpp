#pragma once

#include "kv/kv_byte_range_inventory.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace vulformer {

struct VulkanKvRangeRelocation {
  VulkanKvPageLocation source, destination;
  std::size_t bytes = 0;
};

struct VulkanKvMovementRegion {
  VulkanKvPageLocation first;
  std::size_t bytes;
};

struct VulkanKvMovementReuse {
  // Includes reserved destination tails that do not receive copy commands.
  std::span<const VulkanKvMovementRegion> protected_destinations;
  // The movement exclusively owns these disposable workspace ranges. They
  // become writable at the same boundary as the other movement destinations.
  std::span<const VulkanKvMovementRegion> disposable_workspaces;
};

// Append in traversal order, coalescing simultaneous source and destination runs.
void append_vulkan_kv_range(std::vector<VulkanKvRangeRelocation>& ranges,
                            VulkanKvRangeRelocation next);

// Validate both interval families, then omit identities and merge translations
// with consecutive physical endpoints on both sides.
std::vector<VulkanKvRangeRelocation> normalize_vulkan_kv_ranges(
    std::span<const VulkanKvRangeRelocation> requested, std::size_t unit);

struct VulkanKvRangeCopy {
  VulkanKvPageLocation source, destination;
  std::size_t bytes = 0;
  bool source_is_scratch = false;
  bool destination_is_scratch = false;
  bool reverse_exchange = false;
  // In-place left rotation of one contiguous physical range. Zero is a copy
  // or mirrored exchange. Fragmented tapes retain the original lowering.
  std::size_t rotation_left_bytes = 0;
  // A host transfer still has exactly one scratch endpoint. Its byte offset
  // indexes the movement's private host backing, not the device scratch.
  bool host_transfer = false;
};

struct VulkanKvRangeCopyPlan {
  std::vector<VulkanKvRangeCopy> copies;
  std::size_t moving_extents = 0;
  std::size_t isolated_shifts = 0;
  std::size_t scratch_stages = 0;
  std::size_t reused_range_stages = 0;
  std::size_t peak_staged_bytes = 0, peak_reused_range_bytes = 0;
  std::size_t rotations = 0, rotation_copies = 0;
  std::size_t host_scratch_bytes = 0, host_staged_bytes = 0, host_stages = 0;
  bool uses_range_permutation = false;
};

struct VulkanKvMovementCost {
  std::size_t written_bytes = 0, commands = 0;
};

struct VulkanKvMovementSelection {
  VulkanKvRangeCopyPlan plan;
  VulkanKvMovementCost normal, selected;
  bool staged = false;
};

// Input source ranges and destination ranges must each be disjoint.
// Scratch endpoints index one logical byte range; this planner performs no
// device calls.
VulkanKvRangeCopyPlan plan_vulkan_kv_range_copies(
    std::span<const VulkanKvRangeRelocation> moves, std::size_t scratch_bytes,
    std::vector<VulkanKvRangeRelocation> *diagnostic_extents = nullptr);

// Preserve direct moves and local shifts, then cut each remaining component
// into copies. Host scratch is a size requirement until the movement owner
// grants backing for the complete plan.
VulkanKvRangeCopyPlan plan_vulkan_kv_cycle_cuts(
    std::span<const VulkanKvRangeRelocation> moves, std::size_t gpu_scratch_bytes,
    const VulkanKvMovementReuse *reuse,
    std::vector<VulkanKvRangeRelocation> *diagnostic_extents = nullptr);

// Compare on the same fixed destinations using the granted regions. The
// planner has no Vulkan objects and does not record or submit commands.
VulkanKvMovementSelection select_vulkan_kv_range_copy_plan(
    std::span<const VulkanKvRangeRelocation> moves,
    std::span<const std::size_t> scratch_region_bytes, bool shader_int64,
    std::vector<VulkanKvRangeRelocation> *diagnostic_extents = nullptr,
    const VulkanKvMovementReuse *reuse = nullptr);

// Lower each logical scratch address to a region index and an offset.
// Region lengths describe independent, ordered, disjoint storage slices.
std::vector<VulkanKvRangeCopy> split_vulkan_kv_scratch_copies(
    std::span<const VulkanKvRangeCopy> copies,
    std::span<const std::size_t> scratch_region_bytes);

// Check emitted copy and rotation endpoints before preparing device commands.
// Omitted and identity extents are fixed. Scratch has its own backing.
bool vulkan_kv_copy_plan_uses_declared_ranges(
    std::span<const VulkanKvRangeRelocation> moves,
    std::span<const VulkanKvRangeCopy> copies, std::size_t scratch_bytes,
    std::span<const VulkanKvMovementRegion> disposable_workspaces = {},
    std::size_t host_scratch_bytes = 0);

} // namespace vulformer
