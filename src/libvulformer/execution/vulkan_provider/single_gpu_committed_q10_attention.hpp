#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"
#include "execution/vulkan_provider/single_gpu_paged_attention.hpp"

namespace vulformer {

struct VulkanKvPhysicalPage;

inline constexpr std::size_t kCommittedQ10AttentionMaxPartitions = 4;

std::size_t gpu_committed_q10_attention_parameter_bytes(std::size_t members);

// The caller owns funded workspace and the request planning/physical leases.
// Keep this value through completion of all dispatches in the returned batch.
struct SingleGpuCommittedQ10AttentionBatch {
  std::vector<std::shared_ptr<const VulkanKvPhysicalPage>> leases;
  std::array<PreparedSingleGpuFloat32Dispatch, 2> dispatches;
  std::size_t dispatch_count = 0;
};

std::optional<SingleGpuCommittedQ10AttentionBatch>
prepare_gpu_committed_q10_attention_batch(
    std::span<const SingleGpuCommittedPagedAttentionSpec *const> members,
    const VulkanBufferSlice &query, const VulkanBufferSlice &output,
    const VulkanBufferSlice &parameters, const VulkanBufferSlice &scratch);

} // namespace vulformer

#endif
