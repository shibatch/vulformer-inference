#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"

namespace vulformer {

enum class ParallelResidualOperation : std::uint32_t {
  ExpandEmbedding,
  ActivateLowRank,
  Mix,
  Inject,
  AddPle,
  GatePleValue,
  JoinDraftInput,
  AddDraftInput,
};

// All views are compact Float32. Ordinary rows are [rows, columns]; residual
// rows have streams times that width. Low-rank activation uses its rank as
// columns. The extra and block operands are present only for their consumers.
struct VulkanParallelResidualSpec {
  static constexpr std::size_t max_argument_bytes =
      4 * sizeof(VulkanBufferInvocationAddress);
  ParallelResidualOperation operation;
  VulkanBufferSlice input, output, extra, block;
  std::size_t rows = 0, columns = 0, streams = 0;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
};

PreparedSingleGpuFloat32Dispatch prepare_vulkan_parallel_residual(
    const VulkanParallelResidualSpec &spec, const VulkanBufferSlice &arguments);

} // namespace vulformer
#endif
