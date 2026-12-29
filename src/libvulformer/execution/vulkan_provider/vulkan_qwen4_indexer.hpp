#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "attention/causal_group_selection.hpp"
#include "kv/kv_block_codec.hpp"
#include "execution/vulkan_provider/single_gpu_float32_execution.hpp"

#include <memory>
#include <vector>

namespace vulformer {

// One exact chunk owns the pool, score and selection extents. Geometry is
// independent of the winning groups and of the current backing addresses.
class VulkanQwen4IndexerLayout {
public:
  VulkanQwen4IndexerLayout(std::size_t first_position, std::size_t rows,
                           std::size_t head_width, std::size_t heads,
                           CausalGroupSelection selection);

  std::uint32_t first_position() const noexcept { return first_; }
  std::uint32_t rows() const noexcept { return rows_; }
  std::uint32_t head_width() const noexcept { return width_; }
  std::uint32_t heads() const noexcept { return heads_; }
  std::uint32_t group_size() const noexcept { return group_size_; }
  std::uint32_t group_budget() const noexcept { return group_budget_; }
  std::uint32_t complete_groups() const noexcept { return complete_groups_; }
  std::uint32_t selection_stride() const noexcept { return selection_stride_; }
  std::size_t new_groups() const noexcept;
  bool needs_scores() const noexcept { return complete_groups_ > group_budget_; }

  std::size_t query_bytes() const noexcept;
  std::size_t input_key_bytes() const noexcept;
  std::size_t pooled_key_bytes() const noexcept;
  std::size_t score_bytes() const noexcept;
  std::size_t selection_bytes() const noexcept;

private:
  std::uint32_t first_, rows_, width_, heads_, group_size_, group_budget_;
  std::uint32_t complete_groups_, selection_stride_;
};

struct VulkanQwen4IndexerInvocation {
  static constexpr std::size_t argument_bytes =
      5 * sizeof(VulkanBufferInvocationAddress);
  VulkanBufferSlice arguments;
  VulkanDispatchCorrelation correlation;
  std::optional<VulkanBufferSlice> invocation_root;
};

PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_indexer_pool(
    const VulkanQwen4IndexerLayout &layout, const VulkanBufferSlice &projected_keys,
    const VulkanBufferSlice &tail, const VulkanBufferSlice &new_pooled_keys,
    const VulkanQwen4IndexerInvocation &invocation,
    std::size_t input_row_stride = 0,
    const VulkanBufferSlice &prefix_checkpoints = {});
struct VulkanQwen4IndexerTransform {
  VulkanBufferSlice input, weights, output, cosines, sines;
  std::size_t rotary_dimensions, input_row_stride;
  float epsilon;
  RmsNormWeightKind weight_kind;
  bool split_half;
};

// Queries use the logical position of each row. Each newly pooled key uses
// the beginning of its complete group and writes to the caller's index KV.
PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_indexer_transform(
    const VulkanQwen4IndexerLayout &layout, bool pooled_keys,
    const VulkanQwen4IndexerTransform &transform,
    const VulkanQwen4IndexerInvocation &invocation);

PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_indexer_scores(
    const VulkanQwen4IndexerLayout &layout, const VulkanBufferSlice &query,
    const VulkanBufferSlice &pooled_keys, const VulkanBufferSlice &scores,
    const VulkanQwen4IndexerInvocation &invocation);
PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_indexer_selection(
    const VulkanQwen4IndexerLayout &layout, const VulkanBufferSlice &scores,
    const VulkanBufferSlice &selection, const VulkanQwen4IndexerInvocation &invocation);

// K/V roots are one pair of device addresses per logical page. The provider
// retains the page leases and lends this table through the summary fence.
struct VulkanQwen4SparseKvView {
  VulkanBufferSlice page_table;
  std::size_t page_count = 0, tokens_per_page = 0;
  std::size_t key_row_bytes = 0, value_row_bytes = 0;
  std::optional<KvBlockFormat> format;
};

class VulkanKvRequestReservation;
class RequestPagedKvLayerAuthorization;
struct VulkanKvPhysicalPage;

// The mapped table owns only addresses. The reader carries physical pins
// for every range behind those addresses through its covering completion.
struct VulkanQwen4SparseKvBinding {
  VulkanQwen4SparseKvView view;
  std::vector<std::shared_ptr<const VulkanKvPhysicalPage>> page_pins;
};

VulkanQwen4SparseKvBinding bind_vulkan_qwen4_sparse_kv(
    const RequestPagedKvLayerAuthorization &authorization,
    const VulkanKvRequestReservation &reservation, const VulkanBufferSlice &page_table);

class VulkanQwen4SparseAttentionLayout {
public:
  VulkanQwen4SparseAttentionLayout(const VulkanQwen4IndexerLayout &indexer,
                                   std::size_t query_heads, std::size_t kv_heads,
                                   std::size_t width);

  const VulkanQwen4IndexerLayout &indexer() const noexcept { return indexer_; }
  std::uint32_t query_heads() const noexcept { return query_heads_; }
  std::uint32_t kv_heads() const noexcept { return kv_heads_; }
  std::uint32_t width() const noexcept { return width_; }
  std::uint32_t tiles() const noexcept { return tiles_; }
  std::uint32_t query_rows() const noexcept { return query_rows_; }
  std::size_t activation_bytes() const noexcept;
  std::size_t summary_bytes() const noexcept;

private:
  VulkanQwen4IndexerLayout indexer_;
  std::uint32_t query_heads_, kv_heads_, width_, tiles_, query_rows_;
};

PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_attention_summary(
    const VulkanQwen4SparseAttentionLayout &layout,
    const VulkanQwen4SparseKvView &kv, const VulkanBufferSlice &query,
    const VulkanBufferSlice &selection, const VulkanBufferSlice &summary,
    const VulkanQwen4IndexerInvocation &invocation,
    std::optional<float> score_scale = std::nullopt);
PreparedSingleGpuFloat32Dispatch prepare_vulkan_qwen4_attention_reduction(
    const VulkanQwen4SparseAttentionLayout &layout,
    const VulkanBufferSlice &summary, const VulkanBufferSlice &output,
    const VulkanQwen4IndexerInvocation &invocation);

} // namespace vulformer
#endif
