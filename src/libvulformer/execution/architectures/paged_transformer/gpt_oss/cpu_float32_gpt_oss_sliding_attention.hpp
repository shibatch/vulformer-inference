#pragma once

#include "execution/architectures/paged_transformer/gpt_oss/cpu_float32_gpt_oss_attention.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/transformer_attention_provider.hpp"
#endif

#include <memory>
#include <span>

namespace vulformer {

struct CpuFloat32GptOssSlidingAttentionWorkspace {
  ModelExecutionTensorBinding query_projected, key_projected, value_projected;
  ModelExecutionTensorBinding query_post_rope, key_post_rope;
  CpuFloat32PagedCachedAttentionWorkspace paged;
  ModelExecutionTensorBinding paged_context, merged;
};

class PreparedCpuFloat32GptOssSlidingAttention {
public:
  PreparedCpuFloat32GptOssSlidingAttention(
      RequestPagedKvLayerAuthorization authorization,
      std::span<const int> cache_positions, ModelExecutionTensorBinding input,
      CpuFloat32GptOssAttentionParameters parameters,
      CpuFloat32GptOssSlidingAttentionWorkspace workspace,
      ModelExecutionTensorBinding output, int sliding_window,
      int tile_tokens = 32);
  PreparedCpuFloat32GptOssSlidingAttention(
      RequestPagedKvLayerAuthorization authorization,
      std::span<const int> cache_positions, ModelExecutionTensorBinding input,
      CpuFloat32GptOssAttentionParameters parameters,
      CpuFloat32GptOssSlidingAttentionWorkspace workspace,
      ModelExecutionTensorBinding output,
      PagedCachedAttentionVisibility visibility, int sliding_window, int layer,
      int tile_tokens = 32);
  PreparedCpuFloat32GptOssSlidingAttention(
      CpuFloat32GptOssAttentionConfig config,
      RequestPagedKvLayerAuthorization authorization,
      std::span<const int> cache_positions, ModelExecutionTensorBinding input,
      CpuFloat32GptOssAttentionParameters parameters,
      CpuFloat32GptOssSlidingAttentionWorkspace workspace,
      ModelExecutionTensorBinding output,
      PagedCachedAttentionVisibility visibility, int layer,
      int tile_tokens = 32);
#ifdef VULFORMER_ENABLE_VULKAN
  // Keep the CPU constructor's ABI stable across test-support targets that
  // compile without Vulkan while production selects the GPU grant explicitly.
  PreparedCpuFloat32GptOssSlidingAttention(
      CpuFloat32GptOssAttentionConfig config,
      RequestPagedKvLayerAuthorization authorization,
      std::span<const int> cache_positions, ModelExecutionTensorBinding input,
      CpuFloat32GptOssAttentionParameters parameters,
      CpuFloat32GptOssSlidingAttentionWorkspace workspace,
      ModelExecutionTensorBinding output,
      PagedCachedAttentionVisibility visibility, int layer, int tile_tokens,
      std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
      std::optional<RequestPagedKvLayerAuthorization> gpu_reader);
#endif
  ~PreparedCpuFloat32GptOssSlidingAttention();
  PreparedCpuFloat32GptOssSlidingAttention(
      const PreparedCpuFloat32GptOssSlidingAttention &) = delete;
  PreparedCpuFloat32GptOssSlidingAttention &
  operator=(const PreparedCpuFloat32GptOssSlidingAttention &) = delete;
  PreparedCpuFloat32GptOssSlidingAttention(
      PreparedCpuFloat32GptOssSlidingAttention &&) = delete;
  PreparedCpuFloat32GptOssSlidingAttention &
  operator=(PreparedCpuFloat32GptOssSlidingAttention &&) = delete;

  const ModelExecutionTensorBinding &input() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  const CpuFloat32GptOssSlidingAttentionWorkspace &workspace() const noexcept;
  RequestId request() const noexcept;
  std::uint64_t transaction() const noexcept;
  const std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> &
  paged_attention() const noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  const GpuResidentTransformerAttentionPlan *gpu_attention() const noexcept;
#endif
  void apply_prepared_rope() const noexcept;
  void merge_prepared_context() const noexcept;
  void validate_prepared_output() const noexcept;

private:
  class Impl;
  friend class CpuFloat32GptOssSlidingAttentionExecutor;
  std::unique_ptr<Impl> impl_;
};

class CpuFloat32GptOssSlidingAttentionExecutor {
public:
  void execute(const PreparedCpuFloat32GptOssSlidingAttention &) const noexcept;
};

} // namespace vulformer
