#pragma once

#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_layer_regions.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#endif

#include <memory>
#include <span>

namespace vulformer {

struct CpuFloat32Gemma4PagedAttentionWorkspace {
  ModelExecutionTensorBinding attention_pre_norm;
  ModelExecutionTensorBinding query_projected, key_projected, value_projected;
  ModelExecutionTensorBinding query_post_norm, key_post_norm, value_post_norm;
  ModelExecutionTensorBinding query_post_rope, key_post_rope;
  CpuFloat32PagedCachedAttentionWorkspace paged;
  ModelExecutionTensorBinding paged_context, merged, attention_projection;
  ModelExecutionTensorBinding attention_post_norm;
};

class PreparedCpuFloat32Gemma4PagedAttentionEnvelope {
public:
  PreparedCpuFloat32Gemma4PagedAttentionEnvelope(
      RequestPagedKvLayerAuthorization authorization,
      CpuFloat32DenseSelfAttentionConfig config,
      std::span<const int> cache_positions, ModelExecutionTensorBinding input,
      CpuFloat32Gemma4AttentionEnvelopeParameters parameters,
      CpuFloat32Gemma4PagedAttentionWorkspace workspace,
      ModelExecutionTensorBinding output, int layer,
      int tile_tokens = kCpuPagedCachedAttentionTileTokens);
#ifdef VULFORMER_ENABLE_VULKAN
  // Retain the same Gemma envelope semantics with a GPU page-native provider.
  PreparedCpuFloat32Gemma4PagedAttentionEnvelope(
      GpuResidentTransformerAttentionPlan gpu_attention,
      bool candidate_page_resident, CpuFloat32DenseSelfAttentionConfig config,
      std::span<const int> cache_positions, ModelExecutionTensorBinding input,
      CpuFloat32Gemma4AttentionEnvelopeParameters parameters,
      CpuFloat32Gemma4PagedAttentionWorkspace workspace,
      ModelExecutionTensorBinding output, int layer);
#endif
  ~PreparedCpuFloat32Gemma4PagedAttentionEnvelope();
  PreparedCpuFloat32Gemma4PagedAttentionEnvelope(
      const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &) = delete;
  PreparedCpuFloat32Gemma4PagedAttentionEnvelope &operator=(
      const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &) = delete;

  const ModelExecutionTensorBinding &input() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  const CpuFloat32DenseSelfAttentionConfig &config() const noexcept;
  const CpuFloat32Gemma4AttentionEnvelopeParameters &parameters() const noexcept;
  const CpuFloat32Gemma4PagedAttentionWorkspace &workspace() const noexcept;
  const std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> &
  paged_attention() const noexcept;
  std::span<const int> positions() const noexcept;
#ifdef VULFORMER_ENABLE_VULKAN
  const GpuResidentTransformerAttentionPlan *gpu_attention() const noexcept;
#endif
  // Reports whether this layer consumes an already resident owner candidate.
  bool uses_resident_kv() const noexcept;

private:
  class Impl;
  friend class CpuFloat32Gemma4PagedAttentionEnvelopeExecutor;
  std::unique_ptr<Impl> impl_;
};

class CpuFloat32Gemma4PagedAttentionEnvelopeExecutor {
public:
  void execute_before_paged(
      const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &) const noexcept;
  void execute_after_paged(
      const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &) const noexcept;
  void execute_qkv_norm_and_rope(
      const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &) const noexcept;
  void execute(
      const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &) const noexcept;
};

} // namespace vulformer
