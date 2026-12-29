#pragma once

#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vulformer {

class PreparedCpuFloat32Gemma4Embedding {
public:
  struct BorrowedTokenIds {};
  PreparedCpuFloat32Gemma4Embedding(std::vector<std::int64_t> token_ids,
                                    TransformerWeightParameter token_embedding,
                                    ModelExecutionTensorBinding output,
                                    std::size_t vocabulary_size,
                                    std::size_t hidden_width);
  PreparedCpuFloat32Gemma4Embedding(BorrowedTokenIds,
                                    std::span<const std::int64_t> token_ids,
                                    TransformerWeightParameter token_embedding,
                                    ModelExecutionTensorBinding output,
                                    std::size_t vocabulary_size,
                                    std::size_t hidden_width);
  PreparedCpuFloat32Gemma4Embedding(const PreparedCpuFloat32Gemma4Embedding &) =
      delete;
  PreparedCpuFloat32Gemma4Embedding &
  operator=(const PreparedCpuFloat32Gemma4Embedding &) = delete;
  PreparedCpuFloat32Gemma4Embedding(PreparedCpuFloat32Gemma4Embedding &&) =
      delete;
  PreparedCpuFloat32Gemma4Embedding &
  operator=(PreparedCpuFloat32Gemma4Embedding &&) = delete;

  std::span<const std::int64_t> token_ids() const noexcept;
  const TransformerWeightParameter &token_embedding() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  std::size_t packed_rows() const noexcept;
  std::size_t hidden_width() const noexcept;

private:
  friend class CpuFloat32Gemma4EmbeddingExecutor;
  std::vector<std::int64_t> owned_token_ids_;
  std::span<const std::int64_t> token_ids_;
  TransformerWeightParameter token_embedding_;
  ModelExecutionTensorBinding output_;
  std::size_t vocabulary_size_;
  std::size_t hidden_width_;
};

class CpuFloat32Gemma4EmbeddingExecutor {
public:
  void execute(const PreparedCpuFloat32Gemma4Embedding &) const noexcept;
  // The caller may consume one complete F32 row before its retained storage
  // narrows it. Scratch is borrowed and reused; empty selects no mirror.
  void execute_row(const PreparedCpuFloat32Gemma4Embedding &, std::size_t row,
                   std::span<float> before_narrowing = {}) const;
};

// Finalization's architecture policy shares one Float32 softcap operation.
void apply_cpu_gemma4_final_logit_softcap(
    const ModelExecutionTensorBinding &logits, float softcap) noexcept;

class PreparedCpuFloat32Gemma4Finalization {
public:
  PreparedCpuFloat32Gemma4Finalization(
      ModelExecutionTensorBinding input,
      ModelExecutionTensorBinding final_norm_weight,
      TransformerWeightParameter tied_lm_head,
      ModelExecutionTensorBinding final_norm_scratch,
      ModelExecutionTensorBinding logits, float epsilon,
      RmsNormWeightKind weight_kind, float final_logit_softcap = 0.0f);
  PreparedCpuFloat32Gemma4Finalization(
      const PreparedCpuFloat32Gemma4Finalization &) = delete;
  PreparedCpuFloat32Gemma4Finalization &
  operator=(const PreparedCpuFloat32Gemma4Finalization &) = delete;
  PreparedCpuFloat32Gemma4Finalization(
      PreparedCpuFloat32Gemma4Finalization &&) = delete;
  PreparedCpuFloat32Gemma4Finalization &
  operator=(PreparedCpuFloat32Gemma4Finalization &&) = delete;

  const ModelExecutionTensorBinding &input() const noexcept;
  const ModelExecutionTensorBinding &final_norm_weight() const noexcept;
  const TransformerWeightParameter &tied_lm_head() const noexcept;
  const ModelExecutionTensorBinding &final_norm_scratch() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  float normalization_epsilon() const noexcept;
  void apply_final_logit_softcap() const noexcept;

private:
  friend class CpuFloat32Gemma4FinalizationExecutor;
  ModelExecutionTensorBinding input_;
  ModelExecutionTensorBinding final_norm_weight_;
  TransformerWeightParameter tied_lm_head_;
  ModelExecutionTensorBinding final_norm_scratch_;
  ModelExecutionTensorBinding output_;
  std::unique_ptr<PreparedCpuFloat32RmsNorm> norm_;
  PreparedGemm projection_;
  float normalization_epsilon_;
  float final_logit_softcap_ = 0.0f;
};

class CpuFloat32Gemma4FinalizationExecutor {
public:
  void execute(const PreparedCpuFloat32Gemma4Finalization &) const noexcept;
};

} // namespace vulformer
