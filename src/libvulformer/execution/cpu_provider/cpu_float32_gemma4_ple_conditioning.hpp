#pragma once

#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"

#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/model_instance/transformer_weight_parameter.hpp"
#include <cstdint>
#include <vector>

namespace vulformer {

struct CpuFloat32Gemma4PleConditioningWorkspace {
  ModelExecutionTensorBinding token_identity_scaled;
  ModelExecutionTensorBinding context_projection_raw;
  ModelExecutionTensorBinding context_projection_scaled;
  ModelExecutionTensorBinding context_projection_normalized;
};

// Reduced final-store-only conditioning needs two reusable Float32 rows.
// Float32 execution uses its existing input/output and leaves both rows empty.
// The workspace owner declares only the selected ranges.
struct CpuPleUnroundedModelInput {
  TransformerWeightParameter embedding;
  ModelExecutionTensorBinding embedding_row, projection_row;
  float embedding_scale;
};

// Shared source arithmetic for a single layer's final-store conditioning.
// Projection is an already prepared ordered CPU operation. The caller keeps
// the input/projection rows live and selects their step/layer association.
void execute_cpu_final_store_ple_conditioning_layer(
    const PreparedGemm &projection, std::span<const float> input,
    std::span<float> projected,
    const TransformerWeightParameter &token_embedding,
    std::span<const float> norm, std::size_t token, std::size_t layer,
    const ModelExecutionTensorBinding &output, std::size_t output_offset,
    float epsilon);

class PreparedCpuFloat32Gemma4PleConditioning {
public:
  PreparedCpuFloat32Gemma4PleConditioning(
      std::vector<std::int64_t> token_ids,
      ModelExecutionTensorBinding scaled_model_input,
      TransformerWeightParameter token_embedding,
      ModelExecutionTensorBinding model_projection,
      ModelExecutionTensorBinding projection_norm,
      CpuFloat32Gemma4PleConditioningWorkspace workspace,
      ModelExecutionTensorBinding output, std::size_t layer_count,
      std::size_t hidden_width, std::size_t ple_width,
      std::size_t ple_vocabulary_size, float epsilon,
      std::optional<CpuPleUnroundedModelInput> unrounded = std::nullopt);
  PreparedCpuFloat32Gemma4PleConditioning(
      const PreparedCpuFloat32Gemma4PleConditioning &) = delete;
  PreparedCpuFloat32Gemma4PleConditioning &
  operator=(const PreparedCpuFloat32Gemma4PleConditioning &) = delete;
  PreparedCpuFloat32Gemma4PleConditioning(
      PreparedCpuFloat32Gemma4PleConditioning &&) = delete;
  PreparedCpuFloat32Gemma4PleConditioning &
  operator=(PreparedCpuFloat32Gemma4PleConditioning &&) = delete;

  const std::vector<std::int64_t> &token_ids() const noexcept;
  const ModelExecutionTensorBinding &scaled_model_input() const noexcept;
  const TransformerWeightParameter &token_embedding() const noexcept;
  const ModelExecutionTensorBinding &model_projection() const noexcept;
  const ModelExecutionTensorBinding &projection_norm() const noexcept;
  const CpuFloat32Gemma4PleConditioningWorkspace &workspace() const noexcept;
  const ModelExecutionTensorBinding &output() const noexcept;
  std::size_t packed_rows() const noexcept;
  std::size_t layer_count() const noexcept;
  std::size_t hidden_width() const noexcept;
  std::size_t ple_width() const noexcept;
  float epsilon() const noexcept;
  // Materializes the retained Float32/BF16/packed token row into the shared
  // PLE scratch so every CPU execution path consumes one representation owner.
  void materialize_token_embedding() const noexcept;

private:
  friend class CpuFloat32Gemma4PleConditioningExecutor;
  std::vector<std::int64_t> token_ids_;
  ModelExecutionTensorBinding scaled_model_input_;
  TransformerWeightParameter token_embedding_;
  ModelExecutionTensorBinding model_projection_;
  ModelExecutionTensorBinding projection_norm_;
  CpuFloat32Gemma4PleConditioningWorkspace workspace_;
  ModelExecutionTensorBinding output_;
  std::size_t packed_rows_;
  std::size_t layer_count_;
  std::size_t hidden_width_;
  std::size_t ple_width_;
  std::size_t packed_ple_width_;
  float epsilon_;
  std::optional<PreparedDirectPackedCpuEmbeddingGather> packed_gather_;
  std::optional<CpuPleUnroundedModelInput> unrounded_;
  std::vector<PreparedGemm> layer_projections_;
};

class CpuFloat32Gemma4PleConditioningExecutor {
public:
  void execute(
      const PreparedCpuFloat32Gemma4PleConditioning &prepared) const noexcept;
};

} // namespace vulformer
