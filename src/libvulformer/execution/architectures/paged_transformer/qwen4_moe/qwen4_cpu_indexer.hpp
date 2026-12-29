#pragma once

#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_sparse_selection.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include <span>

namespace vulformer {

struct Qwen4IndexerParameters {
  std::size_t query_heads;
  std::size_t head_width;
  std::size_t group_size;
  std::size_t token_budget;
  // A sole projection contains all queries followed by the key. Separate
  // sources retain independent projection widths and packed storage.
  TransformerWeightParameter query_projection;
  std::optional<TransformerWeightParameter> key_projection;
  ModelExecutionTensorBinding query_norm;
  ModelExecutionTensorBinding key_norm;
  RmsNormWeightKind normalization_kind;
};

struct Qwen4CpuIndexerBuffers {
  // Complete groups occupy one normalized, rotated key row each. Only rows
  // completed by this call are written. The incoming tail sum is supplied by
  // the transaction that owns the incomplete group ending at first_position.
  std::span<float> pooled_keys;
  std::span<float> tail_sum;
  std::span<float> query;
  std::span<Qwen4SparseSelection::Candidate> candidates;
  // Each row uses selected_count(visible) entries. Stride is independent of
  // the data-dependent group selection.
  std::span<std::size_t> selected;
  std::span<float> tail_checkpoints;
};

class PreparedQwen4CpuIndexer final {
public:
  PreparedQwen4CpuIndexer(
      Qwen4IndexerParameters parameters, float epsilon,
      ModelExecutionTensorBinding input, ModelExecutionTensorBinding projected,
      std::optional<ModelExecutionTensorBinding> projected_key = std::nullopt);

  std::size_t selection_stride() const;
  std::size_t selected_count(std::size_t visible) const noexcept;
  std::size_t scratch_count(std::size_t visible) const noexcept;

  void execute(std::size_t first_position, std::span<const float> rotary_frequencies,
               bool split_half, Qwen4CpuIndexerBuffers buffers) const;

private:
  Qwen4IndexerParameters parameters_;
  ModelExecutionTensorBinding projected_;
  std::optional<ModelExecutionTensorBinding> projected_key_;
  float epsilon_;
  std::size_t query_width_;
  Qwen4SparseSelection selection_;
  PreparedCpuFloat32LinearProjection project_;
  std::optional<PreparedCpuFloat32LinearProjection> project_key_;
};

} // namespace vulformer
