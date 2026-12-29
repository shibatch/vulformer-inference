#pragma once

#include "execution/protocol/expert_contribution_order.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vulformer {

class ModelExecutionTensorBinding;

// Normalize residual rows without weights, retain the selected-storage result,
// then apply per-column model scaling divided by sqrt(hidden). Separate
// normalized/output bindings preserve optional source traces; aliasing is valid
// when the intermediate has no remaining consumer.
void prepare_cpu_normalized_router_input(
    const ModelExecutionTensorBinding &residual,
    const ModelExecutionTensorBinding &scales,
    const ModelExecutionTensorBinding &normalized,
    const ModelExecutionTensorBinding &output, float epsilon);

// Accumulates one completed expert value with separate Float32 product and
// sum rounding. Callers retain their contribution and multiplication operand
// order; activation expansion and final narrowing stay with their owners.
// Return the same product used by the sum for optional production traces.
inline float accumulate_cpu_expert_contribution(float multiplicand,
                                                float multiplier,
                                                float &accumulator) noexcept {
  const float contribution = multiplicand * multiplier;
  accumulator += contribution;
  return contribution;
}

// Read-only router inputs need one reusable row of probability/order scratch.
// This owner allocates only that requirement; callers select normalization and
// routed scaling independently of model family and weight representation.
class CpuSoftmaxExpertSelection {
public:
  explicit CpuSoftmaxExpertSelection(std::size_t expert_count);
  void select(std::span<const float> logits, std::span<std::size_t> ids,
              std::span<float> weights, bool normalize_selected,
              float scaling_factor = 1.0f);

private:
  std::vector<float> probabilities_;
  std::vector<std::size_t> order_;
};

// Replaces one complete logit row with its Float32 softmax probabilities and
// publishes stable top-k IDs/weights. The caller owns all scratch and output;
// no allocation, architecture identity or scheduling is involved. Optional
// normalization divides selected probabilities by their selected sum, after
// full softmax, preserving that rounding order rather than softmaxing top-k
// logits alone. Routed scaling applies afterward to published weights only.
void select_cpu_softmax_experts(std::span<float> logits_and_probabilities,
                                std::span<std::size_t> expert_order,
                                std::span<std::size_t> selected_ids,
                                std::span<float> selected_weights,
                                bool normalize_selected,
                                float scaling_factor = 1.0f);

// Select stable raw-logit top-k first, then softmax in selected-slot order.
// This preserves source rounding and uses only caller-owned output ranges.
void select_cpu_topk_logit_softmax(
    std::span<const float> router_logits, std::size_t rows,
    std::size_t expert_count, std::size_t top_k,
    std::span<std::int32_t> selected_logical_experts,
    std::span<float> selected_weights) noexcept;

void select_cpu_topk_logit_softmax(
    std::span<const float> router_logits, std::size_t rows,
    std::size_t expert_count, std::size_t top_k,
    std::span<std::size_t> selected_logical_experts,
    std::span<float> selected_weights) noexcept;

} // namespace vulformer
