#pragma once

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace vulformer {

// DeepSeek V2/V3 CPU physical rounds share this one resolved GEMM bank shape.
// The CpuPhysicalBatcher owns acquisition and release; GPU-selected V2 rounds
// do not construct the plan or its buffers.
template <typename Config>
CpuPhysicalBatcherConfig plan_deepseek_cpu_physical_batcher(
    const Config &config, std::size_t max_members, std::size_t max_packed_rows,
    std::size_t max_n_jobs) {
  const auto add = [](std::size_t left, std::size_t right) {
    const auto value = checked::try_add(left, right);
    if (!value)
      throw std::overflow_error("DeepSeek CPU physical GEMM width overflows");
    return value.value();
  };
  const auto multiply = [](std::size_t left, std::size_t right) {
    const auto value = checked::try_multiply(left, right);
    if (!value)
      throw std::overflow_error("DeepSeek CPU physical GEMM width overflows");
    return value.value();
  };
  const auto maximum_k = std::max(
      {config.hidden_width, config.query_low_rank_width,
       config.kv_low_rank_width,
       multiply(config.query_head_count, config.value_head_width),
       config.dense_intermediate_width, config.routed_expert_intermediate_width,
       config.shared_expert_intermediate_width});
  const auto maximum_n = std::max(
      {config.vocabulary_size, config.hidden_width, config.query_low_rank_width,
       multiply(config.query_head_count, add(config.query_key_nonrotary_width,
                                             config.query_key_rotary_width)),
       add(config.kv_low_rank_width, config.query_key_rotary_width),
       multiply(config.query_head_count,
                add(config.query_key_nonrotary_width, config.value_head_width)),
       config.dense_intermediate_width, config.routed_expert_intermediate_width,
       config.shared_expert_intermediate_width, config.routed_expert_count});
  return {max_members, max_packed_rows, maximum_k, maximum_n, max_n_jobs};
}

// Committed context can exceed the current-token physical row window. Both
// CPU MLA families project bounded views of their already-owned transient
// layout through the same batcher, without context-sized packing workspace.
template <typename Round, typename View, typename Project>
void project_deepseek_visible_compact_history(const Round &round,
                                              std::size_t max_rows,
                                              std::size_t latent_width,
                                              std::size_t expanded_width,
                                              View view, Project project) {
  for (std::size_t member = 0; member < round.prepared.size(); ++member) {
    const auto &prepared = round.prepared[member];
    const auto visible_rows = prepared->prefix + prepared->rows;
    for (std::size_t begin = 0; begin < visible_rows;) {
      const auto rows = std::min(max_rows, visible_rows - begin);
      const auto input =
          view(prepared->layer->visible_latent, begin * latent_width,
               {static_cast<std::int64_t>(rows),
                static_cast<std::int64_t>(latent_width)},
               ModelExecutionTensorBindingRole::Input);
      const auto output =
          view(prepared->layer->expanded_kv, begin * expanded_width,
               {static_cast<std::int64_t>(rows),
                static_cast<std::int64_t>(expanded_width)},
               ModelExecutionTensorBindingRole::Output);
      project(member, input, output);
      begin += rows;
    }
  }
}

} // namespace vulformer
