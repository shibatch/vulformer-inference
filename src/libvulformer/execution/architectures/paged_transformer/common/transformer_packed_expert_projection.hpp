#pragma once

#include "core/checked/checked.hpp"
#include "transformer_vulkan_execution_profile.hpp"
#include <cstddef>
#include <stdexcept>

namespace vulformer {
struct TransformerPackedExpertProjectionPart {
  const char *role;
  bool down;
  std::size_t column_part;
  std::size_t column_parts;
};

// One borrowed source order and geometry for requirement queries and native
// residency construction. The profile retains every view during this visit.
template <class Visitor>
void visit_transformer_packed_expert_projections(
    const TransformerVulkanExecutionProfile &profile, std::size_t layer,
    Visitor &&visitor) {
  const auto &authority = profile.packed_expert_authority();
  if (!authority || !profile.config().has_routed_experts(layer))
    return;
  const auto view = authority->expert_layer(layer);
  const bool mxfp4 = !view.mlp1.empty() || !view.mlp2.empty();
  const bool gguf = !view.gguf_mlp1.empty() || !view.gguf_mlp2.empty() ||
                    !view.gguf_up.empty();
  const bool split = !view.gguf_up.empty();
  const auto count = mxfp4 ? view.mlp1.size() : view.gguf_mlp1.size();
  const auto &c = profile.layer_config(layer);
  if (mxfp4 == gguf || count != c.expert_count ||
      (mxfp4 && view.mlp2.size() != count) ||
      (gguf && view.gguf_mlp2.size() != count) ||
      (split && (view.gguf_up.size() != count || view.gate_up_interleaved)))
    throw std::invalid_argument(
        "packed expert inventory does not match geometry");
  const auto width = checked::try_multiply(
      c.intermediate_width, split ? std::size_t{1} : std::size_t{2});
  if (!width)
    throw std::overflow_error("packed expert gate/up width overflows");
  const auto gate_width = width.value();
  const auto visit = [&](std::size_t expert,
                         TransformerPackedExpertProjectionPart part,
                         const auto &weight) {
    if (weight.logical_k() !=
            (part.down ? c.intermediate_width : c.hidden_width) ||
        weight.logical_n() != (part.down ? c.hidden_width : gate_width))
      throw std::invalid_argument("packed expert projection geometry mismatch");
    visitor(expert, part, weight);
  };
  for (std::size_t expert = 0; expert < count; ++expert) {
    if (mxfp4) {
      visit(expert, {"mlp1", false, 0, 1}, view.mlp1[expert]);
      visit(expert, {"mlp2", true, 0, 1}, view.mlp2[expert]);
    } else {
      visit(expert, {"mlp1", false, 0, split ? 2U : 1U},
            view.gguf_mlp1[expert]);
      if (split)
        visit(expert, {"mlp1_up", false, 1, 2}, view.gguf_up[expert]);
      visit(expert, {"mlp2", true, 0, 1}, view.gguf_mlp2[expert]);
    }
  }
}

} // namespace vulformer
