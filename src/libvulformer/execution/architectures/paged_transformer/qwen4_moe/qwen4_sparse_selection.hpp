#pragma once

#include "attention/causal_group_selection.hpp"

#include <cstddef>
#include <span>

namespace vulformer {

// Select complete causal key groups by the QSA indexer score. The incomplete
// group containing the newest tokens has no pooled key and is always visible.
class Qwen4SparseSelection final {
public:
  struct Candidate {
    float score;
    std::size_t group;
  };

  Qwen4SparseSelection(std::size_t head_count, std::size_t head_width,
                       std::size_t group_size, std::size_t token_budget);

  std::size_t selected_count(std::size_t visible) const noexcept;
  std::size_t scratch_count(std::size_t visible) const noexcept;
  std::size_t capacity() const noexcept { return groups_.capacity(); }

  // Pooled keys are in sequence order, one vector per complete group. Future
  // groups may be present when the caller prepares several query rows together.
  // The selected indices are in chronological order for attention reduction.
  void select(std::size_t visible, std::span<const float> query,
              std::span<const float> pooled_keys, std::span<Candidate> scratch,
              std::span<std::size_t> selected) const;

private:
  std::size_t head_width_;
  std::size_t query_width_;
  CausalGroupSelection groups_;
};

} // namespace vulformer
