#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_sparse_selection.hpp"

#include "core/checked/checked.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace vulformer {

Qwen4SparseSelection::Qwen4SparseSelection(
    std::size_t head_count, std::size_t head_width, std::size_t group_size,
    std::size_t token_budget)
    : head_width_(head_width), query_width_(0), groups_(group_size, token_budget) {
  const auto query_width = checked::try_multiply(head_count, head_width);
  if (!query_width || query_width.value() == 0)
    throw std::invalid_argument("Invalid Qwen 4 sparse indexer geometry");
  query_width_ = query_width.value();
}

std::size_t Qwen4SparseSelection::selected_count(std::size_t visible) const noexcept {
  return groups_.token_count(visible);
}

std::size_t Qwen4SparseSelection::scratch_count(std::size_t visible) const noexcept {
  const auto count = visible / groups_.group_tokens();
  return count > groups_.complete_group_budget() ? count : 0;
}

void Qwen4SparseSelection::select(
    std::size_t visible, std::span<const float> query,
    std::span<const float> pooled_keys, std::span<Candidate> scratch,
    std::span<std::size_t> selected) const {
  const auto group_size = groups_.group_tokens();
  const auto group_budget = groups_.complete_group_budget();
  const auto groups = visible / group_size;
  const auto required_scratch = scratch_count(visible);
  if (query.size() != query_width_ || pooled_keys.size() % head_width_ != 0 ||
      pooled_keys.size() / head_width_ < groups ||
      scratch.size() < required_scratch || selected.size() != selected_count(visible))
    throw std::invalid_argument("Qwen 4 sparse indexer binding has unexpected extent");
  if (required_scratch == 0) {
    std::iota(selected.begin(), selected.end(), std::size_t{0});
    return;
  }

  scratch = scratch.first(required_scratch);
  const auto scale = std::sqrt(static_cast<float>(head_width_));
  for (std::size_t group = 0; group < groups; ++group) {
    const auto key = pooled_keys.subspan(group * head_width_, head_width_);
    float score = 0.0F;
    for (std::size_t offset = 0; offset < query_width_; offset += head_width_) {
      const auto head = query.subspan(offset, head_width_);
      const auto dot = std::inner_product(head.begin(), head.end(), key.begin(), 0.0F);
      score += std::max(dot, 0.0F);
    }
    if (!std::isfinite(score))
      throw std::invalid_argument("Non-finite Qwen 4 sparse indexer score");
    scratch[group] = {score / scale, group};
  }
  std::nth_element(scratch.begin(), scratch.begin() + group_budget, scratch.end(),
                   [](const Candidate &left, const Candidate &right) {
    return left.score == right.score ? left.group < right.group
                                     : left.score > right.score;
  });
  const auto top = scratch.first(group_budget);
  std::ranges::sort(top, {}, &Candidate::group);
  auto output = selected.begin();
  for (const auto &candidate : top) {
    const auto start = candidate.group * group_size;
    std::iota(output, output + group_size, start);
    output += group_size;
  }
  std::iota(output, selected.end(), groups * group_size);
}

} // namespace vulformer
