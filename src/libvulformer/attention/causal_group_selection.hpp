#pragma once

#include "core/checked/checked.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace vulformer {

// A causal query selects a budget of complete groups and retains the entire
// unfinished group. The workspace bound is independent of which groups win.
class CausalGroupSelection final {
public:
  CausalGroupSelection(std::size_t group_tokens, std::size_t token_budget)
      : group_tokens_(group_tokens), token_budget_(token_budget) {
    if (group_tokens_ == 0 || token_budget_ == 0 ||
        token_budget_ % group_tokens_ != 0 ||
        !checked::try_add(token_budget_, group_tokens_ - 1))
      throw std::invalid_argument("Invalid causal attention group budget");
  }

  std::size_t group_tokens() const noexcept { return group_tokens_; }
  std::size_t complete_group_budget() const noexcept { return token_budget_ / group_tokens_; }
  std::size_t capacity() const noexcept { return token_budget_ + (group_tokens_ - 1); }
  std::size_t token_count(std::size_t causal_tokens) const noexcept {
    return std::min(complete_group_budget(), causal_tokens / group_tokens_) *
               group_tokens_ + causal_tokens % group_tokens_;
  }

  friend bool operator==(const CausalGroupSelection &,
                         const CausalGroupSelection &) = default;

private:
  std::size_t group_tokens_, token_budget_;
};

} // namespace vulformer
