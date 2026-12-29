#pragma once
#include "core/checked/checked.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace vulformer {

struct CachedTokenCapacityRequirement {
  std::size_t tokens = 0;
  std::size_t pages = 0;
};

inline std::size_t
checked_cached_token_page_count(std::size_t tokens,
                                std::size_t tokens_per_page) {
  if (tokens_per_page == 0)
    throw std::invalid_argument("cached-token page width must be nonzero");
  return tokens / tokens_per_page +
         static_cast<std::size_t>(tokens % tokens_per_page != 0);
}

// Forward tasks have no generated inputs; generation reuses its prompt output
// for the first token, so only subsequent generated tokens enter cached KV.
inline std::size_t cached_generated_input_count(std::size_t generated_tokens) noexcept {
  return generated_tokens ? generated_tokens - 1 : 0;
}

// Logical cached inputs are shared by paged KV and fixed-size recurrence.
// The latter has no physical page width and must not invent one to count
// tokens.
inline std::size_t cached_input_token_count(std::size_t prompt_tokens,
                                            std::size_t max_new_tokens) {
  if (prompt_tokens == 0)
    throw std::invalid_argument("cached-token prompt must be nonempty");
  const auto generated_inputs = cached_generated_input_count(max_new_tokens);
  const auto tokens = checked::try_add(prompt_tokens, generated_inputs);
  if (!tokens)
    throw std::overflow_error("cached-token capacity overflows");
  return tokens.value();
}

inline CachedTokenCapacityRequirement
cached_token_capacity_requirement(std::size_t prompt_tokens,
                                  std::size_t max_new_tokens,
                                  std::size_t tokens_per_page) {
  const auto tokens = cached_input_token_count(prompt_tokens, max_new_tokens);
  const auto pages = checked_cached_token_page_count(tokens, tokens_per_page);
  return {tokens, pages};
}

} // namespace vulformer
