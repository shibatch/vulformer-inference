#include "execution/architectures/paged_transformer/gemma4/dense/gemma4_generation_policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vulformer {

void GreedyGenerationConfig::validate() const {
  if (vocabulary_size == 0 || max_new_tokens == 0 ||
      max_new_tokens >
          static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("invalid greedy generation limits");
  for (const auto token : eos_token_ids)
    if (token < 0 || static_cast<std::size_t>(token) >= vocabulary_size)
      throw std::runtime_error("invalid greedy EOS token id");
  for (const auto token : suppressed_token_ids)
    if (token < 0 || static_cast<std::size_t>(token) >= vocabulary_size)
      throw std::runtime_error("invalid greedy suppressed token id");
  if (suppressed_token_ids.size() == vocabulary_size)
    throw std::runtime_error("greedy generation suppresses every token");
  if ((!teacher_forcing.tokens.empty() &&
       teacher_forcing.tokens.size() != max_new_tokens) ||
      std::any_of(teacher_forcing.tokens.begin(), teacher_forcing.tokens.end(),
                  [&](std::int64_t token) {
                    return token < 0 ||
                           static_cast<std::size_t>(token) >= vocabulary_size;
                  }))
    throw std::runtime_error("invalid teacher-forced completion");
}

} // namespace vulformer
