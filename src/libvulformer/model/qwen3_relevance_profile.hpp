#pragma once

#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "gemm_backend.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

class Tokenizer;

namespace vulformer {

// The official Qwen3 binary relevance framing and two-row output head. Binding
// uses exact tokenizer semantics and logical weight geometry, never model IDs.
// Immutable rows outlive the prepared GEMM's borrowed source, and scoring uses
// caller-owned scratch so independent completions share no mutable state.
class Qwen3RelevanceProfile final {
public:
  Qwen3RelevanceProfile(const Qwen3RelevanceProfile &) = delete;
  Qwen3RelevanceProfile &operator=(const Qwen3RelevanceProfile &) = delete;
  static std::shared_ptr<const Qwen3RelevanceProfile>
  bind(Tokenizer &, const TransformerWeightParameter &, float logit_softcap);

  struct Input {
    std::vector<std::int64_t> tokens;
    std::size_t truncated_tokens = 0;
  };
  struct Score {
    float no_logit, yes_logit;
    double probability;
  };
  Input prepare_input(Tokenizer &, std::string_view instruction,
                      std::string_view query, std::string_view document,
                      std::size_t maximum_tokens, bool truncate_tail) const;
  Score score(std::span<const float> normalized_hidden) const;
  std::size_t hidden_width() const noexcept {
    return rows_.size() / label_count;
  }

private:
  Qwen3RelevanceProfile() = default;
  static constexpr std::size_t label_count = 2;
  std::vector<std::int64_t> prefix_, suffix_;
  std::vector<float> rows_;
  PreparedGemm projection_;
  float logit_softcap_ = 0;
};

} // namespace vulformer
