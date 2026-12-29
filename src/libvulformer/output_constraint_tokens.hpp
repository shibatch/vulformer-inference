#pragma once

#include <span>
#include <vector>
#include <vulformer/vulformer.h>

namespace vulformer::constraints {

// Shared first-party textual candidate exchange: begin/end one sink, use the
// canonical index when supplied, otherwise preview the actual vocabulary.
// The visitor owns language matching; special/EOS authorization remains with
// the existing request owner. No decoder or language state is committed here.
vulformer_status_t query_text_candidates(
    const vulformer_constraint_step_context &, vulformer_allowed_token_sink &,
    const vulformer_constraint_candidate_visitor &);

// One request's bounded allowed-set exchange. Immutable ordinary/end
// eligibility comes from the model/tokenizer owner before admission. A provider
// fills only host-authorized non-EOS candidates; the host adds EOS after its separate end
// conjunction. No logits, user language state, sampler policy or request handle
// is exposed.
class AllowedTokens final {
public:
  AllowedTokens(std::size_t vocabulary, std::span<const uint64_t> ordinary,
                std::span<const uint64_t> end = {});
  void start_query();
  vulformer_allowed_token_sink sink() noexcept;
  vulformer_status_t end_query(bool allow_end) noexcept;
  std::span<const uint64_t> words() const noexcept;
  // Intersect completed, host-authorized sets without reallocating or exposing
  // mutable mask storage. Geometry and query completion are host invariants.
  void intersect(const AllowedTokens &other) noexcept;
  bool contains(vulformer_token token) const noexcept;
  vulformer_allowed_token_representation representation() const noexcept {
    return representation_;
  }

private:
  enum class Phase { Idle, Empty, Writing, Complete };
  vulformer_status_t
  begin(vulformer_allowed_token_representation representation, uint64_t **words,
        std::size_t *count) noexcept;
  vulformer_status_t add(vulformer_token token) noexcept;
  vulformer_status_t finish() noexcept;
  vulformer_status_t exclude_end_token(vulformer_token token) noexcept;
  vulformer_status_t fail(vulformer_status_t error) noexcept;
  const std::size_t vocabulary_;
  const std::vector<uint64_t> ordinary_, end_;
  std::vector<uint64_t> allowed_;
  // Sparse and reserved from actual host EOS eligibility before admission.
  // A provider can only remove these bits; normal candidate storage is shared.
  std::vector<vulformer_token> excluded_end_;
  Phase phase_ = Phase::Idle;
  bool active_ = false;
  vulformer_allowed_token_representation representation_ = 0;
  vulformer_status_t failure_{};
};

} // namespace vulformer::constraints
