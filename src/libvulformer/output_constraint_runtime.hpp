#pragma once

#include "execution/architectures/common/generation_status.hpp"
#include "output_constraint_registry.hpp"
#include "output_constraint_tokens.hpp"
#include "tokenizer.hpp"
#include <optional>
#include <set>

namespace vulformer::constraints {

// Immutable borrowed operations on the native request's actual output decoder.
// They remain valid through backend completion, just like its progress
// observer. No constraint provider receives this binding or a mutable decoder
// pointer.
struct DecoderBinding {
  void *const context;
  ExactTokenPreview (*const preview)(void *, int);
  void (*const commit)(void *, int);
  bool (*const can_end)(void *) noexcept;
  uint64_t (*const generation)(void *) noexcept;
  bool (*const prepare_candidates)(void *) = nullptr;
  bool (*const visit_candidates)(void *,
                                 const CanonicalCandidateVisitor &) = nullptr;
};

// Owns one native generation's provider state, bounded masks and sampling /
// publication identity. The native request retains it; generation configuration
// only borrows the policy interface, so coordinator teardown cannot invoke user
// destruction under its locks. No logits, RNG, KV or scheduler authority lives
// here. All mutable operations run on the serialized request sampling owner.
class RequestConstraint final : public GenerationTokenConstraint {
public:
  struct Statistics {
    // Read on the serialized owner or after completion. Callback spans include
    // boundary overhead and preparation; these are not exclusive CPU timings.
    const uint64_t queries, inspected_tokens, callback_nanoseconds, state_bytes,
        clone_state_bytes, callback_scratch_bytes, definition_bytes;
    const vulformer_allowed_token_representation representation;
  };
  RequestConstraint(std::vector<PreparedSelection> selections,
                    const Tokenizer &tokenizer, std::size_t vocabulary,
                    std::size_t maximum_new_tokens, std::string model_key,
                    std::string tokenizer_key, std::set<int64_t> eos,
                    std::set<int64_t> suppressed, const void *service_owner,
                    DecoderBinding decoder);
  ~RequestConstraint() noexcept;
  vulformer_status_t
  create_definition(std::size_t index,
                    vulformer_output_constraint_definition **out);
  void retain_definition(std::shared_ptr<const Definition> definition);
  // Caller-selected byte budgets apply to declared provider storage. No state
  // callback or vocabulary workspace allocation precedes this admission check.
  vulformer_status_t initialize(uint64_t state_limit, uint64_t scratch_limit,
                                uint64_t definition_limit);
  bool query(std::size_t step,
             GenerationCancellationCheck cancellation = {}) override;
  GenerationConstraintProbe probe_candidates(
      std::size_t step, std::span<const std::int64_t> tokens,
      std::size_t minimum_allowed,
      GenerationCancellationCheck cancellation = {}) override;
  std::span<const uint64_t> allowed_mask() const noexcept override;
  bool commit(std::size_t step, int64_t token, bool is_eos, bool at_limit,
              GenerationCancellationCheck cancellation = {}) override;
  std::string_view acknowledge_publication(int64_t token) noexcept;
  const vulformer_status_t &failure() const noexcept { return failure_; }
  const char *failure_phase() const noexcept { return failure_phase_; }
  const std::string &name() const noexcept { return component_names_.back(); }
  Statistics statistics() const noexcept;
  static bool callback_active_for(const void *service_owner) noexcept;

private:
  enum class Phase {
    Definition,
    State,
    Ready,
    Querying,
    Queried,
    Publication,
    TerminalPublication,
    Terminal,
    Failed
  };
  class CallbackScope;
  class CandidateTraversal;
  static thread_local const CallbackScope *active_callback_;
  static vulformer_status_t
  preview_bridge(const void *, vulformer_token,
                 vulformer_constraint_token_preview *) noexcept;
  static vulformer_status_t
  enumerate_bridge(const void *,
                   const vulformer_constraint_candidate_visitor *) noexcept;
  vulformer_constraint_token_preview preview_token(vulformer_token token);
  bool fail(const char *phase, vulformer_status_t status) noexcept;
  bool observe_cancellation(GenerationCancellationCheck cancellation) noexcept;
  vulformer_status_t check_end(bool &allowed);
  vulformer_status_t component_status(std::size_t index,
                                      vulformer_status_t status) const noexcept;

  // Native tool policy, mandatory server policy and optional caller constraint. Retire
  // copied parameters after preparation, keeping only immutable diagnostic
  // names and each State's definition/factory ownership during generation.
  std::vector<PreparedSelection> selections_;
  std::vector<std::string> component_names_;
  std::vector<std::shared_ptr<const Definition>> definitions_;
  std::vector<std::unique_ptr<State>> states_;
  const std::string model_key_, tokenizer_key_;
  const Tokenizer &tokenizer_;
  const std::size_t vocabulary_, maximum_new_tokens_;
  const std::set<int64_t> eos_, suppressed_;
  const void *const service_owner_;
  const DecoderBinding decoder_;
  vulformer_constraint_token_source source_;
  std::optional<AllowedTokens> allowed_, component_allowed_;
  // Borrowed only during synchronous pointwise callbacks on the sampling
  // owner. Complete queries retain the ordinary canonical enumeration.
  std::span<const std::int64_t> probe_tokens_;
  bool candidate_local_queries_ = false;
  Phase phase_ = Phase::Definition;
  vulformer_status_t failure_{};
  const char *failure_phase_ = "none";
  std::size_t expected_step_ = 0;
  uint64_t decoder_generation_ = 0, decoder_class_ = 0;
  int64_t selected_token_ = 0;
  std::string_view committed_bytes_;
  uint64_t queries_ = 0, inspected_ = 0, callback_ns_ = 0, state_bytes_ = 0;
  uint64_t clone_state_bytes_ = 0, scratch_bytes_ = 0, definition_bytes_ = 0;
  bool enumerating_ = false, allow_special_ = false;
};

} // namespace vulformer::constraints
