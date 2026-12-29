#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

enum class GreedyGenerationStopReason {
  EndOfSequence,
  MaximumNewTokens,
  OutputConstraintFailure
};

// Immutable observation of the exact existing sampling claim's cancellation
// ingress. It borrows that live control cell and owns no lifecycle or
// scheduler.
struct GenerationCancellationCheck {
  const void *const context = nullptr;
  bool (*const requested)(const void *) noexcept = nullptr;
  bool cancelled() const noexcept { return requested && requested(context); }
};

// Borrowed for one generation's lifetime, like its existing logit/progress
// observers. The native request owns the provider state; service/coordinator
// configuration must never destroy user callbacks while holding its locks.
// False is an explicit extension failure, with its status retained by that
// native owner. This policy boundary exposes masks/tokens, never logits/RNG.
// A successful query must contain a candidate eligible under the already-bound
// model suppression/tokenizer width; an empty set is a reported dead end.
enum class GenerationConstraintProbe {
  Unsupported, Allowed, InsufficientCandidates, Failed
};

class GenerationTokenConstraint {
public:
  virtual ~GenerationTokenConstraint() = default;
  // Pointwise providers can answer a nominated subset. Allowed retains a
  // completed mask after at least minimum_allowed distinct nominated tokens
  // pass. An insufficient set leaves the query ready for a larger subset or
  // complete enumeration. No proposal commits a token or consumes a draw.
  virtual GenerationConstraintProbe probe_candidates(
      std::size_t, std::span<const std::int64_t>, std::size_t,
      GenerationCancellationCheck = {}) {
    return GenerationConstraintProbe::Unsupported;
  }
  virtual bool query(std::size_t step,
                     GenerationCancellationCheck cancellation = {}) = 0;
  virtual std::span<const std::uint64_t> allowed_mask() const noexcept = 0;
  virtual bool commit(std::size_t step, std::int64_t token, bool is_eos,
                      bool at_limit,
                      GenerationCancellationCheck cancellation = {}) = 0;
};

// An optional request-owned receiver borrows the sampling row until return.
// Its owner survives backend completion; capture neither allocates nor blocks
// for consumer progress. The normal token-publication callback owns
// backpressure.
struct GenerationLogitObserver {
  void *context = nullptr;
  void (*capture)(void *, std::int64_t,
                  std::span<const float>) noexcept = nullptr;
  bool prefill_only = false;

  bool observes_step(std::size_t step) const noexcept {
    return capture && (!prefill_only || step == 0);
  }
  GenerationLogitObserver for_step(std::size_t step) const noexcept {
    return observes_step(step) ? *this : GenerationLogitObserver{};
  }
  void observe(std::int64_t token, std::span<const float> row) const noexcept {
    if (capture)
      capture(context, token, row);
  }
};

// Owns an optional prescribed completion. Ordinary generation leaves this
// empty; quality evaluation uses it to commit identical cached-decode inputs
// independently of each candidate's argmax prediction.
struct GenerationTeacherForcing {
  std::vector<std::int64_t> tokens;

  std::optional<std::int64_t> token_for_step(std::size_t step) const noexcept {
    if (tokens.empty() || step >= tokens.size())
      return std::nullopt;
    return tokens[step];
  }
};

// These consumers require their own full vocabulary row even when ordinary
// cohort peers can select on GPU. Basic transforms do not require host data.
template <typename Generation>
bool generation_needs_full_logits(const Generation &generation,
                                  std::size_t step = 0) noexcept {
  if constexpr (requires { generation.output_constraint; })
    if (generation.output_constraint)
      return true;
  return generation.logit_observer.observes_step(step) ||
         !generation.teacher_forcing.tokens.empty();
}

template <typename Generation>
bool generation_has_sampling_transforms(const Generation &generation) noexcept {
  if constexpr (requires { generation.basic_sampling.temperature; })
    if (generation.basic_sampling.temperature > 0.0f)
      return true;
  if constexpr (requires { generation.suppressed_token_ids; })
    return !generation.suppressed_token_ids.empty();
  return false;
}


} // namespace vulformer
