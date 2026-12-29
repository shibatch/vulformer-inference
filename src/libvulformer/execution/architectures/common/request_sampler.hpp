#pragma once

#include "execution/architectures/common/generation_selection.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/common/generation_status.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "model/model_sampling_defaults.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace vulformer {

// Reproduces the fixed transition, ten-step warm-up and low/high 32-bit
// composition of the vendored tlfloat testerutil LCG64. The test utility
// header itself is deliberately not a production dependency.
class SamplingLcg64 final {
public:
  explicit SamplingLcg64(std::uint64_t seed) noexcept : state_(seed) {
    for (int warmup = 0; warmup < 10; ++warmup)
      next32();
  }

  std::uint32_t next32() noexcept {
    state_ =
        state_ * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    return static_cast<std::uint32_t>(state_ >> 32);
  }

  std::uint64_t next64() noexcept {
    const auto low = next32();
    return static_cast<std::uint64_t>(low) |
           (static_cast<std::uint64_t>(next32()) << 32);
  }

private:
  std::uint64_t state_;
};

// Exact arithmetic shared by CPU selection and GPU-oracle tests. Candidate
// masses use a count-derived power of two, keeping their total at most 2^63.
namespace sampling_integer {

// Return the high word of the full unsigned product using only 64-bit words;
// the same decomposition is available to shaders without a 128-bit type.
inline std::uint64_t multiply_high(std::uint64_t left,
                                   std::uint64_t right) noexcept {
  const auto left_low = static_cast<std::uint32_t>(left);
  const auto right_low = static_cast<std::uint32_t>(right);
  const auto left_high = left >> 32;
  const auto right_high = right >> 32;
  const auto low = static_cast<std::uint64_t>(left_low) * right_low;
  const auto middle = left_high * right_low + (low >> 32);
  const auto cross = static_cast<std::uint64_t>(left_low) * right_high +
                     static_cast<std::uint32_t>(middle);
  return left_high * right_high + (middle >> 32) + (cross >> 32);
}

// N is the actual post-suppression/top-k count, never a fixture capacity.
inline unsigned scale_exponent(std::size_t count) {
  if (!count || count > static_cast<std::uint64_t>(
                            std::numeric_limits<std::int64_t>::max()))
    throw std::invalid_argument("unrepresentable sampling candidate count");
  return 63u - static_cast<unsigned>(std::bit_width(count - 1));
}

// Round binary32 weight * 2^q to nearest-even exactly from its bits. Minimum
// mass one preserves underflow tails; no floating accumulation or FP64 occurs.
inline std::uint64_t mass(float weight, unsigned q) noexcept {
  const auto bits = std::bit_cast<std::uint32_t>(weight);
  const auto exponent = (bits >> 23) & 255u;
  const std::uint64_t significand =
      (bits & 0x7fffffu) | (exponent ? 0x800000u : 0u);
  const auto shift = static_cast<int>(q) +
                     (exponent ? static_cast<int>(exponent) - 150 : -149);
  if (shift >= 0)
    return std::max(UINT64_C(1), significand << shift);
  const auto right = static_cast<unsigned>(-shift);
  if (right >= 64)
    return 1;
  const auto whole = significand >> right;
  const auto remainder = significand & ((UINT64_C(1) << right) - 1);
  const auto half = UINT64_C(1) << (right - 1);
  return std::max(UINT64_C(1), whole + (remainder > half ||
                                        (remainder == half && (whole & 1))));
}

// Exact ceil(total * p) for an admitted positive binary32 p <= 1. The
// significand product is two words; subnormal p may require a shift past128.
inline std::uint64_t nucleus_threshold(std::uint64_t total, float p) noexcept {
  const auto bits = std::bit_cast<std::uint32_t>(p);
  const auto exponent = (bits >> 23) & 255u;
  const std::uint64_t significand =
      (bits & 0x7fffffu) | (exponent ? 0x800000u : 0u);
  const auto right = exponent ? 150u - exponent : 149u;
  const auto low = total * significand;
  const auto high = multiply_high(total, significand);
  if (right >= 128)
    return 1; // Positive product below 2^128 and a nonempty nucleus.
  if (right >= 64) {
    const auto high_shift = right - 64;
    const auto remainder =
        low != 0 || (high_shift && (high & ((UINT64_C(1) << high_shift) - 1)));
    return (high >> high_shift) + remainder;
  }
  const auto remainder = (low & ((UINT64_C(1) << right) - 1)) != 0;
  return (low >> right | high << (64 - right)) + remainder;
}

} // namespace sampling_integer

struct BasicSamplingPolicy {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  std::optional<std::uint64_t> seed;
};

inline void validate_basic_sampling_policy(const BasicSamplingPolicy &policy) {
  if (!std::isfinite(policy.temperature) || !std::isfinite(policy.top_p) ||
      policy.temperature < 0.0f || policy.top_p <= 0.0f ||
      policy.top_p > 1.0f || policy.top_k < 0)
    throw std::invalid_argument("invalid basic sampling policy");
}

// Each field is resolved independently. Presence, including an explicit
// zero/default value, takes precedence over every lower-priority source.
inline BasicSamplingPolicy resolve_basic_sampling(
    const BasicSamplingOverrides &request, const BasicSamplingOverrides &server,
    const BasicSamplingOverrides &model, BasicSamplingPolicy common = {}) {
  auto choose = [](const auto &explicit_value, const auto &server_value,
                   const auto &model_value, auto fallback) {
    return explicit_value.value_or(
        server_value.value_or(model_value.value_or(fallback)));
  };
  BasicSamplingPolicy effective;
  effective.temperature = choose(request.temperature, server.temperature,
                                 model.temperature, common.temperature);
  effective.top_p =
      choose(request.top_p, server.top_p, model.top_p, common.top_p);
  effective.top_k =
      choose(request.top_k, server.top_k, model.top_k, common.top_k);
  effective.seed = request.seed  ? request.seed
                   : server.seed ? server.seed
                   : model.seed  ? model.seed
                                 : common.seed;
  validate_basic_sampling_policy(effective);
  return effective;
}

// Constructed once for each admitted generation, including a continuation
// child. A greedy request never draws, whether or not its policy names a seed.
class RequestSamplerState final {
public:
  explicit RequestSamplerState(BasicSamplingPolicy policy = {})
      : policy_(policy) {
    validate_basic_sampling_policy(policy_);
    if (policy_.seed) {
      effective_seed_ = policy_.seed;
    } else if (policy_.temperature > 0.0f) {
      std::random_device entropy;
      const auto low = static_cast<std::uint32_t>(entropy());
      const auto high = static_cast<std::uint32_t>(entropy());
      effective_seed_ = static_cast<std::uint64_t>(low) |
                        (static_cast<std::uint64_t>(high) << 32);
    }
    if (effective_seed_)
      rng_.emplace(*effective_seed_);
  }

  const BasicSamplingPolicy &policy() const noexcept { return policy_; }
  std::optional<std::uint64_t> effective_seed() const noexcept {
    return effective_seed_;
  }
  // Reserve the existing selector's candidate storage during constrained
  // request construction; user callbacks never trigger its first allocation.
  void prepare_constraint_sampling(std::size_t vocabulary_size) {
    if (!vocabulary_size)
      throw std::invalid_argument("constraint sampling vocabulary is empty");
    if (policy_.temperature > 0.0f) {
      candidates_.reserve(vocabulary_size);
      if (policy_.top_k > 0)
        constraint_probe_tokens_.reserve(
            std::min(vocabulary_size, constraint_probe_rank_limit()));
    }
  }
  // Shared CPU/GPU filtering shape. Legal count is after suppression and
  // decodable-vocabulary filtering; top-p does not change the mass scale.
  std::tuple<std::size_t, unsigned, bool>
  selection_shape(std::size_t legal_count) const {
    const auto retained = policy_.top_k > 0
        ? std::min(legal_count, static_cast<std::size_t>(policy_.top_k))
        : legal_count;
    return {retained, sampling_integer::scale_exponent(retained),
            retained < legal_count || policy_.top_p < 1.0f};
  }

  // Export the resolved numerical policy without transferring RNG ownership.
  // Suppression and tokenizer width share the CPU selector's legal-token set;
  // the caller supplies its initialized mask row, not another policy choice.
  std::array<std::uint32_t, 8> selection_parameters(
      std::size_t vocabulary_size, const std::set<std::int64_t> &suppressed,
      std::size_t decodable_vocabulary_size = 0,
      std::uint32_t mask_row = 0) const {
    const auto width = decodable_vocabulary_size
        ? decodable_vocabulary_size : vocabulary_size;
    if (!width || width > vocabulary_size ||
        vocabulary_size > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("invalid sampling parameter vocabulary");
    const auto excluded = std::count_if(suppressed.begin(), suppressed.end(),
        [width](std::int64_t token) {
          return token >= 0 && static_cast<std::uint64_t>(token) < width;
        });
    const auto [retained, q, rank] = selection_shape(width - excluded);
    const bool masked = excluded || width != vocabulary_size;
    return {std::bit_cast<std::uint32_t>(policy_.temperature), q,
            static_cast<std::uint32_t>(retained),
            std::bit_cast<std::uint32_t>(policy_.top_p),
            static_cast<std::uint32_t>((rank && policy_.temperature > 0 ? 1 : 0) |
                                       (masked ? 2 : 0)), mask_row, 0, 0};
  }

  // Fill only caller-owned initialized words. This one-time generation setup
  // also masks model logits outside the tokenizer's decodable vocabulary.
  void write_suppression_mask(
      std::span<std::uint32_t> words, std::size_t vocabulary_size,
      const std::set<std::int64_t> &suppressed,
      std::size_t decodable_vocabulary_size = 0) const {
    const auto width = decodable_vocabulary_size
        ? decodable_vocabulary_size : vocabulary_size;
    if (!width || width > vocabulary_size ||
        words.size() != vocabulary_size / 32 + (vocabulary_size % 32 != 0))
      throw std::invalid_argument("invalid sampling suppression storage");
    std::fill(words.begin(), words.end(), 0);
    for (std::size_t token = width; token < vocabulary_size; ++token)
      words[token / 32] |= std::uint32_t{1} << (token % 32);
    for (const auto token : suppressed)
      if (token >= 0 && static_cast<std::uint64_t>(token) < width)
        words[static_cast<std::size_t>(token) / 32] |=
            std::uint32_t{1} << (token % 32);
  }

  // Coordinator-only preview: cloning does not advance committed randomness.
  // Repeated preparation of one exact logical step reuses its immutable draw.
  std::uint64_t preview_draw(std::size_t step) {
    if (policy_.temperature == 0.0f || !rng_)
      throw std::logic_error("greedy request has no random draw");
    if (pending_draw_) {
      if (std::get<0>(*pending_draw_) != step)
        throw std::logic_error("sampling preview belongs to another step");
      return std::get<1>(*pending_draw_);
    }
    auto successor = *rng_;
    const auto draw = successor.next64();
    pending_draw_.emplace(step, draw, successor);
    return draw;
  }

  // Verify candidate rows using a copy of the committed RNG. Only later
  // accepted-token settlement previews and commits the corresponding draw.
  void preview_verification_draws(std::span<std::uint64_t> draws) const {
    if (policy_.temperature == 0.0f || !rng_ || pending_draw_)
      throw std::logic_error("verification draws require a settled stochastic sampler");
    auto successor = *rng_;
    for (auto &draw : draws)
      draw = successor.next64();
  }

  // Only the existing accepted-token transition commits this preview. A
  // cancelled request simply destroys its unaccepted preview with its owner.
  void commit_draw(std::size_t step) {
    if (!pending_draw_ || std::get<0>(*pending_draw_) != step)
      throw std::logic_error("sampling commit has no matching preview");
    rng_ = std::get<2>(*pending_draw_);
    pending_draw_.reset();
  }

  // The coordinator binds optional randomness to the actual policy/teacher
  // decision. Greedy and prescribed rows neither preview nor consume a draw.
  std::optional<std::uint64_t> prepare_selection(std::size_t step,
                                                 bool prescribed) {
    if (policy_.temperature == 0.0f || prescribed) {
      if (pending_draw_)
        throw std::logic_error("nonrandom selection has a pending draw");
      return std::nullopt;
    }
    return preview_draw(step);
  }

  // Call exactly once after cancellation/terminal arbitration accepts a token,
  // before publishing progress. No worker or callback owns this transition.
  void accept_selection(std::size_t step, bool prescribed) {
    if (policy_.temperature == 0.0f || prescribed) {
      if (pending_draw_)
        throw std::logic_error("nonrandom token has a pending draw");
      return;
    }
    commit_draw(step);
  }

  std::int64_t
  select_checked_greedy(const TensorHandle &logits, std::size_t vocabulary_size,
                        const std::set<std::int64_t> &suppressed = {},
                        std::size_t decodable_vocabulary_size = 0) const {
    return select_greedy_token(logits, vocabulary_size, suppressed,
                               decodable_vocabulary_size);
  }

  std::int64_t
  select_unchecked_greedy(const float *logits, std::size_t elements,
                          std::size_t vocabulary_size) const noexcept {
    return select_unchecked_greedy_token(logits, elements, vocabulary_size);
  }

  std::int64_t
  select_legacy_tensor_greedy(const TensorHandle &logits,
                              std::size_t vocabulary_size) const noexcept {
    if (!logits.is_valid() || logits.desc().dtype != TensorDType::Float32 ||
        logits.desc().element_count < vocabulary_size ||
        !logits.storage()->host_ptr())
      ::vulformer::process_fatal_invariant("request sampler invariant");
    const auto *values = reinterpret_cast<const float *>(
        logits.storage()->host_ptr() + logits.offset_bytes());
    return select_unchecked_greedy_token(values, logits.desc().element_count,
                                         vocabulary_size);
  }

  // Synchronous selection for direct callers. Validate/select before committing
  // a cloned draw, so a rejected row cannot consume request randomness.
  std::int64_t select_from_row(std::span<const float> row,
                               const std::set<std::int64_t> &suppressed = {},
                               std::size_t decodable_vocabulary_size = 0) {
    if (policy_.temperature == 0.0f)
      return select_from_row_with_draw(row, 0, suppressed,
                                       decodable_vocabulary_size);
    if (pending_draw_)
      throw std::logic_error("synchronous sampling has a pending selection");
    const auto draw = preview_draw(0);
    try {
      const auto token = select_from_row_with_draw(row, draw, suppressed,
                                                   decodable_vocabulary_size);
      commit_draw(0);
      return token;
    } catch (...) {
      pending_draw_.reset();
      throw;
    }
  }

  // Worker selection reads the coordinator's immutable raw draw, and only
  // updates request-local candidate scratch; it never advances the RNG owner.
  std::int64_t
  select_from_row_with_draw(std::span<const float> row, std::uint64_t draw,
                            const std::set<std::int64_t> &suppressed = {},
                            std::size_t decodable_vocabulary_size = 0) {
    return select_from_row_impl<false>(row, draw, suppressed,
                                       decodable_vocabulary_size, {});
  }

  // The serialized sampling Runnable calls this outside coordinator/numerical
  // locks. Commit language/decoder state before any accepted-token publication.
  // The coordinator still exclusively accepts the pending RNG draw afterward.
  std::optional<std::int64_t>
  select_constrained_from_row(std::span<const float> row, std::uint64_t draw,
                              const std::set<std::int64_t> &suppressed,
                              std::size_t decodable_vocabulary_size,
                              GenerationTokenConstraint &constraint,
                              std::size_t step, std::size_t maximum_new_tokens,
                              const std::set<std::int64_t> &eos_tokens,
                              GenerationCancellationCheck cancellation = {}) {
    // A provider failure must never conceal a malformed/nonfinite engine row.
    (void)validate_sampling_row(row, decodable_vocabulary_size);
    if (policy_.temperature > 0.0f && candidates_.capacity() < row.size())
      throw std::logic_error(
          "constraint sampling scratch was not prepared before admission");
    if (step >= maximum_new_tokens)
      throw std::logic_error("constraint sampling exceeds its request bound");
    if (cancellation.cancelled())
      return std::nullopt;
    const auto probe = probe_constraint_candidates(
        row, suppressed, decodable_vocabulary_size, constraint, step,
        cancellation);
    if (probe == GenerationConstraintProbe::Failed ||
        (probe != GenerationConstraintProbe::Allowed &&
         !constraint.query(step, cancellation)))
      return std::nullopt;
    const auto allowed = constraint.allowed_mask();
    if (allowed.size() != row.size() / 64 + (row.size() % 64 != 0))
      throw std::logic_error("constraint mask does not cover the sampling row");
    const auto token = select_from_row_impl<true>(
        row, draw, suppressed, decodable_vocabulary_size, allowed);
    if (cancellation.cancelled() ||
        !constraint.commit(step, token, eos_tokens.contains(token),
                           step + 1 == maximum_new_tokens, cancellation))
      return std::nullopt;
    return token;
  }

private:
  // Retain the initial top-k plus one rank, and cap extra grammar work
  // before a complete query. Large top-k requests keep their original probe.
  std::size_t constraint_probe_rank_limit() const noexcept {
    constexpr std::size_t expansion = 4;
    constexpr std::size_t expanded_rank_ceiling = 1024;
    const auto first_count = static_cast<std::size_t>(policy_.top_k) + 1;
    return first_count < expanded_rank_ceiling
        ? std::min(expanded_rank_ceiling, first_count * expansion)
        : first_count;
  }

  // An extra *legal* rank proves that the reference will sort the retained
  // top-k even when top-p=1. Ranking itself uses the common score and ID
  // ordering. Outputs and the raw draw remain owned by the same selector.
  GenerationConstraintProbe probe_constraint_candidates(
      std::span<const float> row, const std::set<std::int64_t> &suppressed,
      std::size_t decodable_vocabulary_size, GenerationTokenConstraint &constraint,
      std::size_t step, GenerationCancellationCheck cancellation) {
    const auto width = decodable_vocabulary_size ? decodable_vocabulary_size : row.size();
    if (policy_.temperature == 0.0f) {
      const auto token = select_greedy_row(row.first(width), suppressed);
      if (!token) return GenerationConstraintProbe::Unsupported;
      const std::array<std::int64_t, 1> proposed{*token};
      return constraint.probe_candidates(step, proposed, proposed.size(), cancellation);
    }
    if (policy_.top_k <= 0)
      return GenerationConstraintProbe::Unsupported;
    const auto top_k = static_cast<std::size_t>(policy_.top_k);
    {
      ExecutionDiagnosticTimingScope ranking(
          ExecutionDiagnosticStage::ConstraintCandidateRanking);
      prepare_ranked_candidates<false>(
          row, width, suppressed, {}, constraint_probe_rank_limit() - top_k);
    }
    if (constraint_probe_tokens_.capacity() < candidates_.size())
      throw std::logic_error("constraint nominated-token scratch was not prepared");
    constraint_probe_tokens_.clear();
    for (const auto &candidate : candidates_)
      constraint_probe_tokens_.push_back(static_cast<std::int64_t>(candidate.token));
    const std::span<const std::int64_t> ranked(constraint_probe_tokens_);
    const auto first = ranked.first(std::min(ranked.size(), top_k + 1));
    const auto result = constraint.probe_candidates(
        step, first, first.size(), cancellation);
    if (result != GenerationConstraintProbe::InsufficientCandidates ||
        ranked.size() == first.size())
      return result;
    return constraint.probe_candidates(step, ranked, first.size(), cancellation);
  }

  static std::size_t
  validate_sampling_row(std::span<const float> row,
                        std::size_t decodable_vocabulary_size) {
    const auto width =
        decodable_vocabulary_size ? decodable_vocabulary_size : row.size();
    if (row.empty() || width > row.size())
      throw std::invalid_argument("invalid sampling vocabulary row");
    for (const auto logit : row)
      if (!std::isfinite(logit))
        throw std::invalid_argument("non-finite sampling logit");
    return width;
  }

  // One ranking owner for ordinary selection, full-mask selection and the
  // nominated query. Filtering precedes top-k and retains the canonical ties.
  template <bool Constrained>
  unsigned prepare_ranked_candidates(
      std::span<const float> row, std::size_t width,
      const std::set<std::int64_t> &suppressed,
      std::span<const std::uint64_t> allowed, std::size_t extra_rank = 0) {
    candidates_.clear();
    for (std::size_t token = 0; token < width; ++token) {
      if constexpr (Constrained)
        if (!(allowed[token / 64] & (std::uint64_t{1} << (token % 64))))
          continue;
      if (!suppressed.count(static_cast<std::int64_t>(token)))
        candidates_.push_back({token, row[token], 0});
    }
    if (candidates_.empty())
      throw std::invalid_argument("sampling suppresses every token");
    const auto ranked = [](const Candidate &left, const Candidate &right) {
      return left.logit > right.logit ||
             (left.logit == right.logit && left.token < right.token);
    };
    const auto [retained, q, needs_rank] = selection_shape(candidates_.size());
    const auto ranked_count = retained + std::min(extra_rank, candidates_.size() - retained);
    if (ranked_count < candidates_.size()) {
      std::partial_sort(candidates_.begin(), candidates_.begin() + ranked_count,
                        candidates_.end(), ranked);
      candidates_.resize(ranked_count);
    } else if (needs_rank) {
      std::sort(candidates_.begin(), candidates_.end(), ranked);
    }

    return q;
  }

  template <bool Constrained>
  std::int64_t select_from_row_impl(std::span<const float> row,
                                    std::uint64_t draw,
                                    const std::set<std::int64_t> &suppressed,
                                    std::size_t decodable_vocabulary_size,
                                    std::span<const std::uint64_t> allowed) {
    const auto width =
        Constrained ? (decodable_vocabulary_size ? decodable_vocabulary_size
                                                 : row.size())
                    : validate_sampling_row(row, decodable_vocabulary_size);
    if (policy_.temperature == 0.0f) {
      const auto selected = [&] {
        if constexpr (!Constrained)
          return select_greedy_row(row.first(width), suppressed);
        else
          return select_greedy_candidates(
              row.first(width), [&](std::size_t token) {
                return (allowed[token / 64] &
                        (std::uint64_t{1} << (token % 64))) &&
                       !suppressed.count(static_cast<std::int64_t>(token));
              });
      }();
      if (!selected)
        throw std::invalid_argument("sampling suppresses every token");
      return *selected;
    }

    const auto q = prepare_ranked_candidates<Constrained>(row, width, suppressed, allowed);

    const float maximum =
        std::max_element(candidates_.begin(), candidates_.end(),
                         [](const Candidate &left, const Candidate &right) {
                           return left.logit < right.logit;
                         })
            ->logit;
    std::uint64_t total = 0;
    for (auto &candidate : candidates_) {
      // Explicit binary32 stages preserve the frozen preparation contract.
      const float difference = candidate.logit - maximum;
      const float score = difference / policy_.temperature;
      const float weight = candidate.logit == maximum
                               ? 1.0f
                               : std::clamp(std::exp(score), 0.0f, 1.0f);
      candidate.mass = sampling_integer::mass(weight, q);
      total += candidate.mass;
    }
    if (policy_.top_p < 1.0f) {
      const auto threshold =
          sampling_integer::nucleus_threshold(total, policy_.top_p);
      std::uint64_t cumulative = 0;
      std::size_t retained = 0;
      do {
        cumulative += candidates_[retained++].mass;
      } while (retained < candidates_.size() && cumulative < threshold);
      candidates_.resize(retained);
      total = cumulative;
    }

    const auto target = sampling_integer::multiply_high(draw, total);
    std::uint64_t cumulative = 0;
    for (const auto &candidate : candidates_) {
      cumulative += candidate.mass;
      if (target < cumulative)
        return static_cast<std::int64_t>(candidate.token);
    }
    throw std::logic_error("sampling integer CDF does not cover target");
  }

private:
  struct Candidate {
    std::size_t token;
    float logit;
    std::uint64_t mass;
  };
  BasicSamplingPolicy policy_;
  std::optional<std::uint64_t> effective_seed_;
  std::optional<SamplingLcg64> rng_;
  // Exact logical step, raw draw and cloned successor state; the tuple is
  // immutable until coordinator commit or request retirement.
  std::optional<std::tuple<std::size_t, std::uint64_t, SamplingLcg64>>
      pending_draw_;
  std::vector<Candidate> candidates_;
  std::vector<std::int64_t> constraint_probe_tokens_;
};

} // namespace vulformer
