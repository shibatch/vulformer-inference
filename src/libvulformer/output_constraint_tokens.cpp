#include "output_constraint_tokens.hpp"
#include "core/process_fatal.hpp"
#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace vulformer::constraints {

vulformer_status_t query_text_candidates(
    const vulformer_constraint_step_context &step,
    vulformer_allowed_token_sink &sink,
    const vulformer_constraint_candidate_visitor &visitor) {
  auto status = sink.begin(sink.host_context, VULFORMER_ALLOWED_TOKEN_ALLOW_LIST,
                           nullptr, nullptr);
  if (status.code) return status;
  const auto &source = *step.token_source;
  if (source.struct_size >= offsetof(vulformer_constraint_token_source, enumerate_candidates) +
                                sizeof(source.enumerate_candidates) && source.enumerate_candidates) {
    status = source.enumerate_candidates(source.host_context, &visitor);
    if (status.code) return status;
  } else {
    for (uint64_t token = 0; token < step.vocabulary_size; ++token) {
      vulformer_constraint_token_preview preview{};
      preview.struct_size = sizeof(preview); preview.api_version = VULFORMER_API_VERSION;
      status = source.preview(source.host_context, static_cast<vulformer_token>(token), &preview);
      if (status.code) return status;
      // Like indexed traversal, this mechanism preserves legal non-EOS
      // previews. The visitor owns its exact ordinary/control policy.
      if (!preview.is_generation_legal || preview.is_eos) continue;
      status = visitor.candidate(visitor.user_context, &preview);
      if (status.code) return status;
    }
  }
  return sink.finish(sink.host_context);
}

namespace {
// Validate the model's immutable mask geometry before allocating request state.
std::size_t validate_eligibility(std::size_t vocabulary,
                                 std::span<const uint64_t> ordinary,
                                 std::span<const uint64_t> end) {
  if (!vocabulary ||
      vocabulary > static_cast<std::size_t>(
                       std::numeric_limits<vulformer_token>::max()) ||
      ordinary.size() != 1 + (vocabulary - 1) / 64 ||
      (!end.empty() && end.size() != ordinary.size()))
    throw std::invalid_argument(
        "constraint eligibility mask has invalid geometry");
  for (std::size_t word = 0; word < ordinary.size(); ++word)
    if (!end.empty() && (ordinary[word] & end[word]))
      throw std::invalid_argument(
          "constraint ordinary and EOS eligibility overlap");
  if (const auto tail = vocabulary % 64;
      tail && ((ordinary.back() | (end.empty() ? 0 : end.back())) >> tail))
    throw std::invalid_argument(
        "constraint eligibility mask has nonzero padding");
  return vocabulary;
}
} // namespace

AllowedTokens::AllowedTokens(std::size_t vocabulary,
                             std::span<const uint64_t> ordinary,
                             std::span<const uint64_t> end)
    : vocabulary_(validate_eligibility(vocabulary, ordinary, end)),
      ordinary_(ordinary.begin(), ordinary.end()), end_(end.begin(), end.end()),
      allowed_(ordinary.size()) {
  std::size_t end_count = 0;
  for (const auto word : end_) end_count += std::popcount(word);
  excluded_end_.reserve(end_count);
}

void AllowedTokens::start_query() {
  if (active_)
    process_fatal_invariant("constraint allowed-token query already active");
  active_ = true;
  phase_ = Phase::Empty;
  representation_ = 0;
  failure_ = {};
  excluded_end_.clear();
}

vulformer_allowed_token_sink AllowedTokens::sink() noexcept {
  return {sizeof(vulformer_allowed_token_sink),
          VULFORMER_API_VERSION,
          this,
          [](void *context,
             vulformer_allowed_token_representation representation,
             uint64_t **words, std::size_t *count) {
            return static_cast<AllowedTokens *>(context)->begin(representation,
                                                                words, count);
          },
          [](void *context, vulformer_token token) {
            return static_cast<AllowedTokens *>(context)->add(token);
          },
          [](void *context) {
            return static_cast<AllowedTokens *>(context)->finish();
          },
          [](void *context, vulformer_token token) {
            return static_cast<AllowedTokens *>(context)->exclude_end_token(token);
          }};
}

// EOS remains outside the ordinary list/dense representation. This borrowed
// query operation only records a narrower end permission, without allocation;
// duplicates are idempotent and cannot exhaust the pre-reserved host EOS count.
vulformer_status_t AllowedTokens::exclude_end_token(vulformer_token token) noexcept {
  if (!active_)
    process_fatal_invariant("constraint EOS exclusion outside callback");
  if (phase_ != Phase::Writing && phase_ != Phase::Complete)
    return fail({VULFORMER_STATUS_INVALID_STATE,
                 "EOS exclusion requires an opened allowed-token query"});
  if (failure_.code) return failure_;
  if (token < 0 || static_cast<std::size_t>(token) >= vocabulary_ || end_.empty() ||
      !(end_[static_cast<std::size_t>(token) / 64] &
        (uint64_t{1} << (token % 64))))
    return fail({VULFORMER_STATUS_INVALID_ARGUMENT,
                 "EOS exclusion token is not host-authorized EOS"});
  if (std::find(excluded_end_.begin(), excluded_end_.end(), token) == excluded_end_.end())
    excluded_end_.push_back(token);
  return {};
}

vulformer_status_t AllowedTokens::fail(vulformer_status_t error) noexcept {
  // Preserve the first protocol/output failure even if the provider ignores
  // its returned status and subsequently returns OK from allowed_tokens.
  if (failure_.code == VULFORMER_STATUS_OK)
    failure_ = error;
  return failure_;
}

// Open exactly one representation and initialize its already reserved words.
vulformer_status_t
AllowedTokens::begin(vulformer_allowed_token_representation representation,
                     uint64_t **words, std::size_t *count) noexcept {
  if (words)
    *words = nullptr;
  if (count)
    *count = 0;
  if (!active_)
    process_fatal_invariant("constraint sink begin outside callback");
  if (phase_ != Phase::Empty)
    return fail({VULFORMER_STATUS_INVALID_STATE,
                 "allowed-token sink begin must occur once per query"});
  if (failure_.code != VULFORMER_STATUS_OK)
    return failure_;
  if (representation != VULFORMER_ALLOWED_TOKEN_ALLOW_LIST &&
      representation != VULFORMER_ALLOWED_TOKEN_DENY_LIST &&
      representation != VULFORMER_ALLOWED_TOKEN_DENSE_MASK)
    return fail({VULFORMER_STATUS_INVALID_ARGUMENT,
                 "unknown allowed-token representation"});
  if (representation == VULFORMER_ALLOWED_TOKEN_DENSE_MASK &&
      (!words || !count))
    return fail({VULFORMER_STATUS_INVALID_ARGUMENT,
                 "dense allowed-token sink needs word and count outputs"});
  representation_ = representation;
  phase_ = Phase::Writing;
  if (representation == VULFORMER_ALLOWED_TOKEN_DENY_LIST)
    std::copy(ordinary_.begin(), ordinary_.end(), allowed_.begin());
  else
    std::fill(allowed_.begin(), allowed_.end(), 0);
  if (representation == VULFORMER_ALLOWED_TOKEN_DENSE_MASK) {
    *words = allowed_.data();
    *count = allowed_.size();
  }
  return {};
}

vulformer_status_t AllowedTokens::add(vulformer_token token) noexcept {
  if (!active_)
    process_fatal_invariant("constraint sink write outside callback");
  if (phase_ != Phase::Writing ||
      representation_ == VULFORMER_ALLOWED_TOKEN_DENSE_MASK)
    return fail({VULFORMER_STATUS_INVALID_STATE,
                 "token ID write requires an active list sink"});
  if (failure_.code != VULFORMER_STATUS_OK)
    return failure_;
  if (token < 0 || static_cast<std::size_t>(token) >= vocabulary_)
    return fail({VULFORMER_STATUS_INVALID_ARGUMENT,
                 "allowed-token ID is outside the vocabulary"});
  const auto word = static_cast<std::size_t>(token) / 64;
  const auto bit = uint64_t{1} << (token % 64);
  if (!(ordinary_[word] & bit))
    return fail({VULFORMER_STATUS_INVALID_ARGUMENT,
                 "allowed-token ID is EOS or is not generation eligible"});
  if (representation_ == VULFORMER_ALLOWED_TOKEN_ALLOW_LIST)
    allowed_[word] |= bit;
  else
    allowed_[word] &= ~bit;
  return {};
}

// Validate provider-controlled dense bits before publishing a complete set.
vulformer_status_t AllowedTokens::finish() noexcept {
  if (!active_)
    process_fatal_invariant("constraint sink finish outside callback");
  if (phase_ != Phase::Writing)
    return fail(
        {VULFORMER_STATUS_INVALID_STATE,
         "allowed-token sink finish requires one active representation"});
  if (failure_.code != VULFORMER_STATUS_OK)
    return failure_;
  for (std::size_t word = 0; word < allowed_.size(); ++word)
    if (allowed_[word] & ~ordinary_[word])
      return fail(
          {VULFORMER_STATUS_INVALID_ARGUMENT,
           "dense allowed-token mask contains ineligible tokens or padding"});
  phase_ = Phase::Complete;
  return {};
}

// Close the callback's borrowed sink before separately applying host EOS policy.
vulformer_status_t AllowedTokens::end_query(bool allow_end) noexcept {
  if (!active_)
    process_fatal_invariant("constraint allowed-token query is not active");
  if (phase_ != Phase::Complete)
    fail({VULFORMER_STATUS_INVALID_STATE,
          "allowed-token callback did not complete begin/write/finish"});
  active_ = false;
  if (failure_.code != VULFORMER_STATUS_OK)
    return failure_;
  if (allow_end && !end_.empty())
    for (std::size_t word = 0; word < allowed_.size(); ++word)
      allowed_[word] |= end_[word];
  for (const auto token : excluded_end_)
    allowed_[static_cast<std::size_t>(token) / 64] &=
        ~(uint64_t{1} << (token % 64));
  return {};
}

std::span<const uint64_t> AllowedTokens::words() const noexcept {
  if (active_ || phase_ != Phase::Complete ||
      failure_.code != VULFORMER_STATUS_OK)
    process_fatal_invariant("constraint allowed-token set is not complete");
  return allowed_;
}
bool AllowedTokens::contains(vulformer_token token) const noexcept {
  const auto mask = words();
  return token >= 0 && static_cast<std::size_t>(token) < vocabulary_ &&
         (mask[static_cast<std::size_t>(token) / 64] &
          (uint64_t{1} << (token % 64)));
}

void AllowedTokens::intersect(const AllowedTokens &other) noexcept {
  if (vocabulary_ != other.vocabulary_)
    process_fatal_invariant("constraint intersection vocabulary mismatch");
  (void)words();
  const auto rhs = other.words();
  for (std::size_t i = 0; i < allowed_.size(); ++i)
    allowed_[i] &= rhs[i];
  representation_ = VULFORMER_ALLOWED_TOKEN_DENSE_MASK;
}

} // namespace vulformer::constraints
