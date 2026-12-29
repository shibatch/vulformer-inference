#include "output_constraint_runtime.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "core/checked/checked.hpp"
#include "core/native_status.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>

namespace vulformer::constraints {
namespace {
// Exact opaque decoder-state identity. Generic providers cannot assume that
// different committed prefixes are equivalent for their own cached previews.
uint64_t next_decoder_class() noexcept {
  static std::atomic<uint64_t> next{1};
  auto current = next.load(std::memory_order_relaxed);
  for (;;) {
    if (current == std::numeric_limits<uint64_t>::max())
      process_fatal_invariant("constraint decoder identity exhausted");
    if (next.compare_exchange_weak(current, current + 1,
                                   std::memory_order_relaxed))
      return current;
  }
}
vulformer_string_view view(const std::string &text) noexcept {
  return {text.data(), text.size()};
}
} // namespace

class RequestConstraint::CallbackScope final {
  friend class RequestConstraint;

public:
  CallbackScope(RequestConstraint &owner, bool source_allowed) noexcept
      : owner_(owner), previous_(active_callback_),
        source_allowed_(source_allowed),
        began_(std::chrono::steady_clock::now()) {
    if (callback_active_for(owner.service_owner_))
      process_fatal_invariant("reentrant constraint provider invocation");
    active_callback_ = this;
  }
  ~CallbackScope() noexcept {
    if (active_callback_ != this)
      process_fatal_invariant("constraint callback scope identity");
    active_callback_ = previous_;
    owner_.callback_ns_ += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - began_)
            .count());
  }

private:
  RequestConstraint &owner_;
  const CallbackScope *const previous_;
  const bool source_allowed_;
  const std::chrono::steady_clock::time_point began_;
};
// Synchronous C visitor exchange on the serialized sampling owner. It owns
// only callback status and a reentrancy flag; decoder/index storage was
// reserved before admission. Neither user callbacks nor traversal acquire
// service locks.
class RequestConstraint::CandidateTraversal final {
public:
  CandidateTraversal(RequestConstraint &owner,
                     const vulformer_constraint_candidate_visitor &visitor)
      : owner_(owner), visitor_(visitor) {}
  vulformer_status_t run() noexcept {
    if (owner_.enumerating_)
      return {VULFORMER_STATUS_INVALID_STATE,
              "candidate enumeration is not reentrant"};
    owner_.enumerating_ = true;
    bool complete = false;
    try {
      if (owner_.probe_tokens_.empty()) {
        complete = owner_.decoder_.visit_candidates(
            owner_.decoder_.context,
            CanonicalCandidateVisitor{this, prefix, token});
      } else {
        // Nominated leaves share canonical preview, role filtering, callback
        // errors and this enumeration guard with the complete traversal.
        complete = true;
        for (const auto candidate : owner_.probe_tokens_)
          if (!token(this, static_cast<int>(candidate))) {
            complete = false;
            break;
          }
      }
    } catch (...) {
      process_fatal_current_exception("canonical candidate traversal", {});
    }
    owner_.enumerating_ = false;
    if (!complete && error_.code == VULFORMER_STATUS_OK)
      process_fatal_invariant(
          "canonical candidate traversal aborted without error");
    return error_;
  }

private:
  static std::optional<bool> prefix(void *data, ExactTokenPreview bytes) {
    auto &self = *static_cast<CandidateTraversal *>(data);
    const vulformer_constraint_prefix_preview preview{
        sizeof(preview),
        VULFORMER_API_VERSION,
        {reinterpret_cast<const uint8_t *>(bytes.bytes().data()),
         bytes.bytes().size()},
        bytes.can_end() ? 1u : 0u,
        self.owner_.decoder_.generation(self.owner_.decoder_.context),
        {reinterpret_cast<const uint8_t *>(bytes.pending_utf8().data()),
         bytes.pending_utf8().size()},
        bytes.pending_utf8_known() ? 1u : 0u};
    uint32_t descend = UINT32_MAX;
    self.error_ = detail::invoke_provider_callback(
        "constraint prefix callback crossed C ABI", [&] {
          return self.visitor_.prefix(self.visitor_.user_context, &preview,
                                      &descend);
        });
    if (self.error_.code)
      return std::nullopt;
    if (descend > 1) {
      self.error_ = {VULFORMER_STATUS_INVALID_ARGUMENT,
                     "candidate prefix must return a boolean"};
      return std::nullopt;
    }
    return descend != 0;
  }
  static bool token(void *data, int token) {
    auto &self = *static_cast<CandidateTraversal *>(data);
    auto &owner = self.owner_;
    if (token < 0 || static_cast<std::size_t>(token) >= owner.vocabulary_)
      process_fatal_invariant(
          "canonical candidate index token outside vocabulary");
    const auto preview = owner.preview_token(token);
    if (!preview.is_generation_legal || preview.is_eos ||
        (!owner.allow_special_ && preview.is_special))
      return true;
    ++owner.inspected_;
    self.error_ = detail::invoke_provider_callback(
        "constraint candidate callback crossed C ABI", [&] {
          return self.visitor_.candidate(self.visitor_.user_context, &preview);
        });
    return !self.error_.code;
  }
  RequestConstraint &owner_;
  const vulformer_constraint_candidate_visitor &visitor_;
  vulformer_status_t error_{};
};

thread_local const RequestConstraint::CallbackScope
    *RequestConstraint::active_callback_ = nullptr;

RequestConstraint::RequestConstraint(
    std::vector<PreparedSelection> selections, const Tokenizer &tokenizer,
    std::size_t vocabulary, std::size_t maximum_new_tokens,
    std::string model_key, std::string tokenizer_key, std::set<int64_t> eos,
    std::set<int64_t> suppressed, const void *service_owner,
    DecoderBinding decoder)
    : selections_(std::move(selections)), model_key_(std::move(model_key)),
      tokenizer_key_(std::move(tokenizer_key)), tokenizer_(tokenizer),
      vocabulary_(vocabulary), maximum_new_tokens_(maximum_new_tokens),
      eos_(std::move(eos)), suppressed_(std::move(suppressed)),
      service_owner_(service_owner), decoder_(decoder),
      source_{sizeof(source_), VULFORMER_API_VERSION, this, preview_bridge},
      decoder_class_(next_decoder_class()) {
  if (selections_.empty() ||
      std::any_of(selections_.begin(), selections_.end(),
                  [](const auto &selection) { return !selection.factory(); }) ||
      !service_owner_ || !vocabulary_ ||
      vocabulary_ > static_cast<std::size_t>(
                        std::numeric_limits<vulformer_token>::max()) ||
      !maximum_new_tokens_ || !decoder_.context || !decoder_.preview ||
      !decoder_.commit || !decoder_.can_end || !decoder_.generation)
    process_fatal_invariant("constraint request binding is incomplete");
  definitions_.reserve(selections_.size());
  states_.reserve(selections_.size());
  component_names_.reserve(selections_.size());
  for (const auto &selection : selections_)
    component_names_.push_back(selection.name());
}

RequestConstraint::~RequestConstraint() noexcept {
  // Both provider state and its last factory capture retire unlocked, inside
  // the same reentry guard used for ordinary provider callbacks.
  CallbackScope scope(*this, false);
  states_.clear();
  definitions_.clear();
  selections_.clear();
}

bool RequestConstraint::callback_active_for(const void *owner) noexcept {
  for (auto *scope = active_callback_; scope; scope = scope->previous_)
    if (scope->owner_.service_owner_ == owner)
      return true;
  return false;
}

vulformer_status_t RequestConstraint::create_definition(
    std::size_t index, vulformer_output_constraint_definition **out) {
  if (phase_ != Phase::Definition || !out || index != definitions_.size() ||
      index >= selections_.size())
    process_fatal_invariant("constraint factory preparation phase");
  *out = nullptr;
  const auto &selection = selections_[index];
  const auto &parameters = selection.parameters();
  const auto &factory = selection.factory();
  const vulformer_output_constraint_factory_context context{
      sizeof(context),
      VULFORMER_API_VERSION,
      view(selection.name()),
      {reinterpret_cast<const uint8_t *>(parameters.data()), parameters.size()},
      view(model_key_),
      view(tokenizer_key_),
      vocabulary_,
      maximum_new_tokens_,
      decoder_class_,
      decoder_.can_end(decoder_.context) ? 1u : 0u,
      &source_};
  CallbackScope scope(*this, true);
  const auto status =
      detail::invoke_provider_callback("constraint factory crossed C ABI", [&] {
        return factory->callbacks().create_definition(factory->data(), &context,
                                                      out);
      });
  if (status.code != VULFORMER_STATUS_OK) {
    if (*out)
      process_fatal_invariant(
          "constraint factory returned a definition on failure");
    fail("factory", component_status(index, status));
    return failure_;
  }
  if (!*out) {
    fail("factory",
         component_status(index, {VULFORMER_STATUS_INVALID_ARGUMENT,
                                  "factory returned an empty definition"}));
    return failure_;
  }
  phase_ = Phase::State;
  return {};
}

void RequestConstraint::retain_definition(
    std::shared_ptr<const Definition> definition) {
  if (phase_ != Phase::State || !definition ||
      definitions_.size() >= selections_.size())
    process_fatal_invariant("constraint returned definition ownership phase");
  // Constructor reserved every slot before any callback could transfer data.
  definitions_.push_back(std::move(definition));
  if (definitions_.size() < selections_.size())
    phase_ = Phase::Definition;
}

vulformer_status_t RequestConstraint::initialize(uint64_t state_limit,
                                                 uint64_t scratch_limit,
                                                 uint64_t definition_limit) {
  if (phase_ != Phase::State || definitions_.size() != selections_.size())
    process_fatal_invariant("constraint state preparation phase");
  uint64_t payload = 0, clones = 0, scratch = 0, immutable = 0;
  bool prefer_index = false;
  candidate_local_queries_ = true;
  allow_special_ = true;
  const auto charge = [](uint64_t &total, uint64_t value) {
    const auto sum = checked::try_add(total, value);
    if (!sum || !checked::try_narrow<std::size_t>(sum.value()))
      return false;
    total = sum.value();
    return true;
  };
  for (const auto &definition : definitions_) {
    const auto &bounds = definition->options();
    if (!charge(payload, bounds.maximum_state_bytes) ||
        !charge(clones, bounds.maximum_clone_state_bytes) ||
        !charge(scratch, bounds.maximum_callback_scratch_bytes) ||
        !charge(immutable, bounds.maximum_definition_bytes)) {
      fail("capacity", {VULFORMER_STATUS_CAPACITY_EXCEEDED,
                        "constraint storage bound is not representable"});
      return failure_;
    }
    prefer_index |= (bounds.capability_flags &
                     VULFORMER_OUTPUT_CONSTRAINT_PREFER_CANDIDATE_INDEX) != 0;
    candidate_local_queries_ &= (bounds.capability_flags &
        VULFORMER_OUTPUT_CONSTRAINT_CANDIDATE_LOCAL_QUERY) != 0;
    allow_special_ &=
        (bounds.capability_flags &
         VULFORMER_OUTPUT_CONSTRAINT_EXPLICIT_SPECIAL_TOKENS) != 0;
  }
  const char *exceeded = nullptr;
  if (payload > state_limit)
    exceeded = "constraint maximum_state_bytes exceeds service state limit";
  else if (clones > state_limit)
    exceeded =
        "constraint maximum_clone_state_bytes exceeds service state limit";
  else if (scratch > scratch_limit)
    exceeded = "constraint maximum_callback_scratch_bytes exceeds service "
               "scratch limit";
  else if (immutable > definition_limit)
    exceeded =
        "constraint maximum_definition_bytes exceeds service definition limit";
  if (exceeded) {
    fail("capacity",
         make_native_status(VULFORMER_STATUS_CAPACITY_EXCEEDED, exceeded));
    return failure_;
  }
  const auto envelopes =
      checked::try_multiply<uint64_t>(sizeof(State), selections_.size());
  if (!envelopes || !charge(payload, envelopes.value())) {
    fail("capacity", {VULFORMER_STATUS_CAPACITY_EXCEEDED,
                      "constraint storage bound is not representable"});
    return failure_;
  }
  if (prefer_index && decoder_.prepare_candidates &&
      decoder_.visit_candidates &&
      decoder_.prepare_candidates(decoder_.context))
    source_.enumerate_candidates = enumerate_bridge;
  const auto words = 1 + (vocabulary_ - 1) / 64;
  std::vector<uint64_t> ordinary(words, 0), end(words, 0);
  for (std::size_t token = 0; token < vocabulary_; ++token) {
    if (!tokenizer_.token_is_generation_legal(static_cast<int>(token)) ||
        suppressed_.contains(static_cast<int64_t>(token)))
      continue;
    const auto bit = uint64_t{1} << (token % 64);
    if (eos_.contains(static_cast<int64_t>(token)))
      end[token / 64] |= bit;
    else if (allow_special_ ||
             !tokenizer_.token_is_special(static_cast<int>(token)))
      ordinary[token / 64] |= bit;
  }
  allowed_.emplace(vocabulary_, ordinary, end);
  if (selections_.size() > 1)
    component_allowed_.emplace(vocabulary_, ordinary, end);
  const vulformer_constraint_create_context context{
      sizeof(context),  VULFORMER_API_VERSION,
      view(model_key_), view(tokenizer_key_),
      vocabulary_,      maximum_new_tokens_,
      decoder_class_,   decoder_.can_end(decoder_.context) ? 1u : 0u,
      &source_};
  {
    CallbackScope scope(*this, true);
    for (std::size_t i = 0; i < selections_.size(); ++i) {
      auto [status, state] =
          State::create(selections_[i].factory(), definitions_[i], context);
      if (status.code != VULFORMER_STATUS_OK) {
        fail("create_state", component_status(i, status));
        return failure_;
      }
      states_.push_back(std::move(state));
    }
    // State owns each definition now. Failed preparation instead retains all
    // definitions until this root's guarded destruction, including unstarted
    // ones.
    definitions_.clear();
    selections_.clear();
  }
  state_bytes_ = payload;
  clone_state_bytes_ = clones;
  scratch_bytes_ = scratch;
  definition_bytes_ = immutable;
  phase_ = Phase::Ready;
  return {};
}

vulformer_constraint_token_preview
RequestConstraint::preview_token(vulformer_token token) {
  vulformer_constraint_token_preview result{};
  result.struct_size = sizeof(result);
  result.api_version = VULFORMER_API_VERSION;
  result.token = token;
  result.decoder_generation = decoder_.generation(decoder_.context);
  result.is_eos = eos_.contains(token);
  if (!tokenizer_.contains_exact_token(token)) {
    result.decoder_can_end = decoder_.can_end(decoder_.context);
    return result;
  }
  result.is_special = tokenizer_.token_is_special(token) || result.is_eos;
  result.is_generation_legal = tokenizer_.token_is_generation_legal(token) &&
                               !suppressed_.contains(token);
  if (!result.is_eos && result.is_generation_legal) {
    const auto candidate = decoder_.preview(decoder_.context, token);
    result.emitted_bytes = {
        reinterpret_cast<const uint8_t *>(candidate.bytes().data()),
        candidate.bytes().size()};
    result.decoder_can_end = candidate.can_end();
    result.pending_utf8_prefix = {
        reinterpret_cast<const uint8_t *>(candidate.pending_utf8().data()),
        candidate.pending_utf8().size()};
    result.pending_utf8_prefix_known = candidate.pending_utf8_known();
  } else {
    // Ordinary candidates already report their prospective boundary. Query
    // the committed boundary only for non-previewed tokens: GGUF computes it
    // from its history, so eagerly doing it for every vocabulary leaf is both
    // redundant and O(history*vocabulary) per sampling step.
    result.decoder_can_end = decoder_.can_end(decoder_.context);
  }
  return result;
}

vulformer_status_t RequestConstraint::enumerate_bridge(
    const void *context,
    const vulformer_constraint_candidate_visitor *visitor) noexcept {
  auto &owner = *const_cast<RequestConstraint *>(
      static_cast<const RequestConstraint *>(context));
  if (!active_callback_ || &active_callback_->owner_ != &owner ||
      !active_callback_->source_allowed_)
    process_fatal_invariant(
        "constraint candidate source used outside its callback");
  if (!visitor || visitor->struct_size < sizeof(*visitor) ||
      visitor->api_version != VULFORMER_API_VERSION || !visitor->prefix ||
      !visitor->candidate)
    return {VULFORMER_STATUS_INVALID_ARGUMENT,
            "candidate visitor table is invalid"};
  return CandidateTraversal(owner, *visitor).run();
}

vulformer_status_t RequestConstraint::preview_bridge(
    const void *context, vulformer_token token,
    vulformer_constraint_token_preview *out) noexcept {
  auto &owner = *const_cast<RequestConstraint *>(
      static_cast<const RequestConstraint *>(context));
  if (!active_callback_ || &active_callback_->owner_ != &owner ||
      !active_callback_->source_allowed_)
    process_fatal_invariant(
        "constraint token source used outside its callback");
  if (!out || out->struct_size < sizeof(*out) ||
      out->api_version != VULFORMER_API_VERSION)
    return {VULFORMER_STATUS_INVALID_ARGUMENT,
            "token preview output size/version is invalid"};
  if (token < 0 || static_cast<std::size_t>(token) >= owner.vocabulary_)
    return {VULFORMER_STATUS_INVALID_ARGUMENT,
            "token preview ID is outside the vocabulary"};
  ++owner.inspected_;
  try {
    auto result = owner.preview_token(token);
    result.struct_size = out->struct_size;
    *out = result;
    return {};
  } catch (...) {
    process_fatal_current_exception("canonical constraint token preview", {});
  }
}

bool RequestConstraint::fail(const char *phase,
                             vulformer_status_t status) noexcept {
  if (status.code == VULFORMER_STATUS_OK)
    process_fatal_invariant("constraint failure has an OK status");
  failure_ = status;
  failure_.reason[sizeof(failure_.reason) - 1] = '\0';
  failure_phase_ = phase;
  phase_ = Phase::Failed;
  return false;
}

vulformer_status_t
RequestConstraint::component_status(std::size_t index,
                                    vulformer_status_t result) const noexcept {
  if (!result.code || component_names_.size() == 1)
    return result;
  result.reason[sizeof(result.reason) - 1] = '\0';
  std::array<char, 256> reason{};
  // Reason precedes identity so long names cannot hide the actual failure.
  std::snprintf(reason.data(), reason.size(), "%s [component %zu: %s]",
                result.reason, index, component_names_[index].c_str());
  return make_native_status(result.code, reason.data());
}

vulformer_status_t RequestConstraint::check_end(bool &allowed) {
  allowed = true;
  for (std::size_t i = 0; i < states_.size(); ++i) {
    bool child = false;
    CallbackScope scope(*this, false);
    const auto status = states_[i]->can_end(child);
    if (status.code)
      return component_status(i, status);
    allowed &= child;
  }
  return {};
}

bool RequestConstraint::observe_cancellation(
    GenerationCancellationCheck cancellation) noexcept {
  if (!cancellation.cancelled())
    return false;
  fail("cancelled",
       {VULFORMER_STATUS_CANCELLED, "request cancellation was recorded"});
  return true;
}

GenerationConstraintProbe RequestConstraint::probe_candidates(
    std::size_t step, std::span<const std::int64_t> tokens,
    std::size_t minimum_allowed, GenerationCancellationCheck cancellation) {
  if (!candidate_local_queries_)
    return GenerationConstraintProbe::Unsupported;
  if (!minimum_allowed || minimum_allowed > tokens.size() ||
      !probe_tokens_.empty() || phase_ != Phase::Ready)
    process_fatal_invariant("constraint nominated query shape or phase");
  for (const auto token : tokens)
    if (token < 0 || static_cast<std::uint64_t>(token) >= vocabulary_)
      process_fatal_invariant("constraint nominated token outside vocabulary");
  probe_tokens_ = tokens;
  const auto enumeration =
      std::exchange(source_.enumerate_candidates, enumerate_bridge);
  const bool complete = query(step, cancellation);
  source_.enumerate_candidates = enumeration;
  probe_tokens_ = {};
  if (!complete) return GenerationConstraintProbe::Failed;
  for (const auto token : tokens)
    if (allowed_->contains(token) && --minimum_allowed == 0)
      return GenerationConstraintProbe::Allowed;
  // No committed state or decoder generation changed. Discard this subset
  // so the sampler can inspect more ranks or use the complete query.
  phase_ = Phase::Ready;
  return GenerationConstraintProbe::InsufficientCandidates;
}

bool RequestConstraint::query(std::size_t step,
                              GenerationCancellationCheck cancellation) {
  if (phase_ != Phase::Ready || step != expected_step_ ||
      states_.size() != component_names_.size() || !allowed_)
    process_fatal_invariant("constraint query request/step identity");
  if (observe_cancellation(cancellation))
    return false;
  ExecutionDiagnosticTimingScope timing(
      probe_tokens_.empty() ? ExecutionDiagnosticStage::ConstraintCompleteQuery
                            : ExecutionDiagnosticStage::ConstraintNominatedQuery);
  phase_ = Phase::Querying;
  decoder_generation_ = decoder_.generation(decoder_.context);
  ++queries_;
  const vulformer_constraint_step_context context{
      sizeof(context), VULFORMER_API_VERSION, step,
      vocabulary_,     decoder_class_,        &source_};
  for (std::size_t i = 0; i < states_.size(); ++i) {
    auto &mask = i == 0 ? *allowed_ : *component_allowed_;
    mask.start_query();
    auto sink = mask.sink();
    vulformer_status_t status{};
    {
      CallbackScope scope(*this, true);
      status = states_[i]->query(context, sink);
    }
    if (observe_cancellation(cancellation))
      return false;
    bool can_end = false;
    auto end_status = status;
    if (!status.code) {
      CallbackScope scope(*this, false);
      end_status = states_[i]->can_end(can_end);
    }
    if (observe_cancellation(cancellation))
      return false;
    const auto sink_status = mask.end_query(!end_status.code && can_end &&
                                            decoder_.can_end(decoder_.context));
    if (decoder_.generation(decoder_.context) != decoder_generation_)
      process_fatal_invariant(
          "constraint query mutated canonical decoder generation");
    if (status.code)
      return fail("allowed_tokens", component_status(i, status));
    if (sink_status.code)
      return fail("sink", component_status(i, sink_status));
    if (end_status.code)
      return fail("can_end", component_status(i, end_status));
    if (i)
      allowed_->intersect(mask);
  }
  if (probe_tokens_.empty() &&
      std::none_of(allowed_->words().begin(), allowed_->words().end(),
                   [](uint64_t word) { return word != 0; }))
    return fail("dead_end", {VULFORMER_STATUS_INVALID_STATE,
                             "constraint permits no token or EOS"});
  phase_ = Phase::Queried;
  return true;
}

std::span<const uint64_t> RequestConstraint::allowed_mask() const noexcept {
  if (phase_ != Phase::Queried)
    process_fatal_invariant("constraint mask read without completed query");
  return allowed_->words();
}

bool RequestConstraint::commit(std::size_t step, int64_t token, bool is_eos,
                               bool at_limit,
                               GenerationCancellationCheck cancellation) {
  ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::ConstraintCommit);
  if (phase_ != Phase::Queried || step != expected_step_ ||
      decoder_.generation(decoder_.context) != decoder_generation_ ||
      token < 0 || token > std::numeric_limits<vulformer_token>::max() ||
      !allowed_->contains(static_cast<vulformer_token>(token)) ||
      is_eos != eos_.contains(token))
    process_fatal_invariant("constraint selected-token/query/decoder identity");
  if (observe_cancellation(cancellation))
    return false;
  committed_bytes_ = {};
  if (!is_eos) {
    const auto selected = preview_token(static_cast<vulformer_token>(token));
    vulformer_status_t status{};
    for (std::size_t i = 0; i < states_.size(); ++i) {
      {
        CallbackScope scope(*this, false);
        status = states_[i]->commit(selected);
      }
      if (observe_cancellation(cancellation))
        return false;
      if (status.code)
        return fail("commit", component_status(i, status));
    }
    if (at_limit) {
      bool can_end = false;
      status = check_end(can_end);
      if (observe_cancellation(cancellation))
        return false;
      if (status.code != VULFORMER_STATUS_OK)
        return fail("can_end", status);
      if (!can_end || !selected.decoder_can_end)
        return fail(
            "limit",
            {VULFORMER_STATUS_INVALID_STATE,
             "token limit reached before constraint/decoder acceptance"});
    }
    // No byte from a callback failure or incomplete final step enters the
    // canonical decoder. It remains unpublished even when private state moved.
    decoder_.commit(decoder_.context, static_cast<int>(token));
    if (decoder_.generation(decoder_.context) != decoder_generation_ + 1)
      process_fatal_invariant("constraint decoder commit did not advance once");
    committed_bytes_ = {
        reinterpret_cast<const char *>(selected.emitted_bytes.data),
        selected.emitted_bytes.size};
    decoder_class_ = next_decoder_class();
  }
  selected_token_ = token;
  ++expected_step_;
  phase_ = is_eos || at_limit ? Phase::TerminalPublication : Phase::Publication;
  return true;
}

std::string_view
RequestConstraint::acknowledge_publication(int64_t token) noexcept {
  if ((phase_ != Phase::Publication && phase_ != Phase::TerminalPublication) ||
      token != selected_token_)
    process_fatal_invariant(
        "constraint publication has no matching selected token");
  const auto bytes = committed_bytes_;
  committed_bytes_ = {};
  phase_ =
      phase_ == Phase::TerminalPublication ? Phase::Terminal : Phase::Ready;
  return bytes;
}

RequestConstraint::Statistics RequestConstraint::statistics() const noexcept {
  return {queries_,           inspected_,
          callback_ns_,       state_bytes_,
          clone_state_bytes_, scratch_bytes_,
          definition_bytes_,  allowed_ ? allowed_->representation() : 0};
}

} // namespace vulformer::constraints
