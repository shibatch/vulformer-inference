#include "core/native_status.hpp"
#define PCRE2_CODE_UNIT_WIDTH 8
#include "core/checked/checked.hpp"
#include "core/json/json_document.hpp"
#include "output_constraint_language.hpp"
#include "output_constraint_incremental.hpp"
#include "output_constraint_schema.hpp"
#include "output_constraint_syntax.hpp"
#include "output_constraint_tokens.hpp"
#include "text/utf8/utf8.hpp"
#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <pcre2.h>
#include <vulformer/output_constraint.hpp>

namespace vulformer::constraints {
namespace {
[[noreturn]] void language_error(vulformer_status_code_t code,
                                 std::string_view message) {
  throw output_constraint_error(make_native_status(code, message));
}
uint64_t byte_sum(std::initializer_list<uint64_t> values) {
  uint64_t total = 0;
  for (auto value : values) {
    const auto next = checked::try_add(total, value);
    if (!next)
      language_error(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                     "language storage byte count overflows");
    total = next.value();
  }
  return total;
}
std::string_view bytes(vulformer_bytes_view value) noexcept {
  return {value.size ? reinterpret_cast<const char *>(value.data) : "",
          value.size};
}

// Token eligibility and UTF-8 preview ownership are independent of the
// byte-language engine. A known pending suffix is checked speculatively.
template <class Extend, class Accept>
bool accepts_text_token(const vulformer_constraint_token_preview &preview,
                        const std::vector<vulformer_token> *controls,
                        Extend can_extend, Accept accept) {
  if (!preview.is_generation_legal || preview.is_eos ||
      (preview.is_special &&
       (!controls || std::find(controls->begin(), controls->end(), preview.token) ==
                         controls->end())))
    return false;
  if (!preview.emitted_bytes.size &&
      !(preview.pending_utf8_prefix_known ? preview.pending_utf8_prefix.size != 0
                                         : !preview.decoder_can_end))
    return false;
  if (!preview.emitted_bytes.size && !preview.pending_utf8_prefix_known)
    return can_extend();
  return accept(bytes(preview.emitted_bytes),
                preview.pending_utf8_prefix_known ? bytes(preview.pending_utf8_prefix)
                                                  : std::string_view{});
}

// PCRE-specific construction allocator. It counts actual requested payload
// cumulatively, bounding even transient compile allocations without allocator
// metadata. Once sealed, it cannot acquire any new memory. Free never blocks
// on another request, and ordinary query uses only its prepared JIT buffers.
class EngineHeap final {
public:
  explicit EngineHeap(std::size_t limit) : limit_(limit) {
    context_.reset(pcre2_general_context_create(allocate, release, this));
    if (!context_)
      allocation_failure();
  }
  EngineHeap(const EngineHeap &) = delete;
  pcre2_general_context *context() const noexcept { return context_.get(); }
  void seal() noexcept { sealed_ = true; }
  uint64_t allocated() const noexcept { return allocated_; }
  [[noreturn]] void allocation_failure() const {
    language_error(
        exhausted_ || sealed_ ? VULFORMER_STATUS_CAPACITY_EXCEEDED
                              : VULFORMER_STATUS_OUT_OF_MEMORY,
        sealed_      ? "language matcher requested memory after preparation"
        : exhausted_ ? "language engine construction exceeds its heap bound"
                     : "language engine allocation failed");
  }

private:
  static void *allocate(PCRE2_SIZE size, void *data) noexcept {
    auto &self = *static_cast<EngineHeap *>(data);
    if (self.sealed_ || size > self.limit_ - self.allocated_) {
      self.exhausted_ = true;
      return nullptr;
    }
    void *result = std::malloc(size);
    if (result)
      self.allocated_ += size;
    return result;
  }
  static void release(void *pointer, void *) noexcept { std::free(pointer); }
  const std::size_t limit_;
  std::size_t allocated_ = 0;
  bool sealed_ = false, exhausted_ = false;
  std::unique_ptr<pcre2_general_context, decltype(&pcre2_general_context_free)>
      context_{nullptr, pcre2_general_context_free};
};
// Owns one prepared engine invocation area. The definition uses a bounded
// minimum-stack preflight to determine opaque metadata payload; actual request
// buffers and the caller's stack size are acquired only after host admission.
class PreparedMatch final {
public:
  PreparedMatch(const pcre2_code *code, std::size_t stack_bytes,
                uint32_t work_limit, std::size_t metadata_limit = 1024 * 1024)
      : code_(code), heap_(metadata_limit) {
    data_.reset(pcre2_match_data_create_from_pattern(code_, heap_.context()));
    context_.reset(pcre2_match_context_create(heap_.context()));
    if (!data_ || !context_)
      heap_.allocation_failure();
    stack_.reset(
        pcre2_jit_stack_create(stack_bytes, stack_bytes, heap_.context()));
    if (!stack_)
      heap_.allocation_failure();
    pcre2_jit_stack_assign(context_.get(), nullptr, stack_.get());
    pcre2_set_match_limit(context_.get(), work_limit);
    heap_.seal();
  }
  std::size_t metadata_bytes() const noexcept { return heap_.allocated(); }
  bool matches(std::string_view text, bool partial,
               const pcre2_code *alternate = nullptr) const {
    // Match data is reusable across programs. Only the boolean status matters;
    // PCRE2 also reports success with zero when captured offsets do not fit.
    // The same fixed context/JIT stack serves this serialized invocation.
    const auto status = pcre2_jit_match(
        alternate ? alternate : code_, reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(), 0,
        partial ? PCRE2_PARTIAL_HARD : 0, data_.get(), context_.get());
    if (status >= 0 || (partial && status == PCRE2_ERROR_PARTIAL))
      return true;
    if (status == PCRE2_ERROR_NOMATCH)
      return false;
    if (status == PCRE2_ERROR_NOMEMORY)
      heap_.allocation_failure();
    if (status == PCRE2_ERROR_MATCHLIMIT ||
        status == PCRE2_ERROR_JIT_STACKLIMIT)
      language_error(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                     status == PCRE2_ERROR_MATCHLIMIT
                         ? "language match work limit exceeded"
                         : "language fixed JIT stack limit exceeded");
    language_error(VULFORMER_STATUS_INTERNAL_ERROR,
                   "prepared language matcher returned an unexpected status");
  }

private:
  const pcre2_code *const code_;
  EngineHeap heap_;
  std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data_{
      nullptr, pcre2_match_data_free};
  std::unique_ptr<pcre2_match_context, decltype(&pcre2_match_context_free)>
      context_{nullptr, pcre2_match_context_free};
  std::unique_ptr<pcre2_jit_stack, decltype(&pcre2_jit_stack_free)> stack_{
      nullptr, pcre2_jit_stack_free};
};
} // namespace

class ByteLanguage::Impl final {
public:
  Impl(std::string_view pattern, ByteLanguageLimits bounds) : limits_(bounds) {
    if (!limits_.maximum_output_bytes || !limits_.match_limit ||
        limits_.jit_stack_bytes < 65536 || limits_.jit_stack_bytes % 65536)
      language_error(VULFORMER_STATUS_INVALID_ARGUMENT,
                     "language requires positive output/work bounds and a JIT "
                     "stack in 64 KiB units");
    const auto representable =
        checked::try_add(limits_.maximum_output_bytes, std::size_t{1});
    if (!representable)
      language_error(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                     "language output bound overflows");
    output_buffer_bytes_ = representable.value();
    int available = 0;
    if (pcre2_config(PCRE2_CONFIG_JIT, &available) || !available)
      language_error(
          VULFORMER_STATUS_UNSUPPORTED,
          "native output languages require PCRE2 JIT on this platform");
    std::unique_ptr<pcre2_compile_context,
                    decltype(&pcre2_compile_context_free)>
        context(pcre2_compile_context_create(heap_.context()),
                pcre2_compile_context_free);
    if (!context)
      heap_.allocation_failure();
    // Covers frontend-generated groups as well as the logical 128-group limit.
    pcre2_set_parens_nest_limit(context.get(), 1024);
    pcre2_set_max_pattern_length(context.get(), 4 * 1024 * 1024);
    int error = 0;
    PCRE2_SIZE offset = 0;
    code_.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()),
                              pattern.size(), 0, &error, &offset,
                              context.get()));
    if (!code_) {
      if (error == PCRE2_ERROR_HEAP_FAILED)
        heap_.allocation_failure();
      PCRE2_UCHAR message[160]{};
      pcre2_get_error_message(error, message, sizeof(message));
      language_error(error == PCRE2_ERROR_PATTERN_TOO_LARGE
                         ? VULFORMER_STATUS_CAPACITY_EXCEEDED
                         : VULFORMER_STATUS_INVALID_ARGUMENT,
                     "language engine compile at byte " +
                         std::to_string(offset) + ": " +
                         reinterpret_cast<const char *>(message));
    }
    const auto jit = pcre2_jit_compile(code_.get(), PCRE2_JIT_COMPLETE |
                                                        PCRE2_JIT_PARTIAL_HARD);
    if (jit)
      language_error(
          jit == PCRE2_ERROR_NOMEMORY ? VULFORMER_STATUS_CAPACITY_EXCEEDED
                                      : VULFORMER_STATUS_UNSUPPORTED,
          "language pattern cannot prepare bounded native JIT execution");
    if (pcre2_pattern_info(code_.get(), PCRE2_INFO_JITSIZE, &jit_bytes_))
      language_error(VULFORMER_STATUS_INTERNAL_ERROR,
                     "language JIT size is unavailable");
    const PreparedMatch preflight(code_.get(), 65536, limits_.match_limit);
    metadata_bytes_ = preflight.metadata_bytes();
    heap_.seal();
  }
  const ByteLanguageLimits &limits() const noexcept { return limits_; }
  const pcre2_code *code() const noexcept { return code_.get(); }
  std::size_t metadata_bytes() const noexcept { return metadata_bytes_; }
  std::size_t output_buffer_bytes() const noexcept {
    return output_buffer_bytes_;
  }
  uint64_t storage_bytes() const {
    return byte_sum({sizeof(Impl), heap_.allocated(), jit_bytes_});
  }

private:
  const ByteLanguageLimits limits_;
  EngineHeap heap_{64 * 1024 * 1024};
  std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> code_{
      nullptr, pcre2_code_free};
  std::size_t jit_bytes_ = 0, metadata_bytes_ = 0, output_buffer_bytes_ = 0;
};
ByteLanguage::ByteLanguage(std::string_view pattern, ByteLanguageLimits limits)
    : impl_(std::make_unique<Impl>(pattern, limits)) {}
ByteLanguage::~ByteLanguage() = default;
uint64_t ByteLanguage::definition_bytes() const {
  return byte_sum({sizeof(ByteLanguage), impl_->storage_bytes()});
}

class ByteLanguageState::Impl final {
public:
  Impl(std::shared_ptr<const ByteLanguage> language, std::string_view initial,
       std::shared_ptr<const std::vector<vulformer_token>> controls)
      : definition_(std::move(language)),
        matcher_(compiled(definition_, initial).code(),
                 definition_->impl_->limits().jit_stack_bytes,
                 definition_->impl_->limits().match_limit,
                 definition_->impl_->metadata_bytes()),
        committed_(std::make_unique<char[]>(
            definition_->impl_->output_buffer_bytes())),
        candidate_(std::make_unique<char[]>(
            definition_->impl_->output_buffer_bytes())),
        committed_size_(initial.size()), controls_(std::move(controls)) {
    std::copy(initial.begin(), initial.end(), committed_.get());
  }
  std::string_view committed_text() const noexcept {
    return {committed_.get(), committed_size_};
  }
  bool extension(std::string_view emitted,
                 std::string_view pending = {},
                 std::span<const std::string> text_delimiters = {},
                 const pcre2_code *call_code = nullptr,
                 std::size_t call_offset = 0) const {
    const auto maximum = definition_->impl_->limits().maximum_output_bytes;
    if (emitted.size() > maximum - committed_size_ ||
        pending.size() > maximum - committed_size_ - emitted.size())
      return false;
    // A frontend-qualified text* region admits complete ordinary scalars.
    // A delimiter's leading byte, pending UTF8 or malformed bytes require the
    // exact matcher; false here never rejects a candidate. Check the shared
    // byte cap first, and retain canonical full matching for every commit.
    if (!text_delimiters.empty() && pending.empty() &&
        std::none_of(text_delimiters.begin(), text_delimiters.end(),
            [&](const auto &marker) {
              return !marker.empty() && emitted.find(marker.front()) != emitted.npos;
            }) && text::utf8::validate(emitted))
      return true;
    // The frontend's equivalent call program omits only already-validated
    // prose. Keep the original total-byte cap above, and reuse this same
    // candidate buffer rather than allocating a second language state.
    auto *next = std::copy_n(committed_.get() + call_offset,
                             committed_size_ - call_offset, candidate_.get());
    next = std::copy(emitted.begin(), emitted.end(), next);
    next = std::copy(pending.begin(), pending.end(), next);
    *next = 0;
    return matcher_.matches(
        {candidate_.get(), static_cast<std::size_t>(next - candidate_.get())},
        true, call_code);
  }
  void begin_query() const noexcept { nonempty_extension_.reset(); }
  // The tool frontend proves its grammar is free scalar text until a literal
  // region end. Qualify once per query instead
  // of rescanning that prefix for every vocabulary leaf. Partial controls and
  // noncanonical initial bytes retain exact matching. Worst-case work is
  // O(B*E + sum(D_i^2)) for B prefix bytes, E end bytes and delimiter lengths
  // D_i. These wire literals are short; there is no mutable phase cache.
  bool text_region(std::span<const std::string> delimiters,
                   std::string_view end) const {
    const auto committed = committed_text();
    if (delimiters.empty() || end.empty() || committed.find(end) != committed.npos ||
        !text::utf8::validate(committed))
      return false;
    for (const auto &marker : delimiters)
      for (std::size_t count = 1; count < marker.size() && count <= committed.size(); ++count)
        if (committed.ends_with(std::string_view(marker).substr(0, count)))
          return false;
    return matcher_.matches(committed, true);
  }
  bool can_extend() const {
    if (nonempty_extension_)
      return *nonempty_extension_;
    if (committed_size_ == definition_->impl_->limits().maximum_output_bytes)
      return *(nonempty_extension_ = false);
    // A viable nonterminal must have a finite nonempty continuation after
    // frontend productivity normalization. At a terminal, probe the bounded
    // byte alphabet once: hard partial matching alone also stops at \z and
    // cannot distinguish an extensible terminal from a final leaf.
    if (!can_end())
      return *(nonempty_extension_ = extension({}));
    for (unsigned value = 0; value < 256; ++value) {
      const char byte = static_cast<char>(value);
      if (extension({&byte, 1}))
        return *(nonempty_extension_ = true);
    }
    return *(nonempty_extension_ = false);
  }
  bool accepts(const vulformer_constraint_token_preview &preview,
               std::span<const std::string> text_delimiters = {},
               const pcre2_code *call_code = nullptr,
               std::size_t call_offset = 0) const {
    return accepts_text_token(preview, controls_.get(),
        [&] { return can_extend(); },
        [&](std::string_view emitted, std::string_view pending) {
          return extension(emitted, pending, text_delimiters, call_code, call_offset);
        });
  }
  const std::shared_ptr<const ByteLanguage> &definition() const noexcept {
    return definition_;
  }
  const std::shared_ptr<const std::vector<vulformer_token>> &
  controls() const noexcept { return controls_; }
  bool can_end() const { return matcher_.matches(committed_text(), false); }
  vulformer_status_t commit(const vulformer_constraint_token_preview &preview) {
    if (!accepts(preview))
      return {VULFORMER_STATUS_INVALID_STATE,
              "selected token leaves the byte language"};
    const auto emitted = bytes(preview.emitted_bytes);
    std::copy(emitted.begin(), emitted.end(),
              committed_.get() + committed_size_);
    committed_size_ += emitted.size();
    nonempty_extension_.reset();
    return {};
  }

private:
  const std::shared_ptr<const ByteLanguage> definition_;
  const PreparedMatch matcher_;
  const std::unique_ptr<char[]> committed_, candidate_;
  std::size_t committed_size_;
  // Profile metadata is immutable and shared with the definition/factory that
  // declares its storage. It does not enter the model-independent language
  // identity. A whitelist cannot legalize a forbidden token or commit EOS.
  const std::shared_ptr<const std::vector<vulformer_token>> controls_;
  mutable std::optional<bool> nonempty_extension_;
  static const ByteLanguage::Impl &
  compiled(const std::shared_ptr<const ByteLanguage> &definition_,
           std::string_view initial) {
    if (!definition_)
      language_error(VULFORMER_STATUS_INVALID_ARGUMENT,
                     "language state has no definition");
    if (initial.size() > definition_->impl_->limits().maximum_output_bytes)
      language_error(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                     "language initial text exceeds output bound");
    return *definition_->impl_;
  }
};
ByteLanguageState::ByteLanguageState(
    std::shared_ptr<const ByteLanguage> language, std::string_view committed,
    std::shared_ptr<const std::vector<vulformer_token>> controls)
    : impl_(std::make_unique<Impl>(std::move(language), committed,
                                   std::move(controls))) {}
ByteLanguageState::~ByteLanguageState() = default;
uint64_t ByteLanguageState::state_bytes(const ByteLanguage &definition) {
  return byte_sum({sizeof(ByteLanguageState), sizeof(Impl),
                   definition.impl_->output_buffer_bytes()});
}
uint64_t ByteLanguageState::scratch_bytes(const ByteLanguage &definition) {
  return byte_sum({definition.impl_->metadata_bytes(),
                   definition.impl_->limits().jit_stack_bytes,
                   definition.impl_->output_buffer_bytes()});
}
uint64_t ByteLanguageState::state_bytes() const {
  return state_bytes(*impl_->definition());
}
uint64_t ByteLanguageState::scratch_bytes() const {
  return scratch_bytes(*impl_->definition());
}
bool ByteLanguageState::can_end() const { return impl_->can_end(); }
std::string_view ByteLanguageState::committed_text() const noexcept {
  return impl_->committed_text();
}
std::unique_ptr<ByteLanguageState> ByteLanguageState::clone() const {
  return std::make_unique<ByteLanguageState>(impl_->definition(),
                                             impl_->committed_text(),
                                             impl_->controls());
}
vulformer_status_t
ByteLanguageState::commit(const vulformer_constraint_token_preview &preview) {
  return impl_->commit(preview);
}
vulformer_status_t
ByteLanguageState::query(const vulformer_constraint_step_context &step,
                         vulformer_allowed_token_sink &sink,
                         std::span<const std::string> text_delimiters,
                         std::string_view text_region_end,
                         const ByteLanguage *call_language) const {
  impl_->begin_query();
  const pcre2_code *call_code = nullptr;
  std::size_t call_offset = 0;
  if (call_language && !text_region_end.empty()) {
    const auto found = impl_->committed_text().find(text_region_end);
    if (found != std::string_view::npos && impl_->extension({})) {
      call_code = call_language->impl_->code();
      call_offset = found;
    }
  }
  if (!impl_->text_region(text_delimiters, text_region_end)) text_delimiters = {};
  struct Visit {
    const Impl &state;
    vulformer_allowed_token_sink &sink;
    const std::span<const std::string> text_delimiters;
    const pcre2_code *const call_code;
    const std::size_t call_offset;
  } visit{*impl_, sink, text_delimiters, call_code, call_offset};
  const vulformer_constraint_candidate_visitor visitor{
      sizeof(visitor), VULFORMER_API_VERSION, &visit,
      [](const void *data, const vulformer_constraint_prefix_preview *prefix,
         uint32_t *descend) noexcept {
        return constraint_detail::callback([&] {
          const auto &v = *static_cast<const Visit *>(data);
          *descend = v.state.extension(bytes(prefix->emitted_bytes), {},
              v.text_delimiters, v.call_code, v.call_offset);
          return vulformer_status_t{};
        });
      },
      [](const void *data,
         const vulformer_constraint_token_preview *preview) noexcept {
        return constraint_detail::callback([&] {
          const auto &v = *static_cast<const Visit *>(data);
          return v.state.accepts(*preview, v.text_delimiters, v.call_code, v.call_offset)
                     ? v.sink.add_token(v.sink.host_context, preview->token)
                     : vulformer_status_t{};
        });
      }};
  return query_text_candidates(step, sink, visitor);
}

StructuredLanguageState::StructuredLanguageState(
    std::shared_ptr<const GrammarProgram> grammar, std::size_t maximum_output,
    uint32_t work, std::shared_ptr<const std::vector<vulformer_token>> controls)
    : StructuredLanguageState(std::make_unique<IncrementalGrammarState>(
          std::move(grammar), maximum_output, work), std::move(controls)) {}

StructuredLanguageState::StructuredLanguageState(
    std::unique_ptr<IncrementalGrammarState> matcher,
    std::shared_ptr<const std::vector<vulformer_token>> controls)
    : matcher_(std::move(matcher)), controls_(std::move(controls)) {}

StructuredLanguageState::~StructuredLanguageState() = default;

bool StructuredLanguageState::can_end() const { return matcher_->complete(); }

bool StructuredLanguageState::accepts(
    const vulformer_constraint_token_preview &preview) const {
  return accepts_text_token(preview, controls_.get(),
      [&] { return matcher_->can_extend(); },
      [&](std::string_view emitted, std::string_view pending) {
        return matcher_->accepts(emitted, pending);
      });
}

vulformer_status_t StructuredLanguageState::commit(
    const vulformer_constraint_token_preview &preview) {
  const auto accepted = accepts_text_token(preview, controls_.get(),
      [&] { return matcher_->can_extend(); },
      [&](std::string_view emitted, std::string_view pending) {
        return (pending.empty() || matcher_->accepts(emitted, pending)) &&
               matcher_->commit(emitted);
      });
  if (!accepted)
    return {VULFORMER_STATUS_INVALID_STATE,
            "selected token leaves the structured byte language"};
  return {};
}

vulformer_status_t StructuredLanguageState::query(
    const vulformer_constraint_step_context &step,
    vulformer_allowed_token_sink &sink) const {
  struct Visit {
    const StructuredLanguageState &state;
    vulformer_allowed_token_sink &sink;
  } visit{*this, sink};
  const vulformer_constraint_candidate_visitor visitor{
      sizeof(visitor), VULFORMER_API_VERSION, &visit,
      [](const void *data, const vulformer_constraint_prefix_preview *prefix,
         uint32_t *descend) noexcept {
        return constraint_detail::callback([&] {
          const auto &v = *static_cast<const Visit *>(data);
          *descend = v.state.matcher_->accepts(bytes(prefix->emitted_bytes));
          return vulformer_status_t{};
        });
      },
      [](const void *data, const vulformer_constraint_token_preview *preview) noexcept {
        return constraint_detail::callback([&] {
          const auto &v = *static_cast<const Visit *>(data);
          return v.state.accepts(*preview)
                     ? v.sink.add_token(v.sink.host_context, preview->token)
                     : vulformer_status_t{};
        });
      }};
  return query_text_candidates(step, sink, visitor);
}

std::unique_ptr<StructuredLanguageState> StructuredLanguageState::clone() const {
  return std::unique_ptr<StructuredLanguageState>(
      new StructuredLanguageState(matcher_->clone(), controls_));
}

uint64_t StructuredLanguageState::state_bytes(uint32_t work) {
  return byte_sum(
      {sizeof(StructuredLanguageState), IncrementalGrammarState::state_bytes(work)});
}

uint64_t StructuredLanguageState::scratch_bytes(uint32_t work) {
  return IncrementalGrammarState::scratch_bytes(work);
}

uint64_t StructuredLanguageState::definition_bytes(const GrammarProgram &program) {
  return IncrementalGrammarState::definition_bytes(program);
}

namespace {
uint64_t optional_limit(const nlohmann::json &object, const char *key,
                        uint64_t fallback) {
  if (!object.contains(key))
    return fallback;
  const auto &value = object.at(key);
  if (!value.is_number_integer() ||
      (!value.is_number_unsigned() && value.get<int64_t>() <= 0))
    language_error(VULFORMER_STATUS_INVALID_ARGUMENT,
                   std::string(key) + " must be a positive integer");
  const auto result = value.get<uint64_t>();
  if (!result)
    language_error(VULFORMER_STATUS_INVALID_ARGUMENT,
                   std::string(key) + " must be positive");
  return result;
}
output_constraint_definition make_incremental_json_definition(
    const nlohmann::json &schema, std::size_t maximum_output,
    uint32_t work) {
  const auto source = lower_json_schema_grammar(schema, "schema", false);
  const auto program = std::make_shared<const GrammarProgram>(
      compile_structured_grammar(source.rules, source.root_rule, source.scalar_rules));
  vulformer_output_constraint_definition_options bounds{};
  vulformer_output_constraint_definition_options_init(&bounds);
  bounds.maximum_state_bytes = StructuredLanguageState::state_bytes(work);
  bounds.maximum_callback_scratch_bytes = StructuredLanguageState::scratch_bytes(work);
  bounds.maximum_clone_state_bytes =
      byte_sum({bounds.maximum_state_bytes, bounds.maximum_callback_scratch_bytes});
  bounds.maximum_definition_bytes = StructuredLanguageState::definition_bytes(*program);
  bounds.capability_flags |= VULFORMER_OUTPUT_CONSTRAINT_PREFER_CANDIDATE_INDEX;
  struct Definition {
    std::shared_ptr<const GrammarProgram> program;
    std::size_t maximum_output;
    uint32_t work;
  };
  return make_output_constraint_definition(
      bounds, Definition{program, maximum_output, work},
      [](const Definition &definition, const vulformer_constraint_create_context &) {
        return std::make_unique<StructuredLanguageState>(
            definition.program, definition.maximum_output, definition.work);
      },
      [](const StructuredLanguageState &state,
         const vulformer_constraint_step_context &step,
         vulformer_allowed_token_sink &sink) {
        return state.query(step, sink);
      },
      [](StructuredLanguageState &state,
         const vulformer_constraint_token_preview &preview) {
        return state.commit(preview);
      },
      [](const StructuredLanguageState &state) { return state.can_end(); },
      [](const StructuredLanguageState &state) { return state.clone(); });
}

enum class NativeLanguage { Regex, Gbnf, JsonSchema };
output_constraint_definition make_language_definition(
    const vulformer_output_constraint_factory_context &context,
    NativeLanguage kind) {
  const bool grammar = kind == NativeLanguage::Gbnf;
  const bool schema = kind == NativeLanguage::JsonSchema;
  const auto parameters =
      vulformer::json::read(bytes(context.parameters_json), true);
  const auto *key = schema ? "schema" : grammar ? "grammar" : "pattern";
  if (!parameters.is_object() || !parameters.contains(key) ||
      (schema ? (!parameters.at(key).is_object() &&
                 !parameters.at(key).is_boolean())
              : !parameters.at(key).is_string()))
    language_error(VULFORMER_STATUS_INVALID_ARGUMENT,
                   schema    ? "JSON Schema requires a schema object or boolean"
                   : grammar ? "GBNF requires a grammar string"
                             : "regex requires a pattern string");
  for (auto it = parameters.begin(); it != parameters.end(); ++it)
    if (it.key() != key && !(grammar && it.key() == "root") &&
        it.key() != "max_output_bytes" && it.key() != "jit_stack_bytes" &&
        it.key() != "match_limit")
      language_error(VULFORMER_STATUS_INVALID_ARGUMENT,
                     "unknown language parameter: " + it.key());
  if (grammar && parameters.contains("root") &&
      !parameters.at("root").is_string())
    language_error(VULFORMER_STATUS_INVALID_ARGUMENT,
                   "GBNF root must be a rule-name string");
  const auto output = checked::try_narrow<std::size_t>(
      optional_limit(parameters, "max_output_bytes", 65536));
  const auto stack = checked::try_narrow<std::size_t>(
      optional_limit(parameters, "jit_stack_bytes", 65536));
  const auto work = checked::try_narrow<uint32_t>(
      optional_limit(parameters, "match_limit", 100000));
  if (!output || !stack || !work)
    language_error(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                   "language limit is not representable");
  if (schema) {
    // Continue validating the former JIT knob for existing callers. The
    // incremental provider prepares no JIT resources.
    if (stack.value() < 65536 || stack.value() % 65536)
      language_error(VULFORMER_STATUS_INVALID_ARGUMENT,
                     "invalid language resource limits");
    return make_incremental_json_definition(parameters.at(key), output.value(),
                                            work.value());
  }
  const auto pattern = [&] {
    const auto &source = parameters.at(key).get_ref<const std::string &>();
    return grammar ? compile_gbnf_pattern(
                         source, parameters.value("root", std::string("root")))
                   : compile_regex_pattern(source);
  }();
  auto definition = std::make_shared<const ByteLanguage>(
      pattern, ByteLanguageLimits{output.value(), stack.value(), work.value()});
  // A pure checked recipe plus definition-time opaque metadata sizing reports
  // bounds without allocating the request's output buffers or configured stack.
  // The host checks these declarations before create_state acquires either.
  vulformer_output_constraint_definition_options bounds{};
  vulformer_output_constraint_definition_options_init(&bounds);
  bounds.maximum_state_bytes = ByteLanguageState::state_bytes(*definition);
  bounds.maximum_callback_scratch_bytes =
      ByteLanguageState::scratch_bytes(*definition);
  bounds.maximum_clone_state_bytes =
      byte_sum({ByteLanguageState::state_bytes(*definition),
                ByteLanguageState::scratch_bytes(*definition)});
  bounds.maximum_definition_bytes = definition->definition_bytes();
  bounds.capability_flags |= VULFORMER_OUTPUT_CONSTRAINT_PREFER_CANDIDATE_INDEX;
  return make_output_constraint_definition(
      bounds, std::move(definition),
      [](const std::shared_ptr<const ByteLanguage> &definition,
         const vulformer_constraint_create_context &) {
        return std::make_unique<ByteLanguageState>(definition);
      },
      [](const ByteLanguageState &state,
         const vulformer_constraint_step_context &step,
         vulformer_allowed_token_sink &sink) {
        return state.query(step, sink);
      },
      [](ByteLanguageState &state,
         const vulformer_constraint_token_preview &preview) {
        return state.commit(preview);
      },
      [](const ByteLanguageState &state) { return state.can_end(); },
      [](const ByteLanguageState &state) { return state.clone(); });
}
template <NativeLanguage Kind>
vulformer_status_t
register_language(vulformer_output_constraint_registry *registry) {
  vulformer_output_constraint_factory_callbacks_v1 callbacks{};
  vulformer_output_constraint_factory_callbacks_v1_init(&callbacks);
  callbacks.create_definition =
      [](const void *,
         const vulformer_output_constraint_factory_context *context,
         vulformer_output_constraint_definition **out) noexcept {
        *out = nullptr;
        return constraint_detail::callback([&] {
          auto definition = make_language_definition(*context, Kind);
          *out = definition.release();
          return vulformer_status_t{};
        });
      };
  callbacks.destroy_factory = [](void *) noexcept {};
  constexpr std::string_view name =
      Kind == NativeLanguage::JsonSchema ? "vulformer.json_schema.v1"
      : Kind == NativeLanguage::Gbnf     ? "vulformer.gbnf.v1"
                                         : "vulformer.regex.v1";
  return vulformer_output_constraint_registry_register(
      registry, {name.data(), name.size()}, &callbacks, nullptr);
}
} // namespace
} // namespace vulformer::constraints

extern "C" vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_register_regex(
    vulformer_output_constraint_registry *registry) {
  return vulformer::constraints::register_language<
      vulformer::constraints::NativeLanguage::Regex>(registry);
}
extern "C" vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_register_gbnf(
    vulformer_output_constraint_registry *registry) {
  return vulformer::constraints::register_language<
      vulformer::constraints::NativeLanguage::Gbnf>(registry);
}

extern "C" vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_register_json_schema(
    vulformer_output_constraint_registry *registry) {
  return vulformer::constraints::register_language<
      vulformer::constraints::NativeLanguage::JsonSchema>(registry);
}
