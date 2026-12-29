#pragma once
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <vulformer/vulformer.h>

namespace vulformer::constraints {

// Immutable native matcher limits, independent of model/tokenizer identity.
// Stack allocation is fixed; work_limit applies to each bounded match call.
struct ByteLanguageLimits {
  const std::size_t maximum_output_bytes = 65536;
  const std::size_t jit_stack_bytes = 65536;
  const uint32_t match_limit = 100000;
};

// Immutable compiled whole-output byte language. PCRE2 implementation details
// stay private; both first-party frontends and later schema compilation share
// the same matching/state owner. No vocabulary or request identity is stored.
class ByteLanguage final {
public:
  ByteLanguage(std::string_view pattern, ByteLanguageLimits limits = {});
  ~ByteLanguage();
  ByteLanguage(const ByteLanguage &) = delete;
  ByteLanguage &operator=(const ByteLanguage &) = delete;
  uint64_t definition_bytes() const;

private:
  friend class ByteLanguageState;
  class Impl;
  const std::unique_ptr<const Impl> impl_;
};

// One serialized request's committed bytes and preallocated candidate/matcher
// scratch. Query only changes scratch. Clone creates independent scratch and
// committed state over the same immutable definition; EOS is still host-owned.
// Optional profile controls retain immutable model-owned IDs; the owning
// provider charges that metadata in its declared definition payload and opts
// into the host's special-token capability. Defaults remain text-only.
class ByteLanguageState final {
public:
  explicit ByteLanguageState(std::shared_ptr<const ByteLanguage> definition,
                             std::string_view committed = {},
                             std::shared_ptr<const std::vector<vulformer_token>>
                                 controls = {});
  ~ByteLanguageState();
  ByteLanguageState(const ByteLanguageState &) = delete;
  ByteLanguageState &operator=(const ByteLanguageState &) = delete;
  // Only a frontend whose grammar proves free delimiter-excluded scalar text
  // before text_region_end may supply this private hint. An equivalent call
  // program may match the suffix after that marker without preceding prose.
  // Generic registrations leave both empty. Commit/EOS always match all bytes.
  vulformer_status_t query(const vulformer_constraint_step_context &,
                           vulformer_allowed_token_sink &,
                           std::span<const std::string> text_delimiters = {},
                           std::string_view text_region_end = {},
                           const ByteLanguage *call_language = nullptr) const;
  vulformer_status_t commit(const vulformer_constraint_token_preview &);
  bool can_end() const;
  std::string_view committed_text() const noexcept;
  std::unique_ptr<ByteLanguageState> clone() const;
  // Pure admission recipes; neither allocates state buffers or a request stack.
  static uint64_t state_bytes(const ByteLanguage &);
  static uint64_t scratch_bytes(const ByteLanguage &);
  uint64_t state_bytes() const;
  uint64_t scratch_bytes() const;

private:
  class Impl;
  const std::unique_ptr<Impl> impl_;
};
struct GrammarProgram;
class IncrementalGrammarState;

// Structured profiles share byte-level candidate, commit and clone semantics
// while using incrementally committed grammar configurations.
class StructuredLanguageState final {
public:
  StructuredLanguageState(std::shared_ptr<const GrammarProgram> program,
                          std::size_t maximum_output, uint32_t work,
                          std::shared_ptr<const std::vector<vulformer_token>>
                              controls = {});
  ~StructuredLanguageState();
  vulformer_status_t query(const vulformer_constraint_step_context &,
                           vulformer_allowed_token_sink &) const;
  vulformer_status_t commit(const vulformer_constraint_token_preview &);
  bool can_end() const;
  std::unique_ptr<StructuredLanguageState> clone() const;

  static uint64_t state_bytes(uint32_t work);
  static uint64_t scratch_bytes(uint32_t work);
  static uint64_t definition_bytes(const GrammarProgram &program);

private:
  StructuredLanguageState(std::unique_ptr<IncrementalGrammarState> matcher,
                          std::shared_ptr<const std::vector<vulformer_token>> controls);
  bool accepts(const vulformer_constraint_token_preview &) const;
  std::unique_ptr<IncrementalGrammarState> matcher_;
  std::shared_ptr<const std::vector<vulformer_token>> controls_;
};
} // namespace vulformer::constraints
