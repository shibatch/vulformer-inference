#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::tokenizer::common {

enum class BpePretokenizer {
  Legacy,
  ByteLevel,
  Metaspace,
  WhitespaceSplit,
  Whitespace,
  DigitsByteLevel,
  QwenSplit,
  Qwen35Split,
  SmollmSplit,
  GgufSmollmSplit,
  O200kSplit,
  DeepseekLlmSplit,
};

// HF's o200k declaration and GGUF's gpt-4o declaration select this same split.
inline constexpr std::string_view o200k_split_pattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// Returns original UTF-8 spans; byte remapping remains the BPE plan's job.
std::vector<std::string> split_o200k(std::string_view text);
// Ordered GGUF deepseek-llm refinement; results retain original UTF-8 bytes.
std::vector<std::string> split_deepseek_llm(std::string_view text);

enum class PrependScheme { Always, First, Never };

struct BpeMerge {
  int left = -1;
  int right = -1;
  int result = -1;
  std::uint32_t rank = 0;
};

struct BpeAddedToken {
  std::string content;
  int id = -1;
  std::size_t order = 0;
};

struct BpeSpecification {
  std::vector<std::string> pieces;
  std::vector<bool> occupied;
  std::vector<BpeMerge> merges;
  std::vector<BpeAddedToken> added_tokens;
  BpePretokenizer pretokenizer = BpePretokenizer::Legacy;
  int unknown_id = -1;
  bool byte_fallback = false;
  bool ignore_merges = false;
  bool add_prefix_space = false;
  bool use_regex = true;
  std::uint32_t metaspace_replacement = 0x2581;
  bool metaspace_split = false;
  PrependScheme prepend_scheme = PrependScheme::First;
};

// Immutable format-neutral authority for the BPE mechanisms shared by HF and
// GGUF. Source-format parsers retain schema validation, diagnostics, token
// roles, added-token policy, post-processing, and output policy.
class BpePlan {
public:
  explicit BpePlan(BpeSpecification specification);
  ~BpePlan();

  BpePlan(BpePlan &&) noexcept;
  BpePlan &operator=(BpePlan &&) noexcept;
  BpePlan(const BpePlan &) = delete;
  BpePlan &operator=(const BpePlan &) = delete;

  std::vector<std::string> pretokenize(std::string_view text,
                                       bool original_start) const;
  std::vector<int> encode_piece(std::string_view piece) const;
  std::vector<int> encode(std::string_view text) const;

  const std::vector<std::string> &pieces() const noexcept;
  bool contains_token(int token) const noexcept;

private:
  class Impl;
  std::unique_ptr<const Impl> impl_;
};

std::vector<std::uint32_t> decode_utf8_exact(std::string_view input);
std::string encode_utf8(std::span<const std::uint32_t> codepoints);
bool unicode_is_letter(std::uint32_t codepoint) noexcept;
bool unicode_is_number(std::uint32_t codepoint) noexcept;
bool unicode_is_word(std::uint32_t codepoint) noexcept;
bool unicode_is_space(std::uint32_t codepoint) noexcept;
bool unicode_is_mark(std::uint32_t codepoint) noexcept;
std::string byte_to_unicode(std::string_view text);
std::optional<unsigned char>
bytelevel_unicode_to_byte(std::uint32_t codepoint) noexcept;
bool parse_byte_token(std::string_view piece, unsigned char &byte) noexcept;

} // namespace vulformer::tokenizer::common
