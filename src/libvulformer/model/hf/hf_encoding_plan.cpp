#include "model/hf/hf_encoding_plan.hpp"
#include "core/process_fatal.hpp"

#include "core/checked/checked.hpp"
#include "text/utf8/utf8.hpp"
#include "tokenizer/common/bpe_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <queue>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

#include <nlohmann/json.hpp>

#include "tokenizer/common/unicode_tables.inc"

namespace vulformer {
namespace {

using tokenizer_unicode_data::Combining;
using tokenizer_unicode_data::Composition;
using tokenizer_unicode_data::Mapping;

template <typename T, std::size_t N>
const T *find_codepoint(const T (&items)[N], uint32_t codepoint) {
  const auto it = std::lower_bound(
      std::begin(items), std::end(items), codepoint,
      [](const T &item, uint32_t value) { return item.source < value; });
  return it != std::end(items) && it->source == codepoint ? &*it : nullptr;
}

template <std::size_t N>
const Combining *find_combining(const Combining (&items)[N],
                                uint32_t codepoint) {
  const auto it =
      std::lower_bound(std::begin(items), std::end(items), codepoint,
                       [](const Combining &item, uint32_t value) {
                         return item.codepoint < value;
                       });
  return it != std::end(items) && it->codepoint == codepoint ? &*it : nullptr;
}

uint8_t combining_class(uint32_t codepoint) {
  const auto *item =
      find_combining(tokenizer_unicode_data::kCombining, codepoint);
  return item == nullptr ? 0 : item->value;
}

bool is_letter(uint32_t codepoint) {
  return tokenizer::common::unicode_is_letter(codepoint);
}

bool is_number(uint32_t codepoint) {
  return tokenizer::common::unicode_is_number(codepoint);
}

bool is_word(uint32_t codepoint) {
  return tokenizer::common::unicode_is_word(codepoint);
}

bool is_space(uint32_t codepoint) {
  return tokenizer::common::unicode_is_space(codepoint);
}

bool is_mark(uint32_t codepoint) {
  return tokenizer::common::unicode_is_mark(codepoint);
}

std::vector<uint32_t> decode_utf8_exact(std::string_view input) {
  std::vector<uint32_t> result;
  result.reserve(input.size());
  const auto visited =
      text::utf8::visit_scalars(input, [&](text::utf8::DecodedScalar scalar) {
        result.push_back(scalar.value);
      });
  if (!visited.valid)
    throw std::runtime_error("HF tokenizer input is not valid UTF-8");
  return result;
}

template <typename Visitor>
void visit_utf8_exact(std::string_view input, Visitor &&visitor) {
  const auto visited = text::utf8::visit_scalars(
      input, [&](text::utf8::DecodedScalar scalar) { visitor(scalar.value); });
  if (!visited.valid)
    throw std::runtime_error("HF tokenizer text is not valid UTF-8");
}

std::string encode_utf8(const std::vector<uint32_t> &codepoints) {
  std::string result;
  for (const auto codepoint : codepoints)
    text::utf8::append_scalar(result, codepoint);
  return result;
}

void decompose_one(uint32_t codepoint, std::vector<uint32_t> &output) {
  constexpr uint32_t kSBase = 0xac00;
  constexpr uint32_t kLBase = 0x1100;
  constexpr uint32_t kVBase = 0x1161;
  constexpr uint32_t kTBase = 0x11a7;
  constexpr uint32_t kLCount = 19;
  constexpr uint32_t kVCount = 21;
  constexpr uint32_t kTCount = 28;
  constexpr uint32_t kNCount = kVCount * kTCount;
  constexpr uint32_t kSCount = kLCount * kNCount;
  if (codepoint >= kSBase && codepoint < kSBase + kSCount) {
    const uint32_t index = codepoint - kSBase;
    output.push_back(kLBase + index / kNCount);
    output.push_back(kVBase + (index % kNCount) / kTCount);
    if (const uint32_t tail = index % kTCount; tail != 0)
      output.push_back(kTBase + tail);
    return;
  }
  if (const auto *mapping =
          find_codepoint(tokenizer_unicode_data::kDecompositions, codepoint)) {
    for (uint8_t index = 0; index < mapping->count; ++index)
      decompose_one(
          tokenizer_unicode_data::kDecompositionValues[mapping->offset + index],
          output);
    return;
  }
  output.push_back(codepoint);
}

std::vector<uint32_t> nfd(std::vector<uint32_t> input) {
  std::vector<uint32_t> output;
  for (const auto codepoint : input)
    decompose_one(codepoint, output);
  std::size_t start = 0;
  while (start < output.size()) {
    const std::size_t marks_start =
        combining_class(output[start]) == 0 ? start + 1 : start;
    std::size_t end = marks_start;
    while (end < output.size() && combining_class(output[end]) != 0)
      ++end;
    std::stable_sort(output.begin() + static_cast<std::ptrdiff_t>(marks_start),
                     output.begin() + static_cast<std::ptrdiff_t>(end),
                     [](uint32_t left, uint32_t right) {
                       return combining_class(left) < combining_class(right);
                     });
    start = end;
  }
  return output;
}

std::optional<uint32_t> compose_pair(uint32_t first, uint32_t second) {
  constexpr uint32_t kSBase = 0xac00;
  constexpr uint32_t kLBase = 0x1100;
  constexpr uint32_t kVBase = 0x1161;
  constexpr uint32_t kTBase = 0x11a7;
  constexpr uint32_t kLCount = 19;
  constexpr uint32_t kVCount = 21;
  constexpr uint32_t kTCount = 28;
  constexpr uint32_t kNCount = kVCount * kTCount;
  constexpr uint32_t kSCount = kLCount * kNCount;
  if (first >= kLBase && first < kLBase + kLCount && second >= kVBase &&
      second < kVBase + kVCount)
    return kSBase + ((first - kLBase) * kVCount + second - kVBase) * kTCount;
  if (first >= kSBase && first < kSBase + kSCount &&
      (first - kSBase) % kTCount == 0 && second > kTBase &&
      second < kTBase + kTCount)
    return first + second - kTBase;
  const auto key = std::pair{first, second};
  const auto it =
      std::lower_bound(std::begin(tokenizer_unicode_data::kCompositions),
                       std::end(tokenizer_unicode_data::kCompositions), key,
                       [](const Composition &item, const auto &value) {
                         return std::pair{item.first, item.second} < value;
                       });
  if (it != std::end(tokenizer_unicode_data::kCompositions) &&
      it->first == first && it->second == second)
    return it->result;
  return std::nullopt;
}

std::vector<uint32_t> nfc(std::vector<uint32_t> input) {
  input = nfd(std::move(input));
  if (input.empty())
    return input;
  std::vector<uint32_t> output;
  output.reserve(input.size());
  output.push_back(input.front());
  std::size_t starter = 0;
  uint8_t last_class = 0;
  for (std::size_t index = 1; index < input.size(); ++index) {
    const uint32_t current = input[index];
    const uint8_t current_class = combining_class(current);
    const auto composition = compose_pair(output[starter], current);
    if (composition && (last_class < current_class || last_class == 0)) {
      output[starter] = *composition;
    } else {
      if (current_class == 0)
        starter = output.size();
      output.push_back(current);
      last_class = current_class;
    }
  }
  return output;
}

std::vector<uint32_t> lowercase(const std::vector<uint32_t> &input) {
  std::vector<uint32_t> output;
  output.reserve(input.size());
  for (const uint32_t codepoint : input) {
    if (codepoint >= 'A' && codepoint <= 'Z') {
      output.push_back(codepoint + ('a' - 'A'));
    } else if (const auto *mapping = find_codepoint(
                   tokenizer_unicode_data::kLowercase, codepoint)) {
      for (uint8_t index = 0; index < mapping->count; ++index)
        output.push_back(
            tokenizer_unicode_data::kLowercaseValues[mapping->offset + index]);
    } else {
      output.push_back(codepoint);
    }
  }
  return output;
}

constexpr uint32_t metaspace_scalar = 0x2581;
constexpr std::string_view metaspace_text = "▁";

enum class NormalizerKind {
  Nfd,
  Nfc,
  Lowercase,
  StripAccents,
  SpaceToMetaspace
};
enum class PretokenizerKind {
  Legacy,
  ByteLevel,
  Metaspace,
  WhitespaceSplit,
  Whitespace,
  DigitsByteLevel,
  QwenSplit,
  SmollmSplit,
  O200kSplit
};
enum class PrependScheme { Always, First, Never };

enum class DecoderKind {
  ByteLevel,
  Metaspace,
  ByteFallbackSequence,
  ByteFallbackByteLevelSequence,
  Identity
};

enum class ModelAlgorithm { Bpe, Unigram, WordLevel };

struct DecoderDeclaration {
  DecoderKind kind = DecoderKind::ByteLevel;
  uint32_t metaspace_replacement = 0x2581;
  PrependScheme metaspace_prepend = PrependScheme::First;
  bool replace_before_byte_fallback = false;
  std::string replace_pattern;
  std::string replace_content;
  bool strip_after_fuse = false;
  std::string strip_content;
  std::size_t strip_start = 0;
  std::size_t strip_stop = 0;
};

struct AddedToken {
  std::string content;
  std::string pattern;
  int id = -1;
  bool single_word = false;
  bool lstrip = false;
  bool rstrip = false;
  bool normalized = false;
  bool special = false;
  std::size_t order = 0;
};

struct Segment {
  std::string text;
  int token_id = -1;
  bool original_start = false;
};

struct MergeRule {
  uint32_t rank = 0;
  int result = -1;
};

uint64_t pair_key(int left, int right) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
         static_cast<uint32_t>(right);
}

bool get_bool(const nlohmann::json &object, const char *key,
              bool default_value) {
  if (!object.contains(key))
    return default_value;
  if (!object.at(key).is_boolean())
    throw std::runtime_error(std::string("Failed to parse tokenizer.json: ") +
                             key + " must be boolean");
  return object.at(key).get<bool>();
}

std::string get_required_string(const nlohmann::json &object, const char *key) {
  if (!object.contains(key) || !object.at(key).is_string())
    throw std::runtime_error(std::string("Failed to parse tokenizer.json: ") +
                             key + " must be a string");
  return object.at(key).get<std::string>();
}

std::vector<uint32_t>
apply_normalizers(std::string_view text,
                  const std::vector<NormalizerKind> &normalizers) {
  auto value = decode_utf8_exact(text);
  for (const auto normalizer : normalizers) {
    switch (normalizer) {
    case NormalizerKind::Nfd:
      value = nfd(std::move(value));
      break;
    case NormalizerKind::Nfc:
      value = nfc(std::move(value));
      break;
    case NormalizerKind::Lowercase:
      value = lowercase(value);
      break;
    case NormalizerKind::StripAccents:
      value.erase(std::remove_if(value.begin(), value.end(), is_mark),
                  value.end());
      break;
    case NormalizerKind::SpaceToMetaspace:
      std::replace(value.begin(), value.end(), uint32_t{' '}, metaspace_scalar);
      break;
    }
  }
  return value;
}

std::vector<std::string> bytelevel_spans(std::string text, bool add_prefix,
                                         bool regex) {
  if (add_prefix && (text.empty() || text.front() != ' '))
    text.insert(text.begin(), ' ');
  if (!regex || text.empty())
    return text.empty() ? std::vector<std::string>{}
                        : std::vector<std::string>{
                              tokenizer::common::byte_to_unicode(text)};
  const auto cps = decode_utf8_exact(text);
  std::vector<std::size_t> byte_offsets(cps.size() + 1);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < cps.size(); ++i) {
    byte_offsets[i] = offset;
    std::string encoded;
    text::utf8::append_scalar(encoded, cps[i]);
    offset += encoded.size();
  }
  byte_offsets.back() = text.size();
  std::vector<std::string> result;
  std::size_t i = 0;
  auto emit = [&](std::size_t begin, std::size_t end) {
    result.push_back(
        tokenizer::common::byte_to_unicode(std::string_view(text).substr(
            byte_offsets[begin], byte_offsets[end] - byte_offsets[begin])));
  };
  while (i < cps.size()) {
    const auto contraction = [&](std::string_view suffix) {
      if (i + suffix.size() > cps.size())
        return false;
      for (std::size_t j = 0; j < suffix.size(); ++j)
        if (cps[i + j] != static_cast<unsigned char>(suffix[j]))
          return false;
      return true;
    };
    std::size_t end = i;
    for (const std::string_view suffix :
         {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
      if (contraction(suffix)) {
        end = i + suffix.size();
        break;
      }
    }
    if (end == i) {
      const std::size_t prefix = cps[i] == ' ' && i + 1 < cps.size() ? 1 : 0;
      const std::size_t start = i + prefix;
      if (start < cps.size() && is_letter(cps[start])) {
        end = start + 1;
        while (end < cps.size() && is_letter(cps[end]))
          ++end;
      } else if (start < cps.size() && is_number(cps[start])) {
        end = start + 1;
        while (end < cps.size() && is_number(cps[end]))
          ++end;
      } else if (start < cps.size() && !is_space(cps[start]) &&
                 !is_letter(cps[start]) && !is_number(cps[start])) {
        end = start + 1;
        while (end < cps.size() && !is_space(cps[end]) &&
               !is_letter(cps[end]) && !is_number(cps[end]))
          ++end;
      }
    }
    if (end == i && is_space(cps[i])) {
      end = i + 1;
      while (end < cps.size() && is_space(cps[end]))
        ++end;
      if (end < cps.size() && end - i > 1)
        --end;
    }
    if (end == i)
      end = i + 1;
    emit(i, end);
    i = end;
  }
  return result;
}

std::vector<std::string>
custom_split(std::string_view text, std::size_t digit_limit,
             bool case_insensitive_contractions = true,
             bool allow_letter_punctuation_prefix = true) {
  const auto cps = decode_utf8_exact(text);
  std::vector<std::string> result;
  std::size_t i = 0;
  auto emit = [&](std::size_t begin, std::size_t end) {
    std::vector<uint32_t> part(cps.begin() + static_cast<std::ptrdiff_t>(begin),
                               cps.begin() + static_cast<std::ptrdiff_t>(end));
    result.push_back(encode_utf8(part));
  };
  while (i < cps.size()) {
    std::size_t end = i;
    auto contraction_equal = [](uint32_t cp, unsigned char expected) {
      if (cp >= 'A' && cp <= 'Z')
        cp += 'a' - 'A';
      // Unicode simple case folding has one non-ASCII scalar equivalent to
      // the ASCII letters used by these two fixed contraction declarations.
      if (expected == 's' && cp == 0x017f)
        return true;
      return cp == expected;
    };
    for (const std::string_view suffix :
         {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
      if (i + suffix.size() > cps.size())
        continue;
      bool match = true;
      for (std::size_t j = 0; j < suffix.size(); ++j)
        match = match &&
                (case_insensitive_contractions
                     ? contraction_equal(cps[i + j],
                                         static_cast<unsigned char>(suffix[j]))
                     : cps[i + j] == static_cast<unsigned char>(suffix[j]));
      if (match) {
        end = i + suffix.size();
        break;
      }
    }
    if (end == i) {
      std::size_t letter_start = i;
      if (allow_letter_punctuation_prefix && cps[i] != '\r' && cps[i] != '\n' &&
          !is_letter(cps[i]) && !is_number(cps[i]) && i + 1 < cps.size() &&
          is_letter(cps[i + 1]))
        ++letter_start;
      if (is_letter(cps[letter_start])) {
        end = letter_start + 1;
        while (end < cps.size() && is_letter(cps[end]))
          ++end;
      } else if (is_number(cps[i])) {
        end = i + 1;
        while (end < cps.size() && is_number(cps[end]) && end - i < digit_limit)
          ++end;
      } else {
        const std::size_t punctuation_start = cps[i] == ' ' ? i + 1 : i;
        if (punctuation_start < cps.size() &&
            !is_space(cps[punctuation_start]) &&
            !is_letter(cps[punctuation_start]) &&
            !is_number(cps[punctuation_start])) {
          end = punctuation_start + 1;
          while (end < cps.size() && !is_space(cps[end]) &&
                 !is_letter(cps[end]) && !is_number(cps[end]))
            ++end;
          while (end < cps.size() && (cps[end] == '\r' || cps[end] == '\n'))
            ++end;
        }
      }
    }
    if (end == i && is_space(cps[i])) {
      std::size_t whitespace_end = i;
      while (whitespace_end < cps.size() && is_space(cps[whitespace_end]))
        ++whitespace_end;
      std::size_t newline = i;
      while (newline < whitespace_end && cps[newline] != '\r' &&
             cps[newline] != '\n')
        ++newline;
      if (newline < whitespace_end) {
        // `\s*[\r\n]+` first consumes the complete whitespace run, then
        // backtracks only far enough to leave a newline at the match end.
        // Consequently the span ends after the last newline, not the first.
        end = whitespace_end;
        while (cps[end - 1] != '\r' && cps[end - 1] != '\n')
          --end;
      } else {
        end = whitespace_end;
        if (end < cps.size() && end - i > 1)
          --end;
      }
    }
    if (end == i)
      end = i + 1;
    emit(i, end);
    i = end;
  }
  return result;
}

} // namespace

class HFEncodingPlan::Impl {
public:
  Impl(const nlohmann::json &root, const nlohmann::json &config,
       const nlohmann::json &generation,
       HFEncodingPlan::InputDialect input_dialect)
      : input_dialect(input_dialect) {
    parse_model(root);
    if (!owns) {
      ensure_unsupported_reason(
          "HF model algorithm or options are unsupported");
      return;
    }
    parse_normalizer(root.value("normalizer", nlohmann::json(nullptr)));
    if (!owns) {
      ensure_unsupported_reason("HF normalizer structure is unsupported");
      return;
    }
    if (input_dialect == HFEncodingPlan::InputDialect::SentencePieceModel) {
      parse_roles(config, generation);
      apply_sentencepiece_piece_roles();
    }
    parse_added(root.value("added_tokens", nlohmann::json::array()));
    if (!owns) {
      ensure_unsupported_reason("HF AddedToken structure is unsupported");
      return;
    }
    parse_pretokenizer(root.value("pre_tokenizer", nlohmann::json(nullptr)));
    if (!owns) {
      ensure_unsupported_reason("HF pre-tokenizer structure is unsupported");
      return;
    }
    if (model_algorithm == ModelAlgorithm::Bpe)
      build_common_bpe_plan();
    if (input_dialect != HFEncodingPlan::InputDialect::SentencePieceModel)
      parse_roles(config, generation);
    parse_postprocessor(root.value("post_processor", nlohmann::json(nullptr)));
    if (!output_supported)
      return;
    parse_decoder(root.value("decoder", nlohmann::json(nullptr)));
    if (!output_supported)
      return;
    calculate_output_bound();
  }

  std::vector<int> encode(const std::string &text, bool bos, bool eos) const {
    auto segments = split_added({Segment{text, -1, true}}, false);
    for (auto &segment : segments) {
      if (segment.token_id < 0)
        segment.text =
            encode_utf8(apply_normalizers(segment.text, normalizers));
    }
    segments = split_added(std::move(segments), true);

    std::vector<int> result;
    for (const auto &segment : segments) {
      if (segment.token_id >= 0) {
        result.push_back(segment.token_id);
        continue;
      }
      const auto words =
          model_algorithm == ModelAlgorithm::Bpe
              ? common_bpe->pretokenize(segment.text, segment.original_start)
              : pretokenize(segment);
      for (const auto &word : words) {
        const auto ids = model_algorithm == ModelAlgorithm::Bpe
                             ? common_bpe->encode_piece(word)
                             : encode_non_bpe_piece(word);
        result.insert(result.end(), ids.begin(), ids.end());
      }
    }
    return apply_postprocessor(std::move(result), bos, eos);
  }

  void decode(const std::vector<int> &tokens, bool skip_special_tokens,
              std::string &output) const {
    std::string scratch;
    const auto capacity = checked_output_capacity(tokens.size());
    output.reserve(capacity);
    scratch.reserve(capacity);
    decode_preallocated(tokens, tokens.size(), skip_special_tokens, false,
                        output, scratch);
  }

  void decode_preallocated(const std::vector<int> &tokens,
                           std::size_t token_count, bool skip_special_tokens,
                           bool stable, std::string &output,
                           std::string &scratch) const {
    if (token_count > tokens.size())
      ::vulformer::process_fatal_invariant("hf encoding plan invariant");
    output.clear();
    switch (decoder.kind) {
    case DecoderKind::ByteLevel:
      decode_bytelevel(tokens, token_count, skip_special_tokens, stable, output,
                       scratch);
      break;
    case DecoderKind::Metaspace:
      decode_metaspace(tokens, token_count, skip_special_tokens, output);
      break;
    case DecoderKind::ByteFallbackSequence:
      decode_byte_fallback(tokens, token_count, skip_special_tokens, output,
                           scratch);
      break;
    case DecoderKind::ByteFallbackByteLevelSequence:
      decode_byte_fallback_bytelevel(tokens, token_count, skip_special_tokens,
                                     stable, output, scratch);
      break;
    case DecoderKind::Identity:
      decode_identity(tokens, token_count, skip_special_tokens, output);
      break;
    }
  }

  void stable_decode(const std::vector<int> &tokens, bool skip_special_tokens,
                     bool finished, std::string &output,
                     std::string &scratch) const {
    if (finished) {
      decode_preallocated(tokens, tokens.size(), skip_special_tokens, false,
                          output, scratch);
      return;
    }
    if (decoder.kind == DecoderKind::ByteLevel) {
      decode_preallocated(tokens, tokens.size(), skip_special_tokens, true,
                          output, scratch);
      return;
    }
    if (decoder.kind == DecoderKind::ByteFallbackByteLevelSequence) {
      decode_preallocated(tokens, tokens.size(), skip_special_tokens, true,
                          output, scratch);
      return;
    }
    if (decoder.kind == DecoderKind::ByteFallbackSequence) {
      std::size_t stable_count = tokens.size();
      while (stable_count != 0) {
        const int token = tokens[stable_count - 1];
        if (token < 0 || token >= static_cast<int>(id_to_piece.size()) ||
            token_always_omitted[token] ||
            (skip_special_tokens && token_special[token])) {
          --stable_count;
          continue;
        }
        unsigned char byte = 0;
        if (!tokenizer::common::parse_byte_token(id_to_piece[token], byte))
          break;
        --stable_count;
      }
      decode_preallocated(tokens, stable_count, skip_special_tokens, false,
                          output, scratch);
      return;
    }
    decode_preallocated(tokens, tokens.size(), skip_special_tokens, false,
                        output, scratch);
  }

  // Read only immediately after official decode_preallocated(), before stable
  // decoding reuses its scratch. A first-stage fallback tail is explicitly
  // unknown; its lossy official bytes are not a final raw UTF-8 prefix.
  std::pair<std::string_view, bool>
  pending_utf8_hint(const std::vector<int> &tokens, bool skip_special_tokens,
                    std::string_view raw_scratch) const {
    if (decoder.kind == DecoderKind::ByteFallbackSequence)
      return {{}, false};
    if (decoder.kind == DecoderKind::ByteFallbackByteLevelSequence) {
      for (auto it = tokens.rbegin(); it != tokens.rend(); ++it) {
        if (skip_token(*it, skip_special_tokens))
          continue;
        unsigned char byte = 0;
        if (tokenizer::common::parse_byte_token(id_to_piece[*it], byte))
          return {{}, false};
        break;
      }
    }
    if (decoder.kind == DecoderKind::ByteLevel ||
        decoder.kind == DecoderKind::ByteFallbackByteLevelSequence)
      return {raw_scratch.substr(text::utf8::stable_prefix_size(raw_scratch)),
              true};
    return {{}, true};
  }

  bool owns = true;
  bool output_supported = true;
  std::string unsupported;

  int vocabulary_size() const noexcept {
    return static_cast<int>(id_to_piece.size());
  }

  bool valid_token(int token) const noexcept {
    return token >= 0 && token < static_cast<int>(id_to_piece.size()) &&
           token_occupied[token];
  }

  bool is_special(int token) const noexcept {
    return valid_token(token) &&
           (token_special[token] || eos_set.contains(token) || token == bos_id);
  }
  bool generation_legal(int token) const noexcept {
    return valid_token(token) && !token_always_omitted[token] &&
           (static_cast<std::size_t>(token) >= sentencepiece_piece_types.size() ||
            sentencepiece_piece_types[token] != 5);
  }

  std::size_t maximum_output_bytes_per_token() const noexcept {
    return maximum_decoded_bytes;
  }
  int resolved_bos_id() const noexcept { return bos_id; }
  int resolved_eos_id() const noexcept { return eos_id; }
  int resolved_unknown_id() const noexcept { return unknown_role_id; }
  const std::set<int> &resolved_eos_ids() const noexcept { return eos_set; }

  std::size_t checked_output_capacity(std::size_t tokens) const {
    const auto capacity = checked::try_multiply(tokens, maximum_decoded_bytes);
    if (!capacity)
      throw std::overflow_error("HF decoded-text bound overflows");
    return capacity.value();
  }

private:
  void build_common_bpe_plan() {
    tokenizer::common::BpeSpecification specification;
    specification.pieces = id_to_piece;
    specification.occupied = token_occupied;
    specification.unknown_id = unknown_id;
    specification.byte_fallback = byte_fallback;
    specification.ignore_merges = ignore_merges;
    specification.add_prefix_space = add_prefix_space;
    specification.use_regex = use_regex;
    specification.metaspace_replacement = metaspace_replacement;
    specification.metaspace_split = metaspace_split;
    switch (prepend_scheme) {
    case PrependScheme::Always:
      specification.prepend_scheme = tokenizer::common::PrependScheme::Always;
      break;
    case PrependScheme::First:
      specification.prepend_scheme = tokenizer::common::PrependScheme::First;
      break;
    case PrependScheme::Never:
      specification.prepend_scheme = tokenizer::common::PrependScheme::Never;
      break;
    }
    switch (pretokenizer) {
    case PretokenizerKind::Legacy:
      specification.pretokenizer = tokenizer::common::BpePretokenizer::Legacy;
      break;
    case PretokenizerKind::ByteLevel:
      specification.pretokenizer =
          tokenizer::common::BpePretokenizer::ByteLevel;
      break;
    case PretokenizerKind::Metaspace:
      specification.pretokenizer =
          tokenizer::common::BpePretokenizer::Metaspace;
      break;
    case PretokenizerKind::WhitespaceSplit:
      specification.pretokenizer =
          tokenizer::common::BpePretokenizer::WhitespaceSplit;
      break;
    case PretokenizerKind::Whitespace:
      specification.pretokenizer =
          tokenizer::common::BpePretokenizer::Whitespace;
      break;
    case PretokenizerKind::DigitsByteLevel:
      specification.pretokenizer =
          tokenizer::common::BpePretokenizer::DigitsByteLevel;
      break;
    case PretokenizerKind::QwenSplit:
      specification.pretokenizer =
          tokenizer::common::BpePretokenizer::QwenSplit;
      break;
    case PretokenizerKind::SmollmSplit:
      specification.pretokenizer =
          tokenizer::common::BpePretokenizer::SmollmSplit;
      break;
    case PretokenizerKind::O200kSplit:
      specification.pretokenizer = tokenizer::common::BpePretokenizer::O200kSplit;
      break;
    }
    specification.merges.reserve(merges.size());
    for (const auto &[key, merge] : merges) {
      specification.merges.push_back({static_cast<int>(key >> 32),
                                      static_cast<int>(key), merge.result,
                                      merge.rank});
    }
    common_bpe =
        std::make_unique<tokenizer::common::BpePlan>(std::move(specification));
  }

  void ensure_unsupported_reason(std::string reason) {
    if (unsupported.empty())
      unsupported = std::move(reason);
  }

  void unsupported_output(std::string reason) {
    output_supported = false;
    ensure_unsupported_reason(std::move(reason));
  }
  void parse_model(const nlohmann::json &root) {
    if (!root.contains("model") || !root.at("model").is_object()) {
      throw std::runtime_error(
          "Failed to parse tokenizer.json: model declaration is malformed");
    }
    const auto &model = root.at("model");
    if (!model.contains("type") || !model.at("type").is_string())
      throw std::runtime_error(
          "Failed to parse tokenizer.json: model type is malformed");
    const auto type = model.at("type").get<std::string>();
    if (type == "BPE")
      model_algorithm = ModelAlgorithm::Bpe;
    else if (type == "Unigram")
      model_algorithm = ModelAlgorithm::Unigram;
    else if (type == "WordLevel")
      model_algorithm = ModelAlgorithm::WordLevel;
    else {
      owns = false;
      return;
    }
    if (!model.contains("vocab"))
      throw std::runtime_error(
          "Failed to parse tokenizer.json: model vocabulary is missing");
    if (model_algorithm == ModelAlgorithm::Unigram) {
      const auto &values = model.at("vocab");
      if (!values.is_array() || values.empty())
        throw std::runtime_error(
            "Failed to parse tokenizer.json: Unigram vocabulary is malformed");
      if (!model.contains("unk_id") || !model.at("unk_id").is_number_integer())
        throw std::runtime_error(
            "Failed to parse tokenizer.json: Unigram unknown ID is missing");
      unknown_id = model.at("unk_id").get<int>();
      id_to_piece.reserve(values.size());
      unigram_scores.reserve(values.size());
      token_occupied.assign(values.size(), true);
      token_special.assign(values.size(), false);
      token_always_omitted.assign(values.size(), false);
      unigram_excluded.assign(values.size(), false);
      for (std::size_t id = 0; id < values.size(); ++id) {
        const auto &entry = values[id];
        if (!entry.is_array() || entry.size() != 2 || !entry[0].is_string() ||
            !entry[1].is_number())
          throw std::runtime_error(
              "Failed to parse tokenizer.json: Unigram piece is malformed");
        auto piece = entry[0].get<std::string>();
        const auto score = entry[1].get<float>();
        if (piece.empty())
          throw std::runtime_error(
              "Failed to parse tokenizer.json: Unigram piece is empty at ID " +
              std::to_string(id));
        if (!std::isfinite(score))
          throw std::runtime_error("Failed to parse tokenizer.json: Unigram "
                                   "score is non-finite at ID " +
                                   std::to_string(id));
        if (!vocab_to_id.emplace(piece, static_cast<int>(id)).second)
          throw std::runtime_error(
              "Failed to parse tokenizer.json: duplicate Unigram piece at ID " +
              std::to_string(id));
        id_to_piece.push_back(std::move(piece));
        unigram_scores.push_back(score);
      }
      if (unknown_id < 0 || unknown_id >= static_cast<int>(id_to_piece.size()))
        throw std::runtime_error(
            "Failed to parse tokenizer.json: Unigram unknown ID is invalid");
      if (input_dialect == HFEncodingPlan::InputDialect::SentencePieceModel) {
        if (!model.contains("vulformer_sentencepiece_piece_types") ||
            !model.at("vulformer_sentencepiece_piece_types").is_array() ||
            model.at("vulformer_sentencepiece_piece_types").size() !=
                values.size())
          throw std::runtime_error(
              "SentencePiece piece-type authority is malformed");
        const auto &types = model.at("vulformer_sentencepiece_piece_types");
        sentencepiece_piece_types.resize(types.size());
        for (std::size_t id = 0; id < types.size(); ++id) {
          if (!types[id].is_number_integer())
            throw std::runtime_error(
                "SentencePiece piece-type authority is malformed");
          const int piece_type = types[id].get<int>();
          if (piece_type < 1 || piece_type > 4)
            throw std::runtime_error(
                "SentencePiece piece-type authority is malformed");
          sentencepiece_piece_types[id] = piece_type;
          if (piece_type == 2 || piece_type == 3)
            unigram_excluded[id] = true;
        }
      }
      byte_fallback = get_bool(model, "byte_fallback", false);
      if (byte_fallback || !get_bool(model, "fuse_unk", true)) {
        owns = false;
        return;
      }
      for (std::size_t id = 0; id < id_to_piece.size(); ++id)
        if (static_cast<int>(id) != unknown_id)
          unigram_candidates[static_cast<unsigned char>(id_to_piece[id][0])]
              .push_back(static_cast<int>(id));
      return;
    }
    if (!model.at("vocab").is_object())
      throw std::runtime_error(
          "Failed to parse tokenizer.json: model vocabulary is malformed");
    int max_id = -1;
    for (const auto &[piece, value] : model.at("vocab").items()) {
      if (!value.is_number_integer())
        throw std::runtime_error(
            "Failed to parse tokenizer.json: invalid model vocabulary ID");
      const int id = value.get<int>();
      if (id < 0)
        throw std::runtime_error(
            "Failed to parse tokenizer.json: negative model vocabulary ID");
      max_id = std::max(max_id, id);
    }
    if (max_id < 0)
      throw std::runtime_error(
          "Failed to parse tokenizer.json: model vocabulary is empty");
    token_occupied.assign(static_cast<std::size_t>(max_id) + 1, false);
    id_to_piece.assign(static_cast<std::size_t>(max_id) + 1, {});
    token_special.assign(static_cast<std::size_t>(max_id) + 1, false);
    token_always_omitted.assign(static_cast<std::size_t>(max_id) + 1, false);
    for (const auto &[piece, value] : model.at("vocab").items()) {
      const int id = value.get<int>();
      if (token_occupied[id])
        throw std::runtime_error(
            "Failed to parse tokenizer.json: duplicate model vocabulary ID");
      token_occupied[id] = true;
      id_to_piece[id] = piece;
      vocab_to_id.emplace(piece, id);
    }
    if (model_algorithm == ModelAlgorithm::WordLevel) {
      if (!model.contains("unk_token") || !model.at("unk_token").is_string())
        throw std::runtime_error("Failed to parse tokenizer.json: WordLevel "
                                 "unknown token is missing");
      const auto unknown = model.at("unk_token").get<std::string>();
      const auto found = vocab_to_id.find(unknown);
      if (found == vocab_to_id.end())
        throw std::runtime_error("Failed to parse tokenizer.json: WordLevel "
                                 "unknown token is absent from vocabulary");
      unknown_id = found->second;
      return;
    }

    byte_fallback = get_bool(model, "byte_fallback", false);
    ignore_merges = get_bool(model, "ignore_merges", false);
    if (model.contains("unk_token") && !model.at("unk_token").is_null()) {
      const auto value = get_required_string(model, "unk_token");
      const auto it = vocab_to_id.find(value);
      if (it == vocab_to_id.end())
        throw std::runtime_error("Failed to parse tokenizer.json: BPE unknown "
                                 "token is absent from vocabulary");
      unknown_id = it->second;
    }
    std::string prefix;
    if (model.contains("continuing_subword_prefix") &&
        !model.at("continuing_subword_prefix").is_null())
      prefix = get_required_string(model, "continuing_subword_prefix");
    std::string suffix;
    if (model.contains("end_of_word_suffix") &&
        !model.at("end_of_word_suffix").is_null())
      suffix = get_required_string(model, "end_of_word_suffix");
    bool dropout = false;
    if (model.contains("dropout") && !model.at("dropout").is_null()) {
      if (!model.at("dropout").is_number())
        throw std::runtime_error(
            "Failed to parse tokenizer.json: dropout must be numeric or null");
      dropout = true;
    }
    const bool fuse_unknown = get_bool(model, "fuse_unk", false);
    // With all UTF-8 byte pieces available, every missing scalar uses byte
    // fallback. The tokenizer can never reach the unknown-token fusion rule.
    if (!prefix.empty() || !suffix.empty() || dropout ||
        (fuse_unknown && unknown_id >= 0 && !has_complete_byte_fallback())) {
      owns = false;
      return;
    }

    if (!model.contains("merges") || !model.at("merges").is_array())
      throw std::runtime_error(
          "Failed to parse tokenizer.json: BPE merges must be an array");
    uint32_t rank = 0;
    for (const auto &value : model.at("merges")) {
      std::string left;
      std::string right;
      if (value.is_array() && value.size() == 2 && value[0].is_string() &&
          value[1].is_string()) {
        left = value[0].get<std::string>();
        right = value[1].get<std::string>();
      } else if (value.is_string()) {
        const auto line = value.get<std::string>();
        const auto separator = line.find(' ');
        if (separator == std::string::npos ||
            line.find(' ', separator + 1) != std::string::npos)
          throw std::runtime_error(
              "Failed to parse tokenizer.json: malformed BPE merge");
        left = line.substr(0, separator);
        right = line.substr(separator + 1);
      } else {
        throw std::runtime_error(
            "Failed to parse tokenizer.json: malformed BPE merge");
      }
      const auto left_it = vocab_to_id.find(left);
      const auto right_it = vocab_to_id.find(right);
      const std::string result_piece =
          left + (prefix.empty() ? right : right.substr(prefix.size()));
      const auto result_it = vocab_to_id.find(result_piece);
      if (left_it == vocab_to_id.end() || right_it == vocab_to_id.end() ||
          result_it == vocab_to_id.end())
        throw std::runtime_error("Failed to parse tokenizer.json: BPE merge "
                                 "token is absent from vocabulary");
      if (!merges
               .emplace(pair_key(left_it->second, right_it->second),
                        MergeRule{rank++, result_it->second})
               .second)
        throw std::runtime_error(
            "Failed to parse tokenizer.json: duplicate BPE merge");
    }
  }

  bool has_complete_byte_fallback() const {
    if (!byte_fallback)
      return false;
    constexpr std::string_view hex = "0123456789ABCDEF";
    std::string piece = "<0x00>";
    for (const auto high : hex)
      for (const auto low : hex) {
        piece[3] = high;
        piece[4] = low;
        if (!vocab_to_id.contains(piece))
          return false;
      }
    return true;
  }

  void parse_normalizer(const nlohmann::json &value) {
    if (value.is_null())
      return;
    if (!value.is_object() || !value.contains("type") ||
        !value.at("type").is_string()) {
      throw std::runtime_error(
          "Failed to parse tokenizer.json: normalizer structure is malformed");
    }
    const auto type = value.at("type").get<std::string>();
    if (type == "Sequence") {
      if (!value.contains("normalizers") || !value.at("normalizers").is_array())
        throw std::runtime_error("Failed to parse tokenizer.json: Sequence "
                                 "normalizers must be an array");
      for (const auto &child : value.at("normalizers"))
        parse_normalizer(child);
    } else if (type == "NFD")
      normalizers.push_back(NormalizerKind::Nfd);
    else if (type == "NFC")
      normalizers.push_back(NormalizerKind::Nfc);
    else if (type == "Lowercase")
      normalizers.push_back(NormalizerKind::Lowercase);
    else if (type == "StripAccents")
      normalizers.push_back(NormalizerKind::StripAccents);
    else if (type == "Replace" &&
             value.value("pattern", nlohmann::json(nullptr)) ==
                 nlohmann::json{{"String", " "}} &&
             get_required_string(value, "content") == metaspace_text)
      normalizers.push_back(NormalizerKind::SpaceToMetaspace);
    else
      owns = false;
  }

  void parse_added(const nlohmann::json &values) {
    if (!values.is_array())
      throw std::runtime_error(
          "Failed to parse tokenizer.json: added_tokens must be an array");
    std::vector<AddedToken> ordinary;
    std::vector<AddedToken> special;
    std::set<int> declared_ids;
    std::set<std::string> declared_contents;
    std::size_t order = 0;
    for (const auto &value : values) {
      if (!value.is_object())
        throw std::runtime_error(
            "Failed to parse tokenizer.json: AddedToken must be an object");
      AddedToken token;
      token.content = get_required_string(value, "content");
      if (!value.contains("id") || !value.at("id").is_number_integer())
        throw std::runtime_error(
            "Failed to parse tokenizer.json: AddedToken id must be an integer");
      token.id = value.at("id").get<int>();
      if (token.id < 0)
        throw std::runtime_error("Failed to parse tokenizer.json: AddedToken "
                                 "id must be nonnegative");
      if (!declared_ids.insert(token.id).second ||
          !declared_contents.insert(token.content).second)
        throw std::runtime_error(
            "Failed to parse tokenizer.json: duplicate AddedToken declaration");
      token.single_word = get_bool(value, "single_word", false);
      token.lstrip = get_bool(value, "lstrip", false);
      token.rstrip = get_bool(value, "rstrip", false);
      token.normalized =
          get_bool(value, "normalized", !get_bool(value, "special", false));
      token.special = get_bool(value, "special", false);
      token.order = order++;
      if (input_dialect == HFEncodingPlan::InputDialect::SentencePieceModel &&
          !configured_special_ids.contains(token.id))
        continue;
      if (token.id >= static_cast<int>(id_to_piece.size())) {
        id_to_piece.resize(static_cast<std::size_t>(token.id) + 1);
        token_occupied.resize(static_cast<std::size_t>(token.id) + 1, false);
        token_special.resize(static_cast<std::size_t>(token.id) + 1, false);
        token_always_omitted.resize(static_cast<std::size_t>(token.id) + 1,
                                    false);
        unigram_excluded.resize(static_cast<std::size_t>(token.id) + 1, false);
      }
      if (token_occupied[token.id] && id_to_piece[token.id] != token.content)
        throw std::runtime_error("Failed to parse tokenizer.json: AddedToken "
                                 "ID conflicts with vocabulary");
      const auto existing = vocab_to_id.find(token.content);
      if (existing != vocab_to_id.end() && existing->second != token.id)
        throw std::runtime_error("Failed to parse tokenizer.json: AddedToken "
                                 "content has contradictory ID");
      token_occupied[token.id] = true;
      id_to_piece[token.id] = token.content;
      token_special[token.id] = token_special[token.id] || token.special;
      if (model_algorithm == ModelAlgorithm::Unigram)
        unigram_excluded[token.id] = true;
      vocab_to_id[token.content] = token.id;
      if (token.normalized)
        token.pattern =
            encode_utf8(apply_normalizers(token.content, normalizers));
      else
        token.pattern = token.content;
      (token.special ? special : ordinary).push_back(std::move(token));
    }
    added.reserve(special.size() + ordinary.size());
    added.insert(added.end(), special.begin(), special.end());
    added.insert(added.end(), ordinary.begin(), ordinary.end());
  }

  void parse_bytelevel(const nlohmann::json &value) {
    pretokenizer = PretokenizerKind::ByteLevel;
    add_prefix_space = get_bool(value, "add_prefix_space", true);
    use_regex = get_bool(value, "use_regex", true);
    if (value.contains("trim_offsets") &&
        !value.at("trim_offsets").is_boolean())
      throw std::runtime_error(
          "Failed to parse tokenizer.json: trim_offsets must be boolean");
  }

  void parse_pretokenizer(const nlohmann::json &value) {
    if (value.is_null()) {
      owns = false;
      return;
    }
    if (!value.is_object() || !value.contains("type") ||
        !value.at("type").is_string()) {
      throw std::runtime_error("Failed to parse tokenizer.json: pre-tokenizer "
                               "structure is malformed");
    }
    const auto type = value.at("type").get<std::string>();
    if (type == "ByteLevel") {
      parse_bytelevel(value);
    } else if (type == "WhitespaceSplit") {
      pretokenizer = PretokenizerKind::WhitespaceSplit;
    } else if (type == "Whitespace") {
      pretokenizer = PretokenizerKind::Whitespace;
    } else if (type == "Split" && normalizers.size() == 1 &&
               normalizers.front() == NormalizerKind::SpaceToMetaspace &&
               value.value("pattern", nlohmann::json(nullptr)) ==
                   nlohmann::json{{"String", " "}} &&
               value.value("behavior", "") == "MergedWithPrevious" &&
               !get_bool(value, "invert", false)) {
      // Normalization already replaced every ASCII space, so this split
      // preserves each segment delimited by added tokens as one BPE piece.
      pretokenizer = PretokenizerKind::Legacy;
    } else if (type == "Metaspace") {
      pretokenizer = PretokenizerKind::Metaspace;
      const auto replacement =
          decode_utf8_exact(get_required_string(value, "replacement"));
      if (replacement.size() != 1)
        throw std::runtime_error("Failed to parse tokenizer.json: Metaspace "
                                 "replacement must be one Unicode scalar");
      metaspace_replacement = replacement.front();
      metaspace_split = get_bool(value, "split", true);
      const auto scheme = value.value("prepend_scheme", "always");
      if (scheme == "always")
        prepend_scheme = PrependScheme::Always;
      else if (scheme == "first")
        prepend_scheme = PrependScheme::First;
      else if (scheme == "never")
        prepend_scheme = PrependScheme::Never;
      else {
        owns = false;
      }
    } else if (type == "Sequence") {
      if (!value.contains("pretokenizers") ||
          !value.at("pretokenizers").is_array())
        throw std::runtime_error("Failed to parse tokenizer.json: Sequence "
                                 "pretokenizers must be an array");
      const auto &children = value.at("pretokenizers");
      if (children.size() == 2 && children[0].is_object() &&
          children[1].is_object() && children[0].value("type", "") == "Split" &&
          children[1].value("type", "") == "ByteLevel") {
        if (children[0].value("behavior", "") != "Isolated" ||
            get_bool(children[0], "invert", false)) {
          owns = false;
          return;
        }
        if (!children[0].contains("pattern") ||
            !children[0].at("pattern").is_object() ||
            !children[0].at("pattern").contains("Regex") ||
            !children[0].at("pattern").at("Regex").is_string())
          throw std::runtime_error(
              "Failed to parse tokenizer.json: Split Regex is missing");
        const auto pattern =
            children[0].at("pattern").at("Regex").get<std::string>();
        static const std::string qwen =
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
            " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        static const std::string smollm =
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{"
            "1,3}| "
            "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        if (pattern == qwen)
          pretokenizer = PretokenizerKind::QwenSplit;
        else if (pattern == smollm)
          pretokenizer = PretokenizerKind::SmollmSplit;
        else if (pattern == tokenizer::common::o200k_split_pattern)
          pretokenizer = PretokenizerKind::O200kSplit;
        else {
          owns = false;
          return;
        }
        if (get_bool(children[1], "use_regex", true)) {
          owns = false;
          return;
        }
        add_prefix_space = get_bool(children[1], "add_prefix_space", true);
        if (children[1].contains("trim_offsets") &&
            !children[1].at("trim_offsets").is_boolean())
          throw std::runtime_error(
              "Failed to parse tokenizer.json: trim_offsets must be boolean");
      } else if (children.size() == 2 && children[0].is_object() &&
                 children[1].is_object() &&
                 children[0].value("type", "") == "Digits" &&
                 children[1].value("type", "") == "ByteLevel") {
        if (!get_bool(children[0], "individual_digits", false)) {
          owns = false;
          return;
        }
        parse_bytelevel(children[1]);
        pretokenizer = PretokenizerKind::DigitsByteLevel;
      } else {
        owns = false;
      }
    } else {
      owns = false;
    }
  }

  int token_id_for_content(std::string_view content) const {
    const auto found = vocab_to_id.find(std::string(content));
    return found == vocab_to_id.end() ? -1 : found->second;
  }

  std::optional<int> parse_role_value(const nlohmann::json &value,
                                      std::string_view owner) const {
    if (value.is_null())
      return std::nullopt;
    if (value.is_number_integer()) {
      const auto id = value.get<std::int64_t>();
      const auto represented = checked::try_narrow<int>(id);
      if (!represented || !valid_token(represented.value()))
        throw std::runtime_error(
            "Failed to parse tokenizer configuration: " + std::string(owner) +
            " is outside the vocabulary");
      return represented.value();
    }
    std::optional<int> declared_id;
    std::optional<std::string> content;
    if (value.is_string()) {
      content = value.get<std::string>();
    } else if (value.is_object()) {
      if (value.contains("id")) {
        if (!value.at("id").is_number_integer())
          throw std::runtime_error("Failed to parse tokenizer configuration: "
                                   "role id must be an integer");
        const auto id = value.at("id").get<std::int64_t>();
        const auto represented = checked::try_narrow<int>(id);
        if (id < 0 || !represented)
          throw std::runtime_error(
              "Failed to parse tokenizer configuration: role id is invalid");
        declared_id = represented.value();
      }
      if (value.contains("content")) {
        if (!value.at("content").is_string())
          throw std::runtime_error("Failed to parse tokenizer configuration: "
                                   "role content must be a string");
        content = value.at("content").get<std::string>();
      }
      if (!declared_id && !content)
        throw std::runtime_error("Failed to parse tokenizer configuration: "
                                 "role object has no id or content");
    } else {
      throw std::runtime_error("Failed to parse tokenizer configuration: " +
                               std::string(owner) + " has an invalid type");
    }
    std::optional<int> content_id;
    if (content) {
      const int id = token_id_for_content(*content);
      if (id < 0)
        throw std::runtime_error(
            "Failed to parse tokenizer configuration: " + std::string(owner) +
            " content is absent from the vocabulary");
      content_id = id;
    }
    if (declared_id && (!valid_token(*declared_id) ||
                        (content_id && *declared_id != *content_id)))
      throw std::runtime_error(
          "Failed to parse tokenizer configuration: " + std::string(owner) +
          " has contradictory id and content");
    return declared_id ? declared_id : content_id;
  }

  std::optional<int> config_role(const nlohmann::json &config,
                                 const char *name) const {
    if (!config.is_object()) {
      if (config.is_null())
        return std::nullopt;
      throw std::runtime_error(
          "Failed to parse tokenizer configuration: root must be an object");
    }
    const std::string id_name = std::string(name) + "_id";
    const auto by_name = config.contains(name)
                             ? parse_role_value(config.at(name), name)
                             : std::nullopt;
    const auto by_id = config.contains(id_name)
                           ? parse_role_value(config.at(id_name), id_name)
                           : std::nullopt;
    if (by_name && by_id && *by_name != *by_id)
      throw std::runtime_error("Failed to parse tokenizer configuration: "
                               "contradictory token role declarations");
    return by_id ? by_id : by_name;
  }

  void parse_roles(const nlohmann::json &config,
                   const nlohmann::json &generation) {
    const auto configured_bos = config_role(config, "bos_token");
    const auto configured_eos = config_role(config, "eos_token");
    const auto configured_unknown = config_role(config, "unk_token");
    const auto configured_pad = config_role(config, "pad_token");
    for (const auto role :
         {configured_bos, configured_eos, configured_unknown, configured_pad})
      if (role)
        configured_special_ids.insert(*role);
    bos_id = configured_bos.value_or(-1);
    eos_id = configured_eos.value_or(-1);
    unknown_role_id = configured_unknown.value_or(unknown_id);
    if (configured_unknown && unknown_id >= 0 &&
        *configured_unknown != unknown_id)
      throw std::runtime_error("Failed to parse tokenizer configuration: "
                               "unknown role contradicts the model");

    if (!generation.is_null() && !generation.is_object())
      throw std::runtime_error(
          "Failed to parse generation configuration: root must be an object");
    if (generation.is_object() && generation.contains("bos_token_id")) {
      const auto generated_bos =
          parse_role_value(generation.at("bos_token_id"), "bos_token_id");
      if (configured_bos && generated_bos && *configured_bos != *generated_bos)
        throw std::runtime_error("Failed to parse generation configuration: "
                                 "BOS role is contradictory");
      if (generated_bos)
        bos_id = *generated_bos;
    }
    if (generation.is_object() && generation.contains("eos_token_id")) {
      const auto &value = generation.at("eos_token_id");
      if (value.is_array()) {
        if (value.empty())
          throw std::runtime_error(
              "Failed to parse generation configuration: EOS list is empty");
        for (const auto &entry : value) {
          const auto id = parse_role_value(entry, "eos_token_id");
          if (!id || !eos_set.insert(*id).second)
            throw std::runtime_error(
                "Failed to parse generation configuration: EOS list is invalid "
                "or duplicated");
        }
      } else {
        const auto id = parse_role_value(value, "eos_token_id");
        if (!id)
          throw std::runtime_error(
              "Failed to parse generation configuration: EOS role is null");
        eos_set.insert(*id);
      }
      // Generation may override its stop set independently of tokenizer EOS
      // insertion, as in official Qwen3 embedding archives. Retain both roles.
      if (eos_id < 0)
        eos_id = *eos_set.begin();
    } else if (configured_eos) {
      eos_set.insert(*configured_eos);
    }
  }

  void apply_sentencepiece_piece_roles() {
    for (const int id : configured_special_ids)
      token_special[static_cast<std::size_t>(id)] = true;
    for (std::size_t id = 0; id < sentencepiece_piece_types.size(); ++id)
      if (sentencepiece_piece_types[id] == 3 &&
          !configured_special_ids.contains(static_cast<int>(id)))
        token_always_omitted[id] = true;
  }

  struct TemplateEntry {
    enum class Kind { Input, Special } kind = Kind::Input;
    std::vector<int> ids;
    bool bos = false;
    bool eos = false;
  };

  void parse_postprocessor(const nlohmann::json &value) {
    if (value.is_null())
      return;
    if (!value.is_object() || !value.contains("type") ||
        !value.at("type").is_string()) {
      throw std::runtime_error(
          "Failed to parse tokenizer.json: post_processor is malformed");
    }
    const auto type = value.at("type").get<std::string>();
    if (type == "ByteLevel") {
      static_cast<void>(get_bool(value, "add_prefix_space", true));
      static_cast<void>(get_bool(value, "trim_offsets", true));
      static_cast<void>(get_bool(value, "use_regex", true));
      return;
    }
    if (type == "Sequence") {
      if (!value.contains("processors") || !value.at("processors").is_array())
        throw std::runtime_error("Failed to parse tokenizer.json: post-processor sequence is malformed");
      for (const auto &processor : value.at("processors")) {
        if (!processor.is_object())
          throw std::runtime_error("Failed to parse tokenizer.json: post-processor sequence child is malformed");
        parse_postprocessor(processor);
      }
      return;
    }
    if (type != "TemplateProcessing") {
      unsupported_output("HF post-processor structure is unsupported");
      return;
    }
    if (!value.contains("single") || !value.at("single").is_array() ||
        !value.contains("special_tokens") ||
        !value.at("special_tokens").is_object())
      throw std::runtime_error("Failed to parse tokenizer.json: "
                               "TemplateProcessing declaration is malformed");

    std::map<std::string, std::vector<int>> special_sequences;
    for (const auto &[name, declaration] : value.at("special_tokens").items()) {
      if (!declaration.is_object() || !declaration.contains("id") ||
          !declaration.at("id").is_string() ||
          declaration.at("id").get<std::string>() != name ||
          !declaration.contains("ids") || !declaration.at("ids").is_array() ||
          !declaration.contains("tokens") ||
          !declaration.at("tokens").is_array() ||
          declaration.at("ids").size() != declaration.at("tokens").size() ||
          declaration.at("ids").empty())
        throw std::runtime_error(
            "Failed to parse tokenizer.json: TemplateProcessing special token "
            "is malformed");
      std::vector<int> ids;
      for (std::size_t index = 0; index < declaration.at("ids").size();
           ++index) {
        const auto &id_value = declaration.at("ids")[index];
        const auto &token_value = declaration.at("tokens")[index];
        if (!id_value.is_number_integer() || !token_value.is_string())
          throw std::runtime_error(
              "Failed to parse tokenizer.json: TemplateProcessing special "
              "token is malformed");
        const auto id64 = id_value.get<std::int64_t>();
        const auto id = checked::try_narrow<int>(id64);
        if (!id || !valid_token(id.value()) ||
            id_to_piece[id.value()] != token_value.get<std::string>() ||
            !token_special[id.value()])
          throw std::runtime_error(
              "Failed to parse tokenizer.json: TemplateProcessing special "
              "token contradicts the vocabulary");
        ids.push_back(static_cast<int>(id64));
      }
      special_sequences.emplace(name, std::move(ids));
    }

    std::vector<TemplateEntry> current_template;
    bool found_input = false;
    for (const auto &entry : value.at("single")) {
      if (!entry.is_object() || entry.size() != 1)
        throw std::runtime_error(
            "Failed to parse tokenizer.json: TemplateProcessing single entry "
            "is malformed");
      if (entry.contains("Sequence")) {
        const auto &sequence = entry.at("Sequence");
        if (!sequence.is_object() || sequence.value("id", "") != "A" ||
            !sequence.contains("type_id") ||
            !sequence.at("type_id").is_number_integer() ||
            sequence.at("type_id").get<int>() != 0 || found_input)
          throw std::runtime_error(
              "Failed to parse tokenizer.json: TemplateProcessing single input "
              "is malformed");
        found_input = true;
        current_template.push_back(
            {TemplateEntry::Kind::Input, {}, false, false});
        continue;
      }
      if (!entry.contains("SpecialToken"))
        throw std::runtime_error(
            "Failed to parse tokenizer.json: TemplateProcessing single entry "
            "is malformed");
      const auto &special = entry.at("SpecialToken");
      if (!special.is_object() || !special.contains("id") ||
          !special.at("id").is_string() || !special.contains("type_id") ||
          !special.at("type_id").is_number_integer() ||
          special.at("type_id").get<int>() != 0)
        throw std::runtime_error(
            "Failed to parse tokenizer.json: TemplateProcessing special entry "
            "is malformed");
      const auto found =
          special_sequences.find(special.at("id").get<std::string>());
      if (found == special_sequences.end())
        throw std::runtime_error(
            "Failed to parse tokenizer.json: TemplateProcessing special entry "
            "is unresolved");
      TemplateEntry parsed;
      parsed.kind = TemplateEntry::Kind::Special;
      parsed.ids = found->second;
      parsed.bos = bos_id >= 0 &&
                   std::find(parsed.ids.begin(), parsed.ids.end(), bos_id) !=
                       parsed.ids.end();
      // Tokenizer EOS insertion survives an independent generation stop set.
      parsed.eos =
          std::any_of(parsed.ids.begin(), parsed.ids.end(), [&](int id) {
            return id == eos_id || eos_set.contains(id);
          });
      if ((bos_id < 0 && eos_set.empty()) || (parsed.bos && parsed.eos)) {
        parsed.bos = !found_input;
        parsed.eos = found_input;
      } else if (parsed.bos == parsed.eos) {
        unsupported_output(
            "HF template special sequence is not an evidenced BOS or EOS role");
      }
      current_template.push_back(std::move(parsed));
    }
    if (!found_input)
      throw std::runtime_error("Failed to parse tokenizer.json: "
                               "TemplateProcessing single input is missing");
    // Compose ID-transforming processors in declaration order. ByteLevel has
    // no token-ID effect; a later template wraps the preceding template's A.
    if (template_entries.empty()) {
      template_entries = std::move(current_template);
    } else {
      std::vector<TemplateEntry> composed;
      for (auto &entry : current_template)
        if (entry.kind == TemplateEntry::Kind::Input)
          composed.insert(composed.end(), template_entries.begin(), template_entries.end());
        else
          composed.push_back(std::move(entry));
      template_entries = std::move(composed);
    }
  }

  void parse_decoder(const nlohmann::json &value) {
    if (value.is_null()) {
      if (model_algorithm == ModelAlgorithm::WordLevel) {
        decoder.kind = DecoderKind::Identity;
        return;
      }
      unsupported_output("HF decoder structure is unsupported");
      return;
    }
    if (!value.is_object() || !value.contains("type") ||
        !value.at("type").is_string()) {
      throw std::runtime_error(
          "Failed to parse tokenizer.json: decoder structure is malformed");
    }
    const auto type = value.at("type").get<std::string>();
    if (type == "ByteLevel") {
      static_cast<void>(get_bool(value, "add_prefix_space", true));
      static_cast<void>(get_bool(value, "trim_offsets", true));
      static_cast<void>(get_bool(value, "use_regex", true));
      decoder.kind = DecoderKind::ByteLevel;
      return;
    }
    if (type == "Metaspace") {
      const auto replacement =
          decode_utf8_exact(get_required_string(value, "replacement"));
      if (replacement.size() != 1)
        throw std::runtime_error(
            "Failed to parse tokenizer.json: decoder Metaspace replacement "
            "must be one Unicode scalar");
      decoder.kind = DecoderKind::Metaspace;
      decoder.metaspace_replacement = replacement.front();
      const auto scheme = value.value("prepend_scheme", "always");
      if (scheme == "first")
        decoder.metaspace_prepend = PrependScheme::First;
      else if (scheme == "never")
        decoder.metaspace_prepend = PrependScheme::Never;
      else {
        unsupported_output(
            "HF decoder Metaspace prepend scheme is unsupported");
        return;
      }
      if (get_bool(value, "split", true))
        unsupported_output("HF decoder Metaspace split option is unsupported");
      return;
    }
    if (type != "Sequence") {
      unsupported_output("HF decoder structure is unsupported");
      return;
    }
    if (!value.contains("decoders") || !value.at("decoders").is_array())
      throw std::runtime_error(
          "Failed to parse tokenizer.json: decoder Sequence is malformed");
    const auto &children = value.at("decoders");
    const bool short_sequence =
        children.size() == 2 && children[0].is_object() &&
        children[0].value("type", "") == "ByteFallback" &&
        children[1].is_object() && children[1].value("type", "") == "Fuse";
    const bool replace_sequence =
        (children.size() == 3 || children.size() == 4) &&
        children[0].is_object() && children[0].value("type", "") == "Replace" &&
        children[1].is_object() &&
        children[1].value("type", "") == "ByteFallback" &&
        children[2].is_object() && children[2].value("type", "") == "Fuse" &&
        (children.size() == 3 ||
         (children[3].is_object() && children[3].value("type", "") == "Strip"));
    const bool bytelevel_sequence =
        children.size() == 2 && children[0].is_object() &&
        children[0].value("type", "") == "ByteFallback" &&
        children[1].is_object() && children[1].value("type", "") == "ByteLevel";
    if (!short_sequence && !replace_sequence && !bytelevel_sequence) {
      unsupported_output("HF decoder Sequence structure is unsupported");
      return;
    }
    if (bytelevel_sequence) {
      const auto &bytelevel = children[1];
      static_cast<void>(get_bool(bytelevel, "add_prefix_space", true));
      static_cast<void>(get_bool(bytelevel, "trim_offsets", true));
      static_cast<void>(get_bool(bytelevel, "use_regex", true));
      decoder.kind = DecoderKind::ByteFallbackByteLevelSequence;
      return;
    }
    decoder.kind = DecoderKind::ByteFallbackSequence;
    if (!replace_sequence)
      return;
    decoder.replace_before_byte_fallback = true;
    const auto &replace = children[0];
    if (!replace.contains("pattern") || !replace.at("pattern").is_object() ||
        !replace.at("pattern").contains("String") ||
        !replace.at("pattern").at("String").is_string())
      throw std::runtime_error("Failed to parse tokenizer.json: decoder "
                               "Replace pattern is malformed");
    decoder.replace_pattern =
        replace.at("pattern").at("String").get<std::string>();
    decoder.replace_content = get_required_string(replace, "content");
    if (decoder.replace_pattern.empty())
      throw std::runtime_error(
          "Failed to parse tokenizer.json: decoder Replace pattern is empty");
    if (decoder.replace_pattern != metaspace_text ||
        decoder.replace_content != " ") {
      unsupported_output(
          "HF decoder Sequence options are outside the evidenced subset");
      return;
    }
    if (children.size() == 3)
      return;
    const auto &strip = children[3];
    decoder.strip_content = get_required_string(strip, "content");
    if (!strip.contains("start") || !strip.at("start").is_number_integer() ||
        strip.at("start").get<std::int64_t>() < 0 || !strip.contains("stop") ||
        !strip.at("stop").is_number_integer() ||
        strip.at("stop").get<std::int64_t>() < 0)
      throw std::runtime_error(
          "Failed to parse tokenizer.json: decoder Strip bounds are malformed");
    decoder.strip_start = strip.at("start").get<std::size_t>();
    decoder.strip_stop = strip.at("stop").get<std::size_t>();
    decoder.strip_after_fuse = true;
    if (decoder.strip_content != " " || decoder.strip_start != 1 ||
        decoder.strip_stop != 0)
      unsupported_output(
          "HF decoder Sequence options are outside the evidenced subset");
  }

  std::vector<int> apply_postprocessor(std::vector<int> core, bool bos,
                                       bool eos) const {
    if (template_entries.empty()) {
      if (input_dialect != HFEncodingPlan::InputDialect::SentencePieceModel)
        return core;
      std::vector<int> result;
      result.reserve(core.size() + (bos && bos_id >= 0 ? 1 : 0) +
                     (eos && eos_id >= 0 ? 1 : 0));
      if (bos && bos_id >= 0)
        result.push_back(bos_id);
      result.insert(result.end(), core.begin(), core.end());
      if (eos && eos_id >= 0)
        result.push_back(eos_id);
      return result;
    }
    std::vector<int> result;
    std::size_t inserted = 0;
    for (const auto &entry : template_entries)
      if (entry.kind == TemplateEntry::Kind::Special &&
          ((entry.bos && bos) || (entry.eos && eos)))
        inserted += entry.ids.size();
    result.reserve(core.size() + inserted);
    for (const auto &entry : template_entries) {
      if (entry.kind == TemplateEntry::Kind::Input) {
        result.insert(result.end(), core.begin(), core.end());
      } else if ((entry.bos && bos) || (entry.eos && eos)) {
        result.insert(result.end(), entry.ids.begin(), entry.ids.end());
      }
    }
    return result;
  }

  bool skip_token(int token, bool skip_special_tokens) const {
    if (!valid_token(token))
      throw std::runtime_error("HF decoded token is outside the vocabulary");
    return token_always_omitted[token] ||
           (skip_special_tokens && token_special[token]);
  }

  void decode_bytelevel(const std::vector<int> &tokens, std::size_t token_count,
                        bool skip_special_tokens, bool stable,
                        std::string &output, std::string &bytes) const {
    bytes.clear();
    for (std::size_t index = 0; index < token_count; ++index) {
      const int token = tokens[index];
      if (skip_token(token, skip_special_tokens))
        continue;
      visit_utf8_exact(id_to_piece[token], [&](uint32_t codepoint) {
        if (const auto byte =
                tokenizer::common::bytelevel_unicode_to_byte(codepoint))
          bytes.push_back(static_cast<char>(*byte));
        else
          text::utf8::append_scalar(bytes, codepoint);
      });
    }
    if (stable)
      bytes.resize(text::utf8::stable_prefix_size(bytes));
    output.clear();
    text::utf8::append_lossy_complete(bytes, output);
  }

  void decode_metaspace(const std::vector<int> &tokens, std::size_t token_count,
                        bool skip_special_tokens, std::string &output) const {
    output.clear();
    for (std::size_t index = 0; index < token_count; ++index) {
      const int token = tokens[index];
      if (skip_token(token, skip_special_tokens))
        continue;
      visit_utf8_exact(id_to_piece[token], [&](uint32_t codepoint) {
        if (codepoint == decoder.metaspace_replacement)
          codepoint = ' ';
        text::utf8::append_scalar(output, codepoint);
      });
    }
    if (decoder.metaspace_prepend == PrependScheme::First && !output.empty() &&
        output.front() == ' ')
      output.erase(output.begin());
  }

  void decode_byte_fallback(const std::vector<int> &tokens,
                            std::size_t token_count, bool skip_special_tokens,
                            std::string &output,
                            std::string &pending_bytes) const {
    output.clear();
    pending_bytes.clear();
    auto flush = [&] {
      if (text::utf8::validate(pending_bytes)) {
        output.append(pending_bytes);
      } else {
        for (std::size_t index = 0; index < pending_bytes.size(); ++index)
          text::utf8::append_replacement(output);
      }
      pending_bytes.clear();
    };
    for (std::size_t index = 0; index < token_count; ++index) {
      const int token = tokens[index];
      if (skip_token(token, skip_special_tokens))
        continue;
      const std::string_view piece = id_to_piece[token];
      unsigned char byte = 0;
      if (tokenizer::common::parse_byte_token(piece, byte)) {
        pending_bytes.push_back(static_cast<char>(byte));
      } else {
        flush();
        if (!decoder.replace_before_byte_fallback) {
          output.append(piece);
        } else {
          std::size_t offset = 0;
          while (offset < piece.size()) {
            const auto found = piece.find(decoder.replace_pattern, offset);
            if (found == std::string_view::npos) {
              output.append(piece.substr(offset));
              break;
            }
            output.append(piece.substr(offset, found - offset));
            output.append(decoder.replace_content);
            offset = found + decoder.replace_pattern.size();
          }
        }
      }
    }
    flush();
    if (decoder.strip_after_fuse) {
      for (std::size_t count = 0; count < decoder.strip_start; ++count)
        if (output.starts_with(decoder.strip_content))
          output.erase(0, decoder.strip_content.size());
      for (std::size_t count = 0; count < decoder.strip_stop; ++count)
        if (output.ends_with(decoder.strip_content))
          output.erase(output.size() - decoder.strip_content.size());
    }
  }

  void decode_byte_fallback_bytelevel(const std::vector<int> &tokens,
                                      std::size_t token_count,
                                      bool skip_special_tokens, bool stable,
                                      std::string &output,
                                      std::string &bytes) const {
    output.clear();
    bytes.clear();
    const auto append_bytelevel_chunk = [&](std::string_view chunk) {
      bool mapped = true;
      visit_utf8_exact(chunk, [&](uint32_t codepoint) {
        mapped =
            mapped &&
            tokenizer::common::bytelevel_unicode_to_byte(codepoint).has_value();
      });
      if (!mapped) {
        bytes.append(chunk);
        return;
      }
      visit_utf8_exact(chunk, [&](uint32_t codepoint) {
        bytes.push_back(static_cast<char>(
            *tokenizer::common::bytelevel_unicode_to_byte(codepoint)));
      });
    };
    const auto flush_byte_tokens = [&] {
      if (output.empty())
        return;
      const auto stable_end =
          stable ? text::utf8::stable_prefix_size(output) : output.size();
      if (stable_end != output.size()) {
        const std::string_view completed(output.data(), stable_end);
        if (text::utf8::validate(completed)) {
          append_bytelevel_chunk(completed);
        } else {
          for (std::size_t index = 0; index < completed.size(); ++index)
            text::utf8::append_replacement(bytes);
        }
        output.clear();
        return;
      }
      if (text::utf8::validate(output)) {
        append_bytelevel_chunk(output);
      } else {
        for (std::size_t index = 0; index < output.size(); ++index)
          text::utf8::append_replacement(bytes);
      }
      output.clear();
    };
    for (std::size_t index = 0; index < token_count; ++index) {
      const int token = tokens[index];
      if (skip_token(token, skip_special_tokens))
        continue;
      const std::string_view piece = id_to_piece[token];
      unsigned char byte = 0;
      if (tokenizer::common::parse_byte_token(piece, byte)) {
        output.push_back(static_cast<char>(byte));
      } else {
        flush_byte_tokens();
        append_bytelevel_chunk(piece);
      }
    }
    flush_byte_tokens();
    if (stable)
      bytes.resize(text::utf8::stable_prefix_size(bytes));
    output.clear();
    text::utf8::append_lossy_complete(bytes, output);
  }

  void decode_identity(const std::vector<int> &tokens, std::size_t token_count,
                       bool skip_special_tokens, std::string &output) const {
    output.clear();
    bool first = true;
    for (std::size_t index = 0; index < token_count; ++index) {
      const int token = tokens[index];
      if (skip_token(token, skip_special_tokens))
        continue;
      if (!first)
        output.push_back(' ');
      output.append(id_to_piece[token]);
      first = false;
    }
  }

  void calculate_output_bound() {
    maximum_decoded_bytes = 1;
    for (const auto &piece : id_to_piece) {
      std::size_t size = piece.size();
      if (decoder.replace_before_byte_fallback &&
          !decoder.replace_pattern.empty()) {
        const auto occurrences = static_cast<std::size_t>(
            std::count(piece.begin(), piece.end(), decoder.replace_pattern[0]));
        if (decoder.replace_content.size() > decoder.replace_pattern.size()) {
          const auto growth =
              decoder.replace_content.size() - decoder.replace_pattern.size();
          const auto added = checked::try_multiply(occurrences, growth);
          const auto expanded =
              added ? checked::try_add(size, added.value())
                    : checked::Result<std::size_t>::failure();
          if (!expanded)
            throw std::overflow_error("HF decoded-text bound overflows");
          size = expanded.value();
        }
      }
      const auto escaped = checked::try_multiply(size, std::size_t{3});
      if (!escaped)
        throw std::overflow_error("HF decoded-text bound overflows");
      maximum_decoded_bytes =
          std::max(maximum_decoded_bytes, escaped.value());
    }
  }

  std::vector<Segment> split_added(std::vector<Segment> input,
                                   bool normalized) const {
    std::vector<Segment> result;
    for (auto &segment : input) {
      if (segment.token_id >= 0) {
        result.push_back(std::move(segment));
        continue;
      }
      const std::string &text = segment.text;
      std::size_t cursor = 0;
      while (cursor < text.size()) {
        const AddedToken *best = nullptr;
        std::size_t best_start = std::string::npos;
        std::size_t best_end = 0;
        for (const auto &token : added) {
          if (token.normalized != normalized || token.pattern.empty())
            continue;
          std::size_t candidate = text.find(token.pattern, cursor);
          while (candidate != std::string::npos) {
            const std::size_t end = candidate + token.pattern.size();
            const auto before =
                decode_utf8_exact(std::string_view(text).substr(0, candidate));
            const auto after =
                decode_utf8_exact(std::string_view(text).substr(end));
            const bool left_ok =
                !token.single_word || before.empty() || !is_word(before.back());
            const bool right_ok =
                !token.single_word || after.empty() || !is_word(after.front());
            if (left_ok && right_ok)
              break;
            candidate = text.find(token.pattern, candidate + 1);
          }
          if (candidate == std::string::npos)
            continue;
          const std::size_t end = candidate + token.pattern.size();
          if (candidate < best_start ||
              (candidate == best_start &&
               token.pattern.size() > best->pattern.size()) ||
              (candidate == best_start &&
               token.pattern.size() == best->pattern.size() &&
               token.order < best->order)) {
            best = &token;
            best_start = candidate;
            best_end = end;
          }
        }
        if (best == nullptr) {
          result.push_back(
              {text.substr(cursor), -1, segment.original_start && cursor == 0});
          break;
        }
        std::size_t consumed_start = best_start;
        if (best->lstrip) {
          auto prefix = decode_utf8_exact(
              std::string_view(text).substr(cursor, best_start - cursor));
          while (!prefix.empty() && is_space(prefix.back()))
            prefix.pop_back();
          consumed_start = cursor + encode_utf8(prefix).size();
        }
        std::size_t consumed_end = best_end;
        if (best->rstrip) {
          auto suffix =
              decode_utf8_exact(std::string_view(text).substr(best_end));
          std::size_t count = 0;
          while (count < suffix.size() && is_space(suffix[count]))
            ++count;
          consumed_end =
              best_end +
              encode_utf8(
                  std::vector<uint32_t>(suffix.begin(),
                                        suffix.begin() +
                                            static_cast<std::ptrdiff_t>(count)))
                  .size();
        }
        if (cursor < consumed_start)
          result.push_back({text.substr(cursor, consumed_start - cursor), -1,
                            segment.original_start && cursor == 0});
        result.push_back(
            {text.substr(consumed_start, consumed_end - consumed_start),
             best->id, segment.original_start && consumed_start == 0});
        cursor = consumed_end;
      }
      if (text.empty())
        result.push_back({{}, -1, segment.original_start});
    }
    return result;
  }

  std::vector<std::string> pretokenize(const Segment &segment) const {
    switch (pretokenizer) {
    case PretokenizerKind::O200kSplit: {
      auto result = tokenizer::common::split_o200k(segment.text);
      for (auto &part : result)
        part = tokenizer::common::byte_to_unicode(part);
      return result;
    }
    case PretokenizerKind::ByteLevel:
      return bytelevel_spans(segment.text, add_prefix_space, use_regex);
    case PretokenizerKind::WhitespaceSplit: {
      const auto cps = decode_utf8_exact(segment.text);
      std::vector<std::string> result;
      std::size_t start = 0;
      while (start < cps.size()) {
        while (start < cps.size() && is_space(cps[start]))
          ++start;
        std::size_t end = start;
        while (end < cps.size() && !is_space(cps[end]))
          ++end;
        if (start < end)
          result.push_back(encode_utf8(std::vector<uint32_t>(
              cps.begin() + static_cast<std::ptrdiff_t>(start),
              cps.begin() + static_cast<std::ptrdiff_t>(end))));
        start = end;
      }
      return result;
    }
    case PretokenizerKind::Whitespace: {
      const auto cps = decode_utf8_exact(segment.text);
      std::vector<std::string> result;
      for (std::size_t start = 0; start < cps.size();) {
        while (start < cps.size() && is_space(cps[start]))
          ++start;
        if (start == cps.size())
          break;
        std::size_t end = start + 1;
        const bool word =
            is_letter(cps[start]) || is_number(cps[start]) || cps[start] == '_';
        while (end < cps.size() && !is_space(cps[end]) &&
               ((is_letter(cps[end]) || is_number(cps[end]) ||
                 cps[end] == '_') == word))
          ++end;
        result.push_back(encode_utf8(std::vector<uint32_t>(
            cps.begin() + static_cast<std::ptrdiff_t>(start),
            cps.begin() + static_cast<std::ptrdiff_t>(end))));
        start = end;
      }
      return result;
    }
    case PretokenizerKind::Metaspace: {
      auto cps = decode_utf8_exact(segment.text);
      for (auto &codepoint : cps)
        if (codepoint == ' ')
          codepoint = metaspace_replacement;
      if (!cps.empty() && prepend_scheme == PrependScheme::Always &&
          segment.original_start)
        cps.insert(cps.begin(), metaspace_replacement);
      else if (prepend_scheme == PrependScheme::First &&
               segment.original_start && !cps.empty() &&
               cps.front() != metaspace_replacement)
        cps.insert(cps.begin(), metaspace_replacement);
      if (!metaspace_split)
        return cps.empty() ? std::vector<std::string>{}
                           : std::vector<std::string>{encode_utf8(cps)};
      std::vector<std::string> result;
      std::size_t start = 0;
      for (std::size_t i = 1; i < cps.size(); ++i) {
        if (cps[i] == metaspace_replacement) {
          result.push_back(encode_utf8(std::vector<uint32_t>(
              cps.begin() + static_cast<std::ptrdiff_t>(start),
              cps.begin() + static_cast<std::ptrdiff_t>(i))));
          start = i;
        }
      }
      if (start < cps.size())
        result.push_back(encode_utf8(std::vector<uint32_t>(
            cps.begin() + static_cast<std::ptrdiff_t>(start), cps.end())));
      return result;
    }
    case PretokenizerKind::DigitsByteLevel: {
      const auto cps = decode_utf8_exact(segment.text);
      std::vector<std::string> digit_parts;
      for (std::size_t start = 0; start < cps.size();) {
        const bool digit = is_number(cps[start]);
        const auto end =
            digit ? start + 1
                  : std::find_if(cps.begin() +
                                     static_cast<std::ptrdiff_t>(start + 1),
                                 cps.end(),
                                 [](std::uint32_t codepoint) {
                                   return is_number(codepoint);
                                 }) -
                        cps.begin();
        digit_parts.push_back(encode_utf8(std::vector<uint32_t>(
            cps.begin() + static_cast<std::ptrdiff_t>(start),
            cps.begin() + static_cast<std::ptrdiff_t>(end))));
        start = end;
      }
      std::vector<std::string> result;
      for (const auto &part : digit_parts) {
        auto spans = bytelevel_spans(part, add_prefix_space, use_regex);
        result.insert(result.end(), std::make_move_iterator(spans.begin()),
                      std::make_move_iterator(spans.end()));
      }
      return result;
    }
    case PretokenizerKind::QwenSplit:
    case PretokenizerKind::SmollmSplit: {
      auto parts = custom_split(
          segment.text, pretokenizer == PretokenizerKind::QwenSplit ? 1 : 3,
          true, true);
      for (auto &part : parts)
        part = bytelevel_spans(part, add_prefix_space, false).front();
      return parts;
    }
    case PretokenizerKind::Legacy:
      break;
    }
    return {segment.text};
  }

  std::vector<int> encode_non_bpe_piece(std::string_view word) const {
    if (word.empty())
      return {};
    if (model_algorithm == ModelAlgorithm::WordLevel) {
      const auto found = vocab_to_id.find(std::string(word));
      return {found == vocab_to_id.end() ? unknown_id : found->second};
    }
    if (model_algorithm == ModelAlgorithm::Unigram)
      return unigram(word);
    throw std::logic_error("HF BPE execution bypassed the common plan");
  }

  std::vector<int> unigram(std::string_view word) const {
    struct Node {
      float score = -std::numeric_limits<float>::infinity();
      std::size_t previous = 0;
      int token = -1;
      bool reachable = false;
    };
    const auto node_count = checked::try_add(word.size(), std::size_t{1});
    if (!node_count)
      throw std::length_error("cannot create unigram path vector");
    std::vector<Node> best(node_count.value());
    best[0].score = 0.0F;
    best[0].reachable = true;
    const auto minimum =
        *std::min_element(unigram_scores.begin(), unigram_scores.end());
    const auto unknown_score = minimum - 10.0F;
    for (std::size_t offset = 0; offset < word.size(); ++offset) {
      if (!best[offset].reachable)
        continue;
      const auto first = static_cast<unsigned char>(word[offset]);
      const auto strict_width = text::utf8::strict_sequence_width(first);
      const std::size_t scalar_bytes = strict_width == 0 ? 1 : strict_width;
      if (offset + scalar_bytes > word.size())
        throw std::runtime_error("HF tokenizer input is not valid UTF-8");
      const auto update = [&](std::size_t next, int token, float score) {
        const auto candidate = best[offset].score + score;
        if (!best[next].reachable || candidate > best[next].score) {
          best[next] = {candidate, offset, token, true};
        }
      };
      update(offset + scalar_bytes, unknown_id, unknown_score);
      const auto candidates = unigram_candidates.find(first);
      if (candidates == unigram_candidates.end())
        continue;
      for (const int token : candidates->second) {
        if (token_special[token] || unigram_excluded[token])
          continue;
        const auto &piece = id_to_piece[token];
        if (piece.size() <= word.size() - offset &&
            word.compare(offset, piece.size(), piece) == 0)
          update(offset + piece.size(), token, unigram_scores[token]);
      }
    }
    if (!best.back().reachable)
      throw std::runtime_error("HF Unigram tokenizer cannot segment input");
    std::vector<int> reversed;
    for (std::size_t offset = word.size(); offset != 0;) {
      const auto &node = best[offset];
      if (node.token != unknown_id || reversed.empty() ||
          reversed.back() != unknown_id)
        reversed.push_back(node.token);
      offset = node.previous;
    }
    std::reverse(reversed.begin(), reversed.end());
    return reversed;
  }

  int bos_id = -1;
  int eos_id = -1;
  int unknown_role_id = -1;
  std::set<int> eos_set;
  std::set<int> configured_special_ids;
  std::unordered_map<std::string, int> vocab_to_id;
  std::vector<std::string> id_to_piece;
  std::vector<bool> token_occupied;
  std::vector<bool> token_special;
  std::vector<bool> token_always_omitted;
  std::vector<int> sentencepiece_piece_types;
  std::unordered_map<uint64_t, MergeRule> merges;
  std::unique_ptr<tokenizer::common::BpePlan> common_bpe;
  std::vector<float> unigram_scores;
  std::unordered_map<unsigned char, std::vector<int>> unigram_candidates;
  std::vector<bool> unigram_excluded;
  ModelAlgorithm model_algorithm = ModelAlgorithm::Bpe;
  std::vector<NormalizerKind> normalizers;
  std::vector<AddedToken> added;
  PretokenizerKind pretokenizer = PretokenizerKind::Legacy;
  bool add_prefix_space = false;
  bool use_regex = true;
  bool byte_fallback = false;
  bool ignore_merges = false;
  int unknown_id = -1;
  uint32_t metaspace_replacement = 0x2581;
  bool metaspace_split = false;
  PrependScheme prepend_scheme = PrependScheme::First;
  std::vector<TemplateEntry> template_entries;
  DecoderDeclaration decoder;
  HFEncodingPlan::InputDialect input_dialect;
  std::size_t maximum_decoded_bytes = 1;
};

class HFDecodedTextState::Impl {
public:
  Impl(const HFEncodingPlan::Impl *authority, std::size_t maximum_tokens,
       std::size_t maximum_text_bytes, bool skip_special)
      : plan(authority), skip_special_tokens(skip_special) {
    tokens.reserve(maximum_tokens);
    official.reserve(maximum_text_bytes);
    stable.reserve(maximum_text_bytes);
    scratch.reserve(maximum_text_bytes);
  }

  template <bool CapturePending = false> void append(int token) {
    if (finished || tokens.size() == tokens.capacity() ||
        !plan->valid_token(token))
      throw std::runtime_error("HF decoder state cannot accept the token");
    tokens.push_back(token);
    plan->decode_preallocated(tokens, tokens.size(), skip_special_tokens, false,
                              official, scratch);
    if constexpr (CapturePending) {
      const auto [pending, known] =
          plan->pending_utf8_hint(tokens, skip_special_tokens, scratch);
      pending_utf8_known = known;
      pending_utf8_size = pending.size();
      if (pending.size() > pending_utf8.size())
        throw std::logic_error(
            "canonical HF pending UTF-8 prefix exceeds one scalar");
      std::copy(pending.begin(), pending.end(), pending_utf8.begin());
    }
    plan->stable_decode(tokens, skip_special_tokens, false, stable, scratch);
    if (official.size() > official.capacity() ||
        stable.size() > stable.capacity())
      ::vulformer::process_fatal_invariant("hf encoding plan invariant");
  }

  void finish_decode() {
    if (finished)
      return;
    plan->stable_decode(tokens, skip_special_tokens, true, stable, scratch);
    if (stable != official)
      ::vulformer::process_fatal_invariant("hf encoding plan invariant");
    finished = true;
  }

  void enable_previews() {
    if (!preview)
      preview = std::make_unique<Impl>(plan, tokens.capacity(),
                                       official.capacity(), skip_special_tokens);
  }

  // Preview uses the identical append/stable-decode owner on a preallocated
  // checkpoint. This retains official retractions without exposing or changing
  // committed stable bytes, and never allocates one checkpoint per candidate.
  ExactTokenPreview preview_token(int token) {
    if (!preview || finished || tokens.size() == tokens.capacity())
      throw std::logic_error("HF token preview has no reserved candidate capacity");
    preview->tokens.assign(tokens.begin(), tokens.end());
    preview->append<true>(token);
    if (!preview->stable.starts_with(stable))
      throw std::logic_error("HF token preview retracted committed output");
    return {std::string_view(preview->stable).substr(stable.size()),
            preview->can_end(),
            std::string_view(preview->pending_utf8.data(),
                             preview->pending_utf8_size),
            preview->pending_utf8_known};
  }

  bool can_end() const noexcept {
    // The stable stream must already contain every terminal byte. This also
    // excludes a delayed byte-fallback run whose official text can retract.
    return stable == official;
  }

  const HFEncodingPlan::Impl *plan;
  bool skip_special_tokens = true;
  bool finished = false;
  std::vector<int> tokens;
  std::string official;
  std::string stable;
  std::string scratch;

private:
  std::array<char, 4> pending_utf8{};
  std::size_t pending_utf8_size = 0;
  bool pending_utf8_known = false;
  std::unique_ptr<Impl> preview;
};

HFDecodedTextState::HFDecodedTextState(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
HFDecodedTextState::~HFDecodedTextState() = default;
HFDecodedTextState::HFDecodedTextState(HFDecodedTextState &&) noexcept =
    default;
HFDecodedTextState &
HFDecodedTextState::operator=(HFDecodedTextState &&) noexcept = default;
void HFDecodedTextState::append(int token) { impl_->append(token); }
void HFDecodedTextState::finish() { impl_->finish_decode(); }
std::string_view HFDecodedTextState::official_text() const noexcept {
  return impl_->official;
}
std::string_view HFDecodedTextState::stable_text() const noexcept {
  return impl_->stable;
}
void HFDecodedTextState::enable_previews() { impl_->enable_previews(); }
ExactTokenPreview HFDecodedTextState::preview(int token) {
  return impl_->preview_token(token);
}
bool HFDecodedTextState::can_end() const noexcept { return impl_->can_end(); }
std::uint64_t HFDecodedTextState::generation() const noexcept {
  return impl_->tokens.size();
}

HFEncodingPlan::HFEncodingPlan(const nlohmann::json &tokenizer_json,
                               const nlohmann::json &tokenizer_config_json,
                               const nlohmann::json &generation_config_json,
                               InputDialect input_dialect)
    : impl_(std::make_unique<const Impl>(tokenizer_json, tokenizer_config_json,
                                         generation_config_json,
                                         input_dialect)) {}

HFEncodingPlan::~HFEncodingPlan() = default;

bool HFEncodingPlan::owns_encoding() const noexcept { return impl_->owns; }

bool HFEncodingPlan::owns_exact_output() const noexcept {
  return impl_->owns && impl_->output_supported;
}

const std::string &HFEncodingPlan::unsupported_reason() const noexcept {
  return impl_->unsupported;
}

std::vector<int> HFEncodingPlan::encode(const std::string &text, bool bos,
                                        bool eos) const {
  if (!impl_->owns)
    throw std::logic_error(
        "HF encoding plan does not own this tokenizer structure");
  return impl_->encode(text, bos, eos);
}

std::unique_ptr<HFDecodedTextState>
HFEncodingPlan::make_decode_state(std::size_t maximum_tokens,
                                  std::size_t maximum_text_bytes,
                                  bool skip_special_tokens) const {
  if (!owns_exact_output())
    throw std::logic_error(
        "HF output plan does not own this tokenizer structure");
  if (maximum_text_bytes < impl_->checked_output_capacity(maximum_tokens))
    throw std::invalid_argument(
        "HF decoder text capacity is below the exact output bound");
  return std::unique_ptr<HFDecodedTextState>(new HFDecodedTextState(
      std::make_unique<HFDecodedTextState::Impl>(impl_.get(), maximum_tokens,
                                                 maximum_text_bytes,
                                                 skip_special_tokens)));
}

std::string HFEncodingPlan::decode(const std::vector<int> &tokens,
                                   bool skip_special_tokens) const {
  if (!owns_exact_output())
    throw std::logic_error(
        "HF output plan does not own this tokenizer structure");
  std::string result;
  impl_->decode(tokens, skip_special_tokens, result);
  return result;
}

int HFEncodingPlan::vocabulary_size() const noexcept {
  return impl_->vocabulary_size();
}
int HFEncodingPlan::bos_id() const noexcept { return impl_->resolved_bos_id(); }
int HFEncodingPlan::eos_id() const noexcept { return impl_->resolved_eos_id(); }
int HFEncodingPlan::unknown_id() const noexcept {
  return impl_->resolved_unknown_id();
}
const std::set<int> &HFEncodingPlan::eos_ids() const noexcept {
  return impl_->resolved_eos_ids();
}
bool HFEncodingPlan::is_eos(int token) const noexcept {
  return impl_->resolved_eos_ids().contains(token);
}
bool HFEncodingPlan::contains_token(int token) const noexcept {
  return impl_->valid_token(token);
}
bool HFEncodingPlan::token_is_special(int token) const noexcept {
  return impl_->is_special(token);
}
bool HFEncodingPlan::token_is_generation_legal(int token) const noexcept {
  return impl_->generation_legal(token);
}
std::size_t HFEncodingPlan::maximum_decoded_bytes_per_token() const noexcept {
  return impl_->maximum_output_bytes_per_token();
}

} // namespace vulformer
