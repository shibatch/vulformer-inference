#include "tokenizer/common/bpe_plan.hpp"

#include "text/utf8/utf8.hpp"
#include "tokenizer/common/unicode_tables.inc"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace vulformer::tokenizer::common {
namespace {

using tokenizer_unicode_data::Range;

template <std::size_t N>
bool in_ranges(const Range (&items)[N], std::uint32_t codepoint) noexcept {
  const auto it =
      std::lower_bound(std::begin(items), std::end(items), codepoint,
                       [](const Range &range, std::uint32_t value) {
                         return range.last < value;
                       });
  return it != std::end(items) && it->first <= codepoint;
}

template <typename Visitor>
void visit_utf8_exact(std::string_view input, Visitor &&visitor) {
  for (std::size_t offset = 0; offset < input.size();) {
    const auto decoded = text::utf8::decode_scalar(input.substr(offset));
    if (decoded.status != text::utf8::DecodeStatus::Scalar)
      throw std::runtime_error("tokenizer input is not valid UTF-8");
    visitor(decoded.scalar.value);
    offset += decoded.scalar.width;
  }
}

std::vector<std::string> bytelevel_spans(std::string text, bool add_prefix,
                                         bool regex) {
  if (add_prefix && (text.empty() || text.front() != ' '))
    text.insert(text.begin(), ' ');
  if (!regex || text.empty())
    return text.empty() ? std::vector<std::string>{}
                        : std::vector<std::string>{byte_to_unicode(text)};
  const auto cps = decode_utf8_exact(text);
  std::vector<std::size_t> byte_offsets(cps.size() + 1);
  std::size_t offset = 0;
  for (std::size_t index = 0; index < cps.size(); ++index) {
    byte_offsets[index] = offset;
    std::string encoded;
    text::utf8::append_scalar(encoded, cps[index]);
    offset += encoded.size();
  }
  byte_offsets.back() = text.size();
  std::vector<std::string> result;
  std::size_t index = 0;
  const auto emit = [&](std::size_t begin, std::size_t end) {
    result.push_back(byte_to_unicode(std::string_view(text).substr(
        byte_offsets[begin], byte_offsets[end] - byte_offsets[begin])));
  };
  while (index < cps.size()) {
    const auto contraction = [&](std::string_view suffix) {
      if (index + suffix.size() > cps.size())
        return false;
      for (std::size_t item = 0; item < suffix.size(); ++item)
        if (cps[index + item] != static_cast<unsigned char>(suffix[item]))
          return false;
      return true;
    };
    std::size_t end = index;
    for (const std::string_view suffix :
         {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
      if (contraction(suffix)) {
        end = index + suffix.size();
        break;
      }
    }
    if (end == index) {
      const std::size_t prefix =
          cps[index] == ' ' && index + 1 < cps.size() ? 1 : 0;
      const std::size_t start = index + prefix;
      if (start < cps.size() && unicode_is_letter(cps[start])) {
        end = start + 1;
        while (end < cps.size() && unicode_is_letter(cps[end]))
          ++end;
      } else if (start < cps.size() && unicode_is_number(cps[start])) {
        end = start + 1;
        while (end < cps.size() && unicode_is_number(cps[end]))
          ++end;
      } else if (start < cps.size() && !unicode_is_space(cps[start]) &&
                 !unicode_is_letter(cps[start]) &&
                 !unicode_is_number(cps[start])) {
        end = start + 1;
        while (end < cps.size() && !unicode_is_space(cps[end]) &&
               !unicode_is_letter(cps[end]) && !unicode_is_number(cps[end]))
          ++end;
      }
    }
    if (end == index && unicode_is_space(cps[index])) {
      end = index + 1;
      while (end < cps.size() && unicode_is_space(cps[end]))
        ++end;
      if (end < cps.size() && end - index > 1)
        --end;
    }
    if (end == index)
      end = index + 1;
    emit(index, end);
    index = end;
  }
  return result;
}

// Matches one greedy o200k word alternative. Keeping alternatives separate
// lets optional-prefix backtracking finish before the next alternative wins.
std::size_t o200k_word_end(std::span<const std::uint32_t> cps,
                          std::size_t start, bool require_lower_suffix) {
  const auto upper = [&](std::size_t at) {
    return at < cps.size() &&
           in_ranges(tokenizer_unicode_data::kO200kUpper, cps[at]);
  };
  const auto lower = [&](std::size_t at) {
    return at < cps.size() &&
           in_ranges(tokenizer_unicode_data::kO200kLower, cps[at]);
  };
  std::size_t end_upper = start;
  while (upper(end_upper))
    ++end_upper;
  if (!require_lower_suffix) {
    if (end_upper == start)
      return start;
    while (lower(end_upper))
      ++end_upper;
    return end_upper;
  }
  std::size_t begin_lower = end_upper;
  while (!lower(begin_lower) && begin_lower > start)
    --begin_lower;
  if (lower(begin_lower)) {
    std::size_t end = begin_lower + 1;
    while (lower(end))
      ++end;
    return end;
  }
  return start;
}

std::vector<std::string> custom_split(std::string_view text,
                                      std::size_t digit_limit,
                                      bool case_insensitive_contractions,
                                      bool allow_letter_punctuation_prefix,
                                      bool o200k = false,
                                      bool include_marks_in_words = false) {
  const auto cps = decode_utf8_exact(text);
  std::vector<std::string> result;
  std::size_t index = 0;
  const auto emit = [&](std::size_t begin, std::size_t end) {
    result.push_back(encode_utf8(std::span(cps).subspan(begin, end - begin)));
  };
  // Qwen3.5 extends the word class to Unicode marks, but its optional
  // leading character still excludes only letters/numbers, exactly as declared.
  const auto word = [&](std::uint32_t cp) {
    return unicode_is_letter(cp) ||
           (include_marks_in_words && unicode_is_mark(cp));
  };
  while (index < cps.size()) {
    std::size_t end = index;
    if (o200k) {
      // Regex alternation outranks prefix greediness: try both prefix paths
      // within the first alternative before considering the second one.
      const bool optional_prefix =
          cps[index] != '\r' && cps[index] != '\n' &&
          !unicode_is_letter(cps[index]) && !unicode_is_number(cps[index]);
      for (const bool require_lower_suffix : {true, false}) {
        if (optional_prefix) {
          const auto prefixed_end =
              o200k_word_end(cps, index + 1, require_lower_suffix);
          if (prefixed_end > index + 1) {
            end = prefixed_end;
            break;
          }
        }
        end = o200k_word_end(cps, index, require_lower_suffix);
        if (end > index)
          break;
      }
    }
    const auto suffix_start = end;
    const auto contraction_equal = [](std::uint32_t codepoint,
                                      unsigned char expected) {
      if (codepoint >= 'A' && codepoint <= 'Z')
        codepoint += 'a' - 'A';
      if (expected == 's' && codepoint == 0x017f)
        return true;
      return codepoint == expected;
    };
    for (const std::string_view suffix :
         {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
      if ((o200k && end == index) || suffix_start + suffix.size() > cps.size())
        continue;
      bool match = true;
      for (std::size_t item = 0; item < suffix.size(); ++item) {
        match =
            match &&
            (case_insensitive_contractions
                 ? contraction_equal(cps[suffix_start + item],
                                     static_cast<unsigned char>(suffix[item]))
                 : cps[suffix_start + item] ==
                       static_cast<unsigned char>(suffix[item]));
      }
      if (match) {
        end = suffix_start + suffix.size();
        break;
      }
    }
    if (end == index) {
      std::size_t letter_start = index;
      if (allow_letter_punctuation_prefix && cps[index] != '\r' &&
          cps[index] != '\n' && !unicode_is_letter(cps[index]) &&
          !unicode_is_number(cps[index]) && index + 1 < cps.size() &&
          word(cps[index + 1]))
        ++letter_start;
      if (!o200k && word(cps[letter_start])) {
        end = letter_start + 1;
        while (end < cps.size() && word(cps[end]))
          ++end;
      } else if (unicode_is_number(cps[index])) {
        end = index + 1;
        while (end < cps.size() && unicode_is_number(cps[end]) &&
               end - index < digit_limit)
          ++end;
      } else {
        const std::size_t punctuation_start =
            cps[index] == ' ' ? index + 1 : index;
        if (punctuation_start < cps.size() &&
            !unicode_is_space(cps[punctuation_start]) &&
            !word(cps[punctuation_start]) &&
            !unicode_is_number(cps[punctuation_start])) {
          end = punctuation_start + 1;
          while (end < cps.size() && !unicode_is_space(cps[end]) &&
                 !word(cps[end]) && !unicode_is_number(cps[end]))
            ++end;
          while (end < cps.size() &&
                 (cps[end] == '\r' || cps[end] == '\n' ||
                  (o200k && cps[end] == '/')))
            ++end;
        }
      }
    }
    if (end == index && unicode_is_space(cps[index])) {
      std::size_t whitespace_end = index;
      while (whitespace_end < cps.size() &&
             unicode_is_space(cps[whitespace_end]))
        ++whitespace_end;
      std::size_t newline = index;
      while (newline < whitespace_end && cps[newline] != '\r' &&
             cps[newline] != '\n')
        ++newline;
      if (newline < whitespace_end) {
        end = whitespace_end;
        while (cps[end - 1] != '\r' && cps[end - 1] != '\n')
          --end;
      } else {
        end = whitespace_end;
        if (end < cps.size() && end - index > 1)
          --end;
      }
    }
    if (end == index)
      end = index + 1;
    emit(index, end);
    index = end;
  }
  return result;
}

std::uint64_t pair_key(int left, int right) noexcept {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
         static_cast<std::uint32_t>(right);
}

struct MergeRule {
  std::uint32_t rank = 0;
  int result = -1;
};

} // namespace

std::vector<std::string> split_o200k(std::string_view text) {
  return custom_split(text, 3, true, true, true);
}

std::vector<std::uint32_t> decode_utf8_exact(std::string_view input) {
  std::vector<std::uint32_t> result;
  result.reserve(input.size());
  visit_utf8_exact(
      input, [&](std::uint32_t codepoint) { result.push_back(codepoint); });
  return result;
}

std::string encode_utf8(std::span<const std::uint32_t> codepoints) {
  std::string result;
  for (const auto codepoint : codepoints)
    text::utf8::append_scalar(result, codepoint);
  return result;
}

bool unicode_is_letter(std::uint32_t codepoint) noexcept {
  return in_ranges(tokenizer_unicode_data::kLetters, codepoint);
}
bool unicode_is_number(std::uint32_t codepoint) noexcept {
  return in_ranges(tokenizer_unicode_data::kNumbers, codepoint);
}
bool unicode_is_word(std::uint32_t codepoint) noexcept {
  return in_ranges(tokenizer_unicode_data::kWords, codepoint);
}
bool unicode_is_space(std::uint32_t codepoint) noexcept {
  return in_ranges(tokenizer_unicode_data::kSpaces, codepoint);
}
bool unicode_is_mark(std::uint32_t codepoint) noexcept {
  return in_ranges(tokenizer_unicode_data::kMarks, codepoint);
}

std::string byte_to_unicode(std::string_view text) {
  static const auto table = [] {
    std::array<std::uint32_t, 256> result{};
    std::array<bool, 256> retained{};
    for (int value = 33; value <= 126; ++value)
      retained[value] = true;
    for (int value = 161; value <= 172; ++value)
      retained[value] = true;
    for (int value = 174; value <= 255; ++value)
      retained[value] = true;
    std::uint32_t extra = 0;
    for (std::uint32_t value = 0; value < 256; ++value)
      result[value] = retained[value] ? value : 256 + extra++;
    return result;
  }();
  std::string result;
  result.reserve(text.size() * 2);
  for (const unsigned char byte : text)
    text::utf8::append_scalar(result, table[byte]);
  return result;
}

std::optional<unsigned char>
bytelevel_unicode_to_byte(std::uint32_t codepoint) noexcept {
  static const auto table = [] {
    std::array<std::uint32_t, 256> result{};
    std::array<bool, 256> retained{};
    for (int value = 33; value <= 126; ++value)
      retained[value] = true;
    for (int value = 161; value <= 172; ++value)
      retained[value] = true;
    for (int value = 174; value <= 255; ++value)
      retained[value] = true;
    std::uint32_t extra = 0;
    for (std::uint32_t value = 0; value < 256; ++value)
      result[value] = retained[value] ? value : 256 + extra++;
    return result;
  }();
  const auto found = std::find(table.begin(), table.end(), codepoint);
  if (found == table.end())
    return std::nullopt;
  return static_cast<unsigned char>(found - table.begin());
}

bool parse_byte_token(std::string_view piece, unsigned char &byte) noexcept {
  if (piece.size() != 6 || !piece.starts_with("<0x") || piece.back() != '>')
    return false;
  const auto digit = [](char value) -> int {
    if (value >= '0' && value <= '9')
      return value - '0';
    if (value >= 'A' && value <= 'F')
      return value - 'A' + 10;
    return -1;
  };
  const int high = digit(piece[3]);
  const int low = digit(piece[4]);
  if (high < 0 || low < 0)
    return false;
  byte = static_cast<unsigned char>((high << 4) | low);
  return true;
}

class BpePlan::Impl {
public:
  explicit Impl(BpeSpecification specification)
      : pieces_(std::move(specification.pieces)),
        occupied_(std::move(specification.occupied)),
        pretokenizer_(specification.pretokenizer),
        unknown_id_(specification.unknown_id),
        byte_fallback_(specification.byte_fallback),
        ignore_merges_(specification.ignore_merges),
        add_prefix_space_(specification.add_prefix_space),
        use_regex_(specification.use_regex),
        metaspace_replacement_(specification.metaspace_replacement),
        metaspace_split_(specification.metaspace_split),
        prepend_scheme_(specification.prepend_scheme) {
    if (pieces_.empty())
      throw std::invalid_argument("BPE specification vocabulary is empty");
    if (occupied_.empty())
      occupied_.assign(pieces_.size(), true);
    if (occupied_.size() != pieces_.size())
      throw std::invalid_argument("BPE specification occupancy differs");
    for (std::size_t token = 0; token < pieces_.size(); ++token) {
      if (!occupied_[token])
        continue;
      if (!vocabulary_.emplace(pieces_[token], static_cast<int>(token)).second)
        throw std::invalid_argument(
            "BPE specification contains duplicate pieces");
    }
    if (unknown_id_ >= 0 && !contains(unknown_id_))
      throw std::invalid_argument("BPE specification unknown token is invalid");
    for (const auto &merge : specification.merges) {
      if (!contains(merge.left) || !contains(merge.right) ||
          !contains(merge.result))
        throw std::invalid_argument("BPE specification merge token is invalid");
      if (!merges_
               .emplace(pair_key(merge.left, merge.right),
                        MergeRule{merge.rank, merge.result})
               .second)
        throw std::invalid_argument("BPE specification merge is duplicated");
    }
    for (auto &token : specification.added_tokens) {
      if (token.content.empty() || !contains(token.id) ||
          pieces_[static_cast<std::size_t>(token.id)] != token.content)
        throw std::invalid_argument("BPE specification added token is invalid");
      added_tokens_.push_back(std::move(token));
    }
  }

  bool contains(int token) const noexcept {
    return token >= 0 && token < static_cast<int>(pieces_.size()) &&
           occupied_[static_cast<std::size_t>(token)];
  }

  std::vector<std::string> pretokenize(std::string_view text,
                                       bool original_start) const {
    switch (pretokenizer_) {
    case BpePretokenizer::ByteLevel:
      return bytelevel_spans(std::string(text), add_prefix_space_, use_regex_);
    case BpePretokenizer::WhitespaceSplit: {
      const auto cps = decode_utf8_exact(text);
      std::vector<std::string> result;
      std::size_t start = 0;
      while (start < cps.size()) {
        while (start < cps.size() && unicode_is_space(cps[start]))
          ++start;
        std::size_t end = start;
        while (end < cps.size() && !unicode_is_space(cps[end]))
          ++end;
        if (start < end)
          result.push_back(
              encode_utf8(std::span(cps).subspan(start, end - start)));
        start = end;
      }
      return result;
    }
    case BpePretokenizer::Whitespace: {
      const auto cps = decode_utf8_exact(text);
      std::vector<std::string> result;
      for (std::size_t start = 0; start < cps.size();) {
        while (start < cps.size() && unicode_is_space(cps[start]))
          ++start;
        if (start == cps.size())
          break;
        std::size_t end = start + 1;
        const bool word = unicode_is_letter(cps[start]) ||
                          unicode_is_number(cps[start]) || cps[start] == '_';
        while (end < cps.size() && !unicode_is_space(cps[end]) &&
               ((unicode_is_letter(cps[end]) || unicode_is_number(cps[end]) ||
                 cps[end] == '_') == word))
          ++end;
        result.push_back(
            encode_utf8(std::span(cps).subspan(start, end - start)));
        start = end;
      }
      return result;
    }
    case BpePretokenizer::Metaspace: {
      auto cps = decode_utf8_exact(text);
      for (auto &codepoint : cps)
        if (codepoint == ' ')
          codepoint = metaspace_replacement_;
      if (!cps.empty() && prepend_scheme_ == PrependScheme::Always &&
          original_start)
        cps.insert(cps.begin(), metaspace_replacement_);
      else if (prepend_scheme_ == PrependScheme::First && original_start &&
               !cps.empty() && cps.front() != metaspace_replacement_)
        cps.insert(cps.begin(), metaspace_replacement_);
      if (!metaspace_split_)
        return cps.empty() ? std::vector<std::string>{}
                           : std::vector<std::string>{encode_utf8(cps)};
      std::vector<std::string> result;
      std::size_t start = 0;
      for (std::size_t index = 1; index < cps.size(); ++index) {
        if (cps[index] == metaspace_replacement_) {
          result.push_back(
              encode_utf8(std::span(cps).subspan(start, index - start)));
          start = index;
        }
      }
      if (start < cps.size())
        result.push_back(encode_utf8(std::span(cps).subspan(start)));
      return result;
    }
    case BpePretokenizer::DigitsByteLevel: {
      const auto cps = decode_utf8_exact(text);
      std::vector<std::string> parts;
      for (std::size_t start = 0; start < cps.size();) {
        const bool digit = unicode_is_number(cps[start]);
        std::size_t end = start + 1;
        if (!digit)
          while (end < cps.size() && !unicode_is_number(cps[end]))
            ++end;
        parts.push_back(
            encode_utf8(std::span(cps).subspan(start, end - start)));
        start = end;
      }
      std::vector<std::string> result;
      for (const auto &part : parts) {
        auto spans = bytelevel_spans(part, add_prefix_space_, use_regex_);
        result.insert(result.end(), std::make_move_iterator(spans.begin()),
                      std::make_move_iterator(spans.end()));
      }
      return result;
    }
    case BpePretokenizer::QwenSplit:
    case BpePretokenizer::Qwen35Split:
    case BpePretokenizer::SmollmSplit:
    case BpePretokenizer::GgufSmollmSplit:
    case BpePretokenizer::O200kSplit:
    case BpePretokenizer::DeepseekLlmSplit: {
      return remap_split_parts(text);
    }
    case BpePretokenizer::Legacy:
      return {std::string(text)};
    }
    throw std::logic_error("BPE pre-tokenizer is invalid");
  }

  // All custom split policies publish raw spans into the same ByteLevel
  // mapping. Preserve their boundaries while sharing the remapping mechanism.
  std::vector<std::string> remap_split_parts(std::string_view text) const {
    auto parts =
        pretokenizer_ == BpePretokenizer::O200kSplit ? split_o200k(text)
        : pretokenizer_ == BpePretokenizer::DeepseekLlmSplit
            ? split_deepseek_llm(text)
            : custom_split(text,
                           (pretokenizer_ == BpePretokenizer::QwenSplit ||
                            pretokenizer_ == BpePretokenizer::Qwen35Split ||
                            pretokenizer_ == BpePretokenizer::GgufSmollmSplit)
                               ? 1
                               : 3,
                           pretokenizer_ != BpePretokenizer::GgufSmollmSplit,
                           pretokenizer_ != BpePretokenizer::GgufSmollmSplit,
                           false,
                           pretokenizer_ == BpePretokenizer::Qwen35Split);
    for (auto &part : parts) {
      auto spans = bytelevel_spans(part, add_prefix_space_, false);
      if (spans.empty())
        part.clear();
      else
        part = std::move(spans.front());
    }
    return parts;
  }

  std::vector<int> encode_piece(std::string_view word) const {
    if (word.empty())
      return {};
    if (ignore_merges_) {
      if (const auto found = vocabulary_.find(std::string(word));
          found != vocabulary_.end())
        return {found->second};
    }
    std::vector<int> symbols;
    for (const auto codepoint : decode_utf8_exact(word)) {
      std::string piece;
      text::utf8::append_scalar(piece, codepoint);
      if (const auto found = vocabulary_.find(piece);
          found != vocabulary_.end()) {
        symbols.push_back(found->second);
        continue;
      }
      bool emitted = false;
      if (byte_fallback_) {
        std::vector<int> bytes;
        for (const unsigned char byte : piece) {
          constexpr char digits[] = "0123456789ABCDEF";
          std::string name = "<0x00>";
          name[3] = digits[byte >> 4];
          name[4] = digits[byte & 15];
          const auto found = vocabulary_.find(name);
          if (found == vocabulary_.end()) {
            bytes.clear();
            break;
          }
          bytes.push_back(found->second);
        }
        if (!bytes.empty()) {
          symbols.insert(symbols.end(), bytes.begin(), bytes.end());
          emitted = true;
        }
      }
      if (!emitted && unknown_id_ >= 0)
        symbols.push_back(unknown_id_);
    }
    while (symbols.size() >= 2) {
      std::optional<std::pair<std::uint32_t, std::size_t>> best;
      int replacement = -1;
      for (std::size_t index = 0; index + 1 < symbols.size(); ++index) {
        const auto found =
            merges_.find(pair_key(symbols[index], symbols[index + 1]));
        if (found == merges_.end())
          continue;
        const auto candidate = std::pair{found->second.rank, index};
        if (!best || candidate < *best) {
          best = candidate;
          replacement = found->second.result;
        }
      }
      if (!best)
        break;
      symbols[best->second] = replacement;
      symbols.erase(symbols.begin() +
                    static_cast<std::ptrdiff_t>(best->second + 1));
    }
    return symbols;
  }

  std::vector<std::string> pieces_;
  std::vector<bool> occupied_;
  std::unordered_map<std::string, int> vocabulary_;
  std::unordered_map<std::uint64_t, MergeRule> merges_;
  std::vector<BpeAddedToken> added_tokens_;
  BpePretokenizer pretokenizer_ = BpePretokenizer::Legacy;
  int unknown_id_ = -1;
  bool byte_fallback_ = false;
  bool ignore_merges_ = false;
  bool add_prefix_space_ = false;
  bool use_regex_ = true;
  std::uint32_t metaspace_replacement_ = 0x2581;
  bool metaspace_split_ = false;
  PrependScheme prepend_scheme_ = PrependScheme::First;
};

BpePlan::BpePlan(BpeSpecification specification)
    : impl_(std::make_unique<Impl>(std::move(specification))) {}
BpePlan::~BpePlan() = default;
BpePlan::BpePlan(BpePlan &&) noexcept = default;
BpePlan &BpePlan::operator=(BpePlan &&) noexcept = default;

std::vector<std::string> BpePlan::pretokenize(std::string_view text,
                                              bool original_start) const {
  return impl_->pretokenize(text, original_start);
}
std::vector<int> BpePlan::encode_piece(std::string_view piece) const {
  return impl_->encode_piece(piece);
}
std::vector<int> BpePlan::encode(std::string_view text) const {
  std::vector<int> result;
  std::size_t cursor = 0;
  bool original_start = true;
  while (cursor < text.size()) {
    const BpeAddedToken *best = nullptr;
    std::size_t best_start = std::string_view::npos;
    for (const auto &token : impl_->added_tokens_) {
      const auto candidate = text.find(token.content, cursor);
      if (candidate == std::string_view::npos)
        continue;
      if (candidate < best_start ||
          (candidate == best_start &&
           (!best || token.content.size() > best->content.size())) ||
          (candidate == best_start && best &&
           token.content.size() == best->content.size() &&
           token.order < best->order)) {
        best = &token;
        best_start = candidate;
      }
    }
    const auto ordinary_end = best ? best_start : text.size();
    if (ordinary_end != cursor) {
      for (const auto &piece : impl_->pretokenize(
               text.substr(cursor, ordinary_end - cursor), original_start)) {
        auto ids = impl_->encode_piece(piece);
        result.insert(result.end(), ids.begin(), ids.end());
      }
      original_start = false;
    }
    if (!best)
      break;
    result.push_back(best->id);
    cursor = best_start + best->content.size();
    original_start = false;
  }
  return result;
}
const std::vector<std::string> &BpePlan::pieces() const noexcept {
  return impl_->pieces_;
}
bool BpePlan::contains_token(int token) const noexcept {
  return impl_->contains(token);
}

} // namespace vulformer::tokenizer::common
