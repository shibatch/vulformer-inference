#include "tokenizer/common/bpe_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace vulformer::tokenizer::common {
namespace {

// These explicit ranges are the serialized deepseek-llm declaration's word
// policy, rather than the Unicode Letter class used by other BPE families.
// Preserve its historic ranges, including their overlaps with the later pass.
struct Range {
  std::uint32_t first;
  std::uint32_t last;
};
constexpr Range word_ranges[] = {
    {0x0041, 0x005a},   {0x0061, 0x007a},   {0x00b5, 0x00b5},
    {0x00c0, 0x00d6},   {0x00d8, 0x00f6},   {0x00f8, 0x01ba},
    {0x01bc, 0x01bf},   {0x01c4, 0x0293},   {0x0295, 0x02af},
    {0x0370, 0x0373},   {0x0376, 0x0376},   {0x0377, 0x0377},
    {0x037b, 0x037d},   {0x037f, 0x037f},   {0x0386, 0x0386},
    {0x0388, 0x038a},   {0x038c, 0x038c},   {0x038e, 0x03a1},
    {0x03a3, 0x03f5},   {0x03f7, 0x0481},   {0x048a, 0x052f},
    {0x0531, 0x0556},   {0x10a0, 0x10c5},   {0x13a0, 0x13f5},
    {0x13f8, 0x13fd},   {0x1c90, 0x1cba},   {0x1cbd, 0x1cbf},
    {0x1d00, 0x1d2b},   {0x1d6b, 0x1d77},   {0x1d79, 0x1d9a},
    {0x1e00, 0x1f15},   {0x1f18, 0x1f1d},   {0x1f20, 0x1f45},
    {0x1f48, 0x1f4d},   {0x1f50, 0x1f57},   {0x1f59, 0x1f59},
    {0x1f5b, 0x1f5b},   {0x1f5d, 0x1f5d},   {0x1f5f, 0x1f7d},
    {0x1f80, 0x1fb4},   {0x1fb6, 0x1fbc},   {0x1fbe, 0x1fbe},
    {0x1fc2, 0x1fc4},   {0x1fc6, 0x1fcc},   {0x1fd0, 0x1fd3},
    {0x1fd6, 0x1fdb},   {0x1fe0, 0x1fec},   {0x1ff2, 0x1ff4},
    {0x1ff6, 0x1ffc},   {0x2102, 0x2102},   {0x2107, 0x2107},
    {0x210a, 0x2113},   {0x2115, 0x2115},   {0x2119, 0x211d},
    {0x2124, 0x2124},   {0x2126, 0x2126},   {0x2128, 0x2128},
    {0x212a, 0x212d},   {0x212f, 0x2134},   {0x2139, 0x2139},
    {0x213c, 0x213f},   {0x2145, 0x2149},   {0x214e, 0x214e},
    {0x2183, 0x2183},   {0x2184, 0x2184},   {0x2c00, 0x2c7b},
    {0x2c7e, 0x2ce4},   {0x2ceb, 0x2cee},   {0x2cf2, 0x2cf2},
    {0x2cf3, 0x2cf3},   {0xa640, 0xa66d},   {0xa680, 0xa69b},
    {0xa722, 0xa76f},   {0xa771, 0xa787},   {0xa78b, 0xa78e},
    {0xab70, 0xabbf},   {0xfb00, 0xfb06},   {0xfb13, 0xfb17},
    {0xff21, 0xff3a},   {0xff41, 0xff5a},   {0x10400, 0x1044f},
    {0x104b0, 0x104d3}, {0x104d8, 0x104fb}, {0x10c80, 0x10cb2},
    {0x10cc0, 0x10cf2}, {0x118a0, 0x118df}, {0x1e900, 0x1e943},
};

// Every interval borrows the immutable scalar sequence for this one split.
// Refinement preserves unmatched text and never rejoins a prior boundary.
struct SplitSpan {
  std::size_t begin;
  std::size_t end;
};

// Upstream normalizes non-ASCII whitespace before matching all six passes.
// Only matching sees that normalization; published spans retain original bytes.
std::uint32_t match_scalar(std::uint32_t value) noexcept {
  return value > 0x7f && unicode_is_space(value) ? 0x0b : value;
}

// Resolve the declaration's historic word class after whitespace normalization.
bool word_scalar(std::uint32_t value) noexcept {
  value = match_scalar(value);
  const auto found =
      std::lower_bound(std::begin(word_ranges), std::end(word_ranges), value,
                       [](const Range &range, std::uint32_t candidate) {
                         return range.last < candidate;
                       });
  return found != std::end(word_ranges) && found->first <= value;
}

// The declaration deliberately treats some ASCII letters as punctuation too;
// earlier word refinement has already isolated those runs before this pass.
bool punctuation_scalar(std::uint32_t value) noexcept {
  value = match_scalar(value);
  return (value >= 0x21 && value <= 0x2f) || (value >= 0x3a && value <= 0x7e) ||
         (value >= 0xff01 && value <= 0xff0f) ||
         (value >= 0xff1a && value <= 0xff5e) ||
         (value >= 0x2018 && value <= 0x201f) ||
         (value >= 0x3000 && value <= 0x3002);
}

// Preserve the broad serialized range, which includes more than CJK letters
// and can subdivide a word accepted by the earlier explicit-range pass.
bool broad_script_scalar(std::uint32_t value) noexcept {
  value = match_scalar(value);
  return (value >= 0x0800 && value <= 0x9fa5) ||
         (value >= 0xac00 && value <= 0xd7ff);
}

// A regex-list Split applies each pattern to every existing span, including
// earlier matches. This shared refinement implements that ordering without
// compiling locale-dependent regexes or dropping intervening unmatched text.
template <typename MatchEnd>
std::vector<SplitSpan> refine(std::span<const SplitSpan> spans,
                              MatchEnd match_end) {
  std::vector<SplitSpan> result;
  result.reserve(spans.size());
  for (const auto span : spans) {
    auto unmatched = span.begin;
    for (auto position = span.begin; position < span.end;) {
      const auto end = match_end(position, span.end);
      if (end == position) {
        ++position;
        continue;
      }
      if (unmatched < position)
        result.push_back({unmatched, position});
      result.push_back({position, end});
      position = unmatched = end;
    }
    if (unmatched < span.end)
      result.push_back({unmatched, span.end});
  }
  return result;
}

// Greedy class runs may consume exactly one leading whitespace scalar. The
// optional prefix backtracks when it cannot be followed by a class member.
template <typename Predicate>
std::vector<SplitSpan> refine_runs(std::span<const SplitSpan> spans,
                                   std::span<const std::uint32_t> scalars,
                                   Predicate member, bool whitespace_prefix) {
  return refine(spans, [&](std::size_t begin, std::size_t limit) {
    auto first = begin;
    if (whitespace_prefix && unicode_is_space(scalars[first]) &&
        first + 1 < limit && member(scalars[first + 1]))
      ++first;
    if (!member(scalars[first]))
      return begin;
    auto end = first + 1;
    while (end < limit && member(scalars[end]))
      ++end;
    return end;
  });
}

// The trailing-space rule is anchored to each previous span, not the whole
// input. Locate each suffix once so long whitespace runs stay linear in length.
std::vector<SplitSpan>
refine_trailing_spaces(std::span<const SplitSpan> spans,
                       std::span<const std::uint32_t> scalars) {
  std::vector<SplitSpan> result;
  result.reserve(spans.size());
  for (const auto span : spans) {
    auto suffix = span.end;
    while (suffix > span.begin && unicode_is_space(scalars[suffix - 1]))
      --suffix;
    if (span.begin < suffix)
      result.push_back({span.begin, suffix});
    if (suffix < span.end)
      result.push_back({suffix, span.end});
  }
  return result;
}

} // namespace

// Resolve the six ordered deepseek-llm rules before byte remapping and BPE.
// Later broad-script/number rules can subdivide words matched by earlier rules.
std::vector<std::string> split_deepseek_llm(std::string_view text) {
  const auto scalars = decode_utf8_exact(text);
  if (scalars.empty())
    return {};
  std::vector<SplitSpan> spans{{0, scalars.size()}};
  spans = refine(spans, [&](std::size_t begin, std::size_t) {
    return scalars[begin] == '\r' || scalars[begin] == '\n' ? begin + 1 : begin;
  });
  spans = refine_runs(spans, scalars, word_scalar, true);
  spans = refine_runs(spans, scalars, punctuation_scalar, true);
  spans = refine_trailing_spaces(spans, scalars);
  spans = refine_runs(spans, scalars, broad_script_scalar, false);
  spans = refine_runs(spans, scalars, unicode_is_number, false);
  std::vector<std::string> result;
  result.reserve(spans.size());
  for (const auto span : spans)
    result.push_back(encode_utf8(
        std::span(scalars).subspan(span.begin, span.end - span.begin)));
  return result;
}

} // namespace vulformer::tokenizer::common
