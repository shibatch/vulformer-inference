#include "output_constraint_syntax.hpp"
#include "core/native_status.hpp"
#include "text/utf8/utf8.hpp"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>
#include <vulformer/output_constraint.hpp>

namespace vulformer::constraints {
namespace {
constexpr std::size_t maximum_pattern_bytes = 4 * 1024 * 1024;
constexpr std::size_t maximum_nesting = 128;
using ScalarRange = std::pair<uint32_t, uint32_t>;

[[noreturn]] void capacity(const char *reason) {
  throw output_constraint_error(
      make_native_status(VULFORMER_STATUS_CAPACITY_EXCEEDED, reason));
}
void append(std::string &out, std::string_view part) {
  if (part.size() > maximum_pattern_bytes - out.size())
    capacity("compiled language pattern exceeds 4 MiB");
  out.append(part);
}
void append_byte(std::string &out, unsigned byte) {
  char digits[2];
  const auto encoded = std::to_chars(digits, digits + sizeof(digits), byte, 16);
  append(out, "\\x");
  if (encoded.ptr == digits + 1)
    append(out, "0");
  append(out, {digits, static_cast<std::size_t>(encoded.ptr - digits)});
}
void append_scalar(std::string &out, uint32_t scalar) {
  const auto bytes = text::utf8::encode_scalar(scalar);
  if (!bytes.size)
    throw output_constraint_error({VULFORMER_STATUS_INVALID_ARGUMENT,
                                   "language escape is not a Unicode scalar"});
  for (unsigned char byte : bytes.view())
    append_byte(out, byte);
}
std::vector<ScalarRange> shorthand_ranges(char c) {
  if (c >= 'A' && c <= 'Z')
    c += 'a' - 'A';
  switch (c) {
  case 'd':
    return {{'0', '9'}};
  case 'w':
    return {{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}};
  case 's':
    return {{9, 13}, {32, 32}};
  default:
    return {};
  }
}
std::vector<ScalarRange> canonical_ranges(std::vector<ScalarRange> ranges,
                                          bool negate) {
  std::sort(ranges.begin(), ranges.end());
  std::vector<ScalarRange> merged;
  for (const auto &[first, last] : ranges) {
    if (merged.empty() || first > merged.back().second + 1)
      merged.emplace_back(first, last);
    else
      merged.back().second = std::max(merged.back().second, last);
  }
  if (negate) {
    std::vector<ScalarRange> complement;
    uint32_t cursor = 0;
    for (const auto &[first, last] : merged) {
      if (cursor < first)
        complement.emplace_back(cursor, first - 1);
      cursor = last + 1;
    }
    if (cursor <= 0x10ffff)
      complement.emplace_back(cursor, 0x10ffff);
    merged = std::move(complement);
  }
  return merged;
}
struct ScalarClass {
  std::string pattern;
  bool nonempty;
  std::vector<text::utf8::EncodedScalarRange> encodings;
};
ScalarClass scalar_class(std::vector<ScalarRange> ranges, bool negate,
                         bool capture_encodings = false) {
  const auto merged = canonical_ranges(std::move(ranges), negate);
  // The UTF-8 owner partitions complete scalars into disjoint, prefix-free
  // byte ranges. Once one scalar matches, no alternative can consume different
  // bytes here; discard its internal backtracking frames before repetition.
  std::string out = capture_encodings ? "" : "(?>";
  struct EmitContext {
    std::string &output;
    std::vector<text::utf8::EncodedScalarRange> *encodings;
    bool emitted = false;
  };
  std::vector<text::utf8::EncodedScalarRange> encodings;
  EmitContext context{out, capture_encodings ? &encodings : nullptr};
  const auto emit = [](void *data,
                       const text::utf8::EncodedScalarRange &range) {
    auto &context = *static_cast<EmitContext *>(data);
    auto &out = context.output;
    if (context.encodings) {
      context.encodings->push_back(range);
      context.emitted = true;
      return;
    }
    if (context.emitted)
      append(out, "|");
    context.emitted = true;
    for (std::size_t i = 0; i < range.size; ++i) {
      if (range.lower[i] == range.upper[i])
        append_byte(out, range.lower[i]);
      else {
        append(out, "[");
        append_byte(out, range.lower[i]);
        append(out, "-");
        append_byte(out, range.upper[i]);
        append(out, "]");
      }
    }
  };
  for (const auto &[first, last] : merged)
    if (!text::utf8::visit_scalar_range(first, last, &context, emit))
      throw output_constraint_error({VULFORMER_STATUS_INVALID_ARGUMENT,
                                     "invalid language character range"});
  if (!context.emitted)
    return {"(?!)", false, {}};
  if (!capture_encodings)
    append(out, ")");
  return {std::move(out), true, std::move(encodings)};
}

// One syntax owner shares scalar/range/quantifier parsing between textual
// regex and GBNF. GBNF references are internal numeric groups; public rule
// names never become PCRE syntax. The temporary graph proves consuming
// recursion before the immutable byte pattern is handed to the matcher.
class SyntaxCompiler final {
public:
  SyntaxCompiler(std::string_view source, bool grammar)
      : source_(source), grammar_(grammar) {
    if (source.size() > maximum_language_source_bytes)
      capacity("language source exceeds 64 KiB");
    if (!text::utf8::validate(source))
      invalid("source is not valid UTF-8");
  }
  std::string regex() {
    std::string scratch;
    const auto root = expression(scratch, false);
    if (position_ != source_.size())
      invalid("unexpected closing group");
    resolve_properties();
    std::string out = "\\A(?:";
    append(out, render(root));
    append(out, ")\\z");
    return out;
  }
  std::string grammar(
      std::string_view root,
      std::span<const DelimiterExcludedScalarRule> scalar_rules = {}) {
    const auto root_rule = parse_grammar(root, scalar_rules);
    // Repeated terminal calls otherwise retain a subroutine frame per scalar.
    // Preserve the existing pattern admission bound: expansion may consume only
    // space left by the unexpanded representation, and never expands recursion.
    const auto lower = [&](std::size_t *inline_budget) {
      std::string out = "(?(DEFINE)";
      for (std::size_t i = 0; i < rules_.size(); ++i) {
        append(out, "(?<r" + std::to_string(i) + ">");
        append(out, render(rules_[i].body, inline_budget));
        append(out, ")");
      }
      append(out, ")\\A(?&r" + std::to_string(root_rule) + ")\\z");
      return out;
    };
    auto baseline = lower(nullptr);
    auto inline_budget = maximum_pattern_bytes - baseline.size();
    return inline_budget ? lower(&inline_budget) : baseline;
  }

  GrammarProgram structured_grammar(
      std::string_view root,
      std::span<const DelimiterExcludedScalarRule> scalar_rules) {
    capture_program_ = true;
    const auto root_rule = parse_grammar(root, scalar_rules);
    GrammarProgram program;
    program.root = rules_[root_rule].body;
    program.nodes.reserve(nodes_.size());
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
      auto &node = nodes_[i];
      node.nullable = nullable_nodes_[i];
      if (!productive_nodes_[i]) {
        node.kind = Kind::Never;
      } else if (node.kind == Kind::Alternative) {
        std::erase_if(node.children,
                      [&](auto child) { return !productive_nodes_[child]; });
      } else if (node.kind == Kind::Reference) {
        node.reference = rules_[node.reference].body;
      }
      program.nodes.push_back(std::move(node));
    }
    return program;
  }

private:
  using Kind = GrammarProgram::Kind;
  struct Node : GrammarProgram::Node {
    std::string pattern;
  };
  struct Rule {
    bool defined = false;
    std::size_t body = 0;
  };

  std::size_t parse_grammar(
      std::string_view root,
      std::span<const DelimiterExcludedScalarRule> scalar_rules) {
    skip(true);
    while (position_ < source_.size()) {
      const auto id = rule(name());
      if (rules_[id].defined)
        invalid("duplicate rule");
      skip(false);
      if (!consume("::="))
        invalid("expected ::=");
      std::string code;
      const auto body = expression(code, false);
      rules_[id].defined = true;
      rules_[id].body = body;
      skip(true);
    }
    define_scalar_rules(scalar_rules);
    const auto found = rule_ids_.find(std::string(root));
    if (found == rule_ids_.end())
      invalid("root rule is undefined");
    for (const auto &value : rules_)
      if (!value.defined)
        invalid("referenced rule is undefined");
    resolve_properties();
    check_recursion();
    return found->second;
  }
  void append_pattern(std::string &out, std::string_view pattern) const {
    if (!capture_program_)
      append(out, pattern);
  }
  // Lexical profile policy supplies literals, not executable matcher syntax.
  // The generated terminal remains consuming, so the existing recursion and
  // productivity analysis applies; scalar encoding stays in the UTF-8 owner.
  void define_scalar_rules(
      std::span<const DelimiterExcludedScalarRule> scalar_rules) {
    auto source_bytes = source_.size();
    const auto charge = [&](std::string_view value) {
      if (value.size() > maximum_language_source_bytes - source_bytes)
        capacity("language source and lexical terminals exceed 64 KiB");
      source_bytes += value.size();
    };
    for (const auto &value : scalar_rules) {
      charge(value.name);
      if (value.name.empty() ||
          !std::all_of(value.name.begin(), value.name.end(), name_byte))
        invalid("lexical terminal requires a rule name");
      const auto id = rule(value.name);
      if (rules_[id].defined)
        invalid("lexical terminal redefines a rule");
      std::vector<std::string_view> delimiters;
      for (const auto &delimiter : value.delimiters) {
        charge(delimiter);
        if (delimiter.empty() || !text::utf8::validate(delimiter))
          invalid("lexical delimiter must be nonempty UTF-8");
        delimiters.push_back(delimiter);
      }
      // A shorter exclusion already forbids every longer literal starting
      // with it. Elide those after validating/charging all input. Otherwise
      // PCRE2 hard-partial may stop inside a longer negative assertion before
      // observing that its shorter prefix is already forbidden.
      std::sort(delimiters.begin(), delimiters.end());
      std::string_view previous;
      std::string pattern;
      const auto body = node(Kind::Terminal);
      for (const auto delimiter : delimiters) {
        if (!previous.empty() && delimiter.starts_with(previous)) continue;
        previous = delimiter;
        if (capture_program_) {
          nodes_[body].excluded_delimiters.emplace_back(delimiter);
          continue;
        }
        append(pattern, "(?!");
        for (unsigned char byte : delimiter)
          append_byte(pattern, byte);
        append(pattern, ")");
      }
      auto scalar = scalar_class({{0, 0x10ffff}}, false, capture_program_);
      append(pattern, scalar.pattern);
      nodes_[body].scalar_ranges = std::move(scalar.encodings);
      nodes_[body].pattern = std::move(pattern);
      rules_[id].defined = true;
      rules_[id].body = body;
    }
  }
  [[noreturn]] void invalid(const char *reason) const {
    throw output_constraint_error(make_native_status(
        VULFORMER_STATUS_INVALID_ARGUMENT,
        std::string(grammar_ ? "GBNF: " : "regex: ") + reason +
            " at source byte " + std::to_string(position_)));
  }
  std::size_t node(Kind kind, std::vector<std::size_t> children = {},
                   std::size_t reference = 0, uint32_t minimum = 1,
                   uint32_t maximum = 1) {
    if (nodes_.size() == maximum_language_source_bytes)
      capacity("language syntax exceeds 65536 nodes");
    nodes_.push_back(
        {{kind, std::move(children), reference, minimum, maximum,
          {}, {}, {}, false}, {}});
    return nodes_.size() - 1;
  }
  bool consume(std::string_view text) {
    if (!source_.substr(position_).starts_with(text))
      return false;
    position_ += text.size();
    return true;
  }
  void skip(bool newline) {
    if (!grammar_)
      return;
    while (position_ < source_.size()) {
      const char c = source_[position_];
      if (c == '#') {
        while (position_ < source_.size() && source_[position_] != '\n' &&
               source_[position_] != '\r')
          ++position_;
      } else if (c == ' ' || c == '\t' || (newline && (c == '\n' || c == '\r')))
        ++position_;
      else
        break;
    }
  }
  static bool name_byte(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '-' || c == '_';
  }
  std::string name() {
    const auto first = position_;
    while (position_ < source_.size() && name_byte(source_[position_]))
      ++position_;
    if (position_ == first)
      invalid("expected rule name");
    return std::string(source_.substr(first, position_ - first));
  }
  std::size_t rule(const std::string &name) {
    if (const auto found = rule_ids_.find(name); found != rule_ids_.end())
      return found->second;
    if (rules_.size() == maximum_language_rules)
      capacity("GBNF exceeds 512 rules");
    const auto index = rules_.size();
    rule_ids_.emplace(name, index);
    rules_.emplace_back();
    return index;
  }
  uint32_t scalar() {
    const auto result = text::utf8::decode_scalar(source_.substr(position_));
    if (result.status != text::utf8::DecodeStatus::Scalar)
      invalid("expected Unicode scalar");
    position_ += result.scalar.width;
    return result.scalar.value;
  }
  uint32_t escaped_scalar() {
    if (position_ == source_.size())
      invalid("unfinished escape");
    const char kind = source_[position_++];
    switch (kind) {
    case 'n':
      return '\n';
    case 'r':
      return '\r';
    case 't':
      return '\t';
    case 'f':
      return '\f';
    case 'v':
      return '\v';
    case 'x':
    case 'u':
    case 'U': {
      const std::size_t digits = kind == 'x' ? 2 : kind == 'u' ? 4 : 8;
      if (digits > source_.size() - position_)
        invalid("unfinished scalar escape");
      uint32_t value = 0;
      const auto begin = source_.data() + position_;
      const auto result = std::from_chars(begin, begin + digits, value, 16);
      if (result.ec != std::errc{} || result.ptr != begin + digits ||
          !text::utf8::encode_scalar(value).size)
        invalid("invalid scalar escape");
      position_ += digits;
      return value;
    }
    default:
      if ((kind >= 'a' && kind <= 'z') || (kind >= 'A' && kind <= 'Z') ||
          (kind >= '0' && kind <= '9'))
        invalid("unsupported escape");
      return static_cast<unsigned char>(kind);
    }
  }
  std::vector<ScalarRange> class_item() {
    if (!consume("\\")) {
      const auto c = scalar();
      return {{c, c}};
    }
    if (!grammar_ && position_ < source_.size()) {
      const char c = source_[position_];
      const char folded = c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
      auto ranges = shorthand_ranges(c);
      if (!ranges.empty()) {
        ++position_;
        return canonical_ranges(std::move(ranges), c != folded);
      }
    }
    const auto c = escaped_scalar();
    return {{c, c}};
  }
  ScalarClass character_class() {
    const bool negated = consume("^");
    std::vector<ScalarRange> ranges;
    while (position_ < source_.size() && source_[position_] != ']') {
      auto item = class_item();
      if (position_ + 1 < source_.size() && source_[position_] == '-' &&
          source_[position_ + 1] != ']') {
        ++position_;
        auto end = class_item();
        if (item.size() != 1 || end.size() != 1 ||
            item[0].first != item[0].second || end[0].first != end[0].second ||
            item[0].first > end[0].first)
          invalid("invalid character range");
        item[0].second = end[0].first;
      }
      ranges.insert(ranges.end(), item.begin(), item.end());
    }
    if (!consume("]") || ranges.empty())
      invalid("empty or unfinished character class");
    return scalar_class(std::move(ranges), negated, capture_program_);
  }
  uint32_t integer() {
    uint32_t value = 0;
    const auto begin = source_.data() + position_;
    const auto result =
        std::from_chars(begin, source_.data() + source_.size(), value);
    if (result.ec != std::errc{} || result.ptr == begin || value > 65535)
      invalid("repetition count must be between 0 and 65535");
    position_ = static_cast<std::size_t>(result.ptr - source_.data());
    return value;
  }
  std::size_t expression(std::string &out, bool nested) {
    std::vector<std::size_t> alternatives;
    for (;;) {
      std::vector<std::size_t> sequence;
      skip(nested);
      while (position_ < source_.size()) {
        const char c = source_[position_];
        if (c == '|' || c == ')' ||
            (grammar_ && !nested && (c == '\n' || c == '\r')))
          break;
        append_pattern(out, "(?:");
        const auto begin = out.size();
        auto id = atom(out);
        if (!capture_program_ && nodes_[id].kind == Kind::Terminal)
          nodes_[id].pattern = out.substr(begin);
        append_pattern(out, ")");
        skip(false);
        uint32_t minimum = 1, maximum = 1;
        if (consume("*")) {
          minimum = 0;
          maximum = UINT32_MAX;
          append_pattern(out, "*");
        } else if (consume("+")) {
          maximum = UINT32_MAX;
          append_pattern(out, "+");
        } else if (consume("?")) {
          minimum = 0;
          append_pattern(out, "?");
        } else if (consume("{")) {
          minimum = maximum = integer();
          if (consume(","))
            maximum = position_ < source_.size() && source_[position_] == '}'
                          ? UINT32_MAX
                          : integer();
          if (!consume("}") || maximum < minimum)
            invalid("invalid repetition bounds");
          append_pattern(out, "{" + std::to_string(minimum));
          if (maximum != minimum)
            append_pattern(out,
                   maximum == UINT32_MAX ? "," : "," + std::to_string(maximum));
          append_pattern(out, "}");
        }
        if (maximum == 0)
          id = node(Kind::Empty);
        else if (minimum != 1 || maximum != 1)
          id = node(Kind::Repeat, {id}, 0, minimum, maximum);
        sequence.push_back(id);
        skip(nested);
      }
      alternatives.push_back(node(Kind::Sequence, std::move(sequence)));
      if (!consume("|"))
        break;
      append_pattern(out, "|");
      skip(true);
    }
    return node(Kind::Alternative, std::move(alternatives));
  }
  std::size_t atom(std::string &out) {
    if (consume("(")) {
      if (++nesting_ > maximum_nesting)
        capacity("language group nesting exceeds 128");
      if (!grammar_ && position_ < source_.size() && source_[position_] == '?')
        if (!consume("?:"))
          invalid("unsupported group extension");
      append_pattern(out, "(?:");
      const auto id = expression(out, true);
      append_pattern(out, ")");
      if (!consume(")"))
        invalid("unfinished group");
      --nesting_;
      return id;
    }
    if (consume("[")) {
      auto expression = character_class();
      append_pattern(out, expression.pattern);
      const auto id = node(expression.nonempty ? Kind::Terminal : Kind::Never);
      nodes_[id].scalar_ranges = std::move(expression.encodings);
      return id;
    }
    if (consume(".")) {
      auto expression = scalar_class({{0, 0x10ffff}}, false, capture_program_);
      append_pattern(out, expression.pattern);
      const auto id = node(Kind::Terminal);
      nodes_[id].scalar_ranges = std::move(expression.encodings);
      return id;
    }
    if (grammar_) {
      if (consume("\"")) {
        bool empty = true;
        std::string literal;
        while (position_ < source_.size() && source_[position_] != '"') {
          const auto c = consume("\\") ? escaped_scalar() : scalar();
          if (capture_program_)
            literal += text::utf8::encode_scalar(c).view();
          else
            append_scalar(out, c);
          empty = false;
        }
        if (!consume("\""))
          invalid("unfinished literal");
        const auto id = node(empty ? Kind::Empty : Kind::Terminal);
        nodes_[id].literal = std::move(literal);
        return id;
      }
      const auto id = rule(name());
      append_pattern(out, "(?&r" + std::to_string(id) + ")");
      return node(Kind::Reference, {}, id);
    }
    if (position_ == 0 && consume("^"))
      return node(Kind::Empty);
    if (position_ + 1 == source_.size() && consume("$"))
      return node(Kind::Empty);
    if (consume("\\")) {
      if (position_ < source_.size()) {
        const char c = source_[position_];
        const char folded = c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
        auto ranges = shorthand_ranges(c);
        if (!ranges.empty()) {
          ++position_;
          append_pattern(out, scalar_class(std::move(ranges), c != folded).pattern);
          return node(Kind::Terminal);
        }
      }
      append_scalar(out, escaped_scalar());
      return node(Kind::Terminal);
    }
    if (position_ == source_.size() ||
        std::string_view("*+?{}^$").find(source_[position_]) !=
            std::string_view::npos)
      invalid("unexpected metacharacter");
    append_scalar(out, scalar());
    return node(Kind::Terminal);
  }
  // Resolve finite derivability independently of nullability. A consuming
  // recursive rule may still have no finite result. Remove such branches
  // before partial matching, which otherwise reports their literal prefixes
  // as viable even though no complete string exists.
  void resolve_properties() {
    std::vector<bool> nullable(rules_.size()), productive(rules_.size());
    nullable_nodes_.assign(nodes_.size(), false);
    productive_nodes_.assign(nodes_.size(), false);
    bool changed;
    do {
      for (std::size_t i = 0; i < nodes_.size(); ++i) {
        const auto &n = nodes_[i];
        bool empty = n.kind == Kind::Empty;
        bool finite = empty || n.kind == Kind::Terminal;
        if (n.kind == Kind::Reference) {
          empty = nullable[n.reference];
          finite = productive[n.reference];
        }
        if (n.kind == Kind::Repeat) {
          empty = n.minimum == 0 || nullable_nodes_[n.children[0]];
          finite = n.minimum == 0 || productive_nodes_[n.children[0]];
        }
        if (n.kind == Kind::Sequence) {
          empty = finite = true;
          for (auto child : n.children) {
            empty = empty && nullable_nodes_[child];
            finite = finite && productive_nodes_[child];
          }
        }
        if (n.kind == Kind::Alternative)
          for (auto child : n.children) {
            empty = empty || nullable_nodes_[child];
            finite = finite || productive_nodes_[child];
          }
        nullable_nodes_[i] = empty;
        productive_nodes_[i] = finite;
      }
      changed = false;
      for (std::size_t i = 0; i < rules_.size(); ++i) {
        if (!nullable[i] && nullable_nodes_[rules_[i].body])
          nullable[i] = changed = true;
        if (!productive[i] && productive_nodes_[rules_[i].body])
          productive[i] = changed = true;
      }
    } while (changed);
  }
  // Render one productive syntax node. The optional compile-time budget permits
  // direct repeated-terminal expansion without growing beyond the old bound;
  // all other references and their recursion remain subroutine calls.
  std::string render(std::size_t id, std::size_t *inline_budget = nullptr) const {
    if (!productive_nodes_[id])
      return "(?!)";
    const auto &n = nodes_[id];
    if (n.kind == Kind::Empty)
      return {};
    if (n.kind == Kind::Terminal)
      return n.pattern;
    if (n.kind == Kind::Reference)
      return "(?&r" + std::to_string(n.reference) + ")";
    if (n.kind == Kind::Repeat && !productive_nodes_[n.children[0]])
      return {};
    std::string out = "(?:";
    bool first = true;
    for (auto child : n.children) {
      if (n.kind == Kind::Alternative && !productive_nodes_[child])
        continue;
      if (n.kind == Kind::Alternative && !first)
        append(out, "|");
      auto code = render(child, inline_budget);
      if (inline_budget && n.kind == Kind::Repeat && n.maximum > 1 &&
          nodes_[child].kind == Kind::Reference) {
        const auto &body = nodes_[rules_[nodes_[child].reference].body];
        if (body.kind == Kind::Terminal) {
          // Compiler-owned terminals have no captures or recursive references;
          // replacing this call preserves matching and hard-partial ordering.
          const auto growth = body.pattern.size() > code.size()
              ? body.pattern.size() - code.size() : 0;
          if (growth <= *inline_budget) {
            *inline_budget -= growth;
            code = body.pattern;
          }
        }
      }
      append(out, code);
      first = false;
    }
    append(out, ")");
    if (n.kind == Kind::Repeat) {
      if (n.minimum == 0 && n.maximum == UINT32_MAX)
        append(out, "*");
      else if (n.minimum == 1 && n.maximum == UINT32_MAX)
        append(out, "+");
      else if (n.minimum == 0 && n.maximum == 1)
        append(out, "?");
      else {
        append(out, "{" + std::to_string(n.minimum));
        if (n.maximum != n.minimum)
          append(out, n.maximum == UINT32_MAX
                          ? ","
                          : "," + std::to_string(n.maximum));
        append(out, "}");
      }
    }
    return out;
  }
  void check_recursion() {
    std::vector<std::vector<std::size_t>> edges(rules_.size());
    const auto collect = [&](auto &&self, std::size_t id,
                             auto &result) -> void {
      const auto &n = nodes_[id];
      if (n.kind == Kind::Reference)
        result.push_back(n.reference);
      else
        for (auto child : n.children) {
          self(self, child, result);
          if (n.kind == Kind::Sequence && !nullable_nodes_[child])
            break;
        }
    };
    for (std::size_t i = 0; i < rules_.size(); ++i)
      collect(collect, rules_[i].body, edges[i]);
    std::vector<unsigned char> color(rules_.size());
    const auto visit = [&](auto &&self, std::size_t id) -> void {
      if (color[id] == 1)
        invalid("non-consuming recursive cycle");
      if (color[id] == 2)
        return;
      color[id] = 1;
      for (auto next : edges[id])
        self(self, next);
      color[id] = 2;
    };
    for (std::size_t i = 0; i < rules_.size(); ++i)
      visit(visit, i);
  }
  const std::string_view source_;
  const bool grammar_;
  bool capture_program_ = false;
  std::size_t position_ = 0, nesting_ = 0;
  std::vector<Node> nodes_;
  std::vector<bool> nullable_nodes_, productive_nodes_;
  std::map<std::string, std::size_t> rule_ids_;
  std::vector<Rule> rules_;
};
} // namespace
std::string quote_gbnf_literal(std::string_view value) {
  if (!text::utf8::validate(value))
    throw output_constraint_error(
        {VULFORMER_STATUS_INVALID_ARGUMENT, "GBNF literal is not valid UTF-8"});
  std::string out = "\"";
  for (unsigned char byte : value) {
    if (byte < 32)
      append_byte(out, byte);
    else {
      if (byte == '"' || byte == '\\')
        append(out, "\\");
      const char literal = static_cast<char>(byte);
      append(out, {&literal, 1});
    }
  }
  append(out, "\"");
  return out;
}
std::string compile_regex_pattern(std::string_view source) {
  return SyntaxCompiler(source, false).regex();
}
std::string compile_gbnf_pattern(std::string_view source,
                                 std::string_view root) {
  return SyntaxCompiler(source, true).grammar(root);
}
std::string compile_gbnf_pattern(
    std::string_view source, std::string_view root,
    std::span<const DelimiterExcludedScalarRule> scalar_rules) {
  return SyntaxCompiler(source, true).grammar(root, scalar_rules);
}
GrammarProgram compile_structured_grammar(
    std::string_view source, std::string_view root,
    std::span<const DelimiterExcludedScalarRule> scalar_rules) {
  return SyntaxCompiler(source, true).structured_grammar(root, scalar_rules);
}
} // namespace vulformer::constraints
