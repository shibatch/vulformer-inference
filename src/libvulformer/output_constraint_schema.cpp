#include "output_constraint_schema.hpp"
#include "core/native_status.hpp"
#include "core/json/json_document.hpp"
#include "output_constraint_syntax.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string_view>
#include <vector>
#include <vulformer/output_constraint.hpp>

namespace vulformer::constraints {
namespace {
using Json = nlohmann::json;
constexpr std::string_view never = R"([^\x00-\U0010FFFF])";
constexpr uint32_t unbounded = UINT32_MAX;

// The reference converter's declaration scope is the original root properties
// map (or root map if absent). Resolving a $ref here would change its semantics.
template<class Value>
SchemaParameterValueKind declared_parameter_kind(const Value &root, std::string_view name) {
  using Kind = SchemaParameterValueKind;
  if (!root.is_object()) return Kind::Untyped;
  const auto properties = root.find("properties");
  const auto &config = properties == root.end() ? root : *properties;
  if (!config.is_object()) return Kind::Untyped;
  const auto member = config.find(name);
  if (member == config.end() || !member->is_object()) return Kind::Untyped;
  const auto type = member->find("type");
  if (type == member->end()) return Kind::Untyped;
  if (!type->is_string()) return Kind::Unsupported;
  const auto &value = type->template get_ref<const std::string &>();
  if (value == "string") return Kind::String;
  if (value == "null") return Kind::Null;
  if (value == "boolean") return Kind::Boolean;
  if (value == "integer") return Kind::Integer;
  if (value == "number") return Kind::Number;
  if (value == "array") return Kind::Array;
  if (value == "object") return Kind::Object;
  return Kind::Unsupported;
}
bool annotation(std::string_view key) {
  return key == "title" || key == "description" || key == "default" ||
         key == "examples" || key == "$schema" || key == "$defs";
}
[[noreturn]] void invalid(std::string_view path, std::string_view reason) {
  throw output_constraint_error(make_native_status(
      VULFORMER_STATUS_INVALID_ARGUMENT,
      "JSON Schema: " + std::string(reason) + " at " + std::string(path)));
}
std::string alternative(const std::vector<std::string> &values) {
  if (values.empty())
    return std::string(never);
  std::string result = "(";
  for (const auto &value : values) {
    if (result.size() > 1)
      result += " | ";
    result += value;
  }
  return result + ")";
}
std::string repeat(uint32_t minimum, uint32_t maximum) {
  if (minimum == 0 && maximum == unbounded)
    return "*";
  if (minimum == 1 && maximum == unbounded)
    return "+";
  if (minimum == maximum)
    return "{" + std::to_string(minimum) + "}";
  return "{" + std::to_string(minimum) + "," +
         (maximum == unbounded ? "" : std::to_string(maximum)) + "}";
}
// Fixed-width nonnegative decimal intervals. Each boundary recurses over at
// most 19 digits; full interior spans collapse into a digit class and repeat.
std::string digit_interval(std::string_view low, std::string_view high) {
  if (low.empty())
    return "\"\"";
  if (low == high)
    return quote_gbnf_literal(low);
  if (low.substr(1).find_first_not_of('0') == low.npos &&
      high.substr(1).find_first_not_of('9') == high.npos) {
    std::string result = "[";
    result += low.front();
    result += '-';
    result += high.front();
    result += ']';
    if (low.size() > 1)
      result += " [0-9]" + repeat(static_cast<uint32_t>(low.size() - 1),
                                  static_cast<uint32_t>(low.size() - 1));
    return result;
  }
  if (low.front() == high.front())
    return quote_gbnf_literal(low.substr(0, 1)) + " " +
           digit_interval(low.substr(1), high.substr(1));
  const auto tail = low.size() - 1;
  std::vector<std::string> terms{
      quote_gbnf_literal(low.substr(0, 1)) + " " +
          digit_interval(low.substr(1), std::string(tail, '9')),
      quote_gbnf_literal(high.substr(0, 1)) + " " +
          digit_interval(std::string(tail, '0'), high.substr(1))};
  if (low.front() + 1 < high.front()) {
    std::string middle = "[";
    middle += static_cast<char>(low.front() + 1);
    middle += '-';
    middle += static_cast<char>(high.front() - 1);
    middle += "]";
    if (tail)
      middle += " [0-9]" + repeat(static_cast<uint32_t>(tail),
                                  static_cast<uint32_t>(tail));
    terms.push_back(std::move(middle));
  }
  return alternative(terms);
}
std::string unsigned_interval(uint64_t low, uint64_t high) {
  const auto first = std::to_string(low), last = std::to_string(high);
  std::vector<std::string> terms;
  for (auto width : {first.size(), last.size()}) {
    const auto lower =
        width == first.size() ? first : "1" + std::string(width - 1, '0');
    const auto upper = width == last.size() ? last : std::string(width, '9');
    terms.push_back(digit_interval(lower, upper));
    if (first.size() == last.size())
      break;
  }
  if (first.size() + 1 < last.size())
    terms.push_back("[1-9] [0-9]" +
                    repeat(static_cast<uint32_t>(first.size()),
                           static_cast<uint32_t>(last.size() - 2)));
  return alternative(terms);
}
uint64_t magnitude(int64_t value) {
  return value >= 0 ? static_cast<uint64_t>(value)
                    : static_cast<uint64_t>(-(value + 1)) + 1;
}
std::string integer_interval(int64_t low, int64_t high) {
  if (low > high)
    return std::string(never);
  std::vector<std::string> terms;
  if (low < 0)
    terms.push_back("\"-\" " +
                    unsigned_interval(magnitude(std::min<int64_t>(high, -1)),
                                      magnitude(low)));
  if (high >= 0)
    terms.push_back(
        unsigned_interval(static_cast<uint64_t>(std::max<int64_t>(low, 0)),
                          static_cast<uint64_t>(high)));
  return alternative(terms);
}
// Low integer bits that a binary64 conversion cannot retain exactly. Reuse
// this lattice for interval endpoints and finite literal representability.
uint64_t binary64_integer_mask(uint64_t value) {
  const auto bits = std::bit_width(value);
  const auto shift = bits > std::numeric_limits<double>::digits
      ? bits - std::numeric_limits<double>::digits : 0;
  return (UINT64_C(1) << shift) - 1;
}
// Lower a nonnegative real interval with integral endpoints. Select plain
// decimal spellings: interior integer parts allow any fractional digits, while
// the inclusive upper endpoint allows only zero digits. Exact endpoints must
// not be rounded before deciding the wire representation's valid interval.
std::string decimal_magnitude(uint64_t low, std::optional<uint64_t> high,
                              bool binary64) {
  // Move endpoints inward before the wire converter rounds generated values.
  // Input magnitudes are at most 2^63, so upward alignment fits uint64_t.
  // This removes no representable semantic value from the original interval.
  if (binary64) {
    low += (UINT64_C(0) - low) & binary64_integer_mask(low);
    if (high) *high &= ~binary64_integer_mask(*high);
  }
  if (high && low > *high) return std::string(never);
  constexpr std::string_view fraction = " (\".\" [0-9]+)?";
  if (!high) {
    const auto first = std::to_string(low);
    const auto integers = alternative({
        digit_interval(first, std::string(first.size(), '9')),
        "[1-9] [0-9]" + repeat(static_cast<uint32_t>(first.size()), unbounded)});
    return integers + std::string(fraction);
  }
  std::vector<std::string> terms;
  if (low < *high)
    terms.push_back(unsigned_interval(low, *high - 1) + std::string(fraction));
  terms.push_back(quote_gbnf_literal(std::to_string(*high)) + " (\".\" \"0\"+)?");
  return alternative(terms);
}
// Split signed real intervals at zero and reuse the existing exact magnitude
// conversion, including INT64_MIN. Construction is bounded by endpoint digit
// counts; sampling executes the same prepared matcher as every other schema.
std::string number_interval(std::optional<int64_t> low,
                            std::optional<int64_t> high, bool binary64 = false) {
  if (low && high && *low > *high)
    return std::string(never);
  std::vector<std::string> terms;
  if (!high || *high >= 0)
    terms.push_back(decimal_magnitude(
        low && *low > 0 ? static_cast<uint64_t>(*low) : 0,
        high ? std::optional<uint64_t>(static_cast<uint64_t>(*high)) : std::nullopt,
        binary64));
  if (!low || *low < 0)
    terms.push_back("\"-\" " + decimal_magnitude(
        high && *high < 0 ? magnitude(*high) : 0,
        low ? std::optional<uint64_t>(magnitude(*low)) : std::nullopt,
        binary64));
  return alternative(terms);
}
bool has_type(const Json &value, std::string_view type) {
  if (type == "string")
    return value.is_string();
  if (type == "boolean")
    return value.is_boolean();
  if (type == "null")
    return value.is_null();
  if (type == "array")
    return value.is_array();
  if (type == "object")
    return value.is_object();
  if (type == "number")
    return value.is_number();
  if (type == "integer")
    return value.is_number_integer() ||
           (value.is_number_float() && std::isfinite(value.get<double>()) &&
            std::floor(value.get<double>()) == value.get<double>());
  return false;
}

// Lower one immutable schema graph through shared assertion/rule machinery.
// Literal context belongs to each graph use, so a referenced schema can appear
// in raw parameters and nested JSON without aliasing either representation.
class SchemaCompiler final {
public:
  SchemaCompiler(const Json &root, std::string rule_namespace,
                 const SchemaWireFormat &format)
      : root_(root), namespace_(std::move(rule_namespace)), format_(format) {
    if (root.dump().size() > 65536)
      throw output_constraint_error(
          make_native_status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                             "JSON Schema source exceeds 64 KiB"));
    if (format_.root_parameters) {
      const auto &layout = *format_.root_parameters;
      if (!format_.raw_string_delimiter.empty() || format_.bare_object_keys ||
          format_.null_literal != "null" || layout.member_prefix.empty() ||
          layout.name_suffix.empty() || layout.value_suffix.empty())
        invalid("#", "parameter layout requires JSON nested values and nonempty framing");
      for (const auto &literal : layout.reserved_literals)
        if (!literal.starts_with('<'))
          invalid("#", "parameter layout reserves markup controls starting with '<'");
      if (!std::any_of(layout.reserved_literals.begin(), layout.reserved_literals.end(),
                       [&](const auto &literal) { return layout.value_suffix.ends_with(literal); }))
        invalid("#", "parameter value suffix must end at its closing markup control");
      if (layout.declared_parameter_types && root_.is_object()) {
        const auto &config = root_.contains("properties") ? root_.at("properties") : root_;
        if (config.is_object())
          for (auto it = config.begin(); it != config.end(); ++it)
            if (parameter_wire_type(root_,it.key()) == SchemaParameterValueKind::Unsupported)
              unrepresentable(std::string(root_.contains("properties") ? "#/properties" : "#") +
                                  (Json::json_pointer{} / it.key()).to_string(),
                  "direct type metadata requires unsupported non-JSON literal evaluation");
      }
    }
  }
  JsonSchemaGrammar lower(bool root_object_only) {
    const auto start = schema(root_, "#", root_object_only ? Location::ObjectRoot : Location::Value);
    const auto ws = ref("json-ws");
    std::string grammar = ref("root") + " ::= " + ws + " " + start + " " + ws + "\n";
    // Builtin references are formed structurally, not by replacing text in an
    // emitted grammar: a user's literal may itself contain a builtin name.
    grammar += ws + " ::= \"\"\n";
    std::vector<DelimiterExcludedScalarRule> scalar_rules;
    // Both representations count semantic Unicode scalars. JSON escape pairs
    // are one unit; raw framing excludes its delimiter through the same syntax
    // owner's internal scalar terminal rather than a second string matcher.
    if (format_.raw_string_delimiter.empty()) {
      const std::string raw = format_.root_parameters
          ? R"GBNF([^\x00-\x1F"\\<])GBNF" : R"GBNF([^\x00-\x1F"\\])GBNF";
      grammar += ref("json-char") + " ::= " + raw + R"GBNF( | "\\" (["\\/bfnrt] | "u" ([0-9a-cA-Ce-fE-F] [0-9a-fA-F]{3} | [dD] [0-7] [0-9a-fA-F]{2} | [dD] [89aAbB] [0-9a-fA-F]{2} "\\u" [dD] [c-fC-F] [0-9a-fA-F]{2}))
)GBNF";
    } else
      scalar_rules.push_back(
          {ref("json-char"), {format_.raw_string_delimiter, std::string(1, '\0')}});
    if (format_.root_parameters) {
      const auto &layout = *format_.root_parameters;
      auto reserved = layout.reserved_literals;
      reserved.push_back(std::string(1, '\0'));
      scalar_rules.push_back({ref("parameter-char"), reserved});
      auto first = reserved;
      // Exclude a complete value only at its first scalar, including its exact
      // closing frame. A longer value beginning with that word remains valid.
      for (const auto &value : layout.forbidden_string_values)
        first.push_back(value + layout.value_suffix);
      scalar_rules.push_back({ref("parameter-first"), std::move(first)});
      reserved.push_back(layout.name_suffix);
      scalar_rules.push_back({ref("parameter-name-char"), std::move(reserved)});
    }
    const auto delimiter = quote_gbnf_literal(string_delimiter());
    grammar += ref("json-string") + " ::= " + delimiter + " " +
               ref("json-char") + "* " + delimiter + "\n";
    grammar += ref("json-number") + R"GBNF( ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
)GBNF";
    grammar += ref("json-value") + " ::= " + ref("json-string") + " | " +
               ref("json-number") + " | \"true\" | \"false\" | " +
               quote_gbnf_literal(format_.null_literal) + " | " +
               ref("json-array") + " | " + ref("json-object") + "\n";
    grammar += ref("json-array") + " ::= \"[\" " + ws + " (" + ref("json-value") +
               " (" + ws + " \",\" " + ws + " " + ref("json-value") + ")*)? " +
               ws + " \"]\"\n";
    const auto key = ref(format_.bare_object_keys ? "json-key" : "json-string");
    if (format_.bare_object_keys)
      grammar += key + R"GBNF( ::= [^\x00{}\[\],:]*
)GBNF";
    grammar += ref("json-object") + " ::= \"{\" " + ws + " (" + key +
               " " + ws + " \":\" " + ws + " " + ref("json-value") + " (" + ws +
               " \",\" " + ws + " " + key + " " + ws + " \":\" " +
               ws + " " + ref("json-value") + ")*)? " + ws + " \"}\"\n";
    for (const auto &body : bodies_)
      grammar += body.first + " ::= " + body.second + "\n";
    return {ref("root"), std::move(grammar), std::move(scalar_rules)};
  }

private:
  // Number conversion belongs to the original direct declaration, including
  // when the same assertion node is visited as a nested JSON value elsewhere.
  enum class Location { Value, ObjectRoot, Parameter, UntypedParameter, NumberParameter };
  static bool direct_parameter(Location location) noexcept {
    return location == Location::Parameter || location == Location::UntypedParameter ||
        location == Location::NumberParameter;
  }
  bool parameter_object(Location location) const noexcept {
    return location == Location::ObjectRoot && format_.root_parameters.has_value();
  }
  // Bind a member's wire conversion before traversing its schema assertions.
  // An unresolved declaration can faithfully carry strings and universal null,
  // even when schema refs/unions independently describe additional value types.
  Location parameter_location(std::string_view name) const {
    if (format_.root_parameters->declared_parameter_types) {
      const auto kind = parameter_wire_type(root_,name);
      if (kind == SchemaParameterValueKind::Untyped) return Location::UntypedParameter;
      if (kind == SchemaParameterValueKind::Number) return Location::NumberParameter;
    }
    return Location::Parameter;
  }
  // Length is semantic Unicode scalars. The special first unit excludes only
  // complete reserved values; later units keep the ordinary framing guard.
  std::string parameter_string(uint32_t low, uint32_t high) const {
    if (low > high) return std::string(never);
    const auto &forbidden = format_.root_parameters->forbidden_string_values;
    const bool empty = low == 0 &&
        std::find(forbidden.begin(), forbidden.end(), "") == forbidden.end();
    if (!high) return empty ? "\"\"" : std::string(never);
    auto body = ref("parameter-first") + " " + ref("parameter-char") +
        repeat(low ? low - 1 : 0, high == unbounded ? high : high - 1);
    return empty ? "(\"\" | " + body + ")" : body;
  }
  // Dictionary roots use the same frame and value rule for each dynamic name;
  // the enclosing object assertion chooses that value rule, not a parser here.
  std::string parameter_dictionary(std::string value) const {
    const auto &layout = *format_.root_parameters;
    return "(" + quote_gbnf_literal(layout.member_prefix) + " " +
        ref("parameter-name-char") + "* " +
        quote_gbnf_literal(layout.name_suffix + layout.value_prefix) + " " +
        value + " " + quote_gbnf_literal(layout.value_suffix + layout.member_separator) + ")*";
  }
  // Unconstrained direct parameters select raw strings, a valid generation
  // family; nested unconstrained values keep the established JSON language.
  std::string any_value(Location location) const {
    if (parameter_object(location))
      return parameter_dictionary(parameter_string(0, unbounded));
    if (direct_parameter(location) && format_.root_parameters)
      return parameter_string(0, unbounded);
    return ref(location == Location::ObjectRoot ? "json-object" : "json-value");
  }
  // Raw names have no escaping convention. Reject an ambiguous finite name
  // with its schema path rather than changing the protocol-visible name.
  std::string parameter_header(std::string_view name, const std::string &path) const {
    const auto &layout = *format_.root_parameters;
    const auto closed = std::string(name) + layout.name_suffix;
    if (name.find('\0') != name.npos || closed.find(layout.name_suffix) != name.size())
      unrepresentable(path, "parameter name contains NUL or its framing delimiter");
    for (const auto &literal : layout.reserved_literals)
      if (name.find(literal) != name.npos)
        unrepresentable(path, "parameter name contains a reserved markup control");
    return layout.member_prefix + closed + layout.value_prefix;
  }
  // Direct scalar spellings come from the frame policy; compound values use
  // the common JSON serializer. A raw string cannot be repaired by quoting it.
  std::string parameter_literal(const Json &value, const std::string &path,
                                Location location = Location::Parameter) const {
    const auto &layout = *format_.root_parameters;
    if (location == Location::UntypedParameter && !value.is_string() && !value.is_null())
      unrepresentable(path, "direct value has no declared conversion for its semantic type");
    if (location == Location::NumberParameter && value.is_number_integer()) {
      const auto integer = value.is_number_unsigned() ? value.get<uint64_t>() : magnitude(value.get<int64_t>());
      if (integer & binary64_integer_mask(integer))
        unrepresentable(path, "number literal has no exact binary64 representation");
    }
    if (value.is_null()) return location == Location::UntypedParameter ? "null" : layout.null_literal;
    if (value.is_boolean()) return value.get<bool>() ? layout.true_literal : layout.false_literal;
    if (!value.is_string()) return value_literal(value, path);
    const auto &text = value.get_ref<const std::string &>();
    if (text.find('\0') != text.npos ||
        std::find(layout.forbidden_string_values.begin(),
                  layout.forbidden_string_values.end(), text) != layout.forbidden_string_values.end())
      unrepresentable(path, "raw parameter string has a reserved value or NUL");
    const auto closed = text + layout.value_suffix;
    for (const auto &literal : layout.reserved_literals)
      if (closed.find(literal) < text.size())
        unrepresentable(path, "raw parameter string contains a reserved markup control");
    return text;
  }
  std::string_view string_delimiter() const noexcept {
    return format_.raw_string_delimiter.empty()
               ? std::string_view("\"")
               : std::string_view(format_.raw_string_delimiter);
  }
  [[noreturn]] static void unrepresentable(std::string_view path,
                                          std::string_view reason) {
    throw output_constraint_error(make_native_status(
        VULFORMER_STATUS_UNSUPPORTED,
        "schema wire literal: " + std::string(reason) + " at " + std::string(path)));
  }
  std::string string_literal(std::string_view value,
                              const std::string &path) const {
    if (format_.raw_string_delimiter.empty())
      return json::write(Json(value), format_.root_parameters
          ? json::StringEscaping::EscapeLessThan : json::StringEscaping::Standard);
    auto body_and_close = std::string(value) + format_.raw_string_delimiter;
    if (value.find('\0') != value.npos ||
        body_and_close.find(format_.raw_string_delimiter) != value.size())
      unrepresentable(path, "raw string contains NUL or its framing delimiter");
    return format_.raw_string_delimiter + body_and_close;
  }
  std::string key_literal(std::string_view value,
                           const std::string &path) const {
    if (!format_.bare_object_keys)
      return string_literal(value, path);
    if (value.find('\0') != value.npos ||
        value.find_first_of("{}[],:") != value.npos)
      unrepresentable(path, "bare key contains NUL or a structural separator");
    return std::string(value);
  }
  // Formatting policy changes only the representation, never const/enum or
  // nested assertion meaning. The original JSON path retains one dump call.
  std::string value_literal(const Json &value, const std::string &path,
                            Location location = Location::Value) const {
    if (direct_parameter(location) && format_.root_parameters)
      return parameter_literal(value, path, location);
    if (parameter_object(location) && value.is_object()) {
      std::string result;
      for (auto it = value.begin(); it != value.end(); ++it) {
        const auto member_path = path + (Json::json_pointer{} / it.key()).to_string();
        result += parameter_header(it.key(), member_path) +
                  parameter_literal(it.value(), member_path, parameter_location(it.key())) + format_.root_parameters->value_suffix +
                  format_.root_parameters->member_separator;
      }
      return result;
    }
    if (format_.raw_string_delimiter.empty() && !format_.bare_object_keys &&
        format_.null_literal == "null")
      return json::write(value, format_.root_parameters
          ? json::StringEscaping::EscapeLessThan : json::StringEscaping::Standard);
    if (value.is_string())
      return string_literal(value.get_ref<const std::string &>(), path);
    if (value.is_null())
      return format_.null_literal;
    if (value.is_array()) {
      std::string result = "[";
      for (std::size_t i = 0; i < value.size(); ++i) {
        if (i) result += ',';
        result += value_literal(value[i], path + "/" + std::to_string(i));
      }
      return result + "]";
    }
    if (value.is_object()) {
      std::string result = "{";
      for (auto it = value.begin(); it != value.end(); ++it) {
        if (it != value.begin()) result += ',';
        const auto member_path = path + (Json::json_pointer{} / it.key()).to_string();
        result += key_literal(it.key(), member_path) + ":" +
                  value_literal(it.value(), member_path);
      }
      return result + "}";
    }
    return value.dump();
  }
  std::string ref(std::string_view name) const {
    return namespace_.empty() ? std::string(name)
                              : namespace_ + "-" + std::string(name);
  }
  std::size_t new_rule() {
    // Root and builtin rules (including an implicit raw scalar) share the
    // frontend's budget; bare-key formatting contributes one additional rule.
    const auto builtin_count = (format_.bare_object_keys ? 9U : 8U) +
                               (format_.root_parameters ? 3U : 0U);
    if (bodies_.size() == maximum_language_rules - builtin_count)
      throw output_constraint_error(make_native_status(
          VULFORMER_STATUS_CAPACITY_EXCEEDED,
          "JSON Schema exceeds bounded grammar rule capacity"));
    const auto id = bodies_.size();
    bodies_.emplace_back(ref("s" + std::to_string(id)), "");
    return id;
  }
  std::string auxiliary(std::string body) {
    const auto id = new_rule();
    bodies_[id].second = std::move(body);
    return bodies_[id].first;
  }
  uint32_t count(const Json &node, const char *key, uint32_t fallback,
                 std::string_view path) const {
    if (!node.contains(key))
      return fallback;
    const auto &value = node.at(key);
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<int64_t>() < 0) ||
        value.get<uint64_t>() > 65535)
      invalid(path, std::string(key) + " must be an integer in [0,65535]");
    return value.get<uint32_t>();
  }
  int64_t bound(const Json &node, const char *key, int64_t fallback,
                std::string_view path) const {
    if (!node.contains(key))
      return fallback;
    const auto &value = node.at(key);
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() && value.get<uint64_t>() > INT64_MAX))
      invalid(path, std::string(key) + " requires a signed64 integer bound");
    return value.get<int64_t>();
  }
  std::vector<std::string> types(const Json &node,
                                 std::string_view path) const {
    if (!node.contains("type"))
      return {};
    const auto &value = node.at("type");
    std::vector<std::string> result;
    if (value.is_string())
      result.push_back(value.get<std::string>());
    else if (value.is_array() && !value.empty()) {
      for (const auto &item : value) {
        if (!item.is_string())
          invalid(path, "type alternatives must be strings");
        result.push_back(item.get<std::string>());
      }
    } else
      invalid(path, "type must be a string or nonempty string array");
    std::set<std::string> unique;
    for (const auto &type : result)
      if ((type != "null" && type != "boolean" && type != "string" &&
           type != "number" && type != "integer" && type != "array" &&
           type != "object") ||
          !unique.insert(type).second)
        invalid(path, "unknown or duplicate type alternative");
    return result;
  }
  void keys(const Json &node, std::string_view path,
            const std::set<std::string> &allowed) const {
    for (auto it = node.begin(); it != node.end(); ++it)
      if (!annotation(it.key()) && !allowed.contains(it.key()))
        invalid(path, "unsupported keyword or combination: " + it.key());
  }
  std::string object(const Json &node, const std::string &path, Location location) {
    // Keep the declared-property generation family without rewriting an open
    // source schema as closed. Undeclared required names use its additional
    // value schema. With no named members, the same policy emits a dictionary.
    std::optional<std::string> additional;
    if (node.contains("additionalProperties")) {
      const auto &value = node.at("additionalProperties");
      if (!value.is_boolean() && !value.is_object())
        invalid(path, "additionalProperties must be a schema");
      if (value != Json(false))
        additional = schema(value, path + "/additionalProperties",
                            parameter_object(location)
                                ? (format_.root_parameters->declared_parameter_types
                                       ? Location::UntypedParameter : Location::Parameter)
                                : Location::Value);
    } else {
      additional = any_value(parameter_object(location) ? Location::Parameter : Location::Value);
    }
    if (node.contains("properties") && !node.at("properties").is_object())
      invalid(path, "properties must be an object");
    const Json empty = Json::object();
    const auto &properties =
        node.contains("properties") ? node.at("properties") : empty;
    std::set<std::string> required;
    if (node.contains("required")) {
      if (!node.at("required").is_array())
        invalid(path, "required must be a string array");
      for (const auto &name : node.at("required"))
        if (!name.is_string() ||
            !required.insert(name.get<std::string>()).second)
          invalid(path, "required names must be unique strings");
    }
    std::vector<std::pair<std::string, std::string>> members;
    for (auto it = properties.begin(); it != properties.end(); ++it)
      members.emplace_back(
          it.key(), schema(it.value(),
                           path + "/properties" +
                               (Json::json_pointer{} / it.key()).to_string(),
                           parameter_object(location) ? parameter_location(it.key()) : Location::Value));
    for (const auto &name : required)
      if (!properties.contains(name)) {
        if (!additional)
          return std::string(never);
        members.emplace_back(name, *additional);
      }
    if (members.size() != properties.size())
      std::sort(members.begin(), members.end());
    // Two suffix states encode whether a comma is already needed: O(P+R)
    // rules for declared and required-only names, independent of permutations.
    const auto ws = ref("json-ws");
    if (members.empty() && additional) {
      if (parameter_object(location)) return parameter_dictionary(*additional);
      const auto key = ref(format_.bare_object_keys ? "json-key" : "json-string");
      const auto member = key + " " + ws + " \":\" " + ws + " " + *additional;
      return "\"{\" " + ws + " (" + member + " (" + ws + " \",\" " + ws +
             " " + member + ")*)? " + ws + " \"}\"";
    }
    std::string fresh = "\"\"", comma = "\"\"";
    for (auto i = members.size(); i > 0; --i) {
      const auto &[name, value] = members[i - 1];
      const auto member_path = properties.contains(name)
          ? path + "/properties" + (Json::json_pointer{} / name).to_string()
          : path + "/required";
      const auto member = parameter_object(location)
          ? quote_gbnf_literal(parameter_header(name, member_path)) + " " + value +
                " " + quote_gbnf_literal(format_.root_parameters->value_suffix +
                                          format_.root_parameters->member_separator)
          : quote_gbnf_literal(key_literal(name, member_path)) +
                " " + ws + " \":\" " + ws + " " + value;
      const bool mandatory = required.contains(name);
      if (parameter_object(location)) {
        // Each framed member owns its separator. One suffix state suffices;
        // nested JSON retains the existing two-state comma construction.
        const auto included = member + " " + fresh;
        fresh = auxiliary(mandatory ? included : "(" + fresh + " | " + included + ")");
        continue;
      }
      const auto with_first = member + " " + comma;
      const auto with_comma = ws + " \",\" " + ws + " " + member + " " + comma;
      fresh = auxiliary(mandatory ? with_first
                                  : "(" + fresh + " | " + with_first + ")");
      comma = auxiliary(mandatory ? with_comma
                                  : "(" + comma + " | " + with_comma + ")");
    }
    return parameter_object(location) ? fresh : "\"{\" " + ws + " " + fresh + " " + ws + " \"}\"";
  }
  // Assertions are representation independent. Only direct scalar spellings
  // change; entering a compound parameter resets its children to nested JSON.
  std::string typed(const Json &node, const std::string &type,
                    const std::string &path, Location location) {
    if (type == "null")
      return quote_gbnf_literal(location == Location::UntypedParameter ? "null" :
          direct_parameter(location) && format_.root_parameters
          ? format_.root_parameters->null_literal : format_.null_literal);
    if (type == "boolean")
      return direct_parameter(location) && format_.root_parameters
          ? alternative({quote_gbnf_literal(format_.root_parameters->false_literal),
                         quote_gbnf_literal(format_.root_parameters->true_literal)})
          : "(\"false\" | \"true\")";
    if (type == "number") {
      if (!node.contains("minimum") && !node.contains("maximum"))
        return ref("json-number");
      return number_interval(
          node.contains("minimum")
              ? std::optional<int64_t>(bound(node, "minimum", 0, path)) : std::nullopt,
          node.contains("maximum")
              ? std::optional<int64_t>(bound(node, "maximum", 0, path)) : std::nullopt,
          location == Location::NumberParameter);
    }
    if (type == "integer")
      return integer_interval(bound(node, "minimum", INT64_MIN, path),
                              bound(node, "maximum", INT64_MAX, path));
    if (type == "string") {
      const auto low = count(node, "minLength", 0, path),
                 high = count(node, "maxLength", unbounded, path);
      if (direct_parameter(location) && format_.root_parameters)
        return parameter_string(low, high);
      return low > high
                 ? std::string(never)
                 : quote_gbnf_literal(string_delimiter()) + " " +
                       ref("json-char") + repeat(low, high) + " " +
                       quote_gbnf_literal(string_delimiter());
    }
    if (type == "array") {
      const auto low = count(node, "minItems", 0, path),
                 high = count(node, "maxItems", unbounded, path);
      const auto item = node.contains("items")
                            ? schema(node.at("items"), path + "/items")
                            : ref("json-value");
      if (low > high)
        return std::string(never);
      const auto ws = ref("json-ws");
      if (!high)
        return "\"[\" " + ws + " \"]\"";
      auto body =
          item + " (" + ws + " \",\" " + ws + " " + item + ")" +
          repeat(low ? low - 1 : 0, high == unbounded ? high : high - 1);
      if (!low)
        body = "(" + body + ")?";
      return "\"[\" " + ws + " " + body + " " + ws + " \"]\"";
    }
    return object(node, path, direct_parameter(location)
                                  ? Location::Value : location);
  }
  // Memoize each schema/location pair, propagating that literal context through
  // references and unions while keeping object-root type intersection local.
  std::string schema(const Json &node, const std::string &path,
                      Location location = Location::Value) {
    const bool object_only = location == Location::ObjectRoot;
    const auto key = std::pair{&node, location};
    if (const auto found = nodes_.find(key); found != nodes_.end())
      return bodies_[found->second].first;
    const auto id = new_rule();
    nodes_.emplace(key, id);
    if (!node.is_object() && !node.is_boolean())
      invalid(path, "schema must be an object or boolean");
    std::string body;
    if (node.is_boolean())
      body = node.get<bool>() ? any_value(location)
                             : std::string(never);
    else {
      if (node.contains("$schema") &&
          node.at("$schema") !=
              Json("https://json-schema.org/draft/2020-12/schema"))
        invalid(path, "only the2020-12 schema declaration is supported");
      for (const auto *name : {"title", "description"})
        if (node.contains(name) && !node.at(name).is_string())
          invalid(path, std::string(name) + " must be a string");
      if (node.contains("examples") && !node.at("examples").is_array())
        invalid(path, "examples must be an array");
      if (node.contains("$defs")) {
        if (!node.at("$defs").is_object())
          invalid(path, "$defs must be an object");
        for (auto it = node.at("$defs").begin(); it != node.at("$defs").end();
             ++it)
          schema(it.value(), path + "/$defs" +
                                 (Json::json_pointer{} / it.key()).to_string());
      }
      const auto alternatives = types(node, path);
      if (node.contains("$ref")) {
        keys(node, path, {"$ref"});
        if (!node.at("$ref").is_string())
          invalid(path, "$ref must be a string");
        const auto ref = node.at("$ref").get<std::string>();
        if ((ref != "#" && !ref.starts_with("#/$defs/")) ||
            ref.find('%') != ref.npos)
          invalid(path, "$ref requires a plain local #/$defs JSON pointer");
        const Json *target = nullptr;
        try {
          target = &root_.at(Json::json_pointer(ref.substr(1)));
        } catch (const Json::exception &) {
          invalid(path, "$ref target does not exist");
        }
        body = schema(*target, ref, location);
      } else if (node.contains("anyOf")) {
        keys(node, path, {"anyOf"});
        if (!node.at("anyOf").is_array() || node.at("anyOf").empty())
          invalid(path, "anyOf requires a nonempty schema array");
        std::vector<std::string> choices;
        for (std::size_t i = 0; i < node.at("anyOf").size(); ++i)
          choices.push_back(schema(node.at("anyOf")[i],
                                   path + "/anyOf/" + std::to_string(i), location));
        body = alternative(choices);
      } else if (node.contains("const") || node.contains("enum")) {
        const bool constant = node.contains("const");
        keys(node, path, {"type", constant ? "const" : "enum"});
        if (!constant &&
            (!node.at("enum").is_array() || node.at("enum").empty()))
          invalid(path, "enum requires a nonempty array");
        std::vector<std::string> values;
        const auto add = [&](const Json &value, const std::string &value_path) {
          if ((!object_only || value.is_object()) &&
              (location != Location::UntypedParameter || value.is_string() || value.is_null()) &&
              (alternatives.empty() || std::any_of(
                  alternatives.begin(), alternatives.end(),
                  [&](const auto &type) { return has_type(value, type); })))
            values.push_back(quote_gbnf_literal(value_literal(value, value_path, location)));
        };
        if (constant)
          add(node.at("const"), path + "/const");
        else
          for (std::size_t i = 0; i < node.at("enum").size(); ++i)
            add(node.at("enum")[i], path + "/enum/" + std::to_string(i));
        body = alternative(values);
      } else {
        std::set<std::string> allowed{"type"};
        for (const auto &type : alternatives) {
          if (type == "string") {
            allowed.insert("minLength");
            allowed.insert("maxLength");
          }
          if (type == "array") {
            allowed.insert("items");
            allowed.insert("minItems");
            allowed.insert("maxItems");
          }
          if (type == "integer" || type == "number") {
            allowed.insert("minimum");
            allowed.insert("maximum");
          }
          if (type == "object")
            for (const auto *key :
                 {"properties", "required", "additionalProperties"})
              allowed.insert(key);
        }
        keys(node, path, allowed);
        std::vector<std::string> choices;
        for (const auto &type : alternatives) {
          // Validate all selected keyword/type combinations even when the
          // function-argument root intersection removes this branch.
          auto value = typed(node, type, path, location);
          if ((!object_only || type == "object") &&
              (location != Location::UntypedParameter || type == "string" || type == "null"))
            choices.push_back(std::move(value));
        }
        body = alternatives.empty()
                   ? any_value(location)
                   : alternative(choices);
      }
    }
    bodies_[id].second = std::move(body);
    return bodies_[id].first;
  }
  const Json &root_;
  const std::string namespace_;
  const SchemaWireFormat format_;
  using NodeKey = std::pair<const Json *, Location>;
  struct NodeLess {
    bool operator()(const NodeKey &a, const NodeKey &b) const noexcept {
      return a.first == b.first ? a.second < b.second
                                : std::less<const Json *>{}(a.first, b.first);
    }
  };
  // One referenced schema may be an object root, a raw parameter or a nested
  // JSON value. Memoization preserves those different literal contexts.
  std::map<NodeKey, std::size_t, NodeLess> nodes_;
  std::vector<std::pair<std::string, std::string>> bodies_;
};
} // namespace
SchemaParameterValueKind parameter_wire_type(const nlohmann::json &root, std::string_view name) {
  return declared_parameter_kind(root,name);
}
SchemaParameterValueKind parameter_wire_type(const nlohmann::ordered_json &root, std::string_view name) {
  return declared_parameter_kind(root,name);
}
std::string compile_json_schema_pattern(const nlohmann::json &schema) {
  const auto grammar = lower_json_schema_grammar(schema, {});
  return compile_gbnf_pattern(grammar.rules, grammar.root_rule, grammar.scalar_rules);
}
JsonSchemaGrammar lower_json_schema_grammar(const nlohmann::json &schema,
                                            std::string_view rule_namespace,
                                            bool root_object_only,
                                            const SchemaWireFormat &format) {
  return SchemaCompiler(schema, std::string(rule_namespace), format).lower(root_object_only);
}
} // namespace vulformer::constraints
