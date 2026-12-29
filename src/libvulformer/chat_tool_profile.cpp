#include "chat_tool_profile.hpp"
#include "core/native_status.hpp"
#include "core/checked/checked.hpp"
#include "output_constraint_language.hpp"
#include "text/utf8/utf8.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
#include <map>
#include <set>
#include <vulformer/output_constraint.hpp>

namespace vulformer {
namespace {
using constraints::quote_gbnf_literal;
[[noreturn]] void invalid(std::string_view reason) {
  throw output_constraint_error(make_native_status(
      VULFORMER_STATUS_INVALID_ARGUMENT, "tool output: " + std::string(reason)));
}

// Grammar lowering and projection use one canonical name representation. The
// catalog retains the decoded value, so projection needs no second JSON parser.
std::string tool_name_literal(const ChatToolWireFormat &wire, std::string_view name) {
  if (wire.quoted_function_name) return nlohmann::json(name).dump();
  const std::string_view terminator = wire.arguments.root_parameters
      ? wire.arguments.root_parameters->name_suffix : std::string_view("{");
  if (name.find(terminator) != name.npos)
    throw output_constraint_error(make_native_status(
        VULFORMER_STATUS_UNSUPPORTED,
        "tool name cannot be represented in the selected wire profile"));
  return std::string(name);
}

// Selection never creates alternative schemas: returned pointers refer to the
// immutable catalog for the duration of lowering. Catalog order is stable even
// when the request lists the same enabled set in a different order.
std::vector<const TemplarityChatTool *> select_tools(
    std::span<const TemplarityChatTool> catalog,
    const ChatToolOutputPolicy &policy) {
  std::map<std::string_view, const TemplarityChatTool *> names;
  for (const auto &tool : catalog)
    if (!names.emplace(tool.name(), &tool).second)
      invalid("catalog contains duplicate names");
  std::set<std::string_view> enabled;
  if (policy.enabled_tools)
    for (const auto &name : *policy.enabled_tools) {
      if (!names.contains(name)) invalid("enabled tool is absent from the catalog");
      if (!enabled.insert(name).second) invalid("enabled tool is duplicated");
    }
  const auto selected = [&](std::string_view name) {
    return !policy.enabled_tools || enabled.contains(name);
  };
  if (policy.choice == ChatToolChoice::Named) {
    if (policy.named_tool.empty() || !names.contains(policy.named_tool) ||
        !selected(policy.named_tool))
      invalid("named choice is not an enabled catalog tool");
  } else if (!policy.named_tool.empty()) {
    invalid("a tool name requires named choice");
  }
  std::vector<const TemplarityChatTool *> result;
  for (const auto &tool : catalog)
    if (selected(tool.name()) &&
        (policy.choice != ChatToolChoice::Named || tool.name() == policy.named_tool))
      result.push_back(&tool);
  if ((policy.choice == ChatToolChoice::Named ||
       policy.choice == ChatToolChoice::Required) && result.empty())
    invalid("required choice has no enabled catalog tool");
  return result;
}
} // namespace

// Prompt bytes may supply an opener that is not part of generated output.
// Keep this phase query with wire policy rather than duplicate it in serving.
bool ChatToolWireFormat::prompt_opens_reasoning(std::string_view rendered) const noexcept {
  if (reasoning_open.empty()) return false;
  const auto opened = rendered.rfind(reasoning_open);
  if (opened == rendered.npos) return false;
  const auto suffix = rendered.substr(opened + reasoning_open.size());
  return std::all_of(suffix.begin(),suffix.end(),[](char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
  });
}

// These literals follow the published processors/templates. They are caller
// policy inputs to the same compiler, rather than model switches inside it.
const ChatToolWireFormat &gemma4_native_tool_wire(bool null_as_none) {
  const auto make = [](std::string null_literal) {
    return ChatToolWireFormat{
        "<|tool_call>", "call:", "", "", "<tool_call|>", false,
        {"<|\"|>", true, std::move(null_literal)}, "<|channel>thought\n", "<channel|>",
        "<|tool_response>", true,
        {"<|tool_call>", "<tool_call|>", "<|\"|>", "<|channel>", "<channel|>"},
        {"<|tool>", "<tool|>", "<|tool_response>", "<tool_response|>",
         "<|turn>", "<turn|>", "<|think|>"}, true,
        "<|turn>model\n", "<|tool_response>", "<|turn>user\n", "<turn|>",
        "<|tool_response>", "response:", "<tool_response|>"};
  };
  static const ChatToolWireFormat native = make("null"), template_none = make("None");
  return null_as_none ? template_none : native;
}
const ChatToolWireFormat &qwen3_hermes_tool_wire() {
  static const ChatToolWireFormat format{
      "<tool_call>", "{\"name\":", ",\"arguments\":", "}", "</tool_call>",
      true, {}, "<think>", "</think>", "", false,
      {"<tool_call>", "</tool_call>", "<think>", "</think>"},
      {"<|im_start|>", "<|im_end|>"}, false,
      "<|im_start|>assistant\n", "<|im_end|>", "<|im_start|>user\n", "<|im_end|>",
      "<tool_response>", "", "</tool_response>"};
  return format;
}

// Coder's direct parameters use the pinned template/parser spellings. Nested
// values remain JSON; raw string null aliases cannot preserve a string value.
static const ChatToolWireFormat &qwen_coder_tool_wire(bool separate_tool_turns) {
  const auto make = [](bool separate_tool_turns) {
    std::vector<std::string> null_spellings;
    for (unsigned mask = 0; mask < 16; ++mask) {
      std::string value = "null";
      for (unsigned i = 0; i < value.size(); ++i)
        if (mask & (1U << i)) value[i] -= 'a' - 'A';
      null_spellings.push_back(std::move(value));
    }
    return ChatToolWireFormat{
        "<tool_call>", "<function=", ">\n", "</function>\n", "</tool_call>",
        false, {{}, false, "null", constraints::SchemaParameterWireFormat{
            "<parameter=", ">", "\n", "\n</parameter>", "\n",
            separate_tool_turns ? "true" : "True", separate_tool_turns ? "false" : "False",
            separate_tool_turns ? "null" : "None",
            {"<parameter=", "</parameter>", "</function>", "<tool_call>", "</tool_call>"},
            std::move(null_spellings), true}},
        separate_tool_turns ? "<think>" : "", separate_tool_turns ? "</think>" : "",
        "", false,
        separate_tool_turns ? std::vector<std::string>{"<tool_call>", "</tool_call>", "<think>", "</think>"}
                            : std::vector<std::string>{"<tool_call>", "</tool_call>"},
        {"<|im_start|>", "<|im_end|>"}, false,
        "<|im_start|>assistant\n", "<|im_end|>", "<|im_start|>user\n", "<|im_end|>",
        separate_tool_turns ? "<|im_start|>tool\n" : "<tool_response>", "",
        separate_tool_turns ? "<|im_end|>" : "</tool_response>"};
  };
  static const auto inline_results = make(false);
  static const auto separate_results = make(true);
  return separate_tool_turns ? separate_results : inline_results;
}

const ChatToolWireFormat &qwen3_coder_tool_wire() {
  return qwen_coder_tool_wire(false);
}

std::vector<TemplarityChatTool> select_chat_tools(
    std::span<const TemplarityChatTool> catalog, const ChatToolOutputPolicy &policy) {
  std::vector<TemplarityChatTool> result;
  for (const auto *tool : select_tools(catalog, policy)) result.push_back(*tool);
  return result;
}

std::string unused_chat_tool_call_namespace(std::span<const TemplarityChatMessage> messages) {
  // O(total ID bytes + C log C), before admission and without metadata locks.
  // A first gap avoids imported IDs without renaming their client-owned calls.
  std::set<uint64_t> occupied;
  for (const auto &message : messages)
    for (const auto &call : message.calls()) {
      std::string_view id = call.id();
      if (!id.starts_with("call-")) continue;
      id.remove_prefix(5);
      const auto end = id.find('-');
      if (end == id.npos || end == 0) continue;
      uint64_t value = 0;
      const auto parsed = std::from_chars(id.data(), id.data() + end, value);
      if (parsed.ec == std::errc{} && parsed.ptr == id.data() + end) occupied.insert(value);
    }
  uint64_t available = 0;
  for (const auto value : occupied) {
    if (value != available) break;
    // A finite allocated set cannot occupy all uint64 namespaces.
    ++available;
  }
  return "call-" + std::to_string(available) + "-";
}

// One wire-owned exclusion inventory keeps generated grammar and its safe
// text-query optimization in agreement; literals are data, not engine syntax.
std::vector<std::string> chat_tool_text_delimiters(const ChatToolWireFormat &wire) {
  std::vector<std::string> reserved{wire.call_open, wire.call_close, std::string(1, '\0')};
  for (const auto &marker : {wire.reasoning_open, wire.reasoning_close})
    if (!marker.empty()) reserved.push_back(marker);
  if (!wire.terminal_marker.empty()) reserved.push_back(wire.terminal_marker);
  // A channel/string control is protocol even without its expected suffix.
  // Reserve atomic output markers in body text; argument rules retain their
  // independent string-data semantics, including marker-looking contents.
  for (const auto &control : wire.output_controls)
    if (std::find(reserved.begin(), reserved.end(), control) == reserved.end())
      reserved.push_back(control);
  return reserved;
}

static constraints::JsonSchemaGrammar lower_chat_tool_grammar(
    const ChatToolWireFormat &wire, std::span<const TemplarityChatTool> catalog,
    const ChatToolOutputPolicy &policy) {
  if (policy.choice != ChatToolChoice::None &&
      policy.choice != ChatToolChoice::Auto &&
      policy.choice != ChatToolChoice::Required &&
      policy.choice != ChatToolChoice::Named)
    invalid("unknown choice");
  // Quantifier representability is the existing syntax owner's limit, not a
  // fixture-derived parallel-call capacity. Actual output bytes have their own
  // provider budget at native binding.
  if (!policy.maximum_calls || policy.maximum_calls > 65535)
    invalid("maximum_calls must be between 1 and 65535");
  const bool reasoning = policy.reasoning &&
      !wire.reasoning_open.empty() && !wire.reasoning_close.empty();
  if (policy.initial_reasoning && !reasoning)
    invalid("the generation prompt opened disabled reasoning");
  const auto selected = select_tools(catalog, policy);
  const bool calls = policy.choice != ChatToolChoice::None && !selected.empty();
  std::vector<constraints::DelimiterExcludedScalarRule> scalars{
      {"body-char", chat_tool_text_delimiters(wire)}};
  std::string grammar = "ws ::= [ \\t\\r\\n]*\ntext ::= body-char*\n";

  // Only selected tools contribute language/rule budgets. Neither discarded
  // subset members nor profile markers are recognized as generic text calls.
  if (calls) {
    std::string alternatives;
    for (std::size_t i = 0; i < selected.size(); ++i) {
      const auto &tool = *selected[i];
      auto fragment = constraints::lower_json_schema_grammar(
          tool.parameters(), "tool-" + std::to_string(i), true, wire.arguments);
      grammar += fragment.rules;
      for (const auto &scalar : fragment.scalar_rules) scalars.push_back(scalar);
      if (!alternatives.empty()) alternatives += " | ";
      const auto name = tool_name_literal(wire, tool.name());
      // JSON quotes delimit the name independently of whitespace. In a raw
      // name, however, whitespace belongs to that name up to its wire terminator;
      // inserting optional space there would alias distinct catalog names.
      const std::string field_space = wire.quoted_function_name ? " ws " : " ";
      alternatives += quote_gbnf_literal(wire.call_open) + " ws " +
          quote_gbnf_literal(wire.function_prefix) + field_space +
          quote_gbnf_literal(name) + field_space +
          quote_gbnf_literal(wire.arguments_prefix) + field_space +
          fragment.root_rule + " ws " + quote_gbnf_literal(wire.arguments_suffix) +
          " ws " + quote_gbnf_literal(wire.call_close);
      // Stop composition at the frontend's existing source budget, rather than
      // constructing an unbounded catalog expansion and rejecting it afterward.
      const auto limit = constraints::maximum_language_source_bytes;
      if (grammar.size() > limit || alternatives.size() > limit - grammar.size())
        throw output_constraint_error(make_native_status(
            VULFORMER_STATUS_CAPACITY_EXCEEDED,
            "tool profile exceeds the language source byte budget"));
    }
    grammar += "call ::= " + alternatives + "\ncalls ::= call (ws call){0," +
               std::to_string(policy.maximum_calls - 1) + "} ws\n";
  }

  // Reasoning may finish before an answer/call. Gemma additionally permits a
  // call in the thought channel and ends at the tool-response EOS boundary;
  // preserving that unclosed reasoning span is a parser obligation, not repair.
  std::string root;
  if (reasoning) {
    const auto closed = (policy.initial_reasoning ? std::string{} :
        quote_gbnf_literal(wire.reasoning_open) + " ") + "text " +
        quote_gbnf_literal(wire.reasoning_close) + " ws";
    root = policy.initial_reasoning ? closed + " " : "(" + closed + ")? ";
  }
  root += "text";
  if (calls)
    root += policy.choice == ChatToolChoice::Auto ? " calls?" : " calls";
  if (calls && reasoning && wire.calls_in_reasoning)
    root += " | " + (policy.initial_reasoning ? std::string{} :
        quote_gbnf_literal(wire.reasoning_open) + " ") + "text calls";
  grammar += "root ::= " + root + "\n";
  return {"root", std::move(grammar), std::move(scalars)};
}

constraints::GrammarProgram compile_chat_tool_grammar(
    const ChatToolWireFormat &wire, std::span<const TemplarityChatTool> catalog,
    const ChatToolOutputPolicy &policy) {
  const auto source = lower_chat_tool_grammar(wire, catalog, policy);
  return constraints::compile_structured_grammar(
      source.rules, source.root_rule, source.scalar_rules);
}

std::string compile_chat_tool_pattern(
    const ChatToolWireFormat &wire, std::span<const TemplarityChatTool> catalog,
    const ChatToolOutputPolicy &policy) {
  const auto source = lower_chat_tool_grammar(wire, catalog, policy);
  return constraints::compile_gbnf_pattern(
      source.rules, source.root_rule, source.scalar_rules);
}

namespace {
bool wire_space(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

} // namespace

// Preparation reserves the maximum representation expansion once; schema and
// wire byte limits remain independent from the common JSON reader's bounds.
RawToolArgumentReader::RawToolArgumentReader(
    const constraints::SchemaWireFormat &format, const json::ReadLimits &limits)
    : format_(format), limits_(limits) {
  if (!format_.root_parameters && (format_.raw_string_delimiter.empty() ||
      !format_.bare_object_keys || format_.null_literal.empty()))
    invalid("raw argument cursor requires delimiter strings and bare keys");
  if (format_.root_parameters && (format_.root_parameters->member_prefix.empty() ||
      format_.root_parameters->name_suffix.empty() || format_.root_parameters->value_suffix.empty()))
    invalid("parameter argument cursor requires nonempty frame delimiters");
  const auto expanded = checked::try_multiply(limits.bytes(), std::size_t{6});
  if (!expanded)
    throw json::ReadError(json::ReadFailure::ByteLimit, "raw argument JSON bound overflows");
  output_.resize(expanded.value());
  containers_.reserve(std::min(limits.nesting(), limits.bytes()));
}

void RawToolArgumentReader::reset(const nlohmann::ordered_json *parameters) noexcept {
  position_ = written_ = 0;
  key_next_ = key_started_ = in_string_ = complete_ = false;
  containers_.clear();
  parameters_ = parameters;
  parameter_phase_ = ParameterPhase::Start;
  parameter_type_ = ParameterType::String;
  parameter_name_begin_ = parameter_value_begin_ = parameter_count_ = 0;
}

// All derived writes retain a stable backing address and never rewrite an
// already exposed prefix. The sixfold bound includes quotes for bare keys.
void RawToolArgumentReader::append(std::string_view bytes) {
  if (bytes.size() > output_.size() - written_)
    throw json::ReadError(json::ReadFailure::ByteLimit, "raw argument JSON capacity exceeded");
  std::copy(bytes.begin(), bytes.end(), output_.begin() + written_);
  written_ += bytes.size();
}
void RawToolArgumentReader::append_scalar(std::string_view bytes) {
  written_ += json::write_string_content(bytes,
      std::span<char>(output_).subspan(written_));
}
void RawToolArgumentReader::consume(std::size_t bytes) {
  if (bytes > limits_.bytes() - position_)
    throw json::ReadError(json::ReadFailure::ByteLimit, "raw argument byte limit exceeded");
  position_ += bytes;
}

// A partial closing delimiter stays in the borrowed source. Ordinary body
// scalars use M06 and the JSON owner's escaping; no independent UTF8 decoder.
bool RawToolArgumentReader::consume_string(std::string_view source) {
  const auto remaining = source.substr(position_);
  const auto &marker = format_.raw_string_delimiter;
  if (remaining.starts_with(marker)) {
    consume(marker.size()); append("\""); in_string_ = false; return true;
  }
  if (marker.starts_with(remaining)) return false;
  const auto scalar = text::utf8::decode_scalar(remaining);
  if (scalar.status == text::utf8::DecodeStatus::Incomplete) return false;
  if (scalar.status != text::utf8::DecodeStatus::Scalar || !scalar.scalar.value)
    invalid("raw argument string contains invalid UTF8 or NUL");
  consume(scalar.scalar.width);
  append_scalar(remaining.substr(0, scalar.scalar.width));
  return true;
}

// Whitespace is data in a bare key. Quote each complete scalar as it arrives,
// including an empty key at ':', rather than trimming or rescanning the key.
bool RawToolArgumentReader::consume_key(std::string_view source) {
  const auto remaining = source.substr(position_);
  if (remaining.front() == ':') {
    consume(1);
    if (!key_started_) append("\"");
    append("\":"); key_started_ = key_next_ = false; return true;
  }
  if (std::string_view("{}[],").find(remaining.front()) != std::string_view::npos)
    invalid("raw argument has no unambiguous key separator");
  const auto scalar = text::utf8::decode_scalar(remaining);
  if (scalar.status == text::utf8::DecodeStatus::Incomplete) return false;
  if (scalar.status != text::utf8::DecodeStatus::Scalar || !scalar.scalar.value)
    invalid("raw argument key contains invalid UTF8 or NUL");
  consume(scalar.scalar.width);
  if (!key_started_) { append("\""); key_started_ = true; }
  append_scalar(remaining.substr(0, scalar.scalar.width));
  return true;
}

// Resume only at the consumed cursor. Lexical framing and raw representation
// are handled here; strict JSON syntax/duplicates/value bounds are checked once
// by value(). Incomplete input is ordinary while the canonical prefix grows.
void RawToolArgumentReader::advance(std::string_view source) {
  if (source.size() < position_) invalid("raw argument prefix was shortened");
  if (format_.root_parameters) { advance_parameters(source); return; }
  while (!complete_ && position_ < source.size()) {
    if (position_ == limits_.bytes())
      throw json::ReadError(json::ReadFailure::ByteLimit, "raw argument byte limit exceeded");
    const char c = source[position_];
    if (!position_ && c != '{') invalid("raw arguments must start with an object");
    if (in_string_) {
      if (!consume_string(source)) break;
    } else if (key_next_ && (key_started_ || c != '}')) {
      if (!consume_key(source)) break;
    } else if (source.substr(position_).starts_with(format_.raw_string_delimiter)) {
      consume(format_.raw_string_delimiter.size()); append("\""); in_string_ = true;
    } else if (format_.raw_string_delimiter.starts_with(source.substr(position_))) {
      break;
    } else if (c == '{' || c == '[') {
      if (containers_.size() == limits_.nesting())
        throw json::ReadError(json::ReadFailure::NestingLimit, "raw argument nesting limit exceeded");
      consume(1); containers_.push_back(c); append({&c, 1}); key_next_ = c == '{';
    } else if (c == '}' || c == ']') {
      if (containers_.empty() || containers_.back() != (c == '}' ? '{' : '['))
        invalid("raw argument containers do not match");
      consume(1); containers_.pop_back(); append({&c, 1}); key_next_ = false;
      complete_ = containers_.empty();
    } else if (c == ',') {
      if (containers_.empty()) invalid("raw argument comma is outside a container");
      consume(1); append(","); key_next_ = containers_.back() == '{';
    } else if (c == format_.null_literal.front() || c == 't' || c == 'f') {
      const std::string_view literal = c == 't' ? "true" : c == 'f' ? "false" :
          std::string_view(format_.null_literal);
      const auto remaining = source.substr(position_);
      if (remaining.size() < literal.size() && literal.starts_with(remaining)) break;
      if (!remaining.starts_with(literal)) invalid("raw argument literal is invalid");
      consume(literal.size());
      append(literal == format_.null_literal ? "null" : literal);
    } else if (wire_space(c) || std::string_view("0123456789-+.eE").find(c) != std::string_view::npos) {
      consume(1); append({&c, 1});
    } else invalid("raw argument value is not a string, number, boolean or null literal");
  }
}

// Publish a complete primitive only after its closing frame is unambiguous.
// Coder number parameters pass through binary64 in the reference converter;
// normalize zero before shortest JSON serialization so eager/final agree.
void RawToolArgumentReader::finish_parameter(std::string_view value) {
  const auto &layout = *format_.root_parameters;
  switch (parameter_type_) {
  case ParameterType::Untyped: {
    // The reference recognizes null before declaration lookup. Other unknown
    // values remain raw strings, so wait for the frame before choosing quotes.
    const bool null = value.size() == 4 &&
        (value[0] == 'n' || value[0] == 'N') && (value[1] == 'u' || value[1] == 'U') &&
        (value[2] == 'l' || value[2] == 'L') && (value[3] == 'l' || value[3] == 'L');
    if (null) append("null");
    else { append("\""); append_scalar(value); append("\""); }
    break;
  }
  case ParameterType::String: append("\""); break;
  case ParameterType::Integer: case ParameterType::Array: case ParameterType::Object: break;
  case ParameterType::Unsupported:
    invalid("parameter type requires unsupported non-JSON literal evaluation");
  case ParameterType::Boolean:
    if (value == layout.true_literal) append("true");
    else if (value == layout.false_literal) append("false");
    else invalid("parameter boolean differs from its canonical literal");
    break;
  case ParameterType::Null:
    if (value != layout.null_literal) invalid("parameter null differs from its canonical literal");
    append("null"); break;
  case ParameterType::Number: {
    const auto number = json::read_finite_number(value);
    // The wire grammar permits JSON numbers beyond the host's finite range.
    // Keep that provisional spelling and let the existing complete JSON read
    // reject it as request data, rather than throw in noexcept event commit.
    if (!number) { append(value); break; }
    // max_digits10 significant digits plus sign, point and exponent spelling.
    std::array<char, std::numeric_limits<double>::max_digits10 + 8> encoded{};
    const auto size = json::write_number(*number == 0 ? 0 : *number, encoded);
    append({encoded.data(), size}); break;
  }
  }
}

// Parameter frames share the existing scalar/escaping owner and prepared JSON
// buffer. C1 shields '<' in nested JSON, so every payload has the same closing
// delimiter. Retain partial delimiters/UTF8 in the borrowed source; a framing
// newline is consumed separately from any leading/trailing newline in data.
void RawToolArgumentReader::advance_parameters(std::string_view source) {
  const auto &layout = *format_.root_parameters;
  const auto literal = [&](std::string_view expected) {
    const auto remaining = source.substr(position_);
    if (remaining.starts_with(expected)) { consume(expected.size()); return true; }
    if (expected.starts_with(remaining)) return false;
    invalid("parameter argument framing has unexpected content");
  };
  while (!complete_) {
    const auto remaining = source.substr(position_);
    switch (parameter_phase_) {
    case ParameterPhase::Start:
      append("{"); parameter_phase_ = ParameterPhase::Boundary; break;
    case ParameterPhase::Boundary:
      if (remaining.starts_with(layout.member_prefix)) {
        consume(layout.member_prefix.size());
        if (parameter_count_) append(",");
        append("\""); parameter_name_begin_ = position_;
        parameter_phase_ = ParameterPhase::Name;
      } else if (layout.member_prefix.starts_with(remaining)) return;
      else { append("}"); complete_ = true; }
      break;
    case ParameterPhase::Name:
      if (remaining.starts_with(layout.name_suffix)) {
        parameter_type_ = parameters_ ? constraints::parameter_wire_type(*parameters_,
            source.substr(parameter_name_begin_, position_ - parameter_name_begin_)) : ParameterType::Untyped;
        consume(layout.name_suffix.size()); append("\":");
        parameter_phase_ = ParameterPhase::ValuePrefix;
      } else if (layout.name_suffix.starts_with(remaining)) return;
      else {
        const auto scalar = text::utf8::decode_scalar(remaining);
        if (scalar.status == text::utf8::DecodeStatus::Incomplete) return;
        if (scalar.status != text::utf8::DecodeStatus::Scalar || !scalar.scalar.value)
          invalid("parameter name contains invalid UTF8 or NUL");
        append_scalar(remaining.substr(0, scalar.scalar.width)); consume(scalar.scalar.width);
      }
      break;
    case ParameterPhase::ValuePrefix:
      if (!literal(layout.value_prefix)) return;
      parameter_value_begin_ = position_;
      if (parameter_type_ == ParameterType::String) append("\"");
      parameter_phase_ = ParameterPhase::Value; break;
    case ParameterPhase::Value:
      if (remaining.starts_with(layout.value_suffix)) {
        finish_parameter(source.substr(parameter_value_begin_, position_ - parameter_value_begin_));
        consume(layout.value_suffix.size()); parameter_phase_ = ParameterPhase::Separator;
      } else if (layout.value_suffix.starts_with(remaining)) return;
      else {
        const auto scalar = text::utf8::decode_scalar(remaining);
        if (scalar.status == text::utf8::DecodeStatus::Incomplete) return;
        if (scalar.status != text::utf8::DecodeStatus::Scalar || !scalar.scalar.value)
          invalid("parameter value contains invalid UTF8 or NUL");
        const auto bytes = remaining.substr(0, scalar.scalar.width);
        if (parameter_type_ == ParameterType::String) append_scalar(bytes);
        else if (parameter_type_ == ParameterType::Integer || parameter_type_ == ParameterType::Array ||
                 parameter_type_ == ParameterType::Object) append(bytes);
        consume(scalar.scalar.width);
      }
      break;
    case ParameterPhase::Separator:
      if (!literal(layout.member_separator)) return;
      ++parameter_count_; parameter_phase_ = ParameterPhase::Boundary; break;
    }
  }
}

// Read only the completed normalized object. The JSON owner retains duplicate,
// numerical representability and entry validation, independent of raw framing.
nlohmann::json RawToolArgumentReader::value() const {
  if (!complete_) invalid("raw argument object is incomplete");
  auto value = json::read(json_prefix(), true,
      json::ReadLimits(output_.size(), limits_.nesting(), limits_.entries()));
  if (!value.is_object()) invalid("tool arguments must be an object");
  return value;
}

// The immutable catalog is already admitted by the host/root. Match its exact
// grammar spelling incrementally, preserving decoded names without allocating
// or introducing a second tool-choice/schema authority during publication.
ChatToolOutputReader::ChatToolOutputReader(
    const ChatToolWireFormat &wire, std::span<const TemplarityChatTool> catalog,
    std::size_t maximum_calls, const json::ReadLimits &limits, bool initial_reasoning)
    : wire_(wire), limits_(limits), maximum_calls_(maximum_calls),
      initial_reasoning_(initial_reasoning), json_frame_(limits) {
  if (initial_reasoning_ && (wire.reasoning_open.empty() || wire.reasoning_close.empty()))
    invalid("the selected wire profile has no reasoning channel");
  names_.reserve(catalog.size());
  candidates_.reserve(catalog.size());
  for (const auto &tool : catalog)
    names_.emplace_back(&tool, tool_name_literal(wire, tool.name()));
  if (maximum_calls_ && !wire.quoted_function_name) raw_.emplace(wire.arguments, limits);
}

// Protocol literals are short fixed markers. A partial literal remains at the
// cursor until more input is available; no prefix is copied or repaired.
bool ChatToolOutputReader::literal(std::string_view source, std::string_view expected) {
  const auto remaining = source.substr(position_);
  if (remaining.starts_with(expected)) { position_ += expected.size(); return true; }
  if (expected.starts_with(remaining)) return false;
  invalid("tool call framing has unexpected content");
}
void ChatToolOutputReader::skip_space(std::string_view source) noexcept {
  while (position_ < source.size() && wire_space(source[position_])) ++position_;
}
void ChatToolOutputReader::begin_name() {
  candidates_.clear(); name_offset_ = 0;
  for (std::size_t i = 0; i < names_.size(); ++i) candidates_.push_back(i);
}

// Publish only complete Unicode scalars and disambiguated body bytes. A marker
// prefix may still be ordinary terminal text; final resolves that ambiguity.
bool ChatToolOutputReader::body(
    std::string_view source, ChatToolFragmentSink sink, bool final) {
  const bool reasoning = phase_ == Phase::Reasoning;
  const bool recognize_calls = maximum_calls_ && (!reasoning || wire_.calls_in_reasoning);
  const auto begin = position_;
  const auto emit = [&] {
    if (position_ != begin)
      sink.emit(sink.context, {reasoning ? ChatToolFragmentKind::Reasoning :
                                         ChatToolFragmentKind::Text,
                               call_index_, source.substr(begin, position_ - begin)});
  };
  while (position_ < source.size()) {
    const auto remaining = source.substr(position_);
    if (reasoning && remaining.starts_with(wire_.reasoning_close)) {
      emit(); position_ += wire_.reasoning_close.size(); phase_ = Phase::Text; return true;
    }
    if (recognize_calls && remaining.starts_with(wire_.call_open)) {
      emit(); position_ += wire_.call_open.size(); phase_ = Phase::CallPrefix; return true;
    }
    if (!final && ((reasoning && wire_.reasoning_close.starts_with(remaining)) ||
        (recognize_calls && wire_.call_open.starts_with(remaining)))) {
      emit(); return false;
    }
    const auto scalar = text::utf8::decode_scalar(remaining);
    if (scalar.status == text::utf8::DecodeStatus::Incomplete) { emit(); return false; }
    if (scalar.status != text::utf8::DecodeStatus::Scalar)
      invalid("tool output body contains invalid UTF8");
    position_ += scalar.scalar.width;
  }
  emit(); return false;
}

// Candidate indices shrink in place as new name bytes arrive. Even a very
// long name is consumed once; raw names wait for their wire terminator to
// resolve prefix aliases without trimming meaningful catalog whitespace.
bool ChatToolOutputReader::name(std::string_view source, ChatToolFragmentSink sink) {
  for (;;) {
    for (const auto candidate : candidates_) {
      const auto &[tool, encoded] = names_[candidate];
      const std::string_view terminator = wire_.arguments.root_parameters
          ? wire_.arguments.root_parameters->name_suffix : std::string_view("{");
      const auto remaining = source.substr(position_);
      if (name_offset_ == encoded.size() && (wire_.quoted_function_name ||
          remaining.starts_with(terminator))) {
        parameters_ = &tool->parameters();
        sink.emit(sink.context, {ChatToolFragmentKind::CallBegin, call_index_, tool->name()});
        phase_ = Phase::BeforeArgumentPrefix; return true;
      }
      if (!wire_.quoted_function_name && name_offset_ == encoded.size() &&
          terminator.starts_with(remaining)) return false;
    }
    if (position_ == source.size()) return false;
    std::size_t retained = 0;
    for (const auto candidate : candidates_) {
      const auto &encoded = names_[candidate].second;
      if (name_offset_ < encoded.size() && encoded[name_offset_] == source[position_])
        candidates_[retained++] = candidate;
    }
    candidates_.resize(retained);
    if (candidates_.empty()) invalid("tool call name differs from its canonical catalog spelling");
    ++position_; ++name_offset_;
  }
}

// Argument framing is delegated to its existing owner. Raw JSON is derived in
// prepared storage; JSON-wire arguments borrow the canonical input directly.
bool ChatToolOutputReader::arguments(std::string_view source, ChatToolFragmentSink sink) {
  std::string_view projected;
  bool complete;
  std::size_t consumed;
  if (raw_) {
    raw_->advance(source.substr(argument_begin_));
    projected = raw_->json_prefix(); complete = raw_->complete(); consumed = raw_->consumed();
  } else {
    json_frame_.advance(source.substr(argument_begin_));
    consumed = json_frame_.consumed(); complete = json_frame_.complete();
    projected = source.substr(argument_begin_, consumed);
    const auto new_bytes = projected.substr(argument_published_);
    projected = projected.substr(0, argument_published_ +
        text::utf8::stable_prefix_size(new_bytes));
  }
  if (projected.size() > argument_published_) {
    sink.emit(sink.context, {ChatToolFragmentKind::Arguments, call_index_,
                            projected.substr(argument_published_)});
    argument_published_ = projected.size();
  }
  position_ = argument_begin_ + consumed;
  if (complete) phase_ = Phase::BeforeSuffix;
  return complete;
}

// Advance same-level protocol phases, emitting borrowed fragments only from
// newly approved bytes. Completion/acceptance and actual tool execution remain
// outside this representation cursor; final requires a complete wire frame.
void ChatToolOutputReader::advance(
    std::string_view source, ChatToolFragmentSink sink, bool final) {
  if (!sink.emit || source.size() < observed_) invalid("tool projection has invalid growing input/sink");
  if (source.size() > limits_.bytes())
    throw json::ReadError(json::ReadFailure::ByteLimit, "tool output byte limit exceeded");
  observed_ = source.size();
  bool progress = true;
  while (progress) {
    switch (phase_) {
    case Phase::Initial:
      if (initial_reasoning_ || (!wire_.reasoning_open.empty() && source.starts_with(wire_.reasoning_open))) {
        if (!initial_reasoning_) position_ = wire_.reasoning_open.size();
        sink.emit(sink.context, {ChatToolFragmentKind::Reasoning, 0, {}});
        phase_ = Phase::Reasoning;
      } else if (!final && !wire_.reasoning_open.empty() && wire_.reasoning_open.starts_with(source)) progress = false;
      else phase_ = Phase::Text;
      break;
    case Phase::Text: case Phase::Reasoning:
      progress = body(source, sink, final); break;
    case Phase::CallPrefix:
      if (call_index_ == maximum_calls_)
        throw json::ReadError(json::ReadFailure::EntryLimit, "tool call count limit exceeded");
      skip_space(source);
      if ((progress = literal(source, wire_.function_prefix))) phase_ = Phase::BeforeName;
      break;
    case Phase::BeforeName:
      if (wire_.quoted_function_name) skip_space(source);
      if (position_ == source.size()) { progress = false; break; }
      begin_name(); phase_ = Phase::Name; break;
    case Phase::Name: progress = name(source, sink); break;
    case Phase::BeforeArgumentPrefix:
      if (wire_.quoted_function_name) skip_space(source);
      if ((progress = literal(source, wire_.arguments_prefix))) phase_ = Phase::BeforeArguments;
      break;
    case Phase::BeforeArguments:
      if (wire_.quoted_function_name) skip_space(source);
      argument_begin_ = position_; argument_published_ = 0;
      if (raw_) raw_->reset(parameters_); else json_frame_.reset();
      phase_ = Phase::Arguments; break;
    case Phase::Arguments: progress = arguments(source, sink); break;
    case Phase::BeforeSuffix:
      skip_space(source);
      if ((progress = literal(source, wire_.arguments_suffix))) phase_ = Phase::BeforeClose;
      break;
    case Phase::BeforeClose:
      skip_space(source);
      if ((progress = literal(source, wire_.call_close))) {
        sink.emit(sink.context, {ChatToolFragmentKind::CallEnd, call_index_, {}});
        ++call_index_; phase_ = Phase::CallGap;
      }
      break;
    case Phase::CallGap:
      skip_space(source);
      if (position_ == source.size()) progress = false;
      else if ((progress = literal(source, wire_.call_open))) phase_ = Phase::CallPrefix;
      break;
    }
  }
  if (final && (position_ != source.size() ||
      (phase_ != Phase::Text && phase_ != Phase::CallGap &&
       !(maximum_calls_ == 0 && phase_ == Phase::Reasoning))))
    invalid("tool output framing is incomplete");
}

// A complete result is a collector over the same incremental representation.
// Only this final-value boundary constructs JSON/ToolCall objects; eager sinks
// do not parse or validate schemas again and never authorize tool execution.
ParsedChatToolOutput parse_chat_tool_output(
    const ChatToolWireFormat &wire, std::span<const TemplarityChatTool> catalog,
    std::string_view canonical_output, std::string_view call_id_prefix,
    std::size_t maximum_calls, const json::ReadLimits &limits, bool initial_reasoning) {
  struct Collected {
    std::string text, name, arguments;
    std::optional<std::string> reasoning;
    std::vector<TemplarityToolCall> calls;
    const std::string_view prefix;
    const json::ReadLimits &limits;
  } output{{}, {}, {}, {}, {}, call_id_prefix, limits};
  ChatToolOutputReader reader(wire, catalog, maximum_calls, limits, initial_reasoning);
  reader.advance(canonical_output, {&output, [](void *context, const ChatToolFragment &fragment) {
    auto &out = *static_cast<Collected *>(context);
    switch (fragment.kind) {
    case ChatToolFragmentKind::Text: out.text += fragment.bytes; break;
    case ChatToolFragmentKind::Reasoning:
      if (!out.reasoning) out.reasoning.emplace();
      *out.reasoning += fragment.bytes; break;
    case ChatToolFragmentKind::CallBegin:
      out.name = fragment.bytes; out.arguments.clear(); break;
    case ChatToolFragmentKind::Arguments: out.arguments += fragment.bytes; break;
    case ChatToolFragmentKind::CallEnd: {
      if (out.prefix.empty()) invalid("generated calls require a request ID prefix");
      const auto expanded = checked::try_multiply(out.limits.bytes(), std::size_t{6});
      if (!expanded)
        throw json::ReadError(json::ReadFailure::ByteLimit, "tool argument JSON bound overflows");
      auto value = json::read(out.arguments, true,
          json::ReadLimits(expanded.value(), out.limits.nesting(), out.limits.entries()));
      if (!value.is_object()) invalid("tool arguments must be an object");
      out.calls.emplace_back(std::string(out.prefix) + std::to_string(fragment.call_index),
                              out.name, std::move(value));
      break;
    }
    }
  }}, true);
  return {std::move(output.text), std::move(output.reasoning), std::move(output.calls)};
}

namespace {
// Historical tool responses use the same raw argument conversion, independently
// of the surrounding call framing. Keep their strict final-value boundary.
nlohmann::json read_raw_object(std::string_view source,
                              const constraints::SchemaWireFormat &format,
                              const json::ReadLimits &limits,
                              std::size_t &consumed) {
  consumed = 0;
  RawToolArgumentReader reader(format, limits);
  reader.advance(source);
  auto value = reader.value();
  consumed = reader.consumed();
  return value;
}

constexpr auto tool_grammar_work = constraints::ByteLanguageLimits{}.match_limit;

struct ToolLanguageData {
  const std::shared_ptr<const constraints::GrammarProgram> program;
  const std::size_t maximum_output_bytes;
  const std::shared_ptr<const std::vector<vulformer_token>> controls;
  const std::vector<int64_t> eos;
  const std::optional<vulformer_token> tool_end;
  const std::string_view call_close;
};

// The profile's separate EOS rule only needs the suffix at the last non-space
// byte. The prepared ring does not retain or rescan the full output.
class ToolLanguageState final {
public:
  explicit ToolLanguageState(std::shared_ptr<const ToolLanguageData> data)
      : data_(std::move(data)),
        language_(data_->program, data_->maximum_output_bytes, tool_grammar_work,
                  data_->controls),
        ending_(data_->tool_end ? data_->call_close.size() : 0) {}
  vulformer_status_t query(const vulformer_constraint_step_context &step,
                           vulformer_allowed_token_sink &sink) const {
    auto status = language_.query(step, sink);
    if (status.code || !data_->tool_end) return status;
    if (sink.struct_size < offsetof(vulformer_allowed_token_sink, exclude_end_token) +
                               sizeof(sink.exclude_end_token) || !sink.exclude_end_token)
      return make_native_status(VULFORMER_STATUS_UNSUPPORTED,
                                 "tool output requires per-end-token refinement");
    const bool calls = tool_call_ending_;
    for (const auto token : data_->eos)
      if ((token == *data_->tool_end) != calls) {
        status = sink.exclude_end_token(sink.host_context, token);
        if (status.code) return status;
      }
    return {};
  }
  vulformer_status_t commit(const vulformer_constraint_token_preview &preview) {
    auto status = language_.commit(preview);
    if (status.code || ending_.empty() || !preview.emitted_bytes.size)
      return status;
    const std::string_view emitted(
        reinterpret_cast<const char *>(preview.emitted_bytes.data),
        preview.emitted_bytes.size);
    const auto last = std::find_if_not(emitted.rbegin(), emitted.rend(), wire_space);
    const auto last_nonspace = last == emitted.rend()
        ? emitted.size() : emitted.size() - 1 - (last - emitted.rbegin());
    for (std::size_t i = 0; i < emitted.size(); ++i) {
      ending_[cursor_] = emitted[i];
      if (++cursor_ == ending_.size())
        cursor_ = 0;
      if (filled_ < ending_.size())
        ++filled_;
      if (i == last_nonspace) {
        const auto first = std::string_view(ending_.data() + cursor_,
                                            ending_.size() - cursor_);
        const auto second = std::string_view(ending_.data(), cursor_);
        tool_call_ending_ = filled_ == ending_.size() &&
            data_->call_close.starts_with(first) && data_->call_close.ends_with(second);
      }
    }
    return status;
  }
  bool can_end() const { return language_.can_end(); }

private:
  const std::shared_ptr<const ToolLanguageData> data_;
  constraints::StructuredLanguageState language_;
  std::vector<char> ending_;
  std::size_t cursor_ = 0, filled_ = 0;
  bool tool_call_ending_ = false;
};

output_constraint_definition make_tool_definition(
    const std::shared_ptr<const ToolLanguageData> &data) {
  vulformer_output_constraint_definition_options bounds{};
  vulformer_output_constraint_definition_options_init(&bounds);
  const auto fixed_state = checked::try_add<uint64_t>(
      constraints::StructuredLanguageState::state_bytes(tool_grammar_work),
      sizeof(ToolLanguageState) - sizeof(constraints::StructuredLanguageState));
  const auto state = fixed_state ? checked::try_add<uint64_t>(fixed_state.value(),
      data->tool_end ? data->call_close.size() : 0)
                                 : checked::Result<uint64_t>::failure();
  const auto ids = checked::try_add<uint64_t>(data->controls->capacity(), data->eos.capacity());
  const auto id_bytes = ids ? checked::try_multiply<uint64_t>(ids.value(), sizeof(vulformer_token))
                            : checked::Result<uint64_t>::failure();
  const auto metadata = id_bytes ? checked::try_add<uint64_t>(id_bytes.value(),
      sizeof(ToolLanguageData) + sizeof(std::vector<vulformer_token>) +
      sizeof(std::shared_ptr<const ToolLanguageData>)) : checked::Result<uint64_t>::failure();
  const auto payload = metadata ? checked::try_add<uint64_t>(
      metadata.value(), constraints::StructuredLanguageState::definition_bytes(*data->program))
                                : checked::Result<uint64_t>::failure();
  if (!state || !payload)
    throw output_constraint_error(make_native_status(VULFORMER_STATUS_CAPACITY_EXCEEDED,
                                                      "tool language storage bound overflows"));
  bounds.maximum_state_bytes = state.value();
  bounds.maximum_callback_scratch_bytes =
      constraints::StructuredLanguageState::scratch_bytes(tool_grammar_work);
  bounds.maximum_definition_bytes = payload.value();
  bounds.capability_flags = VULFORMER_OUTPUT_CONSTRAINT_EXPLICIT_SPECIAL_TOKENS |
                           VULFORMER_OUTPUT_CONSTRAINT_PREFER_CANDIDATE_INDEX |
                           VULFORMER_OUTPUT_CONSTRAINT_CANDIDATE_LOCAL_QUERY;
  return make_output_constraint_definition(bounds, data,
      [](const auto &data, const vulformer_constraint_create_context &) {
        return std::make_unique<ToolLanguageState>(data);
      },
      [](const ToolLanguageState &state, const auto &step, auto &sink) {
        return state.query(step, sink);
      },
      [](ToolLanguageState &state, const auto &preview) { return state.commit(preview); },
      [](const ToolLanguageState &state) { return state.can_end(); });
}
} // namespace

constraints::PreparedSelection prepare_chat_tool_constraint(
    const ChatToolModelBinding &binding, std::span<const TemplarityChatTool> tools,
    const ChatToolOutputPolicy &policy, const std::set<int64_t> &effective_eos,
    std::size_t maximum_output_bytes) {
  if (!binding.wire()) invalid("service has no resolved tool wire profile");
  auto program = std::make_shared<const constraints::GrammarProgram>(
      compile_chat_tool_grammar(*binding.wire(), tools, policy));
  auto controls = std::make_shared<const std::vector<vulformer_token>>(binding.controls());
  auto data = std::make_shared<const ToolLanguageData>(ToolLanguageData{
      std::move(program), maximum_output_bytes, std::move(controls),
      {effective_eos.begin(), effective_eos.end()}, binding.tool_end(),
      binding.wire()->call_close});
  using Capture = std::shared_ptr<const ToolLanguageData>;
  auto capture = std::make_unique<const Capture>(std::move(data));
  vulformer_output_constraint_factory_callbacks_v1 callbacks{};
  vulformer_output_constraint_factory_callbacks_v1_init(&callbacks);
  callbacks.create_definition = [](const void *data,
      const vulformer_output_constraint_factory_context *,
      vulformer_output_constraint_definition **out) noexcept {
    *out = nullptr;
    return constraint_detail::callback([&] {
      *out = make_tool_definition(*static_cast<const Capture *>(data)).release();
      return vulformer_status_t{};
    });
  };
  callbacks.destroy_factory = [](void *data) noexcept { delete static_cast<const Capture *>(data); };
  auto factory = std::make_shared<const constraints::Factory>(callbacks,
      const_cast<Capture *>(capture.get()));
  (void)capture.release();
  return {"native.tool-output", "{}", std::move(factory)};
}

namespace {
// These are initialization witnesses, not model-name or template-source
// heuristics. The actual renderer must preserve typed calls, ID-correlated
// results and user text in the selected published wire format.
std::string_view verify_template_binding(TemplarityChatHost &host,
                                         const ChatToolWireFormat &wire) {
  using Json = nlohmann::json;
  constexpr auto name = "vulformer_binding_probe";
  const std::vector<TemplarityChatTool> tools{{name, "Protocol binding witness",
      {{"type", "object"}, {"additionalProperties", false},
       {"properties", {{"binding_null", {{"type", "null"}}},
                        {"binding_value", {{"type", "string"}}}}},
       {"required", {"binding_null", "binding_value"}}}}};
  const Json first{{"binding_null", nullptr}, {"binding_value", "argument-one"}};
  const Json second{{"binding_null", nullptr}, {"binding_value", "argument-two"}};
  const std::vector<TemplarityChatMessage> messages{
      {"user", "900037"},
      TemplarityChatMessage::assistant("", {{"one", name, first}, {"two", name, second}}),
      TemplarityChatMessage::tool_result("two", Json{{"r", "reply-two"}}),
      TemplarityChatMessage::tool_result("one", Json{{"r", "reply-one"}})};
  const auto rendered = host.render(messages, false, tools).utf8;
  const auto user = rendered.find(wire.user_turn_open + "900037" + wire.user_turn_close);
  const auto begin = rendered.find(wire.assistant_turn_open, user);
  if (user == rendered.npos || begin == rendered.npos ||
      rendered.substr(0, user).find(name) == std::string::npos ||
      rendered.substr(0, user).find("binding_value") == std::string::npos)
    return "rendered tool declarations or user/assistant framing differ";
  const auto body = begin + wire.assistant_turn_open.size();
  const auto end = rendered.find(wire.history_call_block_end, body);
  if (end == rendered.npos) return "rendered assistant turn has no closing marker";
  // Probe literals contain no protocol delimiters. Arbitrary generated values
  // are framed by the shared bounded parser, never by this witness extraction.
  const json::ReadLimits limits(rendered.size() * 6, 4, 16);
  const auto parsed = parse_chat_tool_output(wire, tools,
      std::string_view(rendered).substr(body, end - body), "probe-", 2, limits);
  if (!std::all_of(parsed.text.begin(), parsed.text.end(), wire_space) ||
      parsed.calls.size() != 2 ||
      parsed.calls[0].name() != name || parsed.calls[1].name() != name ||
      parsed.calls[0].template_value()["function"]["arguments"] != first ||
      parsed.calls[1].template_value()["function"]["arguments"] != second)
    return "rendered assistant tool calls differ";
  auto position = end;
  for (const auto reply : {"reply-one", "reply-two"}) {
    position = rendered.find(wire.result_open, position);
    if (position == rendered.npos) return "rendered tool result has no opening marker";
    position += wire.result_open.size();
    const auto prefix = wire.result_prefix.empty() ? std::string{} :
        wire.result_prefix + name;
    if (!std::string_view(rendered).substr(position).starts_with(prefix))
      return "rendered tool result name differs";
    position += prefix.size();
    std::size_t consumed = 0;
    const auto remaining = std::string_view(rendered).substr(position);
    const auto response = wire.arguments.raw_string_delimiter.empty()
        ? json::read_object_prefix(remaining, consumed, true, limits)
        : read_raw_object(remaining, wire.arguments, limits, consumed);
    if (response != Json{{"r", reply}}) return "rendered tool results differ or are out of order";
    position += consumed;
    while (position < rendered.size() && wire_space(rendered[position])) ++position;
    if (!std::string_view(rendered).substr(position).starts_with(wire.result_close))
      return "rendered tool result has no closing marker";
    position += wire.result_close.size();
  }
  return {};
}

enum class MarkerUse { TemplateInput, GeneratedBytes, ChatControl, End };
std::optional<int> atomic_control(Tokenizer &tokenizer, const std::string &literal,
                                  bool require_special, MarkerUse use) {
  const auto ids = tokenizer.encode_chat_template(literal, false);
  if (!tokenizer.owns_exact_semantics() || ids.size() != 1 ||
      !tokenizer.contains_exact_token(ids[0]) ||
      (use != MarkerUse::TemplateInput && !tokenizer.token_is_generation_legal(ids[0])) ||
      (require_special && !tokenizer.token_is_special(ids[0])) ||
      (use == MarkerUse::GeneratedBytes && tokenizer.decode_exact(ids, false) != literal) ||
      (use == MarkerUse::ChatControl && tokenizer.decode_chat_control(ids[0]) != literal))
    return std::nullopt;
  return ids[0];
}

// A template can open a reasoning channel independently of its tool syntax.
// Reuse the readiness prompt and qualify the delimiters as generated bytes.
ChatReasoningBinding bind_reasoning_wire(
    Tokenizer &tokenizer, const TemplarityChatHost &host,
    const ChatToolWireFormat *tool_wire) {
  const auto &chatml = qwen3_hermes_tool_wire();
  const bool has_tool_reasoning = tool_wire && !tool_wire->reasoning_open.empty();
  if (has_tool_reasoning && tool_wire->reasoning_open != chatml.reasoning_open)
    return {tool_wire, {}};
  const auto &wire = has_tool_reasoning ? *tool_wire : chatml;
  const std::string_view prompt = host.readiness_render().utf8;
  if (!has_tool_reasoning &&
      (!wire.prompt_opens_reasoning(prompt) ||
       !prompt.substr(0, prompt.rfind(wire.reasoning_open)).ends_with(wire.assistant_turn_open)))
    return {};
  const auto open = atomic_control(tokenizer, wire.reasoning_open, false, MarkerUse::TemplateInput);
  const auto close = atomic_control(tokenizer, wire.reasoning_close, false, MarkerUse::TemplateInput);
  if (!open || !close || !tokenizer.token_is_generation_legal(*close) ||
      tokenizer.decode_chat_control(*open) != wire.reasoning_open ||
      tokenizer.decode_chat_control(*close) != wire.reasoning_close)
    return {};
  return {&wire, {*open, *close}};
}
} // namespace

std::unique_ptr<TemplarityChatHost> ChatToolModelBinding::prepare(
    vulformer_tool_profile expected, Tokenizer &tokenizer,
    const TemplarityChatModelFacts &facts, std::size_t maximum_messages,
    const std::vector<TemplarityChatTool> &catalog,
    std::shared_ptr<const ChatToolModelBinding> &resolved) {
  const auto none = [&] {
    auto host = std::make_unique<TemplarityChatHost>(facts, maximum_messages, catalog);
    resolved.reset(new ChatToolModelBinding(VULFORMER_TOOL_PROFILE_NONE, nullptr,
        bind_reasoning_wire(tokenizer, *host, nullptr), {}, {}, {}, std::nullopt));
    return host;
  };
  if (expected == VULFORMER_TOOL_PROFILE_NONE) {
    // Disabling tool output must not break a template's ordinary typed-content
    // input. Reuse verified context resolution, then withhold output capability.
    std::shared_ptr<const ChatToolModelBinding> detected;
    auto host = prepare(VULFORMER_TOOL_PROFILE_AUTO, tokenizer, facts,
                         maximum_messages, catalog, detected);
    resolved.reset(new ChatToolModelBinding(VULFORMER_TOOL_PROFILE_NONE, nullptr,
        detected->reasoning(), detected->context(), {}, {}, std::nullopt));
    return host;
  }
  if (expected != VULFORMER_TOOL_PROFILE_AUTO &&
      expected != VULFORMER_TOOL_PROFILE_GEMMA4_NATIVE &&
      expected != VULFORMER_TOOL_PROFILE_QWEN3_HERMES &&
      expected != VULFORMER_TOOL_PROFILE_QWEN3_CODER)
    throw TemplarityChatError(TemplarityChatFailure::InvalidRequest,
                             "unknown tool profile");
  std::string reason = "required atomic control tokens are absent or ineligible";
  const std::array candidates{
      std::pair{VULFORMER_TOOL_PROFILE_GEMMA4_NATIVE, &gemma4_native_tool_wire()},
      std::pair{VULFORMER_TOOL_PROFILE_QWEN3_HERMES, &qwen3_hermes_tool_wire()},
      std::pair{VULFORMER_TOOL_PROFILE_QWEN3_CODER, &qwen_coder_tool_wire(true)},
      std::pair{VULFORMER_TOOL_PROFILE_QWEN3_CODER, &qwen3_coder_tool_wire()}};
  for (const auto &[kind, format] : candidates) {
    if (expected != VULFORMER_TOOL_PROFILE_AUTO && expected != kind) continue;
    const auto &wire = *format;
    std::vector<vulformer_token> controls;
    std::vector<int> visible_controls;
    const auto output_use = format == &qwen_coder_tool_wire(true)
        ? MarkerUse::ChatControl : MarkerUse::GeneratedBytes;
    bool complete = true;
    for (const auto &literal : wire.output_controls) {
      auto id = atomic_control(tokenizer, literal, wire.special_controls_required, output_use);
      if (!id) { complete = false; break; }
      controls.push_back(*id);
      if (output_use == MarkerUse::ChatControl && tokenizer.decode_exact({*id}, false) != literal)
        visible_controls.push_back(*id);
    }
    for (const auto &literal : wire.template_controls)
      if (!atomic_control(tokenizer, literal, true, MarkerUse::TemplateInput))
        complete = false;
    std::optional<vulformer_token> tool_end;
    if (!wire.terminal_marker.empty()) {
      tool_end = atomic_control(tokenizer, wire.terminal_marker, true, MarkerUse::End);
      complete = complete && tool_end.has_value();
    }
    if (!complete) continue;
    const std::array<TemplarityChatBinding, 3> contexts = kind == VULFORMER_TOOL_PROFILE_GEMMA4_NATIVE
        ? std::array<TemplarityChatBinding, 3>{{
            {TemplarityToolResultPlacement::AssistantTurn, false, true},
            {TemplarityToolResultPlacement::SeparateMessages, true, true},
            {TemplarityToolResultPlacement::SeparateMessages, false, true}}}
        : std::array<TemplarityChatBinding, 3>{{
            {TemplarityToolResultPlacement::SeparateMessages, false, true},
            {TemplarityToolResultPlacement::SeparateMessages, true, true},
            {TemplarityToolResultPlacement::AssistantTurn, false, true}}};
    for (const auto &context : contexts) {
      try {
        // Four messages are required by this independent two-call witness.
        // The returned production host still enforces the configured ceiling.
        auto host = std::make_unique<TemplarityChatHost>(facts,
            std::max(maximum_messages, std::size_t{4}), catalog, context);
        for (const bool null_as_none : {false, true}) {
          if (kind != VULFORMER_TOOL_PROFILE_GEMMA4_NATIVE && null_as_none) break;
          const auto &candidate = kind == VULFORMER_TOOL_PROFILE_GEMMA4_NATIVE
              ? gemma4_native_tool_wire(null_as_none) : wire;
          try {
            if (const auto mismatch = verify_template_binding(*host, candidate); !mismatch.empty()) {
              reason = mismatch;
              continue;
            }
          } catch (const output_constraint_error &error) {
            if (error.status().code != VULFORMER_STATUS_INVALID_ARGUMENT) throw;
            reason = error.what();
            continue;
          } catch (const json::ReadError &error) {
            reason = error.what();
            continue;
          }
          if (maximum_messages < 4)
            host = std::make_unique<TemplarityChatHost>(facts, maximum_messages,
                                                       catalog, context);
          resolved.reset(new ChatToolModelBinding(kind, &candidate,
              bind_reasoning_wire(tokenizer, *host, &candidate), context,
              std::move(controls), std::move(visible_controls), tool_end));
          return host;
        }
      } catch (const TemplarityChatError &error) {
        if (error.failure() != TemplarityChatFailure::InvalidRequest &&
            error.failure() != TemplarityChatFailure::Unsupported) throw;
        reason = error.what();
      }
    }
  }
  if (expected == VULFORMER_TOOL_PROFILE_AUTO) return none();
  throw TemplarityChatError(TemplarityChatFailure::Unsupported,
      "requested tool profile does not match the loaded tokenizer/template: " + reason);
}
} // namespace vulformer
