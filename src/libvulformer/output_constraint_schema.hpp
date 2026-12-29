#pragma once
#include "output_constraint_syntax.hpp"
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <string>
#include <string_view>

namespace vulformer::constraints {
// Named markup parameters replace only the argument object's outer members.
// Nested values retain JSON. All controls are immutable protocol literals;
// reserved string values have no faithful raw spelling in that protocol.
struct SchemaParameterWireFormat {
  const std::string member_prefix, name_suffix, value_prefix, value_suffix;
  // The value suffix ends at its complete closing control. Later formatting
  // whitespace belongs here, so prefix rejection never waits for that space.
  const std::string member_separator{};
  const std::string true_literal = "true", false_literal = "false", null_literal = "null";
  const std::vector<std::string> reserved_literals{}, forbidden_string_values{};
  // Some wire converters consult only the root's declared member types rather
  // than resolving schema references/unions. Undeclared values are strings/null.
  const bool declared_parameter_types = false;
};

// Representation metadata lookup shared by the lowerer and projection cursor.
// This is not schema resolution/validation. Unsupported metadata would invoke
// a non-JSON literal evaluator in the reference and is diagnosed before use.
enum class SchemaParameterValueKind {
  Untyped, String, Null, Boolean, Integer, Number, Array, Object, Unsupported
};
SchemaParameterValueKind parameter_wire_type(const nlohmann::json &, std::string_view name);
SchemaParameterValueKind parameter_wire_type(const nlohmann::ordered_json &, std::string_view name);
// Caller-owned protocol policy over the same JSON Schema assertions. Empty
// raw delimiter selects ordinary escaped JSON strings. Profiles supply these
// literals as data; the compiler never guesses a model or accepts engine code.
struct SchemaWireFormat {
  const std::string raw_string_delimiter{};
  const bool bare_object_keys = false;
  const std::string null_literal = "null";
  const std::optional<SchemaParameterWireFormat> root_parameters{};
};
// Compile the documented JSON Schema generation profile through the existing
// GBNF frontend. JSON syntax reading and native matcher state remain separate
// canonical owners; this module owns schema assertions and lowering only.
std::string compile_json_schema_pattern(const nlohmann::json &schema);

// Immutable composition result. The namespace is a caller-generated GBNF rule
// identifier, never a tool name or user literal. A joint grammar includes each
// fragment's rules and references its root; the common frontend enforces the
// combined construction bounds. Function calls may intersect only the root
// with object values, preserving ordinary nested schemas and recursive refs.
struct JsonSchemaGrammar {
  const std::string root_rule;
  const std::string rules;
  const std::vector<DelimiterExcludedScalarRule> scalar_rules{};
};
JsonSchemaGrammar lower_json_schema_grammar(
    const nlohmann::json &schema, std::string_view rule_namespace,
    bool root_object_only = false, const SchemaWireFormat &format = {});
} // namespace vulformer::constraints
