#pragma once
#include "output_constraint_program.hpp"
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::constraints {
inline constexpr std::size_t maximum_language_rules = 512;
inline constexpr std::size_t maximum_language_source_bytes = 65536;
// Quote exact UTF-8 bytes as one GBNF literal for other language frontends.
std::string quote_gbnf_literal(std::string_view value);
// Native text-language frontends. Return anchored PCRE2 byte patterns whose
// terminals are exact UTF-8 encodings; no vocabulary, request or matcher state.
// Unsupported syntax/invalid recursion and construction limits throw the
// ordinary output_constraint_error before request admission.
std::string compile_regex_pattern(std::string_view source);
std::string compile_gbnf_pattern(std::string_view source,
                                 std::string_view root = "root");
// Private frontend terminal: consume one complete Unicode scalar unless a
// literal delimiter starts here. The ordinary textual dialect cannot supply
// these definitions. Literal data is quoted by the syntax owner, never treated
// as engine code; names/exclusions share the grammar's construction budget.
struct DelimiterExcludedScalarRule {
  const std::string name;
  const std::vector<std::string> delimiters;
};
std::string compile_gbnf_pattern(
    std::string_view source, std::string_view root,
    std::span<const DelimiterExcludedScalarRule> scalar_rules);
GrammarProgram compile_structured_grammar(
    std::string_view source, std::string_view root,
    std::span<const DelimiterExcludedScalarRule> scalar_rules = {});
} // namespace vulformer::constraints
