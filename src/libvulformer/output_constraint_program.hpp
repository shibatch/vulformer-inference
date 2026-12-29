#pragma once

#include "text/utf8/utf8.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vulformer::constraints {

// Shared syntax is resolved before a matcher consumes this program. A
// reference addresses a node, and alternatives contain only productive arms.
struct GrammarProgram {
  enum class Kind { Empty, Never, Terminal, Reference, Sequence, Alternative, Repeat };

  struct Node {
    Kind kind;
    std::vector<std::size_t> children;
    std::size_t reference = 0;
    uint32_t minimum = 1;
    uint32_t maximum = 1;
    std::string literal;
    std::vector<text::utf8::EncodedScalarRange> scalar_ranges;
    std::vector<std::string> excluded_delimiters;
    bool nullable = false;
  };

  std::vector<Node> nodes;
  std::size_t root = 0;
};

} // namespace vulformer::constraints
