#pragma once

#include "output_constraint_program.hpp"
#include <memory>
#include <string_view>

namespace vulformer::constraints {

// Consumes a structured grammar one byte at a time. Committed configurations
// are shared across candidate queries; trials never change the accepted prefix.
class IncrementalGrammarState final {
public:
  IncrementalGrammarState(std::shared_ptr<const GrammarProgram> program,
                          std::size_t maximum_output_bytes,
                          uint32_t transition_budget);
  ~IncrementalGrammarState();
  IncrementalGrammarState(const IncrementalGrammarState &) = delete;
  IncrementalGrammarState &operator=(const IncrementalGrammarState &) = delete;

  bool viable() const noexcept;
  bool complete() const noexcept;
  bool can_extend() const;
  bool accepts(std::string_view suffix, std::string_view pending = {}) const;
  bool commit(std::string_view suffix);
  std::unique_ptr<IncrementalGrammarState> clone() const;

  // The committed inventory and query workspace are prepared and charged
  // separately. Neither grows at token sampling time.
  static uint64_t state_bytes(uint32_t transition_budget);
  static uint64_t scratch_bytes(uint32_t transition_budget);
  static uint64_t definition_bytes(const GrammarProgram &program);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer::constraints
