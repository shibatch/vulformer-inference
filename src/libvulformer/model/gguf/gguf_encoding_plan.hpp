#pragma once

#include "gguf_model.hpp"
#include "tokenizer.hpp"

#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace vulformer {

class GGUFTokenizerUnsupported final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class GGUFTokenizerInvalid final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// Immutable construction-time authority for supported exact GGUF tokenizers.
// REFERENCE_CONFORMANCE owns their independent witnesses. Metadata resolves once;
// request execution never reinterprets GGUF values.
class GGUFEncodingPlan {
public:
  class Impl;

  explicit GGUFEncodingPlan(const GGUFModel &model);
  ~GGUFEncodingPlan();

  GGUFEncodingPlan(const GGUFEncodingPlan &) = delete;
  GGUFEncodingPlan &operator=(const GGUFEncodingPlan &) = delete;

  std::vector<int> encode(const std::string &text, bool bos, bool eos) const;
  std::vector<int> encode_declared(const std::string &text, bool add_special,
                                   bool parse_special) const;
  std::string decode(const std::vector<int> &tokens, bool remove_special,
                     bool unparse_special = false) const;
  std::string decode_compat(int previous_token, int token) const;
  std::unique_ptr<ExactDecodedTextState>
  make_decode_state(std::size_t maximum_tokens, std::size_t maximum_text_bytes,
                    bool remove_special, std::span<const int> visible_controls = {}) const;

  int vocabulary_size() const noexcept;
  int bos_id() const noexcept;
  int eos_id() const noexcept;
  bool is_eos(int token) const noexcept;
  const std::set<int> &eos_ids() const noexcept;
  const std::set<int> &suppressed_ids() const noexcept;
  bool contains_token(int token) const noexcept;
  bool token_is_special(int token) const noexcept;
  bool token_is_generation_legal(int token) const noexcept;
  std::size_t maximum_decoded_bytes_per_token() const noexcept;
  const std::vector<std::string> &pieces() const noexcept;

private:
  std::shared_ptr<const Impl> impl_;
};

} // namespace vulformer
