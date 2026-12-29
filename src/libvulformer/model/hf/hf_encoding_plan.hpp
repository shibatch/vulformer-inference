#pragma once

#include <memory>
#include <nlohmann/json_fwd.hpp>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer.hpp"

namespace vulformer {

class HFDecodedTextState final : public ExactDecodedTextState {
public:
  ~HFDecodedTextState();
  HFDecodedTextState(HFDecodedTextState &&) noexcept;
  HFDecodedTextState &operator=(HFDecodedTextState &&) noexcept;

  HFDecodedTextState(const HFDecodedTextState &) = delete;
  HFDecodedTextState &operator=(const HFDecodedTextState &) = delete;

  void append(int token) override;
  void finish() override;
  std::string_view official_text() const noexcept override;
  std::string_view stable_text() const noexcept override;
  void enable_previews() override;
  ExactTokenPreview preview(int token) override;
  bool can_end() const noexcept override;
  std::uint64_t generation() const noexcept override;

private:
  friend class HFEncodingPlan;
  class Impl;
  explicit HFDecodedTextState(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Immutable, construction-time authority for the exact HF tokenizer subset.
// It owns encoding, single-input post-processing, token roles, decoding, and
// the structural capability decision consumed by production loading.
class HFEncodingPlan {
public:
  class Impl;
  enum class InputDialect { HuggingFace, SentencePieceModel };
  HFEncodingPlan(const nlohmann::json &tokenizer_json,
                 const nlohmann::json &tokenizer_config_json,
                 const nlohmann::json &generation_config_json,
                 InputDialect input_dialect = InputDialect::HuggingFace);
  ~HFEncodingPlan();

  HFEncodingPlan(const HFEncodingPlan &) = delete;
  HFEncodingPlan &operator=(const HFEncodingPlan &) = delete;

  bool owns_encoding() const noexcept;
  bool owns_exact_output() const noexcept;
  const std::string &unsupported_reason() const noexcept;
  std::vector<int> encode(const std::string &text, bool bos, bool eos) const;
  std::unique_ptr<HFDecodedTextState>
  make_decode_state(std::size_t maximum_tokens, std::size_t maximum_text_bytes,
                    bool skip_special_tokens) const;
  std::string decode(const std::vector<int> &tokens,
                     bool skip_special_tokens) const;
  int vocabulary_size() const noexcept;
  int bos_id() const noexcept;
  int eos_id() const noexcept;
  int unknown_id() const noexcept;
  const std::set<int> &eos_ids() const noexcept;
  bool is_eos(int token) const noexcept;
  bool contains_token(int token) const noexcept;
  bool token_is_special(int token) const noexcept;
  bool token_is_generation_legal(int token) const noexcept;
  std::size_t maximum_decoded_bytes_per_token() const noexcept;

private:
  std::unique_ptr<const Impl> impl_;
};

} // namespace vulformer
