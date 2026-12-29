#pragma once
#include "tokenizer/common/generic_tokenizer.hpp"
#include <map>
#include <memory>
#include <optional>
#include <nlohmann/json_fwd.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer {
class HFEncodingPlan;
class HFDecodedTextState;

class HFTokenizerUnsupported final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
} // namespace vulformer

class HFTokenizer : public GenericTokenizer {
public:
  // A preloaded standalone template overrides tokenizer_config without
  // reopening the source directory during immutable model construction.
  struct LoadedPayloads {
    std::optional<std::string_view> chat_template_payload;
  };
  enum class Admission { LegacyCompatible, ExactProduction };
  HFTokenizer(const std::string &path,
              Admission admission = Admission::LegacyCompatible);
  HFTokenizer(const nlohmann::json &tokenizer_json,
              const nlohmann::json &tokenizer_config_json,
              Admission admission = Admission::LegacyCompatible);
  HFTokenizer(std::string_view tokenizer_payload,
              std::string_view tokenizer_config_payload, LoadedPayloads);
  HFTokenizer(std::string_view tokenizer_payload,
              std::string_view tokenizer_config_payload,
              std::string_view generation_config_payload, LoadedPayloads);
  ~HFTokenizer() override;

  std::vector<int> encode(const std::string &text, bool bos, bool eos) override;
  std::string decode(int prev_token, int token) override;
  const std::string &loaded_source_identity() const noexcept;
  std::string loaded_semantic_identity() const override;
  std::string get_unk_token() const override;
  std::vector<vulformer::ChatTemplateSpecialToken>
  chat_template_special_tokens() const override;
  bool owns_exact_semantics() const noexcept override;
  std::unique_ptr<vulformer::ExactDecodedTextState>
  make_exact_decode_state(std::size_t maximum_tokens,
                          std::size_t maximum_text_bytes,
                          bool skip_special_tokens = true) const override;
  std::unique_ptr<vulformer::HFDecodedTextState>
  make_decode_state(std::size_t maximum_tokens, std::size_t maximum_text_bytes,
                    bool skip_special_tokens = true) const;
  std::string decode_exact(const std::vector<int> &tokens,
                           bool skip_special_tokens = true) const override;
  std::size_t maximum_decoded_bytes_per_token() const noexcept override;
  bool is_eos(int token_id) const override;
  const std::set<int> &exact_eos_ids() const override;
  bool contains_exact_token(int token) const noexcept override;
  bool token_is_special(int token) const override;
  bool token_is_generation_legal(int token) const override;

private:
  void initialize(const nlohmann::json &tokenizer_json,
                  const nlohmann::json &tokenizer_config_json,
                  const nlohmann::json &generation_config_json,
                  Admission admission);
  void initialize_sentencepiece(std::string_view model_payload,
                                const nlohmann::json &tokenizer_config_json,
                                const nlohmann::json &generation_config_json,
                                Admission admission);

  std::map<unsigned char, std::string> byte_to_unicode;
  std::map<std::string, unsigned char> unicode_to_byte;
  std::unique_ptr<vulformer::HFEncodingPlan> encoding_plan_;
  std::set<int> eos_authority_;
  std::string source_identity_;
  std::string tokenizer_payload_identity_;
  std::string unk_token_;
  std::vector<vulformer::ChatTemplateSpecialToken>
      chat_template_special_tokens_;
};
