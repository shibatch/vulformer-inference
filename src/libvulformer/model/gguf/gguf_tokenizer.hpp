#pragma once
#include "gguf_model.hpp"
#include "model/gguf/gguf_encoding_plan.hpp"
#include "tokenizer/common/generic_tokenizer.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>

class GGUFTokenizer : public GenericTokenizer {
public:
  enum class Admission { LegacyCompatible, ExactProduction };

  explicit GGUFTokenizer(const GGUFModel &model,
                         Admission admission = Admission::LegacyCompatible);
  ~GGUFTokenizer() override;

  std::vector<int> encode(const std::string &text, bool bos, bool eos) override;
  std::vector<int> encode_chat_template(const std::string &text,
                                        bool add_special_tokens) override;
  std::string decode(int prev_token, int token) override;
  bool is_eos(int token_id) const override;
  bool owns_exact_semantics() const noexcept override {
    return static_cast<bool>(encoding_plan_);
  }
  std::unique_ptr<vulformer::ExactDecodedTextState>
  make_exact_decode_state(std::size_t maximum_tokens,
                          std::size_t maximum_text_bytes,
                          bool skip_special_tokens = true) const override;
  std::unique_ptr<vulformer::ExactDecodedTextState>
  make_chat_decode_state(std::size_t maximum_tokens, std::size_t maximum_text_bytes,
                         std::span<const int> visible_controls) const override;
  std::string decode_exact(const std::vector<int> &tokens,
                           bool skip_special_tokens = true) const override;
  std::string decode_chat_control(int token) const override;
  std::size_t maximum_decoded_bytes_per_token() const noexcept override;
  const std::set<int> &exact_eos_ids() const override;
  const std::set<int> &exact_suppressed_ids() const override;
  bool contains_exact_token(int token) const noexcept override;
  bool token_is_special(int token) const override;
  bool token_is_generation_legal(int token) const override;
  std::vector<vulformer::ChatTemplateSpecialToken>
  chat_template_special_tokens() const override;

  std::vector<int> encode_declared(const std::string &text,
                                   bool add_special_tokens,
                                   bool parse_special_tokens) const;
  std::string decode_declared(const std::vector<int> &tokens,
                              bool remove_special,
                              bool unparse_special = false) const;

private:
  std::map<unsigned char, std::string> byte_to_unicode;
  std::unique_ptr<vulformer::GGUFEncodingPlan> encoding_plan_;
  std::vector<vulformer::ChatTemplateSpecialToken>
      chat_template_special_tokens_;
};
