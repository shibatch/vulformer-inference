#include "model/gguf/gguf_tokenizer.hpp"
#include "core/checked/checked.hpp"
#include "tokenizer/common/tokenizer_utils.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>

using namespace vulformer;

GGUFTokenizer::GGUFTokenizer(const GGUFModel &model, Admission admission) {
  if (const auto found = model.get_metadata().find("tokenizer.chat_template");
      found != model.get_metadata().end()) {
    const auto *value = std::get_if<std::string>(&found->second.value);
    if (!value)
      throw vulformer::GGUFTokenizerInvalid(
          "GGUF tokenizer chat template must be a string");
    chat_template = *value;
  }
  if (admission == Admission::ExactProduction) {
    encoding_plan_ = std::make_unique<GGUFEncodingPlan>(model);
    vocab_size = encoding_plan_->vocabulary_size();
    vocab = encoding_plan_->pieces();
    vocab_scores.assign(static_cast<std::size_t>(vocab_size), 0.0F);
    is_special.assign(static_cast<std::size_t>(vocab_size), false);
    lstrip_special.assign(static_cast<std::size_t>(vocab_size), false);
    rstrip_special.assign(static_cast<std::size_t>(vocab_size), false);
    bos_id = encoding_plan_->bos_id();
    eos_id = encoding_plan_->eos_id();
    static constexpr std::pair<std::string_view, std::string_view> roles[] = {
        {"tokenizer.ggml.bos_token_id", "bos_token"},
        {"tokenizer.ggml.eos_token_id", "eos_token"},
        {"tokenizer.ggml.unknown_token_id", "unk_token"},
        {"tokenizer.ggml.padding_token_id", "pad_token"}};
    for (const auto &[key, name] : roles) {
      std::optional<int> token;
      if (const auto value =
              model.get_metadata_value<std::uint32_t>(std::string(key));
          value) {
        const auto represented = vulformer::checked::try_narrow<int>(*value);
        if (represented)
          token = represented.value();
      } else if (const auto value =
                     model.get_metadata_value<std::int32_t>(std::string(key));
                 value && *value >= 0)
        token = *value;
      if (token && encoding_plan_->contains_token(*token))
        chat_template_special_tokens_.push_back(
            {std::string(name), encoding_plan_->decode({*token}, false, true)});
    }
    build_sorted_vocab();
    return;
  }

  const auto tokens_ptr =
      model.get_metadata_value<std::vector<GGUFModel::MetadataValue>>(
          "tokenizer.ggml.tokens");
  const auto scores_ptr =
      model.get_metadata_value<std::vector<GGUFModel::MetadataValue>>(
          "tokenizer.ggml.scores");
  const auto types_ptr =
      model.get_metadata_value<std::vector<GGUFModel::MetadataValue>>(
          "tokenizer.ggml.token_type");
  if (!tokens_ptr)
    throw std::runtime_error(
        "GGUF model is missing required tokenizer metadata "
        "(tokenizer.ggml.tokens)");
  if (tokens_ptr->empty())
    throw std::runtime_error(
        "GGUF tokenizer metadata array is empty (tokenizer.ggml.tokens)");

  vocab_size = static_cast<int>(tokens_ptr->size());
  vocab.resize(vocab_size);
  vocab_scores.resize(vocab_size);
  is_special.assign(vocab_size, false);
  lstrip_special.assign(vocab_size, false);
  rstrip_special.assign(vocab_size, false);
  if (types_ptr)
    token_types.resize(vocab_size);

  bool found_sentencepiece_space = false;
  bool found_gpt2_space = false;
  for (int index = 0; index < vocab_size; ++index) {
    const auto token = std::get<std::string>(
        (*tokens_ptr)[static_cast<std::size_t>(index)].value);
    found_sentencepiece_space = found_sentencepiece_space ||
                                token.find("\xe2\x96\x81") != std::string::npos;
    found_gpt2_space =
        found_gpt2_space || token.find("\xc4\xa0") != std::string::npos;
  }

  const auto byte_mapping = get_byte_to_unicode();
  for (int index = 0; index < vocab_size; ++index) {
    auto token = std::get<std::string>(
        (*tokens_ptr)[static_cast<std::size_t>(index)].value);
    vocab_scores[index] =
        scores_ptr ? std::get<float>((*scores_ptr)[index].value) : 0.0F;
    if (types_ptr) {
      const auto type = std::get<std::int32_t>((*types_ptr)[index].value);
      token_types[index] = type;
      if (type == 2 || type == 3)
        is_special[index] = true;
    }
    if (found_gpt2_space && token.size() == 6 && token.substr(0, 3) == "<0x" &&
        token.back() == '>') {
      unsigned int value = 0;
      if (std::sscanf(token.c_str(), "<0x%02X>", &value) == 1)
        token = byte_mapping.at(static_cast<unsigned char>(value));
    }
    vocab[index] = std::move(token);
  }

  const auto normalize = [](std::string value) {
    for (std::size_t position = 0;
         (position = value.find("\xc4\xa0", position)) != std::string::npos;) {
      value.replace(position, 2, "\xe2\x96\x81");
      position += 3;
    }
    for (std::size_t position = 0;
         (position = value.find("\xc4\x8a", position)) != std::string::npos;) {
      value.replace(position, 2, "\n");
      ++position;
    }
    return value;
  };
  std::map<std::string, int> clean_vocab;
  for (int index = 0; index < vocab_size; ++index) {
    vocab[index] = normalize(vocab[index]);
    clean_vocab[vocab[index]] = index;
  }

  if (found_gpt2_space) {
    byte_to_unicode = byte_mapping;
    bos_id = -1;
    eos_id = 0;
  } else {
    bos_id = 1;
    eos_id = 2;
  }
  const auto token_id = [&](const std::string &key, int fallback) {
    if (const auto value = model.get_metadata_value<std::uint32_t>(key))
      return static_cast<int>(*value);
    if (const auto value = model.get_metadata_value<std::int32_t>(key))
      return static_cast<int>(*value);
    return fallback;
  };
  bos_id = token_id("tokenizer.ggml.bos_token_id", bos_id);
  eos_id = token_id("tokenizer.ggml.eos_token_id", eos_id);

  if (found_sentencepiece_space) {
    add_dummy_prefix = true;
  } else if (found_gpt2_space) {
    add_dummy_prefix = false;
    if (const auto value =
            model.get_metadata_value<bool>("tokenizer.ggml.add_space_prefix"))
      add_dummy_prefix = *value;
    else if (const auto value = model.get_metadata_value<std::uint8_t>(
                 "tokenizer.ggml.add_space_prefix"))
      add_dummy_prefix = *value != 0;
    else if (const auto value = model.get_metadata_value<std::int32_t>(
                 "tokenizer.ggml.add_space_prefix"))
      add_dummy_prefix = *value != 0;
  }

  const auto merges_ptr =
      model.get_metadata_value<std::vector<GGUFModel::MetadataValue>>(
          "tokenizer.ggml.merges");
  if (found_gpt2_space && merges_ptr) {
    for (std::size_t index = 0; index < merges_ptr->size(); ++index) {
      const auto merge = std::get<std::string>((*merges_ptr)[index].value);
      const auto separator = merge.find(' ');
      if (separator == std::string::npos)
        continue;
      const auto combined = normalize(merge.substr(0, separator)) +
                            normalize(merge.substr(separator + 1));
      if (const auto found = clean_vocab.find(combined);
          found != clean_vocab.end())
        vocab_scores[found->second] =
            static_cast<float>(merges_ptr->size() - index);
    }
  }
  build_sorted_vocab();
}

GGUFTokenizer::~GGUFTokenizer() = default;

std::vector<int> GGUFTokenizer::encode(const std::string &text, bool bos,
                                       bool eos) {
  if (encoding_plan_)
    return encoding_plan_->encode(text, bos, eos);
  return encode_shared(
      text, bos, eos, vocab_size, vocab, is_special, lstrip_special,
      rstrip_special, byte_to_unicode,
      [this](const std::string &value, bool add_bos, bool add_eos) {
        return GenericTokenizer::encode(value, add_bos, add_eos);
      });
}

std::vector<int> GGUFTokenizer::encode_chat_template(const std::string &text,
                                                     bool add_special_tokens) {
  if (encoding_plan_)
    return encoding_plan_->encode_declared(text, add_special_tokens, true);
  return Tokenizer::encode_chat_template(text, add_special_tokens);
}

std::string GGUFTokenizer::decode(int previous_token, int token) {
  if (encoding_plan_)
    return encoding_plan_->decode_compat(previous_token, token);
  static const auto unicode_to_byte = get_unicode_to_byte();
  return decode_shared(
      previous_token, token, vocab_size, vocab, has_space_symbol,
      byte_to_unicode.empty() ? std::map<std::string, unsigned char>{}
                              : unicode_to_byte,
      [this](int previous, int current) {
        return GenericTokenizer::decode(previous, current);
      });
}

bool GGUFTokenizer::is_eos(int token_id) const {
  return encoding_plan_ ? encoding_plan_->is_eos(token_id)
                        : GenericTokenizer::is_eos(token_id);
}

std::unique_ptr<vulformer::ExactDecodedTextState>
GGUFTokenizer::make_exact_decode_state(std::size_t maximum_tokens,
                                       std::size_t maximum_text_bytes,
                                       bool skip_special_tokens) const {
  return encoding_plan_ ? encoding_plan_->make_decode_state(maximum_tokens,
                                                            maximum_text_bytes,
                                                            skip_special_tokens)
                        : nullptr;
}

std::string GGUFTokenizer::decode_exact(const std::vector<int> &tokens,
                                        bool skip_special_tokens) const {
  if (!encoding_plan_)
    throw std::logic_error("GGUF tokenizer has no exact output authority");
  return encoding_plan_->decode(tokens, skip_special_tokens);
}

std::unique_ptr<vulformer::ExactDecodedTextState>
GGUFTokenizer::make_chat_decode_state(std::size_t maximum_tokens,
                                     std::size_t maximum_text_bytes,
                                     std::span<const int> visible_controls) const {
  return encoding_plan_ ? encoding_plan_->make_decode_state(
                              maximum_tokens, maximum_text_bytes, false, visible_controls)
                        : nullptr;
}

std::string GGUFTokenizer::decode_chat_control(int token) const {
  return decode_declared({token}, false, true);
}

std::size_t GGUFTokenizer::maximum_decoded_bytes_per_token() const noexcept {
  return encoding_plan_ ? encoding_plan_->maximum_decoded_bytes_per_token() : 0;
}

const std::set<int> &GGUFTokenizer::exact_eos_ids() const {
  if (!encoding_plan_)
    return Tokenizer::exact_eos_ids();
  return encoding_plan_->eos_ids();
}

const std::set<int> &GGUFTokenizer::exact_suppressed_ids() const {
  if (!encoding_plan_)
    return Tokenizer::exact_suppressed_ids();
  return encoding_plan_->suppressed_ids();
}

bool GGUFTokenizer::contains_exact_token(int token) const noexcept {
  return encoding_plan_ ? encoding_plan_->contains_token(token)
                        : Tokenizer::contains_exact_token(token);
}
bool GGUFTokenizer::token_is_special(int token) const {
  return encoding_plan_ ? encoding_plan_->token_is_special(token)
                        : GenericTokenizer::token_is_special(token);
}
bool GGUFTokenizer::token_is_generation_legal(int token) const {
  return encoding_plan_ ? encoding_plan_->token_is_generation_legal(token)
                        : GenericTokenizer::token_is_generation_legal(token);
}

std::vector<vulformer::ChatTemplateSpecialToken>
GGUFTokenizer::chat_template_special_tokens() const {
  return chat_template_special_tokens_;
}

std::vector<int>
GGUFTokenizer::encode_declared(const std::string &text, bool add_special_tokens,
                               bool parse_special_tokens) const {
  if (!encoding_plan_)
    throw std::logic_error("GGUF tokenizer has no exact encoding authority");
  return encoding_plan_->encode_declared(text, add_special_tokens,
                                         parse_special_tokens);
}

std::string GGUFTokenizer::decode_declared(const std::vector<int> &tokens,
                                           bool remove_special,
                                           bool unparse_special) const {
  if (!encoding_plan_)
    throw std::logic_error("GGUF tokenizer has no exact output authority");
  return encoding_plan_->decode(tokens, remove_special, unparse_special);
}
