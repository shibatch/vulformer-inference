#include "model/gguf/gguf_encoding_plan.hpp"

#include "core/checked/checked.hpp"
#include "gguf_model.hpp"
#include "text/utf8/utf8.hpp"
#include "tokenizer/common/bpe_plan.hpp"
#include "tokenizer/common/byte_trie.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace vulformer {
namespace {

enum class Family {
  Spm,
  Gpt2,
  LlamaBpe,
  Smaug,
  Qwen2,
  Qwen35,
  Qwen4,
  Smollm,
  Gemma4,
  O200k,
  DeepseekLlm
};
enum class TokenType : std::int32_t {
  Normal = 1,
  Unknown = 2,
  Control = 3,
  UserDefined = 4,
  Unused = 5,
  Byte = 6,
};

struct Segment {
  std::string text;
  int token = -1;
};

template <typename T>
const T &required_scalar(const GGUFModel &model, const char *key,
                         const char *diagnostic) {
  const auto found = model.get_metadata().find(key);
  if (found == model.get_metadata().end())
    throw std::runtime_error(diagnostic);
  const auto *value = std::get_if<T>(&found->second.value);
  if (!value)
    throw std::runtime_error(std::string(diagnostic) + " has the wrong type");
  return *value;
}

template <typename T>
std::optional<T> optional_scalar(const GGUFModel &model, const char *key,
                                 const char *diagnostic) {
  const auto found = model.get_metadata().find(key);
  if (found == model.get_metadata().end())
    return std::nullopt;
  const auto *value = std::get_if<T>(&found->second.value);
  if (!value)
    throw std::runtime_error(std::string(diagnostic) + " has the wrong type");
  return *value;
}

const std::vector<GGUFModel::MetadataValue> &
required_array(const GGUFModel &model, const char *key,
               const char *diagnostic) {
  return required_scalar<std::vector<GGUFModel::MetadataValue>>(model, key,
                                                                diagnostic);
}

std::vector<std::string>
string_array(const std::vector<GGUFModel::MetadataValue> &values,
             const char *diagnostic) {
  std::vector<std::string> result;
  result.reserve(values.size());
  for (const auto &value : values) {
    const auto *text = std::get_if<std::string>(&value.value);
    if (value.type != GGUFModel::Type::STRING || !text)
      throw std::runtime_error(std::string(diagnostic) +
                               " must contain only strings");
    result.push_back(*text);
  }
  return result;
}

std::optional<unsigned char> parse_byte_piece(std::string_view piece) {
  if (piece.size() != 6 || !piece.starts_with("<0x") || piece.back() != '>')
    return std::nullopt;
  const auto nibble = [](char value) -> std::optional<unsigned char> {
    if (value >= '0' && value <= '9')
      return static_cast<unsigned char>(value - '0');
    if (value >= 'A' && value <= 'F')
      return static_cast<unsigned char>(value - 'A' + 10);
    if (value >= 'a' && value <= 'f')
      return static_cast<unsigned char>(value - 'a' + 10);
    return std::nullopt;
  };
  const auto high = nibble(piece[3]);
  const auto low = nibble(piece[4]);
  if (!high || !low)
    return std::nullopt;
  return static_cast<unsigned char>((*high << 4) | *low);
}

} // namespace

class GGUFEncodingPlan::Impl {
public:
  explicit Impl(const GGUFModel &model) {
    byte_tokens.fill(-1);
    const auto declared_model = required_scalar<std::string>(
        model, "tokenizer.ggml.model", "GGUF tokenizer model is missing");
    const auto optional_pre = optional_scalar<std::string>(
        model, "tokenizer.ggml.pre", "GGUF tokenizer pre-type");
    if (!optional_pre && declared_model != "llama" &&
        declared_model != "gemma4")
      throw std::runtime_error("GGUF tokenizer pre-type is missing");
    const auto declared_pre = optional_pre.value_or("default");
    if (declared_model == "llama" && declared_pre == "default")
      family = Family::Spm;
    else if (declared_model == "gpt2" && declared_pre == "gpt-2")
      family = Family::Gpt2;
    else if (declared_model == "gpt2" && declared_pre == "llama-bpe")
      family = Family::LlamaBpe;
    // SMAUG shares Llama3 splitting, but retains declared merge ranks and
    // defaults to no BOS. Keep those policies separate from LlamaBpe's
    // ignore-merges shortcut; the shared BPE plan still owns all execution.
    else if (declared_model == "gpt2" && declared_pre == "smaug-bpe")
      family = Family::Smaug;
    else if (declared_model == "gpt2" && declared_pre == "qwen2")
      family = Family::Qwen2;
    else if (declared_model == "gpt2" && declared_pre == "qwen35")
      family = Family::Qwen35;
    else if (declared_model == "gpt2" && declared_pre == "qwen4")
      family = Family::Qwen4;
    else if (declared_model == "gpt2" && declared_pre == "smollm")
      family = Family::Smollm;
    else if (declared_model == "gpt2" && declared_pre == "gpt-4o")
      family = Family::O200k;
    else if (declared_model == "gpt2" && declared_pre == "deepseek-llm")
      family = Family::DeepseekLlm;
    else if (declared_model == "gemma4" &&
             (!optional_pre || declared_pre == "gemma4"))
      family = Family::Gemma4;
    else
      throw GGUFTokenizerUnsupported(
          "GGUF tokenizer model/pre semantics are unsupported");

    pieces =
        string_array(required_array(model, "tokenizer.ggml.tokens",
                                    "GGUF tokenizer token array is missing"),
                     "GGUF tokenizer token array");
    if (pieces.empty() || pieces.size() > static_cast<std::size_t>(
                                              std::numeric_limits<int>::max()))
      throw std::runtime_error("GGUF tokenizer token array has invalid size");
    types.reserve(pieces.size());
    const auto &type_values =
        required_array(model, "tokenizer.ggml.token_type",
                       "GGUF tokenizer token-type array is missing");
    if (type_values.size() != pieces.size())
      throw std::runtime_error(
          "GGUF tokenizer token/type array lengths differ");
    for (const auto &value : type_values) {
      const auto *type = std::get_if<std::int32_t>(&value.value);
      if (value.type != GGUFModel::Type::INT32 || !type)
        throw std::runtime_error(
            "GGUF tokenizer token types must be signed INT32 values");
      if (*type < 0 || *type > 6)
        throw std::runtime_error("GGUF tokenizer token type is invalid");
      if (*type == 0)
        throw GGUFTokenizerUnsupported(
            "GGUF tokenizer UNDEFINED token semantics are unsupported");
      types.push_back(static_cast<TokenType>(*type));
    }
    for (std::size_t index = 0; index < pieces.size(); ++index) {
      if (pieces[index].empty())
        throw std::runtime_error("GGUF tokenizer contains an empty token");
      if (!text::utf8::validate(pieces[index]))
        throw std::runtime_error("GGUF tokenizer token is not valid UTF-8");
      if (!piece_to_id.emplace(pieces[index], static_cast<int>(index)).second)
        throw std::runtime_error("GGUF tokenizer contains duplicate tokens");
      const auto byte = parse_byte_piece(pieces[index]);
      if (types[index] == TokenType::Byte && !byte)
        throw std::runtime_error("GGUF BYTE token spelling is malformed");
      if (family == Family::Spm && byte) {
        if (byte_tokens[*byte] != -1)
          throw std::runtime_error(
              "GGUF SentencePiece byte fallback contains a duplicate byte");
        byte_tokens[*byte] = static_cast<int>(index);
      }
    }

    scores.assign(pieces.size(), 0.0F);
    const auto score_values =
        model.get_metadata().find("tokenizer.ggml.scores");
    if (score_values == model.get_metadata().end()) {
      if (family == Family::Spm)
        throw GGUFTokenizerUnsupported(
            "GGUF SentencePiece score array is required");
    } else {
      const auto *values = std::get_if<std::vector<GGUFModel::MetadataValue>>(
          &score_values->second.value);
      if (!values || values->size() != pieces.size())
        throw std::runtime_error(
            "GGUF tokenizer token/score array lengths differ");
      for (std::size_t index = 0; index < values->size(); ++index) {
        const auto *score = std::get_if<float>(&(*values)[index].value);
        if ((*values)[index].type != GGUFModel::Type::FLOAT32 || !score)
          throw std::runtime_error(
              "GGUF tokenizer scores must be FLOAT32 values");
        scores[index] = *score;
      }
    }
    bos = role(model, "tokenizer.ggml.bos_token_id", 1, "BOS");
    eos = role(model, "tokenizer.ggml.eos_token_id", 2, "EOS");
    unknown = role(model, "tokenizer.ggml.unknown_token_id", 0, "unknown");
    padding = role(model, "tokenizer.ggml.padding_token_id", -1, "padding");
    (void)padding;
    add_bos = family == Family::Spm || family == Family::LlamaBpe ||
              family == Family::Gemma4;
    add_eos = false;
    add_space = family == Family::Spm;
    if (const auto value =
            optional_scalar<bool>(model, "tokenizer.ggml.add_bos_token",
                                  "GGUF tokenizer add_bos_token"))
      add_bos = *value;
    if (const auto value =
            optional_scalar<bool>(model, "tokenizer.ggml.add_eos_token",
                                  "GGUF tokenizer add_eos_token"))
      add_eos = *value;
    if (const auto value =
            optional_scalar<bool>(model, "tokenizer.ggml.add_space_prefix",
                                  "GGUF tokenizer add_space_prefix"))
      add_space = *value;

    eos_set.insert(eos);
    // Match the pinned llama.cpp EOG declaration semantics. Some converters
    // preserve only one primary EOS metadata field and retain additional EOG
    // roles through their canonical token spellings.
    constexpr std::string_view eog_spellings[] = {"<|eot_id|>",
                                                  "<|im_end|>",
                                                  "<|end|>",
                                                  "<|return|>",
                                                  "<|call|>",
                                                  "<|flush|>",
                                                  "<|calls|>",
                                                  "<end_of_turn>",
                                                  "<|endoftext|>",
                                                  "</s>",
                                                  "<|eom_id|>",
                                                  "<EOT>",
                                                  "_<EOT>",
                                                  "[EOT]",
                                                  "[EOS]",
                                                  "<|end_of_text|>",
                                                  "<end_of_utterance>",
                                                  "<eos>",
                                                  "<turn|>",
                                                  "<|tool_response>",
                                                  "<｜end▁of▁sentence｜>"};
    for (const auto spelling : eog_spellings)
      if (const auto found = piece_to_id.find(std::string(spelling));
          found != piece_to_id.end())
        eos_set.insert(found->second);
    const auto erase_spelling = [&](std::string_view spelling) {
      if (const auto found = piece_to_id.find(std::string(spelling));
          found != piece_to_id.end())
        eos_set.erase(found->second);
    };
    const auto contains_spelling = [&](std::string_view spelling) {
      return piece_to_id.contains(std::string(spelling));
    };
    if ((contains_spelling("<|return|>") && contains_spelling("<|call|>")) ||
        (contains_spelling("<|calls|>") && contains_spelling("<|flush|>")))
      erase_spelling("<|end|>");
    if (contains_spelling("<|tool_response>"))
      erase_spelling("</s>");
    if (const auto found =
            model.get_metadata().find("tokenizer.ggml.suppress_tokens");
        found != model.get_metadata().end()) {
      const auto *values = std::get_if<std::vector<GGUFModel::MetadataValue>>(
          &found->second.value);
      if (found->second.type != GGUFModel::Type::ARRAY || !values)
        throw std::runtime_error(
            "GGUF tokenizer suppress-token declaration must be an array");
      for (const auto &value : *values) {
        const auto *token = std::get_if<std::int32_t>(&value.value);
        if (value.type != GGUFModel::Type::INT32 || !token)
          throw std::runtime_error(
              "GGUF tokenizer suppress-token IDs must be signed INT32 values");
        if (!contains(*token))
          throw std::runtime_error(
              "GGUF tokenizer suppress-token ID is outside the vocabulary");
        suppressed_set.insert(*token);
      }
    }
    for (std::size_t index = 0; index < pieces.size(); ++index)
      if (types[index] == TokenType::UserDefined ||
          types[index] == TokenType::Control ||
          types[index] == TokenType::Unknown)
        special_ids.push_back(static_cast<int>(index));
    std::sort(special_ids.begin(), special_ids.end(), [&](int left, int right) {
      if (pieces[left].size() != pieces[right].size())
        return pieces[left].size() > pieces[right].size();
      return left < right;
    });

    if (family != Family::Spm) {
      const auto merges =
          string_array(required_array(model, "tokenizer.ggml.merges",
                                      "GGUF BPE merge array is missing"),
                       "GGUF BPE merge array");
      validate_merges(merges);
      if (family == Family::Gemma4) {
        for (std::size_t rank = 0; rank < merges.size(); ++rank) {
          const auto separator = merges[rank].find(' ');
          gemma4_merge_ranks.emplace(
              std::make_pair(merges[rank].substr(0, separator),
                             merges[rank].substr(separator + 1)),
              rank);
        }
        calculate_output_bound();
        return;
      }
      tokenizer::common::BpeSpecification specification;
      specification.pieces = pieces;
      specification.occupied.assign(pieces.size(), true);
      // Qwen 4 uses the Qwen3.5 split with the exact-vocabulary shortcut
      // declared by its tiktoken-converted BPE model.
      specification.ignore_merges = family == Family::LlamaBpe || family == Family::Qwen4;
      specification.add_prefix_space = false;
      specification.use_regex = family == Family::Gpt2;
      for (std::size_t token = 0; token < types.size(); ++token)
        if (types[token] == TokenType::UserDefined)
          specification.added_tokens.push_back(
              {pieces[token], static_cast<int>(token), token});
      if (family == Family::Gpt2)
        specification.pretokenizer =
            tokenizer::common::BpePretokenizer::ByteLevel;
      else if (family == Family::Qwen2)
        specification.pretokenizer =
            tokenizer::common::BpePretokenizer::QwenSplit;
      else if (family == Family::Qwen35 || family == Family::Qwen4)
        specification.pretokenizer =
            tokenizer::common::BpePretokenizer::Qwen35Split;
      else if (family == Family::Smollm)
        specification.pretokenizer =
            tokenizer::common::BpePretokenizer::GgufSmollmSplit;
      else if (family == Family::O200k)
        specification.pretokenizer =
            tokenizer::common::BpePretokenizer::O200kSplit;
      else if (family == Family::DeepseekLlm)
        specification.pretokenizer =
            tokenizer::common::BpePretokenizer::DeepseekLlmSplit;
      else
        specification.pretokenizer =
            tokenizer::common::BpePretokenizer::SmollmSplit;
      specification.merges.reserve(merges.size());
      for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const auto &merge = merges[rank];
        const auto separator = merge.find(' ');
        const auto left = merge.substr(0, separator);
        const auto right = merge.substr(separator + 1);
        const auto left_id = piece_to_id.find(left);
        const auto right_id = piece_to_id.find(right);
        const auto result_id = piece_to_id.find(left + right);
        if (left_id != piece_to_id.end() && right_id != piece_to_id.end() &&
            result_id != piece_to_id.end())
          specification.merges.push_back({left_id->second, right_id->second,
                                          result_id->second,
                                          static_cast<std::uint32_t>(rank)});
      }
      bpe = std::make_unique<tokenizer::common::BpePlan>(
          std::move(specification));
    }
    calculate_output_bound();
  }

  std::vector<int> encode(const std::string &text, bool requested_bos,
                          bool requested_eos) const {
    auto result = encode_core(text, false);
    if (requested_bos && add_bos)
      result.insert(result.begin(), bos);
    if (requested_eos && add_eos)
      result.push_back(eos);
    return result;
  }

  std::vector<int> encode_declared(const std::string &text, bool add_special,
                                   bool parse_special) const {
    auto result = encode_core(text, parse_special);
    if (add_special && add_bos)
      result.insert(result.begin(), bos);
    if (add_special && add_eos)
      result.push_back(eos);
    return result;
  }

  // One positional output policy serves complete decoding and candidate deltas.
  // Leading-space removal belongs to input position zero, even when that
  // position emits nothing; a removed initial BOS suppresses that removal.
  void append_output_piece(int token, bool first, bool last,
                           bool remove_special, bool unparse_special,
                           std::string &output) const {
    if (!contains(token))
      throw std::runtime_error("GGUF decoded token is outside the vocabulary");
    if (remove_special && ((first && add_bos && token == bos) ||
                           (last && add_eos && token == eos)))
      return;
    append_piece(token, unparse_special, output);
    trim_initial_space(first, output);
  }
  void trim_initial_space(bool first, std::string &output) const {
    if (first && add_space && !output.empty() && output.front() == ' ')
      output.erase(output.begin());
  }

  void decode_into(const std::vector<int> &tokens, bool remove_special,
                   bool unparse_special, std::string &output,
                   std::span<const int> visible_controls = {}) const {
    output.clear();
    for (std::size_t index = 0; index < tokens.size(); ++index)
      append_output_piece(tokens[index], index == 0, index + 1 == tokens.size(),
                          remove_special, unparse_special ||
                              std::ranges::find(visible_controls, tokens[index]) !=
                                  visible_controls.end(), output);
  }

  bool contains(int token) const noexcept {
    return token >= 0 && token < static_cast<int>(pieces.size());
  }

  std::string decode_compat(int previous_token, int token) const {
    if (!contains(token))
      return {};
    std::string result;
    result.reserve(maximum_piece_bytes);
    append_piece(token, false, result);
    if (family == Family::Spm && add_space && previous_token == -1 &&
        !result.empty() && result.front() == ' ')
      result.erase(result.begin());
    return result;
  }

  Family family = Family::Spm;
  std::shared_ptr<const tokenizer::common::ByteTrie> candidate_index() const {
    // O(V + total piece bytes * 256) once under call_once publication. No
    // execution lock or user callback is involved; ordinary decoding never
    // touches this gate. Concurrent first index users share the finished table.
    std::call_once(candidate_index_once_, [&] {
      std::vector<std::string> raw(pieces.size());
      std::vector<tokenizer::common::ByteTrie::Entry> entries;
      entries.reserve(pieces.size());
      for (std::size_t token = 0; token < pieces.size(); ++token) {
        if (types[token] == TokenType::Unused) continue;
        append_piece(static_cast<int>(token), false, raw[token]);
        entries.push_back({raw[token], static_cast<int>(token)});
      }
      candidate_index_ = std::make_shared<const tokenizer::common::ByteTrie>(entries);
    });
    return candidate_index_;
  }

  std::vector<std::string> pieces;
  std::vector<float> scores;
  std::array<int, 256> byte_tokens;
  std::vector<TokenType> types;
  std::unordered_map<std::string, int> piece_to_id;
  std::vector<int> special_ids;
  std::set<int> eos_set;
  std::set<int> suppressed_set;
  std::unique_ptr<tokenizer::common::BpePlan> bpe;
  std::map<std::pair<std::string, std::string>, std::size_t> gemma4_merge_ranks;
  int bos = -1;
  int eos = -1;
  int unknown = -1;
  int padding = -1;
  bool add_bos = false;
  bool add_eos = false;
  bool add_space = false;
  std::size_t maximum_piece_bytes = 1;

private:
  mutable std::once_flag candidate_index_once_;
  mutable std::shared_ptr<const tokenizer::common::ByteTrie> candidate_index_;
  int role(const GGUFModel &model, const char *key, int fallback,
           const char *name) const {
    int resolved = fallback;
    if (const auto value = optional_scalar<std::uint32_t>(model, key, key)) {
      if (std::string_view(name) == "padding" &&
          *value == std::numeric_limits<std::uint32_t>::max())
        return -1;
      const auto token = checked::try_narrow<int>(*value);
      if (!token)
        throw std::runtime_error(std::string("GGUF tokenizer ") + name +
                                 " role is outside the vocabulary");
      resolved = token.value();
    }
    if (resolved < 0) {
      if (std::string_view(name) == "padding")
        return resolved;
      throw std::runtime_error(std::string("GGUF tokenizer ") + name +
                               " role is missing");
    }
    if (!contains(resolved))
      throw std::runtime_error(std::string("GGUF tokenizer ") + name +
                               " role is outside the vocabulary");
    return resolved;
  }

  void validate_merges(const std::vector<std::string> &merges) const {
    std::set<std::pair<std::string, std::string>> seen;
    for (const auto &merge : merges) {
      const auto separator = merge.find(' ');
      if (separator == std::string::npos || separator == 0 ||
          separator + 1 == merge.size() ||
          merge.find(' ', separator + 1) != std::string::npos)
        throw std::runtime_error("GGUF BPE merge declaration is malformed");
      const auto left = merge.substr(0, separator);
      const auto right = merge.substr(separator + 1);
      if (!seen.emplace(left, right).second)
        throw std::runtime_error("GGUF BPE merge declaration is duplicated");
    }
  }

  std::vector<Segment> partition(std::string text, bool parse_special) const {
    std::vector<Segment> result{{std::move(text), -1}};
    for (const int token : special_ids) {
      if (!parse_special && (types[token] == TokenType::Control ||
                             types[token] == TokenType::Unknown))
        continue;
      std::vector<Segment> next;
      for (auto &segment : result) {
        if (segment.token >= 0) {
          next.push_back(std::move(segment));
          continue;
        }
        std::size_t offset = 0;
        while (offset < segment.text.size()) {
          const auto match = segment.text.find(pieces[token], offset);
          if (match == std::string::npos)
            break;
          if (match != offset)
            next.push_back({segment.text.substr(offset, match - offset), -1});
          next.push_back({{}, token});
          offset = match + pieces[token].size();
        }
        if (offset < segment.text.size())
          next.push_back({segment.text.substr(offset), -1});
      }
      result = std::move(next);
    }
    return result;
  }

  std::vector<int> encode_core(const std::string &text,
                               bool parse_special) const {
    if (family == Family::Gemma4) {
      std::vector<int> output;
      for (const auto &segment : partition(text, parse_special)) {
        if (segment.token >= 0) {
          output.push_back(segment.token);
          continue;
        }
        auto encoded = gemma4_bpe(segment.text);
        output.insert(output.end(), encoded.begin(), encoded.end());
      }
      return output;
    }
    if (family != Family::Spm) {
      if (!text::utf8::validate(text))
        throw std::runtime_error("HF tokenizer input is not valid UTF-8");
      if (!parse_special)
        return bpe->encode(text);
      // The ordinary product API does not request control/unknown parsing.
      // AUDE1's parse-special witness is handled by the same typed partition.
      std::vector<int> output;
      for (const auto &segment : partition(text, true)) {
        if (segment.token >= 0)
          output.push_back(segment.token);
        else {
          auto encoded = bpe->encode(segment.text);
          output.insert(output.end(), encoded.begin(), encoded.end());
        }
      }
      return output;
    }
    std::vector<int> output;
    bool previous_special = true;
    for (const auto &segment : partition(text, parse_special)) {
      if (segment.token >= 0) {
        output.push_back(segment.token);
        previous_special = true;
        continue;
      }
      std::string value;
      if (add_space && previous_special)
        value.push_back(' ');
      value += segment.text;
      for (std::size_t offset = 0;
           (offset = value.find(' ', offset)) != std::string::npos;) {
        value.replace(offset, 1, "\xe2\x96\x81");
        offset += 3;
      }
      auto encoded = spm(value);
      output.insert(output.end(), encoded.begin(), encoded.end());
      previous_special = false;
    }
    return output;
  }

  std::vector<int> spm(const std::string &text) const {
    struct Symbol {
      std::string text;
      int previous = -1;
      int next = -1;
      bool alive = true;
    };
    struct Bigram {
      float score = 0;
      int left = -1;
      int right = -1;
      std::size_t size = 0;
    };
    struct Compare {
      bool operator()(const Bigram &left, const Bigram &right) const {
        return left.score < right.score ||
               (left.score == right.score && left.left > right.left);
      }
    };
    std::vector<Symbol> symbols;
    for (std::size_t offset = 0; offset < text.size();) {
      auto size = text::utf8::strict_sequence_width(
          static_cast<unsigned char>(text[offset]));
      if (!size || offset + size > text.size())
        size = 1;
      const int index = static_cast<int>(symbols.size());
      symbols.push_back({text.substr(offset, size), index - 1, -1, true});
      if (index)
        symbols[index - 1].next = index;
      offset += size;
    }
    std::priority_queue<Bigram, std::vector<Bigram>, Compare> queue;
    auto add = [&](int left, int right) {
      if (left < 0 || right < 0 || !symbols[left].alive ||
          !symbols[right].alive)
        return;
      const auto combined = symbols[left].text + symbols[right].text;
      const auto found = piece_to_id.find(combined);
      if (found != piece_to_id.end())
        queue.push({scores[found->second], left, right, combined.size()});
    };
    for (int index = 1; index < static_cast<int>(symbols.size()); ++index)
      add(index - 1, index);
    while (!queue.empty()) {
      const auto candidate = queue.top();
      queue.pop();
      auto &left = symbols[candidate.left];
      auto &right = symbols[candidate.right];
      if (!left.alive || !right.alive || left.next != candidate.right ||
          left.text.size() + right.text.size() != candidate.size)
        continue;
      left.text += right.text;
      right.alive = false;
      left.next = right.next;
      if (right.next >= 0)
        symbols[right.next].previous = candidate.left;
      add(left.previous, candidate.left);
      add(candidate.left, left.next);
    }
    std::vector<int> output;
    if (symbols.empty())
      return output;
    for (int index = 0; index >= 0; index = symbols[index].next) {
      const auto found = piece_to_id.find(symbols[index].text);
      if (found != piece_to_id.end()) {
        output.push_back(found->second);
        continue;
      }
      bool has_complete_byte_fallback = true;
      for (const unsigned char byte : symbols[index].text)
        has_complete_byte_fallback &= byte_tokens[byte] >= 0;
      if (!has_complete_byte_fallback) {
        output.push_back(unknown);
        continue;
      }
      for (const unsigned char byte : symbols[index].text)
        output.push_back(byte_tokens[byte]);
    }
    return output;
  }

  std::vector<int> gemma4_bpe(const std::string &text) const {
    struct Symbol {
      std::string text;
      int previous = -1;
      int next = -1;
      bool alive = true;
    };
    struct Bigram {
      std::size_t rank = 0;
      int left = -1;
      int right = -1;
      std::string text;
    };
    struct Compare {
      bool operator()(const Bigram &left, const Bigram &right) const {
        return left.rank > right.rank ||
               (left.rank == right.rank && left.left > right.left);
      }
    };

    std::string normalized;
    normalized.reserve(text.size());
    for (const char value : text) {
      if (value == ' ')
        normalized.append("\xe2\x96\x81");
      else
        normalized.push_back(value);
    }

    std::vector<int> output;
    for (std::size_t begin = 0; begin < normalized.size();) {
      const bool newline = normalized[begin] == '\n';
      std::size_t end = begin + 1;
      while (end < normalized.size() && (normalized[end] == '\n') == newline)
        ++end;
      const auto word = normalized.substr(begin, end - begin);
      if (newline) {
        if (const auto found = piece_to_id.find(word);
            found != piece_to_id.end()) {
          output.push_back(found->second);
          begin = end;
          continue;
        }
      }

      std::vector<Symbol> symbols;
      for (std::size_t offset = 0; offset < word.size();) {
        auto size = text::utf8::strict_sequence_width(
            static_cast<unsigned char>(word[offset]));
        if (!size || offset + size > word.size())
          size = 1;
        const int index = static_cast<int>(symbols.size());
        symbols.push_back({word.substr(offset, size), index - 1, -1, true});
        if (index)
          symbols[index - 1].next = index;
        offset += size;
      }
      std::priority_queue<Bigram, std::vector<Bigram>, Compare> queue;
      const auto add = [&](int left, int right) {
        if (left < 0 || right < 0 || !symbols[left].alive ||
            !symbols[right].alive)
          return;
        const auto found =
            gemma4_merge_ranks.find({symbols[left].text, symbols[right].text});
        if (found != gemma4_merge_ranks.end())
          queue.push({found->second, left, right,
                      symbols[left].text + symbols[right].text});
      };
      for (int index = 1; index < static_cast<int>(symbols.size()); ++index)
        add(index - 1, index);
      while (!queue.empty()) {
        const auto candidate = queue.top();
        queue.pop();
        auto &left = symbols[candidate.left];
        auto &right = symbols[candidate.right];
        if (!left.alive || !right.alive || left.next != candidate.right ||
            left.text + right.text != candidate.text)
          continue;
        left.text += right.text;
        right.alive = false;
        left.next = right.next;
        if (right.next >= 0)
          symbols[right.next].previous = candidate.left;
        add(left.previous, candidate.left);
        add(candidate.left, left.next);
      }
      for (int index = symbols.empty() ? -1 : 0; index >= 0;
           index = symbols[index].next) {
        const auto found = piece_to_id.find(symbols[index].text);
        if (found != piece_to_id.end()) {
          output.push_back(found->second);
          continue;
        }
        for (const unsigned char byte : symbols[index].text) {
          constexpr char digits[] = "0123456789ABCDEF";
          std::string spelling = "<0x00>";
          spelling[3] = digits[byte >> 4];
          spelling[4] = digits[byte & 15];
          if (const auto byte_token = piece_to_id.find(spelling);
              byte_token != piece_to_id.end())
            output.push_back(byte_token->second);
        }
      }
      begin = end;
    }
    return output;
  }

  void append_piece(int token, bool unparse_special,
                    std::string &output) const {
    const auto type = types[token];
    if ((type == TokenType::Unknown || type == TokenType::Control) &&
        !unparse_special)
      return;
    if (type == TokenType::Unused)
      return;
    // Declared special spellings are literal output in every GGUF family.
    // ByteLevel inverse mapping and SentencePiece whitespace replacement
    // belong only to NORMAL pieces, including when controls are unparsed.
    if (type == TokenType::UserDefined || type == TokenType::Control ||
        type == TokenType::Unknown) {
      output.append(pieces[token]);
      return;
    }
    if (type == TokenType::Byte) {
      const auto byte = parse_byte_piece(pieces[token]);
      if (!byte)
        throw std::runtime_error("GGUF BYTE token spelling is malformed");
      output.push_back(static_cast<char>(*byte));
      return;
    }
    if (family == Family::Spm || family == Family::Gemma4) {
      std::size_t offset = 0;
      while (offset < pieces[token].size()) {
        const auto found = pieces[token].find("\xe2\x96\x81", offset);
        if (found == std::string::npos) {
          output.append(pieces[token], offset, std::string::npos);
          break;
        }
        output.append(pieces[token], offset, found - offset);
        output.push_back(' ');
        offset = found + 3;
      }
      return;
    }
    for (std::size_t offset = 0; offset < pieces[token].size();) {
      auto size = text::utf8::strict_sequence_width(
          static_cast<unsigned char>(pieces[token][offset]));
      if (!size || offset + size > pieces[token].size())
        throw std::runtime_error("GGUF BPE token is not valid UTF-8");
      const auto scalar = std::string_view(pieces[token]).substr(offset, size);
      const auto decoded = text::utf8::decode_scalar(scalar);
      if (decoded.status != text::utf8::DecodeStatus::Scalar)
        throw std::runtime_error("GGUF BPE token is not valid UTF-8");
      const auto value =
          tokenizer::common::bytelevel_unicode_to_byte(decoded.scalar.value);
      if (!value)
        throw GGUFTokenizerUnsupported(
            "GGUF BPE token uses an unsupported byte mapping");
      output.push_back(static_cast<char>(*value));
      offset += size;
    }
  }

  void calculate_output_bound() {
    std::string decoded;
    for (std::size_t token = 0; token < pieces.size(); ++token) {
      decoded.clear();
      append_piece(static_cast<int>(token), true, decoded);
      maximum_piece_bytes = std::max(maximum_piece_bytes, decoded.size());
    }
    const auto bound =
        checked::try_multiply(maximum_piece_bytes, std::size_t{3});
    if (!bound)
      throw std::overflow_error("GGUF decoded-text bound overflows");
    maximum_piece_bytes = bound.value();
  }
};

class GGUFDecodedTextState final : public ExactDecodedTextState {
public:
  GGUFDecodedTextState(std::shared_ptr<const GGUFEncodingPlan::Impl> plan,
                       std::size_t maximum_tokens,
                       std::size_t maximum_text_bytes, bool remove_special,
                       std::span<const int> visible_controls)
      : plan_(std::move(plan)), remove_special_(remove_special),
        visible_controls_(visible_controls.begin(), visible_controls.end()) {
    if (plan_->maximum_piece_bytes &&
        maximum_tokens > maximum_text_bytes / plan_->maximum_piece_bytes)
      throw std::invalid_argument(
          "GGUF decoder text capacity is below the exact output bound");
    tokens_.reserve(maximum_tokens);
    official_.reserve(maximum_text_bytes);
    stable_.reserve(maximum_text_bytes);
  }

  void append(int token) override {
    if (tokens_.size() == tokens_.capacity() || !plan_->contains(token))
      throw std::logic_error("GGUF decoder state cannot accept the token");
    tokens_.push_back(token);
    plan_->decode_into(tokens_, remove_special_, false, official_, visible_controls_);
    stable_.clear();
    text::utf8::append_stable_prefix(official_, stable_);
    stable_official_bytes_ = text::utf8::stable_prefix_size(official_);
  }

  void finish() override {
    plan_->decode_into(tokens_, remove_special_, false, official_, visible_controls_);
    stable_.clear();
    text::utf8::append_lossy_complete(official_, stable_);
  }

  std::string_view official_text() const noexcept override { return official_; }
  std::string_view stable_text() const noexcept override { return stable_; }

  void enable_previews() override {
    if (!preview_)
      preview_ = std::make_unique<GGUFDecodedTextState>(
          plan_, tokens_.capacity(), official_.capacity(), remove_special_, visible_controls_);
  }

  // Only the incomplete UTF-8 suffix can change after appending a piece.
  // Reuse reserved scratch and the canonical positional policy, not O(history)
  // replay per vocabulary candidate. A formerly trailing removed EOS becomes
  // an interior token and must be restored before the candidate is decoded.
  ExactTokenPreview preview(int token) override {
    if (!preview_ || tokens_.size() == tokens_.capacity())
      throw std::logic_error("GGUF token preview has no reserved candidate capacity");
    if (!plan_->contains(token))
      throw std::logic_error("GGUF decoder state cannot accept the token");
    begin_preview();
    plan_->append_output_piece(token, tokens_.empty(), true, remove_special_,
                               shows_control(token), preview_->official_);
    return end_preview();
  }

  bool prepare_candidate_index() override {
    if (!preview_)
      throw std::logic_error("GGUF candidate index needs reserved preview scratch");
    index_ = plan_->candidate_index();
    index_stack_.resize(index_->maximum_key_bytes());
    index_path_.reserve(index_->maximum_key_bytes());
    return true;
  }

  bool visit_candidates(const CanonicalCandidateVisitor &visitor) override {
    if (!index_ || tokens_.size() == tokens_.capacity())
      throw std::logic_error("GGUF candidate index has no prepared candidate capacity");
    // Raw key prefixes project through the same UTF-8 suffix and positional
    // trim policy as complete candidates. BOS/EOS roles are visited separately
    // because their first/last-position omission cannot be indexed statically.
    const auto complete = index_->walk(index_stack_, index_path_,
        [&](std::string_view raw_prefix) {
          begin_preview();
          preview_->official_.append(raw_prefix);
          plan_->trim_initial_space(tokens_.empty(), preview_->official_);
          return visitor.prefix(visitor.context, end_preview());
        }, [&](int token) {
          return token == plan_->bos || token == plan_->eos || shows_control(token) ||
                 visitor.token(visitor.context, token);
        });
    if (!complete) return false;
    const auto visit_dynamic = [&](int token) {
      if (!plan_->contains(token)) return true;
      const auto descend = visitor.prefix(visitor.context, preview(token));
      return descend && (!*descend || visitor.token(visitor.context, token));
    };
    if (!visit_dynamic(plan_->bos) ||
        (plan_->eos != plan_->bos && !visit_dynamic(plan_->eos))) return false;
    for (const int token : visible_controls_)
      if (token != plan_->bos && token != plan_->eos && !visit_dynamic(token))
        return false;
    return true;
  }

  bool can_end() const noexcept override {
    // Official GGUF bytes can contain complete malformed sequences; stable
    // output replaces those. Only an incomplete trailing scalar delays EOS.
    return text::utf8::stable_prefix_size(official_) == official_.size();
  }
  std::uint64_t generation() const noexcept override { return tokens_.size(); }

private:
  bool shows_control(int token) const {
    return std::ranges::find(visible_controls_, token) != visible_controls_.end();
  }

  void begin_preview() {
    auto &raw = preview_->official_;
    raw.assign(official_, stable_official_bytes_, std::string::npos);
    if (remove_special_ && plan_->add_eos && !tokens_.empty() &&
        tokens_.back() == plan_->eos)
      plan_->append_output_piece(tokens_.back(), tokens_.size() == 1, false,
                                 remove_special_, shows_control(tokens_.back()), raw);
  }
  ExactTokenPreview end_preview() {
    auto &raw = preview_->official_;
    auto &stable = preview_->stable_;
    stable.clear();
    text::utf8::append_stable_prefix(raw, stable);
    const auto pending = text::utf8::stable_prefix_size(raw);
    return {stable, pending == raw.size(), std::string_view(raw).substr(pending), true};
  }
  std::shared_ptr<const tokenizer::common::ByteTrie> index_;
  std::vector<tokenizer::common::ByteTrie::Index> index_stack_;
  std::string index_path_;
  std::shared_ptr<const GGUFEncodingPlan::Impl> plan_;
  bool remove_special_ = true;
  const std::vector<int> visible_controls_;
  std::vector<int> tokens_;
  std::string official_;
  std::string stable_;
  std::size_t stable_official_bytes_ = 0;
  std::unique_ptr<GGUFDecodedTextState> preview_;
};

GGUFEncodingPlan::GGUFEncodingPlan(const GGUFModel &model)
    : impl_(std::make_shared<Impl>(model)) {}

GGUFEncodingPlan::~GGUFEncodingPlan() = default;

std::vector<int> GGUFEncodingPlan::encode(const std::string &text, bool bos,
                                          bool eos) const {
  return impl_->encode(text, bos, eos);
}

std::vector<int> GGUFEncodingPlan::encode_declared(const std::string &text,
                                                   bool add_special,
                                                   bool parse_special) const {
  return impl_->encode_declared(text, add_special, parse_special);
}

std::string GGUFEncodingPlan::decode(const std::vector<int> &tokens,
                                     bool remove_special,
                                     bool unparse_special) const {
  std::string result;
  const auto bound =
      checked::try_multiply(tokens.size(), impl_->maximum_piece_bytes);
  if (!bound)
    throw std::overflow_error("GGUF decoded-text bound overflows");
  result.reserve(bound.value());
  impl_->decode_into(tokens, remove_special, unparse_special, result);
  return result;
}

std::string GGUFEncodingPlan::decode_compat(int previous_token,
                                            int token) const {
  return impl_->decode_compat(previous_token, token);
}

std::unique_ptr<ExactDecodedTextState>
GGUFEncodingPlan::make_decode_state(std::size_t maximum_tokens,
                                    std::size_t maximum_text_bytes,
                                    bool remove_special,
                                    std::span<const int> visible_controls) const {
  return std::make_unique<GGUFDecodedTextState>(
      impl_, maximum_tokens, maximum_text_bytes, remove_special, visible_controls);
}

int GGUFEncodingPlan::vocabulary_size() const noexcept {
  return static_cast<int>(impl_->pieces.size());
}
int GGUFEncodingPlan::bos_id() const noexcept { return impl_->bos; }
int GGUFEncodingPlan::eos_id() const noexcept { return impl_->eos; }
bool GGUFEncodingPlan::is_eos(int token) const noexcept {
  return impl_->eos_set.contains(token);
}
const std::set<int> &GGUFEncodingPlan::eos_ids() const noexcept {
  return impl_->eos_set;
}
const std::set<int> &GGUFEncodingPlan::suppressed_ids() const noexcept {
  return impl_->suppressed_set;
}
bool GGUFEncodingPlan::contains_token(int token) const noexcept {
  return impl_->contains(token);
}
bool GGUFEncodingPlan::token_is_special(int token) const noexcept {
  return impl_->contains(token) &&
         (impl_->eos_set.contains(token) || token == impl_->bos ||
          (impl_->types[token] != TokenType::Normal &&
           impl_->types[token] != TokenType::Byte));
}
bool GGUFEncodingPlan::token_is_generation_legal(int token) const noexcept {
  return impl_->contains(token) && impl_->types[token] != TokenType::Unused &&
         !impl_->suppressed_set.contains(token);
}
std::size_t GGUFEncodingPlan::maximum_decoded_bytes_per_token() const noexcept {
  return impl_->maximum_piece_bytes;
}
const std::vector<std::string> &GGUFEncodingPlan::pieces() const noexcept {
  return impl_->pieces;
}

} // namespace vulformer
