#include "model/hf/hf_tokenizer.hpp"
#include "core/checked/checked.hpp"
#include "core/digest/sha256.hpp"
#include "core/identity/stable_identity.hpp"
#include "model/hf/hf_encoding_plan.hpp"
#include "io/file/file_io.hpp"
#include "tokenizer/common/tokenizer_utils.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace vulformer;

namespace {

void record_production_identity_component(
    identity::LoadedSourceIdentityBuilder &builder, std::string name,
    std::string_view payload) {
  builder.record_model_source_component(
      std::move(name),
      std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t *>(payload.data()),
          payload.size()));
}

std::string production_payload_identity(std::string_view payload) {
  if (payload.size() < identity::kMaximumExactModelSourceComponentBytes)
    return digest::prefixed_sha256(digest::sha256(payload));
  identity::LoadedSourceIdentityBuilder builder(
      "vulformer-large-tokenizer-sample-v1");
  builder.record_bounded_sample(
      "tokenizer",
      std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t *>(payload.data()),
          payload.size()));
  return "bounded:" + builder.finish();
}

std::string read_payload(const std::filesystem::path &path, bool required) {
  auto payload = file_io::read_binary_until_stream_stop(path);
  if (!payload) {
    if (!required && !std::filesystem::exists(path))
      return {};
    throw std::runtime_error("Failed to open tokenizer source: " +
                             path.string());
  }
  return std::move(payload).value();
}

std::string tokenizer_identity(
    std::string_view tokenizer_payload, std::string_view config_payload,
    std::string_view generation_payload = {},
    std::optional<std::string_view> chat_template_payload = std::nullopt) {
  identity::LoadedSourceIdentityBuilder identity(
      chat_template_payload ? "vulformer-hf-tokenizer-loaded-v3"
                            : "vulformer-hf-tokenizer-loaded-v2");
  record_production_identity_component(identity, "tokenizer.json",
                                       tokenizer_payload);
  record_production_identity_component(identity, "tokenizer_config.json",
                                       config_payload);
  if (!generation_payload.empty())
    record_production_identity_component(identity, "generation_config.json",
                                         generation_payload);
  if (chat_template_payload)
    record_production_identity_component(identity, "chat_template.jinja",
                                         *chat_template_payload);
  return identity.finish();
}

std::string sentencepiece_identity(
    std::string_view model_payload, std::string_view config_payload,
    std::string_view generation_payload,
    std::optional<std::string_view> chat_template_payload = std::nullopt) {
  identity::LoadedSourceIdentityBuilder identity(
      chat_template_payload ? "vulformer-hf-tokenizer-loaded-v3"
                            : "vulformer-hf-tokenizer-loaded-v2");
  record_production_identity_component(identity, "tokenizer.model",
                                       model_payload);
  record_production_identity_component(identity, "tokenizer_config.json",
                                       config_payload);
  if (!generation_payload.empty())
    record_production_identity_component(identity, "generation_config.json",
                                         generation_payload);
  if (chat_template_payload)
    record_production_identity_component(identity, "chat_template.jinja",
                                         *chat_template_payload);
  return identity.finish();
}

std::string configured_token(const nlohmann::json &config, const char *name) {
  if (!config.is_object() || !config.contains(name) ||
      config.at(name).is_null())
    return {};
  const auto &value = config.at(name);
  if (value.is_string())
    return value.get<std::string>();
  if (value.is_object() && value.contains("content") &&
      value.at("content").is_string())
    return value.at("content").get<std::string>();
  return {};
}

std::vector<vulformer::ChatTemplateSpecialToken>
configured_chat_template_special_tokens(const nlohmann::json &config) {
  static constexpr std::string_view names[] = {
      "bos_token", "eos_token", "unk_token", "pad_token",
      "sep_token", "cls_token", "mask_token"};
  std::vector<vulformer::ChatTemplateSpecialToken> result;
  for (const auto name : names) {
    auto value = configured_token(config, name.data());
    if (!value.empty())
      result.push_back({std::string(name), std::move(value)});
  }
  return result;
}

class ProtobufCursor {
public:
  explicit ProtobufCursor(std::string_view bytes) : bytes_(bytes) {}

  bool empty() const noexcept { return offset_ == bytes_.size(); }

  std::uint64_t varint() {
    std::uint64_t value = 0;
    for (unsigned int shift = 0; shift < 64; shift += 7) {
      if (offset_ == bytes_.size())
        throw std::runtime_error("SentencePiece model is truncated");
      const auto byte = static_cast<unsigned char>(bytes_[offset_++]);
      if (shift == 63 && (byte & 0xfeU) != 0)
        throw std::runtime_error("SentencePiece varint overflows");
      value |= static_cast<std::uint64_t>(byte & 0x7fU) << shift;
      if ((byte & 0x80U) == 0)
        return value;
    }
    throw std::runtime_error("SentencePiece varint overflows");
  }

  std::string_view bytes() {
    const auto size = varint();
    if (size > bytes_.size() - offset_)
      throw std::runtime_error("SentencePiece field is truncated");
    const auto result = bytes_.substr(offset_, static_cast<std::size_t>(size));
    offset_ += static_cast<std::size_t>(size);
    return result;
  }

  std::uint32_t fixed32() {
    if (bytes_.size() - offset_ < 4)
      throw std::runtime_error("SentencePiece scalar is truncated");
    std::uint32_t value = 0;
    for (unsigned int index = 0; index < 4; ++index)
      value |= static_cast<std::uint32_t>(
                   static_cast<unsigned char>(bytes_[offset_ + index]))
               << (8 * index);
    offset_ += 4;
    return value;
  }

  void skip(unsigned int wire) {
    switch (wire) {
    case 0:
      (void)varint();
      return;
    case 1:
      advance(8);
      return;
    case 2:
      (void)bytes();
      return;
    case 5:
      advance(4);
      return;
    default:
      throw std::runtime_error("SentencePiece field has an invalid wire type");
    }
  }

private:
  void advance(std::size_t count) {
    if (count > bytes_.size() - offset_)
      throw std::runtime_error("SentencePiece field is truncated");
    offset_ += count;
  }

  std::string_view bytes_;
  std::size_t offset_ = 0;
};

int protobuf_int32(std::uint64_t value, const char *owner) {
  const auto signed_value = static_cast<std::int64_t>(value);
  if (signed_value < std::numeric_limits<int>::min() ||
      signed_value > std::numeric_limits<int>::max())
    throw std::runtime_error(std::string("SentencePiece ") + owner +
                             " is outside the int32 domain");
  return static_cast<int>(signed_value);
}

struct SentencePieceTrainerDeclaration {
  bool present = false;
  int model_type = 1;
  bool byte_fallback = false;
  int unknown_id = 0;
  int bos_id = 1;
  int eos_id = 2;
  int pad_id = -1;
};

SentencePieceTrainerDeclaration
parse_sentencepiece_trainer(std::string_view payload) {
  SentencePieceTrainerDeclaration result;
  result.present = true;
  ProtobufCursor cursor(payload);
  while (!cursor.empty()) {
    const auto tag = cursor.varint();
    const auto field = tag >> 3;
    const auto wire = static_cast<unsigned int>(tag & 7U);
    const auto integer = [&](const char *owner) {
      if (wire != 0)
        throw std::runtime_error(std::string("SentencePiece ") + owner +
                                 " has an invalid wire type");
      return cursor.varint();
    };
    switch (field) {
    case 3:
      result.model_type = protobuf_int32(integer("model type"), "model type");
      break;
    case 35: {
      const auto value = integer("byte fallback");
      if (value > 1)
        throw std::runtime_error("SentencePiece byte fallback is not boolean");
      result.byte_fallback = value != 0;
      break;
    }
    case 40:
      result.unknown_id = protobuf_int32(integer("unknown ID"), "unknown ID");
      break;
    case 41:
      result.bos_id = protobuf_int32(integer("BOS ID"), "BOS ID");
      break;
    case 42:
      result.eos_id = protobuf_int32(integer("EOS ID"), "EOS ID");
      break;
    case 43:
      result.pad_id = protobuf_int32(integer("padding ID"), "padding ID");
      break;
    default:
      cursor.skip(wire);
      break;
    }
  }
  return result;
}

struct SentencePieceNormalizerDeclaration {
  bool present = false;
  std::string name;
  std::string precompiled_charsmap;
  bool add_dummy_prefix = true;
  bool remove_extra_whitespaces = true;
  bool escape_whitespaces = true;
  std::string rule_tsv;
};

SentencePieceNormalizerDeclaration
parse_sentencepiece_normalizer(std::string_view payload) {
  SentencePieceNormalizerDeclaration result;
  result.present = true;
  ProtobufCursor cursor(payload);
  while (!cursor.empty()) {
    const auto tag = cursor.varint();
    const auto field = tag >> 3;
    const auto wire = static_cast<unsigned int>(tag & 7U);
    const auto string_value = [&](const char *owner) {
      if (wire != 2)
        throw std::runtime_error(std::string("SentencePiece ") + owner +
                                 " has an invalid wire type");
      return std::string(cursor.bytes());
    };
    const auto boolean_value = [&](const char *owner) {
      if (wire != 0)
        throw std::runtime_error(std::string("SentencePiece ") + owner +
                                 " has an invalid wire type");
      const auto value = cursor.varint();
      if (value > 1)
        throw std::runtime_error(std::string("SentencePiece ") + owner +
                                 " is not boolean");
      return value != 0;
    };
    switch (field) {
    case 1:
      result.name = string_value("normalizer name");
      break;
    case 2:
      result.precompiled_charsmap = string_value("normalizer precompiled map");
      break;
    case 3:
      result.add_dummy_prefix = boolean_value("normalizer dummy prefix");
      break;
    case 4:
      result.remove_extra_whitespaces =
          boolean_value("normalizer whitespace removal");
      break;
    case 5:
      result.escape_whitespaces =
          boolean_value("normalizer whitespace escaping");
      break;
    case 6:
      result.rule_tsv = string_value("normalizer rule TSV");
      break;
    default:
      cursor.skip(wire);
      break;
    }
  }
  return result;
}

int scalar_token_id(const nlohmann::json &primary,
                    const nlohmann::json &fallback, const char *key,
                    int default_value) {
  for (const auto *source : {&primary, &fallback}) {
    if (!source->is_object() || !source->contains(key) ||
        source->at(key).is_null())
      continue;
    const auto &value = source->at(key);
    if (!value.is_number_integer())
      throw std::runtime_error(std::string("SentencePiece ") + key +
                               " must be an integer");
    return value.get<int>();
  }
  return default_value;
}

std::vector<int> eos_token_ids(const nlohmann::json &primary,
                               const nlohmann::json &fallback,
                               int default_value) {
  for (const auto *source : {&primary, &fallback}) {
    if (!source->is_object() || !source->contains("eos_token_id") ||
        source->at("eos_token_id").is_null())
      continue;
    const auto &value = source->at("eos_token_id");
    if (value.is_number_integer())
      return {value.get<int>()};
    if (!value.is_array() || value.empty())
      throw std::runtime_error(
          "SentencePiece eos_token_id must be an integer or nonempty array");
    std::vector<int> result;
    result.reserve(value.size());
    for (const auto &entry : value) {
      if (!entry.is_number_integer())
        throw std::runtime_error(
            "SentencePiece eos_token_id array must contain integers");
      const int id = entry.get<int>();
      if (std::find(result.begin(), result.end(), id) == result.end())
        result.push_back(id);
    }
    return result;
  }
  return {default_value};
}

} // namespace

HFTokenizer::~HFTokenizer() = default;

HFTokenizer::HFTokenizer(const std::string &path, Admission admission) {
  std::filesystem::path input_path(path);
  std::filesystem::path tokenizer_json_path;
  std::filesystem::path base_dir;

  if (std::filesystem::is_directory(input_path)) {
    base_dir = input_path;
    tokenizer_json_path = input_path / "tokenizer.json";
    if (!std::filesystem::is_regular_file(tokenizer_json_path))
      tokenizer_json_path = input_path / "tokenizer.model";
  } else {
    tokenizer_json_path = input_path;
    base_dir = input_path.parent_path();
  }

  const auto tokenizer_payload = read_payload(tokenizer_json_path, true);
  std::filesystem::path config_json_path = base_dir / "tokenizer_config.json";
  const auto config_payload = read_payload(config_json_path, false);
  const auto generation_payload =
      read_payload(base_dir / "generation_config.json", false);
  const auto chat_template_path = base_dir / "chat_template.jinja";
  const bool has_chat_template_file =
      std::filesystem::exists(chat_template_path);
  const auto chat_template_payload = read_payload(chat_template_path, false);
  nlohmann::json config_j;
  nlohmann::json generation_j;
  try {
    if (!config_payload.empty())
      config_j = nlohmann::json::parse(config_payload);
    if (!generation_payload.empty())
      generation_j = nlohmann::json::parse(generation_payload);
  } catch (const std::exception &error) {
    throw std::runtime_error("Failed to parse tokenizer configuration: " +
                             std::string(error.what()));
  }
  if (has_chat_template_file)
    config_j["chat_template"] = chat_template_payload;
  const auto standalone_chat_template =
      has_chat_template_file
          ? std::optional<std::string_view>(chat_template_payload)
          : std::nullopt;
  if (tokenizer_json_path.filename() == "tokenizer.model") {
    initialize_sentencepiece(tokenizer_payload, config_j, generation_j,
                             admission);
    tokenizer_payload_identity_ = production_payload_identity(tokenizer_payload);
    source_identity_ =
        sentencepiece_identity(tokenizer_payload, config_payload,
                               generation_payload, standalone_chat_template);
  } else {
    nlohmann::json j;
    try {
      j = nlohmann::json::parse(tokenizer_payload);
    } catch (const std::exception &e) {
      throw std::runtime_error("Failed to parse tokenizer.json: " +
                               std::string(e.what()));
    }
    initialize(j, config_j, generation_j, admission);
    tokenizer_payload_identity_ = production_payload_identity(tokenizer_payload);
    source_identity_ =
        tokenizer_identity(tokenizer_payload, config_payload,
                           generation_payload, standalone_chat_template);
  }
}

HFTokenizer::HFTokenizer(const nlohmann::json &tokenizer_json,
                         const nlohmann::json &tokenizer_config_json,
                         Admission admission) {
  initialize(tokenizer_json, tokenizer_config_json, nlohmann::json(),
             admission);
  const auto tokenizer_payload = tokenizer_json.dump();
  tokenizer_payload_identity_ = production_payload_identity(tokenizer_payload);
  const auto config_payload = tokenizer_config_json.dump();
  source_identity_ = tokenizer_identity(tokenizer_payload, config_payload);
}

HFTokenizer::HFTokenizer(std::string_view tokenizer_payload,
                         std::string_view tokenizer_config_payload,
                         LoadedPayloads loaded) {
  nlohmann::json tokenizer_json;
  nlohmann::json config_json;
  try {
    tokenizer_json = nlohmann::json::parse(tokenizer_payload);
    config_json = tokenizer_config_payload.empty()
                      ? nlohmann::json::object()
                      : nlohmann::json::parse(tokenizer_config_payload);
  } catch (const std::exception &error) {
    throw std::runtime_error("Failed to parse tokenizer source: " +
                             std::string(error.what()));
  }
  if (loaded.chat_template_payload)
    config_json["chat_template"] = *loaded.chat_template_payload;
  initialize(tokenizer_json, config_json, nlohmann::json::object(),
             Admission::ExactProduction);
  tokenizer_payload_identity_ = production_payload_identity(tokenizer_payload);
  source_identity_ = tokenizer_identity(tokenizer_payload,
                                        tokenizer_config_payload, {},
                                        loaded.chat_template_payload);
}

HFTokenizer::HFTokenizer(std::string_view tokenizer_payload,
                         std::string_view tokenizer_config_payload,
                         std::string_view generation_config_payload,
                         LoadedPayloads loaded) {
  nlohmann::json tokenizer_json;
  nlohmann::json config_json;
  nlohmann::json generation_json;
  try {
    tokenizer_json = nlohmann::json::parse(tokenizer_payload);
    config_json = tokenizer_config_payload.empty()
                      ? nlohmann::json::object()
                      : nlohmann::json::parse(tokenizer_config_payload);
    generation_json = generation_config_payload.empty()
                          ? nlohmann::json::object()
                          : nlohmann::json::parse(generation_config_payload);
  } catch (const std::exception &error) {
    throw std::runtime_error("Failed to parse tokenizer source: " +
                             std::string(error.what()));
  }
  if (loaded.chat_template_payload)
    config_json["chat_template"] = *loaded.chat_template_payload;
  initialize(tokenizer_json, config_json, generation_json,
             Admission::ExactProduction);
  tokenizer_payload_identity_ = production_payload_identity(tokenizer_payload);
  source_identity_ = tokenizer_identity(
      tokenizer_payload, tokenizer_config_payload, generation_config_payload,
      loaded.chat_template_payload);
}

const std::string &HFTokenizer::loaded_source_identity() const noexcept {
  return source_identity_;
}

std::string HFTokenizer::loaded_semantic_identity() const {
  return tokenizer_payload_identity_;
}

std::string HFTokenizer::get_unk_token() const { return unk_token_; }

std::vector<vulformer::ChatTemplateSpecialToken>
HFTokenizer::chat_template_special_tokens() const {
  return chat_template_special_tokens_;
}

void HFTokenizer::initialize_sentencepiece(
    std::string_view model_payload, const nlohmann::json &tokenizer_config_json,
    const nlohmann::json &generation_config_json, Admission admission) {
  nlohmann::json resolved_tokenizer_config = tokenizer_config_json;
  unk_token_ = configured_token(tokenizer_config_json, "unk_token");
  if (model_payload.empty())
    throw std::runtime_error("SentencePiece model is empty");

  struct Piece {
    std::string text;
    float score = 0.0F;
    int type = 1;
  };
  std::vector<Piece> pieces;
  SentencePieceTrainerDeclaration trainer;
  SentencePieceNormalizerDeclaration normalizer;
  bool has_denormalizer = false;
  ProtobufCursor model(model_payload);
  while (!model.empty()) {
    const auto tag = model.varint();
    const auto field = tag >> 3;
    const auto wire = static_cast<unsigned int>(tag & 7U);
    if (field == 2 || field == 3 || field == 5) {
      if (wire != 2)
        throw std::runtime_error(
            "SentencePiece model declaration has an invalid wire type");
      const auto declaration = model.bytes();
      if (field == 2) {
        if (trainer.present)
          throw std::runtime_error(
              "SentencePiece trainer declaration is duplicated");
        trainer = parse_sentencepiece_trainer(declaration);
      } else if (field == 3) {
        if (normalizer.present)
          throw std::runtime_error(
              "SentencePiece normalizer declaration is duplicated");
        normalizer = parse_sentencepiece_normalizer(declaration);
      } else {
        has_denormalizer = true;
      }
      continue;
    }
    if (field != 1) {
      model.skip(wire);
      continue;
    }
    if (wire != 2)
      throw std::runtime_error(
          "SentencePiece vocabulary field has an invalid wire type");
    Piece piece;
    bool has_text = false;
    ProtobufCursor entry(model.bytes());
    while (!entry.empty()) {
      const auto entry_tag = entry.varint();
      const auto entry_field = entry_tag >> 3;
      const auto entry_wire = static_cast<unsigned int>(entry_tag & 7U);
      if (entry_field == 1) {
        if (entry_wire != 2)
          throw std::runtime_error(
              "SentencePiece token field has an invalid wire type");
        piece.text = std::string(entry.bytes());
        has_text = true;
      } else if (entry_field == 2) {
        if (entry_wire != 5)
          throw std::runtime_error(
              "SentencePiece score field has an invalid wire type");
        piece.score = std::bit_cast<float>(entry.fixed32());
      } else if (entry_field == 3) {
        if (entry_wire != 0)
          throw std::runtime_error(
              "SentencePiece type field has an invalid wire type");
        const auto type = entry.varint();
        if (type < 1 || type > 6)
          throw std::runtime_error("SentencePiece token type is invalid");
        piece.type = static_cast<int>(type);
      } else {
        entry.skip(entry_wire);
      }
    }
    if (!has_text || piece.text.empty())
      throw std::runtime_error("SentencePiece token is empty");
    const auto next_piece_count =
        vulformer::checked::try_add(pieces.size(), std::size_t{1});
    if (!next_piece_count ||
        !vulformer::checked::try_narrow<int>(next_piece_count.value()))
      throw std::runtime_error("SentencePiece vocabulary is too large");
    pieces.push_back(std::move(piece));
  }
  if (pieces.empty())
    throw std::runtime_error("SentencePiece vocabulary is empty");

  if (admission == Admission::ExactProduction) {
    const auto unsupported = [](const char *reason) {
      throw vulformer::HFTokenizerUnsupported(reason);
    };
    if (!trainer.present || trainer.model_type != 1)
      unsupported(
          "SentencePiece model type is outside the implemented Unigram subset");
    if (trainer.byte_fallback)
      unsupported(
          "SentencePiece byte fallback is outside the implemented subset");
    if (!normalizer.present || normalizer.name != "identity" ||
        !normalizer.precompiled_charsmap.empty() ||
        !normalizer.add_dummy_prefix || normalizer.remove_extra_whitespaces ||
        !normalizer.escape_whitespaces || !normalizer.rule_tsv.empty() ||
        has_denormalizer)
      unsupported("SentencePiece normalizer is outside the implemented "
                  "identity-metaspace subset");
    const auto valid_id = [&](int id) {
      return id >= 0 && static_cast<std::size_t>(id) < pieces.size();
    };
    if (!valid_id(trainer.unknown_id) ||
        pieces[static_cast<std::size_t>(trainer.unknown_id)].type != 2 ||
        (trainer.bos_id >= 0 && !valid_id(trainer.bos_id)) ||
        (trainer.eos_id >= 0 && !valid_id(trainer.eos_id)) ||
        (trainer.pad_id >= 0 && !valid_id(trainer.pad_id)))
      unsupported("SentencePiece trainer roles are outside the vocabulary");
    const auto resolve_llama_default = [&](const char *key, int id,
                                           const char *spelling) {
      const std::string id_key = std::string(key) + "_id";
      if (tokenizer_config_json.contains(key)) {
        if (tokenizer_config_json.at(key).is_null())
          unsupported("SentencePiece explicit null token roles are outside "
                      "the implemented subset");
        return;
      }
      if (!valid_id(id) ||
          pieces[static_cast<std::size_t>(id)].text != spelling)
        unsupported("SentencePiece omitted token roles do not match the "
                    "implemented LlamaTokenizer defaults");
      if (tokenizer_config_json.contains(id_key) &&
          !tokenizer_config_json.at(id_key).is_null() &&
          (!tokenizer_config_json.at(id_key).is_number_integer() ||
           tokenizer_config_json.at(id_key).get<std::int64_t>() != id))
        unsupported("SentencePiece omitted token role ID contradicts the "
                    "implemented LlamaTokenizer default");
      resolved_tokenizer_config[key] = spelling;
    };
    resolve_llama_default("bos_token", trainer.bos_id, "<s>");
    resolve_llama_default("eos_token", trainer.eos_id, "</s>");
    resolve_llama_default("unk_token", trainer.unknown_id, "<unk>");
    unk_token_ = configured_token(resolved_tokenizer_config, "unk_token");
    if (std::any_of(pieces.begin(), pieces.end(), [](const Piece &piece) {
          return piece.type != 1 && piece.type != 2 && piece.type != 3 &&
                 piece.type != 4;
        }))
      unsupported("SentencePiece piece type is outside the implemented subset");
    const auto required_bool = [&](const char *key, bool expected) {
      if (!tokenizer_config_json.is_object() ||
          !tokenizer_config_json.contains(key) ||
          !tokenizer_config_json.at(key).is_boolean() ||
          tokenizer_config_json.at(key).get<bool>() != expected)
        unsupported("SentencePiece tokenizer options are outside the "
                    "implemented subset");
    };
    required_bool("add_prefix_space", true);
    required_bool("add_bos_token", true);
    required_bool("add_eos_token", false);
    const auto unsupported_added_roles = [&](const char *key) {
      if (!tokenizer_config_json.contains(key) ||
          tokenizer_config_json.at(key).is_null())
        return false;
      const auto &value = tokenizer_config_json.at(key);
      return !((value.is_array() || value.is_object()) && value.empty());
    };
    if (unsupported_added_roles("additional_special_tokens") ||
        unsupported_added_roles("added_tokens_decoder"))
      unsupported("SentencePiece additional special-token declarations are "
                  "outside the implemented subset");
  }
  chat_template_special_tokens_ =
      configured_chat_template_special_tokens(resolved_tokenizer_config);

  vocab_size = static_cast<int>(pieces.size());
  vocab.resize(pieces.size());
  vocab_scores.resize(pieces.size());
  token_types.resize(pieces.size());
  is_special.assign(pieces.size(), false);
  lstrip_special.assign(pieces.size(), false);
  rstrip_special.assign(pieces.size(), false);
  for (std::size_t index = 0; index < pieces.size(); ++index) {
    // The exact immutable plan is constructed from the same parsed pieces
    // below, so retain this source declaration until both owners are built.
    vocab[index] = pieces[index].text;
    vocab_scores[index] = pieces[index].score;
    token_types[index] = pieces[index].type;
    is_special[index] = pieces[index].type == 2 || pieces[index].type == 3 ||
                        pieces[index].type == 4;
  }
  add_dummy_prefix = true;
  if (tokenizer_config_json.is_object() &&
      tokenizer_config_json.contains("add_prefix_space") &&
      tokenizer_config_json.at("add_prefix_space").is_boolean())
    add_dummy_prefix = tokenizer_config_json.at("add_prefix_space").get<bool>();
  if (tokenizer_config_json.is_object() &&
      tokenizer_config_json.contains("chat_template") &&
      tokenizer_config_json.at("chat_template").is_string())
    chat_template =
        tokenizer_config_json.at("chat_template").get<std::string>();

  if (admission == Admission::ExactProduction) {
    nlohmann::json translated;
    translated["model"] = {
        {"type", "Unigram"},
        {"vocab", nlohmann::json::array()},
        {"vulformer_sentencepiece_piece_types", nlohmann::json::array()},
        {"unk_id", trainer.unknown_id},
        {"byte_fallback", false},
        {"fuse_unk", true}};
    translated["normalizer"] = nullptr;
    translated["pre_tokenizer"] = {{"type", "Metaspace"},
                                   {"replacement", "▁"},
                                   {"prepend_scheme", "always"},
                                   {"split", true}};
    translated["post_processor"] = nullptr;
    translated["decoder"] = {{"type", "Metaspace"},
                             {"replacement", "▁"},
                             {"prepend_scheme", "first"},
                             {"split", false}};
    translated["added_tokens"] = nlohmann::json::array();
    for (std::size_t index = 0; index < pieces.size(); ++index) {
      translated["model"]["vocab"].push_back(
          nlohmann::json::array({pieces[index].text, pieces[index].score}));
      translated["model"]["vulformer_sentencepiece_piece_types"].push_back(
          pieces[index].type);
      // The exact plan filters these declarations against roles parsed from
      // the HF sidecars. Non-role CONTROL pieces remain unavailable to TEXT,
      // while USER_DEFINED pieces stay in SentencePiece Unigram processing.
      translated["added_tokens"].push_back({{"id", index},
                                            {"content", pieces[index].text},
                                            {"single_word", false},
                                            {"lstrip", false},
                                            {"rstrip", false},
                                            {"normalized", false},
                                            {"special", true}});
    }
    encoding_plan_ = std::make_unique<HFEncodingPlan>(
        translated, resolved_tokenizer_config, generation_config_json,
        HFEncodingPlan::InputDialect::SentencePieceModel);
    if (!encoding_plan_->owns_encoding() ||
        !encoding_plan_->owns_exact_output() ||
        encoding_plan_->vocabulary_size() != vocab_size ||
        encoding_plan_->eos_ids().empty())
      throw vulformer::HFTokenizerUnsupported(
          encoding_plan_->unsupported_reason().empty()
              ? "SentencePiece tokenizer structure is unsupported"
              : encoding_plan_->unsupported_reason());
    bos_id = encoding_plan_->bos_id();
    eos_id = encoding_plan_->eos_id();
    eos_ids.clear();
    for (const int id : encoding_plan_->eos_ids())
      if (id != eos_id)
        eos_ids.push_back(id);
  } else {
    bos_id = scalar_token_id(generation_config_json, tokenizer_config_json,
                             "bos_token_id", 1);
    auto all_eos =
        eos_token_ids(generation_config_json, tokenizer_config_json, 2);
    eos_id = all_eos.front();
    eos_ids.assign(all_eos.begin() + 1, all_eos.end());
  }
  const auto valid_role = [this](int id) { return id >= 0 && id < vocab_size; };
  if (!valid_role(bos_id) || !valid_role(eos_id) ||
      std::any_of(eos_ids.begin(), eos_ids.end(),
                  [&](int id) { return !valid_role(id); })) {
    if (admission == Admission::ExactProduction)
      throw vulformer::HFTokenizerUnsupported(
          "SentencePiece generation roles are unsupported or incomplete");
    bos_id = valid_role(bos_id) ? bos_id : 1;
    eos_id = valid_role(eos_id) ? eos_id : 2;
    eos_ids.clear();
  }
  eos_authority_.clear();
  eos_authority_.insert(eos_id);
  eos_authority_.insert(eos_ids.begin(), eos_ids.end());
  if (admission != Admission::ExactProduction)
    encoding_plan_.reset();
  byte_to_unicode.clear();
  unicode_to_byte.clear();
  build_sorted_vocab();
}

void HFTokenizer::initialize(const nlohmann::json &tokenizer_json,
                             const nlohmann::json &tokenizer_config_json,
                             const nlohmann::json &generation_config_json,
                             Admission admission) {
  has_space_symbol = true;
  const auto &j = tokenizer_json;
  const auto &config_j = tokenizer_config_json;
  const bool has_config = config_j.is_object();
  unk_token_ = configured_token(config_j, "unk_token");
  chat_template_special_tokens_ =
      configured_chat_template_special_tokens(config_j);

  if (!j.is_object() || !j.contains("model") || !j.at("model").is_object() ||
      !j.at("model").contains("vocab") ||
      !j.at("model").at("vocab").is_object()) {
    throw std::runtime_error(
        "Failed to parse tokenizer.json: model vocabulary is missing");
  }
  std::map<std::string, int> vocab_map;
  try {
    vocab_map = j.at("model").at("vocab").get<std::map<std::string, int>>();
  } catch (const std::exception &e) {
    throw std::runtime_error(
        "Failed to parse tokenizer.json: invalid model vocabulary: " +
        std::string(e.what()));
  }
  if (vocab_map.empty()) {
    throw std::runtime_error(
        "Failed to parse tokenizer.json: model vocabulary is empty");
  }

  int max_vocab_id = -1;
  bool found_sentencepiece_space = false;
  bool found_gpt2_space = false;
  for (auto const &[str, id] : vocab_map) {
    if (id > max_vocab_id)
      max_vocab_id = id;
    if (!found_sentencepiece_space &&
        str.find("\xe2\x96\x81") != std::string::npos) {
      found_sentencepiece_space = true;
    }
    if (!found_gpt2_space && str.find("\xc4\xa0") != std::string::npos) {
      found_gpt2_space = true;
    }
  }

  // --- Added Tokens handling ---
  struct AddedToken {
    std::string content;
    int id;
    bool special;
    bool lstrip;
    bool rstrip;
  };
  std::vector<AddedToken> added_tokens_list;
  int next_added_id = max_vocab_id + 1;

  if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
    for (auto const &item : j["added_tokens"]) {
      if (item.contains("content") && item["content"].is_string()) {
        std::string content = item["content"].get<std::string>();
        int id = -1;
        if (item.contains("id") && item["id"].is_number_integer()) {
          id = item["id"].get<int>();
          if (id >= next_added_id)
            next_added_id = id + 1;
        } else {
          auto it = vocab_map.find(content);
          if (it != vocab_map.end()) {
            id = it->second;
          } else {
            // Check if we already assigned an ID to this content in
            // added_tokens
            bool found = false;
            for (const auto &at : added_tokens_list) {
              if (at.content == content) {
                id = at.id;
                found = true;
                break;
              }
            }
            if (!found) {
              id = next_added_id++;
            }
          }
        }

        AddedToken at;
        at.content = content;
        at.id = id;
        at.special = item.contains("special") && item["special"].is_boolean()
                         ? item["special"].get<bool>()
                         : false;
        at.lstrip = item.contains("lstrip") && item["lstrip"].is_boolean()
                        ? item["lstrip"].get<bool>()
                        : false;
        at.rstrip = item.contains("rstrip") && item["rstrip"].is_boolean()
                        ? item["rstrip"].get<bool>()
                        : false;
        added_tokens_list.push_back(at);
      }
    }
  }

  int max_id = max_vocab_id;
  for (const auto &at : added_tokens_list) {
    if (at.id > max_id)
      max_id = at.id;
  }

  vocab_size = max_id + 1;
  vocab.assign(vocab_size, "");
  vocab_scores.assign(vocab_size, 0.0f);
  is_special.assign(vocab_size, false);
  lstrip_special.assign(vocab_size, false);
  rstrip_special.assign(vocab_size, false);

  for (auto const &[str, id] : vocab_map) {
    if (id >= 0 && id < vocab_size) {
      std::string s = str;
      size_t pos = 0;
      while ((pos = s.find("\xc4\xa0", pos)) != std::string::npos) {
        s.replace(pos, 2, "\xe2\x96\x81");
        pos += 3;
      }
      pos = 0;
      while ((pos = s.find("\xc4\x8a", pos)) != std::string::npos) {
        s.replace(pos, 2, "\n");
        pos += 1;
      }
      vocab[id] = s;
    }
  }

  std::set<std::string> seen_content;
  std::map<std::string, int> content_to_canonical_id;
  for (const auto &at : added_tokens_list) {
    if (at.id >= 0 && at.id < vocab_size) {
      vocab[at.id] = at.content;
      // Only the first encounter of a content gets to be "special" (greedy
      // match)
      if (seen_content.find(at.content) == seen_content.end()) {
        is_special[at.id] = at.special;
        lstrip_special[at.id] = at.lstrip;
        rstrip_special[at.id] = at.rstrip;
        seen_content.insert(at.content);
        content_to_canonical_id[at.content] = at.id;
      }
    }
  }

  if (j.at("model").contains("merges")) {
    auto merges_json = j.at("model").at("merges");
    if (merges_json.is_array()) {
      for (size_t i = 0; i < merges_json.size(); i++) {
        std::string part1, part2;
        if (merges_json[i].is_string()) {
          std::string merge = merges_json[i].get<std::string>();
          size_t space_pos = merge.find(' ');
          if (space_pos != std::string::npos) {
            part1 = merge.substr(0, space_pos);
            part2 = merge.substr(space_pos + 1);
          }
        } else if (merges_json[i].is_array() && merges_json[i].size() == 2) {
          part1 = merges_json[i][0].get<std::string>();
          part2 = merges_json[i][1].get<std::string>();
        }

        if (!part1.empty() && !part2.empty()) {
          std::string combined_orig = part1 + part2;
          auto it = vocab_map.find(combined_orig);
          if (it != vocab_map.end()) {
            vocab_scores[it->second] = (float)(merges_json.size() - i);
          }
        }
      }
    }
  }

  if (found_gpt2_space) {
    byte_to_unicode = get_byte_to_unicode();
    unicode_to_byte = get_unicode_to_byte();
  }

  // --- Chat Template and Special Tokens Fallback handling ---
  if (has_config && config_j.contains("chat_template") &&
      config_j["chat_template"].is_string()) {
    chat_template = config_j["chat_template"].get<std::string>();
  }

  if (found_sentencepiece_space) {
    add_dummy_prefix = true;
  } else {
    add_dummy_prefix = false;
  }

  auto check_prefix = [&](const nlohmann::json &obj) {
    if (obj.is_object() && obj.contains("add_prefix_space") &&
        !obj["add_prefix_space"].is_null() &&
        obj["add_prefix_space"].get<bool>()) {
      add_dummy_prefix = true;
    }
  };

  // Check top-level tokenizer.json
  check_prefix(j);

  // Check pre_tokenizer in tokenizer.json
  if (j.contains("pre_tokenizer") && !j["pre_tokenizer"].is_null()) {
    auto const &pre = j["pre_tokenizer"];
    if (pre.is_array()) {
      for (auto const &item : pre)
        check_prefix(item);
    } else if (pre.is_object()) {
      check_prefix(pre);
      if (pre.contains("pre_tokenizers") && pre["pre_tokenizers"].is_array()) {
        for (auto const &item : pre["pre_tokenizers"])
          check_prefix(item);
      }
    }
  }

  // Check tokenizer_config.json
  if (has_config) {
    check_prefix(config_j);
  }

  encoding_plan_ =
      std::make_unique<HFEncodingPlan>(j, config_j, generation_config_json);
  if (admission == Admission::ExactProduction) {
    if (!encoding_plan_->owns_encoding() ||
        !encoding_plan_->owns_exact_output())
      throw vulformer::HFTokenizerUnsupported(
          encoding_plan_->unsupported_reason().empty()
              ? "HF tokenizer structure is unsupported"
              : encoding_plan_->unsupported_reason());
    if (encoding_plan_->vocabulary_size() != vocab_size ||
        encoding_plan_->eos_ids().empty())
      throw vulformer::HFTokenizerUnsupported(
          "HF tokenizer generation roles are unsupported or incomplete");
    bos_id = encoding_plan_->bos_id();
    eos_id = encoding_plan_->eos_id();
    eos_ids.clear();
    for (const int id : encoding_plan_->eos_ids())
      if (id != eos_id)
        eos_ids.push_back(id);
  } else {
    bos_id = encoding_plan_->bos_id();
    eos_id = encoding_plan_->eos_id();
    eos_ids.clear();
    for (const int id : encoding_plan_->eos_ids())
      if (id != eos_id)
        eos_ids.push_back(id);
    auto find_token_id = [&](const std::string &content) {
      auto it = content_to_canonical_id.find(content);
      if (it != content_to_canonical_id.end())
        return it->second;
      auto it2 = vocab_map.find(content);
      return it2 != vocab_map.end() ? it2->second : -1;
    };
    if (bos_id < 0)
      for (const auto *spelling :
           {"<s>", "<|begin_of_text|>", "<|startoftext|>"})
        if ((bos_id = find_token_id(spelling)) >= 0)
          break;
    if (eos_id < 0)
      for (const auto *spelling :
           {"</s>", "<|end_of_text|>", "<|endoftext|>", "<|return|>"})
        if ((eos_id = find_token_id(spelling)) >= 0)
          break;
    if (found_gpt2_space) {
      if (eos_id < 0)
        eos_id = 0;
    } else {
      if (bos_id < 0)
        bos_id = 1;
      if (eos_id < 0)
        eos_id = 2;
    }
  }
  eos_authority_.clear();
  eos_authority_.insert(eos_id);
  eos_authority_.insert(eos_ids.begin(), eos_ids.end());
  build_sorted_vocab();
}

std::vector<int> HFTokenizer::encode(const std::string &text, bool bos,
                                     bool eos) {
  if (encoding_plan_ && encoding_plan_->owns_encoding())
    return encoding_plan_->encode(text, bos, eos);
  return encode_shared(text, bos, eos, vocab_size, vocab, is_special,
                       lstrip_special, rstrip_special, byte_to_unicode,
                       [this](const std::string &t, bool b, bool e) {
                         return GenericTokenizer::encode(t, b, e);
                       });
}

std::string HFTokenizer::decode(int prev_token, int token) {
  return decode_shared(
      prev_token, token, vocab_size, vocab, has_space_symbol, unicode_to_byte,
      [this](int pt, int t) { return GenericTokenizer::decode(pt, t); });
}

bool HFTokenizer::owns_exact_semantics() const noexcept {
  return encoding_plan_ && encoding_plan_->owns_encoding() &&
         encoding_plan_->owns_exact_output();
}

std::unique_ptr<vulformer::HFDecodedTextState>
HFTokenizer::make_decode_state(std::size_t maximum_tokens,
                               std::size_t maximum_text_bytes,
                               bool skip_special_tokens) const {
  if (!encoding_plan_)
    throw std::logic_error("HF tokenizer has no immutable plan");
  return encoding_plan_->make_decode_state(maximum_tokens, maximum_text_bytes,
                                           skip_special_tokens);
}

std::unique_ptr<vulformer::ExactDecodedTextState>
HFTokenizer::make_exact_decode_state(std::size_t maximum_tokens,
                                     std::size_t maximum_text_bytes,
                                     bool skip_special_tokens) const {
  return make_decode_state(maximum_tokens, maximum_text_bytes,
                           skip_special_tokens);
}

std::string HFTokenizer::decode_exact(const std::vector<int> &tokens,
                                      bool skip_special_tokens) const {
  if (!encoding_plan_)
    throw std::logic_error("HF tokenizer has no immutable plan");
  return encoding_plan_->decode(tokens, skip_special_tokens);
}

std::size_t HFTokenizer::maximum_decoded_bytes_per_token() const noexcept {
  return encoding_plan_ && encoding_plan_->owns_exact_output()
             ? encoding_plan_->maximum_decoded_bytes_per_token()
             : 0;
}

bool HFTokenizer::is_eos(int token_id) const {
  return owns_exact_semantics() && !encoding_plan_->eos_ids().empty()
             ? encoding_plan_->is_eos(token_id)
             : GenericTokenizer::is_eos(token_id);
}

const std::set<int> &HFTokenizer::exact_eos_ids() const {
  return owns_exact_semantics() && !encoding_plan_->eos_ids().empty()
             ? encoding_plan_->eos_ids() : eos_authority_;
}

bool HFTokenizer::contains_exact_token(int token) const noexcept {
  return encoding_plan_ && encoding_plan_->contains_token(token);
}
bool HFTokenizer::token_is_special(int token) const {
  return encoding_plan_ && encoding_plan_->token_is_special(token);
}
bool HFTokenizer::token_is_generation_legal(int token) const {
  return encoding_plan_ && encoding_plan_->token_is_generation_legal(token);
}
