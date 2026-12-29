#include "execution/architectures/paged_transformer/gemma3/gemma3_dense_production_assets.hpp"

#include "gguf_model.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "model/hf/hf_tokenizer.hpp"
#include "io/file/file_io.hpp"

#include <filesystem>
#include <stdexcept>

namespace vulformer {
namespace {

std::string read_payload(const std::filesystem::path &path) {
  if (!std::filesystem::is_regular_file(path))
    throw std::runtime_error("dense Gemma 3 production asset is missing: " +
                             path.filename().string());
  auto payload = file_io::read_binary_until_stream_stop(path);
  if (!payload)
    throw std::runtime_error("unreadable dense Gemma 3 production asset");
  return std::move(payload).value();
}

std::string read_optional_payload(const std::filesystem::path &path) {
  if (!std::filesystem::exists(path))
    return {};
  return read_payload(path);
}

} // namespace

Gemma3DenseProductionAssets
load_r6_2_gemma3_dense_production_assets(const std::string &model_directory) {
  const std::filesystem::path directory(model_directory);
  const auto tokenizer_config_payload =
      read_payload(directory / "tokenizer_config.json");
  const auto tokenizer_payload = read_payload(directory / "tokenizer.json");
  const auto generation_payload =
      read_optional_payload(directory / "generation_config.json");

  auto model = load_r6_1_gemma3_dense_model_package(model_directory);
  auto tokenizer = std::make_shared<HFTokenizer>(
      tokenizer_payload, tokenizer_config_payload, generation_payload,
      HFTokenizer::LoadedPayloads{});
  if (tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) >
          model->config().vocabulary_size ||
      tokenizer->get_bos_id() < 0 || tokenizer->get_eos_id() < 0 ||
      static_cast<std::size_t>(tokenizer->get_bos_id()) >=
          model->config().vocabulary_size ||
      static_cast<std::size_t>(tokenizer->get_eos_id()) >=
          model->config().vocabulary_size)
    throw std::runtime_error("dense Gemma 3 model/tokenizer metadata mismatch");
  LoadedModelSourceIdentity source_identity{
      model->identity().source_identity, tokenizer->loaded_source_identity()};
  return {std::move(model), std::move(tokenizer), std::move(source_identity)};
}

Gemma3DenseProductionAssets
load_gemma3_dense_gguf_production_assets(const std::string &gguf_path) {
  auto model = load_gemma3_dense_gguf_model_package(gguf_path);
  const auto packed = model->packed_source();
  if (!packed)
    throw std::logic_error("Gemma 3 GGUF package lost packed source ownership");
  GGUFModel reader;
  reader.load(packed->storage_view(), packed->capability().source_identity);
  auto tokenizer = std::make_shared<GGUFTokenizer>(
      reader, GGUFTokenizer::Admission::ExactProduction);
  const auto vocabulary = tokenizer->get_vocab_size();
  const auto eos = tokenizer->get_eos_id();
  if (vocabulary <= 0 ||
      static_cast<std::size_t>(vocabulary) !=
          model->config().vocabulary_size ||
      eos < 0 || eos >= vocabulary || !tokenizer->is_eos(eos))
    throw std::runtime_error("dense Gemma 3 GGUF tokenizer metadata mismatch");
  const auto source_identity = packed->capability().source_identity;
  return {std::move(model), std::move(tokenizer),
          {source_identity, source_identity}};
}

Gemma3DenseProductionAssets
load_gemma2_dense_gguf_production_assets(const std::string &gguf_path) {
  auto model = load_gemma2_dense_gguf_model_package(gguf_path);
  GGUFModel reader;
  reader.load(gguf_path);
  auto tokenizer = std::make_shared<GGUFTokenizer>(
      reader, GGUFTokenizer::Admission::ExactProduction);
  if (tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) !=
          model->config().vocabulary_size ||
      tokenizer->get_bos_id() < 0 || tokenizer->get_eos_id() < 0 ||
      static_cast<std::size_t>(tokenizer->get_bos_id()) >=
          model->config().vocabulary_size ||
      static_cast<std::size_t>(tokenizer->get_eos_id()) >=
          model->config().vocabulary_size)
    throw std::runtime_error("dense Gemma 2 model/tokenizer metadata mismatch");
  LoadedModelSourceIdentity source_identity{model->identity().source_identity,
                                            model->identity().source_identity};
  return {std::move(model), std::move(tokenizer), std::move(source_identity)};
}

Gemma3DenseProductionAssets
load_gemma2_dense_hf_production_assets(const std::string &model_directory) {
  const std::filesystem::path directory(model_directory);
  const auto tokenizer_config_payload =
      read_payload(directory / "tokenizer_config.json");
  const auto tokenizer_payload = read_payload(directory / "tokenizer.json");
  const auto generation_payload =
      read_optional_payload(directory / "generation_config.json");
  auto model = load_gemma2_dense_hf_model_package(model_directory);
  auto tokenizer = std::make_shared<HFTokenizer>(
      tokenizer_payload, tokenizer_config_payload, generation_payload,
      HFTokenizer::LoadedPayloads{});
  if (tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) >
          model->config().vocabulary_size ||
      tokenizer->get_bos_id() < 0 || tokenizer->get_eos_id() < 0)
    throw std::runtime_error("dense Gemma 2 model/tokenizer metadata mismatch");
  LoadedModelSourceIdentity source_identity{
      model->identity().source_identity, tokenizer->loaded_source_identity()};
  return {std::move(model), std::move(tokenizer), std::move(source_identity)};
}

} // namespace vulformer
