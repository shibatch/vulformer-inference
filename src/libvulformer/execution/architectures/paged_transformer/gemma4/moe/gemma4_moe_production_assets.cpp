#include "execution/architectures/paged_transformer/gemma4/moe/gemma4_moe_production_assets.hpp"

#include "execution/model_instance/packed_gguf_model_package.hpp"
#include "gguf_model.hpp"
#include "io/file/file_io.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "model/hf/hf_tokenizer.hpp"

#include <filesystem>
#include <stdexcept>

namespace vulformer {
namespace {

std::string read_required(const std::filesystem::path &path) {
  if (!std::filesystem::is_regular_file(path))
    throw std::runtime_error("Gemma 4 MoE production asset is missing: " +
                             path.filename().string());
  auto payload = file_io::read_binary_until_stream_stop(path);
  if (!payload)
    throw std::runtime_error("unreadable Gemma 4 MoE production asset");
  return std::move(payload).value();
}

} // namespace

Gemma4MoeProductionAssets
load_r8_2_gemma4_moe_production_assets(const std::string &model_directory) {
  const std::filesystem::path directory(model_directory);
  if (std::filesystem::is_regular_file(directory)) {
    auto model = load_gemma4_moe_gguf_model_package(model_directory);
    GGUFModel reader;
    reader.load(model->packed_source()->storage_view(),
                model->packed_source()->capability().capability_id);
    auto tokenizer = std::make_shared<GGUFTokenizer>(
        reader, GGUFTokenizer::Admission::ExactProduction);
    if (tokenizer->get_vocab_size() <= 0 ||
        static_cast<std::size_t>(tokenizer->get_vocab_size()) >
            model->config().vocabulary_size)
      throw std::runtime_error(
          "Gemma 4 MoE GGUF model/tokenizer metadata mismatch");
    LoadedModelSourceIdentity source_identity{
        model->source_identity(), tokenizer->loaded_semantic_identity()};
    return {std::move(model), std::move(tokenizer),
            std::move(source_identity)};
  }
  const auto tokenizer_config_payload =
      read_required(directory / "tokenizer_config.json");
  const auto tokenizer_payload = read_required(directory / "tokenizer.json");

  auto model = load_r8_1_gemma4_moe_model_package(model_directory);
  std::shared_ptr<HFTokenizer> tokenizer;
  const auto generation_path = directory / "generation_config.json";
  if (std::filesystem::is_regular_file(generation_path))
    tokenizer = std::make_shared<HFTokenizer>(
        tokenizer_payload, tokenizer_config_payload,
        read_required(generation_path), HFTokenizer::LoadedPayloads{});
  else
    tokenizer = std::make_shared<HFTokenizer>(tokenizer_payload,
                                              tokenizer_config_payload,
                                              HFTokenizer::LoadedPayloads{});
  if (tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) >
          model->config().vocabulary_size ||
      tokenizer->get_bos_id() < 0 || tokenizer->get_eos_id() < 0 ||
      static_cast<std::size_t>(tokenizer->get_bos_id()) >=
          model->config().vocabulary_size ||
      static_cast<std::size_t>(tokenizer->get_eos_id()) >=
          model->config().vocabulary_size)
    throw std::runtime_error("Gemma 4 MoE model/tokenizer metadata mismatch");
  LoadedModelSourceIdentity source_identity{
      model->source_identity(), tokenizer->loaded_source_identity()};
  return {std::move(model), std::move(tokenizer), std::move(source_identity)};
}

} // namespace vulformer
