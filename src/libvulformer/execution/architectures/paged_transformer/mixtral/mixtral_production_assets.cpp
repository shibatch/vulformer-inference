#include "execution/architectures/paged_transformer/mixtral/mixtral_production_assets.hpp"

#include "gguf_model.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "model/hf/hf_tokenizer.hpp"
#include "io/file/file_io.hpp"

#include <filesystem>
#include <stdexcept>

namespace vulformer {
namespace {

std::string read_required(const std::filesystem::path &path) {
  if (!std::filesystem::is_regular_file(path))
    throw std::runtime_error("Mixtral production asset is missing: " +
                             path.filename().string());
  auto payload = file_io::read_binary_until_stream_stop(path);
  if (!payload)
    throw std::runtime_error("unreadable Mixtral production asset");
  return std::move(payload).value();
}

} // namespace

MixtralProductionAssets
load_r6_4_mixtral_production_assets(const std::string &model_directory) {
  const std::filesystem::path directory(model_directory);
  const auto tokenizer_config_payload =
      read_required(directory / "tokenizer_config.json");
  const auto tokenizer_payload = read_required(directory / "tokenizer.json");

  auto model = load_r6_3_mixtral_model_package(model_directory);
  auto tokenizer =
      std::make_shared<HFTokenizer>(tokenizer_payload, tokenizer_config_payload,
                                    HFTokenizer::LoadedPayloads{});
  if (tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) >
          model->config().vocabulary_size ||
      tokenizer->get_bos_id() < 0 || tokenizer->get_eos_id() < 0 ||
      static_cast<std::size_t>(tokenizer->get_bos_id()) >=
          model->config().vocabulary_size ||
      static_cast<std::size_t>(tokenizer->get_eos_id()) >=
          model->config().vocabulary_size)
    throw std::runtime_error("Mixtral model/tokenizer metadata mismatch");
  LoadedModelSourceIdentity source_identity{
      model->identity().source_identity, tokenizer->loaded_source_identity()};
  return {std::move(model), std::move(tokenizer), std::move(source_identity)};
}

MixtralProductionAssets
load_llama_moe_gguf_production_assets(const std::string &gguf_path) {
  auto model = load_llama_moe_gguf_model_package(gguf_path);
  GGUFModel reader;
  reader.load(gguf_path);
  auto tokenizer = std::make_shared<GGUFTokenizer>(
      reader, GGUFTokenizer::Admission::ExactProduction);
  if (tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) !=
          model->config().vocabulary_size ||
      tokenizer->get_bos_id() < 0 || tokenizer->get_eos_id() < 0)
    throw std::runtime_error("Llama MoE model/tokenizer metadata mismatch");
  LoadedModelSourceIdentity source_identity{model->identity().source_identity,
                                            model->identity().source_identity};
  return {std::move(model), std::move(tokenizer), std::move(source_identity)};
}

} // namespace vulformer
