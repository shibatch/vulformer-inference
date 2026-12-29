#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_production_assets.hpp"

#include "core/identity/stable_identity.hpp"
#include "model/gpt_oss/gpt_oss_mxfp4_packed_model_package.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_packed_cpu_model_package.hpp"
#include "model/hf/hf_tokenizer.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "model/gguf/packed_gguf_model_package.hpp"
#include "io/file/file_io.hpp"

#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>

namespace vulformer {
namespace {

std::string read_required(const std::filesystem::path &path) {
  if (!std::filesystem::is_regular_file(path))
    throw std::runtime_error("GPT-OSS production asset is missing: " +
                             path.filename().string());
  auto payload = file_io::read_binary_until_stream_stop(path);
  if (!payload)
    throw std::runtime_error("unreadable GPT-OSS production asset");
  return std::move(payload).value();
}

std::optional<std::uintmax_t>
optional_regular_file_size(const std::filesystem::path &path) {
  std::error_code error;
  const bool regular = std::filesystem::is_regular_file(path, error);
  if (error == std::errc::no_such_file_or_directory) {
    error.clear();
    return std::nullopt;
  }
  if (error)
    throw std::filesystem::filesystem_error(
        "failed to inspect GPT-OSS production weights", path, error);
  if (!regular)
    return std::nullopt;
  const auto size = std::filesystem::file_size(path, error);
  if (error)
    throw std::filesystem::filesystem_error(
        "failed to inspect GPT-OSS production weights", path, error);
  return size;
}

} // namespace

GptOssWeightSource select_gpt_oss_weight_source(
    bool top_level_is_regular, bool original_is_regular,
    std::uintmax_t original_size) {
  (void)original_size;
  if (top_level_is_regular)
    return GptOssWeightSource::TopLevelTiny;
  if (original_is_regular)
    return GptOssWeightSource::OriginalOfficial;
  throw std::runtime_error("GPT-OSS production weights are unavailable");
}

GptOssProductionAssets load_r3_2_gpt_oss_production_assets(
    const std::string &model_directory,
    std::function<void()> after_load_for_testing) {
  const std::filesystem::path directory(model_directory);
  if (std::filesystem::is_regular_file(directory)) {
    // Both the package and tokenizer use the canonical GGUF reader. Expert
    // layout normalization is model-owned; execution remains the existing
    // GPT-OSS service with CPU-resident paged KV and explicit Vulkan bridges.
    auto source = load_packed_gguf_model_package(directory);
    GGUFModel metadata;
    metadata.load_header(directory.string());
    auto tokenizer = std::make_shared<GGUFTokenizer>(
        metadata, GGUFTokenizer::Admission::ExactProduction);
    auto model = make_gpt_oss_packed_gguf_model(
        source, {source->capability().model_id,
                 source->capability().source_identity, {}});
    if (after_load_for_testing)
      after_load_for_testing();
    if (tokenizer->get_vocab_size() <= 0 ||
        static_cast<std::size_t>(tokenizer->get_vocab_size()) !=
            model->config().vocabulary_size)
      throw PackedGgufModelInvalid("GPT-OSS GGUF model/tokenizer vocabulary differs");
    LoadedModelSourceIdentity source_identity{
        source->capability().source_identity, source->capability().source_identity};
    return {std::move(model), std::move(tokenizer), std::move(source_identity)};
  }
  const auto official_checkpoint = directory / "original/model.safetensors";
  const auto original_size = optional_regular_file_size(official_checkpoint);
  const auto top_level_checkpoint = directory / "model.safetensors";
  const auto top_level_size = optional_regular_file_size(top_level_checkpoint);
  const auto source = select_gpt_oss_weight_source(
      top_level_size.has_value(), original_size.has_value(),
      original_size.value_or(0));
  // Capture the optional standalone template with the tokenizer payloads;
  // the shared tokenizer owner applies its source-defined override and binds
  // the same bytes into the loaded semantic identity.
  const auto template_path = directory / "chat_template.jinja";
  const auto template_payload = optional_regular_file_size(template_path)
                                    ? std::optional<std::string>{
                                          read_required(template_path)}
                                    : std::nullopt;
  const auto template_view = template_payload
                                 ? std::optional<std::string_view>{
                                       *template_payload}
                                 : std::nullopt;
  if (source == GptOssWeightSource::OriginalOfficial) {
    auto config_payload = read_required(directory / "config.json");
    const auto tokenizer_config_payload =
        read_required(directory / "tokenizer_config.json");
    const auto tokenizer_payload = read_required(directory / "tokenizer.json");
    const auto generation_payload =
        read_required(directory / "generation_config.json");
    auto mapped =
        load_q1_3_gpt_oss_mxfp4_packed_model_package(official_checkpoint);
    identity::LoadedSourceIdentityBuilder model_identity(
        "vulformer-pinned-hf-model-loaded-v2");
    model_identity.record("config.json", config_payload);
    model_identity.record("original/model.safetensors.structure",
                          mapped->capability().source_identity);
    const auto model_source_identity = model_identity.finish();
    if (after_load_for_testing)
      after_load_for_testing();
    const auto parsed_config = nlohmann::json::parse(config_payload);
    auto model = make_a3_gpt_oss_packed_cpu_model(
        std::move(mapped), parsed_config,
        {parsed_config.value("_name_or_path", std::string("gpt_oss")), {}});
    auto tokenizer = std::make_shared<HFTokenizer>(
        tokenizer_payload, tokenizer_config_payload, generation_payload,
        HFTokenizer::LoadedPayloads{template_view});
    if (!model->packed_cpu_authority() || tokenizer->get_vocab_size() <= 0 ||
        static_cast<std::size_t>(tokenizer->get_vocab_size()) >
            model->config().vocabulary_size ||
        tokenizer->get_bos_id() < 0 ||
        static_cast<std::size_t>(tokenizer->get_bos_id()) >=
            model->config().vocabulary_size)
      throw std::runtime_error(
          "GPT-OSS model/tokenizer metadata mismatch: vocab=" +
          std::to_string(tokenizer->get_vocab_size()) +
          " bos=" + std::to_string(tokenizer->get_bos_id()));
    LoadedModelSourceIdentity source_identity{
        model_source_identity, tokenizer->loaded_source_identity()};
    return {std::move(model), std::move(tokenizer), std::move(source_identity)};
  }
  auto config_payload = read_required(directory / "config.json");
  auto model_payload = read_required(top_level_checkpoint);
  const auto tokenizer_config_payload =
      read_required(directory / "tokenizer_config.json");
  const auto tokenizer_payload = read_required(directory / "tokenizer.json");
  const auto generation_payload =
      read_required(directory / "generation_config.json");
  identity::LoadedSourceIdentityBuilder model_identity(
      "vulformer-pinned-hf-model-loaded-v2");
  model_identity.record("config.json", config_payload);
  if (after_load_for_testing)
    after_load_for_testing();
  auto model = load_r3_2_gpt_oss_model_package_from_loaded_payloads(
      std::move(config_payload), std::move(model_payload));
  model_identity.record("model.safetensors.structure",
                        model->identity().revision);
  const auto model_source_identity = model_identity.finish();
  auto tokenizer = std::make_shared<HFTokenizer>(
      tokenizer_payload, tokenizer_config_payload, generation_payload,
      HFTokenizer::LoadedPayloads{template_view});
  if (tokenizer->get_vocab_size() <= 0 ||
      static_cast<std::size_t>(tokenizer->get_vocab_size()) >
          model->config().vocabulary_size ||
      tokenizer->get_bos_id() < 0 || tokenizer->get_eos_id() < 0 ||
      static_cast<std::size_t>(tokenizer->get_bos_id()) >=
          model->config().vocabulary_size ||
      static_cast<std::size_t>(tokenizer->get_eos_id()) >=
          model->config().vocabulary_size)
    throw std::runtime_error("GPT-OSS model/tokenizer metadata mismatch");
  LoadedModelSourceIdentity source_identity{
      model_source_identity, tokenizer->loaded_source_identity()};
  return {std::move(model), std::move(tokenizer), std::move(source_identity)};
}

} // namespace vulformer
