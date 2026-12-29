#include "execution/model_instance/packed_gguf_model_package.hpp"

#include <algorithm>
#include <string>

namespace vulformer {

namespace {

bool packed_gguf_weight_provider_supported(
    std::string_view physical_format, PackedGgufTensorRole role) noexcept {
  const bool packed_role = role == PackedGgufTensorRole::TokenEmbedding ||
                           role == PackedGgufTensorRole::AttentionProjection ||
                           role == PackedGgufTensorRole::FfnProjection ||
                           role == PackedGgufTensorRole::OutputProjection;
  if (!packed_role)
    return false;
  return physical_format == "gguf-f16-le-v1" ||
         physical_format == "gguf-q4-0-b10079" ||
         physical_format == "gguf-q5-0-b10079" ||
         physical_format == "gguf-q5-1-b10079" ||
         physical_format == "gguf-q8-0-b10079" ||
         physical_format == "gguf-q4-k-b10079" ||
         physical_format == "gguf-q5-k-b10079" ||
         physical_format == "gguf-q6-k-b10079" ||
         physical_format == "gguf-q3-k-b10079" ||
         physical_format == "gguf-iq4-nl" || physical_format == "gguf-iq4-xs" ||
         physical_format == "internal-four-bit-palette-v1";
}

bool common_palette_cpu_role_supported(PackedGgufTensorRole role) noexcept {
  return role == PackedGgufTensorRole::TokenEmbedding ||
         role == PackedGgufTensorRole::AttentionProjection ||
         role == PackedGgufTensorRole::FfnProjection ||
         role == PackedGgufTensorRole::OutputProjection;
}

} // namespace

bool packed_gguf_vulkan_weight_provider_supported(
    std::string_view physical_format, PackedGgufTensorRole role) noexcept {
  return packed_gguf_weight_provider_supported(physical_format, role);
}

// Verifies every semantic consumer of the packed token table before a package
// may advertise complete Vulkan execution.
bool packed_gguf_vulkan_package_supported(
    const PackedGgufModelPackage &package) noexcept {
  // Matrix providers alone do not supply the compact-MLA execution graph.
  if (package.model_config().mla)
    return false;
  // The existing separate grouped gate/up atlases can each consume one
  // immutable palette owner. Their geometry is checked during atlas binding.
  const auto tensors_supported = std::all_of(
      package.tensors().begin(), package.tensors().end(),
      [](const auto &tensor) {
        return tensor.classification != PackedGgufTensorClass::Packed ||
               packed_gguf_vulkan_weight_provider_supported(
                   tensor.physical_format, tensor.role);
      });
  if (!tensors_supported || !package.model_config().tied_embeddings)
    return tensors_supported;

  if (!package.contains_tensor("token_embd.weight"))
    return false;
  const auto &embedding = package.tensor("token_embd.weight");
  return embedding.classification != PackedGgufTensorClass::Packed ||
         packed_gguf_vulkan_weight_provider_supported(
             embedding.physical_format,
             PackedGgufTensorRole::OutputProjection);
}

std::shared_ptr<const PackedGgufModelPackage>
load_q1_2_packed_gguf_model_package(const std::filesystem::path &path) {
  auto package = load_packed_gguf_model_package(path);
  bool vulkan_ready = false;
#ifdef VULFORMER_ENABLE_VULKAN
  vulkan_ready = packed_gguf_vulkan_package_supported(*package);
#endif
  const auto cpu_ready =
      package->model_config().expert_count == 0 &&
      !package->model_config().mla &&
      std::all_of(package->tensors().begin(), package->tensors().end(),
                  [](const auto &tensor) {
                    return tensor.classification !=
                               PackedGgufTensorClass::Packed ||
                           (tensor.physical_format ==
                                "internal-four-bit-palette-v1" &&
                            common_palette_cpu_role_supported(tensor.role)) ||
                           packed_gguf_weight_provider_supported(
                               tensor.physical_format, tensor.role);
                  });
  return with_packed_gguf_execution_capabilities(std::move(package), cpu_ready,
                                                 vulkan_ready);
}

} // namespace vulformer
