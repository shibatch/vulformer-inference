#pragma once

#include "model/gguf/packed_gguf_model_package.hpp"

namespace vulformer {

bool packed_gguf_vulkan_weight_provider_supported(
    std::string_view physical_format, PackedGgufTensorRole role) noexcept;

std::shared_ptr<const PackedGgufModelPackage>
load_q1_2_packed_gguf_model_package(const std::filesystem::path &path);

} // namespace vulformer
