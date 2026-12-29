#pragma once

#include "generation_modes.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>

namespace vulformer::web_chat {

struct DiffusionImageMode {
  std::shared_ptr<const GenerationMode> mode;
  std::string device_label;
};

DiffusionImageMode load_diffusion_image_mode(
    const std::filesystem::path &root, std::string_view backend,
    const std::optional<std::string> &device, std::uint64_t seed);

} // namespace vulformer::web_chat
