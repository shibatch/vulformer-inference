#pragma once

#include "generation_modes.hpp"

#include <nlohmann/json_fwd.hpp>

namespace vulformer::web_chat {

GenerationInput read_generation_input(const GenerationModeInfo &mode,
                                      const nlohmann::ordered_json &content,
                                      std::size_t maximum_bytes);
nlohmann::json generation_output_json(const GenerationResult &result);

} // namespace vulformer::web_chat
