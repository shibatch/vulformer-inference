#include "generation_modes.hpp"

#include <algorithm>
#include <stdexcept>

namespace vulformer::web_chat {

GenerationResult run_generation_mode(const GenerationMode &mode,
                                     GenerationInput input,
                                     const GenerationCancelled &cancelled) {
  if (cancelled())
    return {};

  const auto &info = mode.info();
  if ((!info.text_input && !input.text.empty()) ||
      (!info.image_input && !input.images.empty()) ||
      (input.text.empty() && input.images.empty()))
    throw std::invalid_argument(
        "Input content does not match the generation mode");

  auto output = mode.generate(std::move(input), cancelled);
  if (cancelled())
    return {};

  if (output.empty())
    throw std::logic_error("Generation mode returned no output");
  for (const auto &part : output) {
    if (const auto *image = std::get_if<GeneratedImage>(&part)) {
      if (!info.image_output || image->bytes.empty())
        throw std::logic_error("Unexpected image from generation mode");
    } else if (!info.text_output) {
      throw std::logic_error("Unexpected text from generation mode");
    }
  }
  return output;
}

GenerationModes::GenerationModes(
    std::vector<std::shared_ptr<const GenerationMode>> modes) {
  modes_.reserve(modes.size());
  for (auto &mode : modes) {
    if (!mode)
      throw std::invalid_argument("Generation mode has no provider");
    const auto &info = mode->info();
    if (info.id.empty() || info.id == "chat" || info.label.empty() ||
        info.model_key.empty() || (!info.text_input && !info.image_input) ||
        (!info.text_output && !info.image_output) ||
        (!info.text_input && !info.text_input_hint.empty()))
      throw std::invalid_argument("Invalid generation mode capabilities");
    if (find(info.id))
      throw std::invalid_argument("Duplicate generation mode " + info.id);
    modes_.push_back(std::move(mode));
  }
}

const GenerationMode *
GenerationModes::find(std::string_view id) const noexcept {
  const auto it = std::ranges::find_if(
      modes_, [&](const auto &mode) { return mode->info().id == id; });
  return it == modes_.end() ? nullptr : it->get();
}

} // namespace vulformer::web_chat
