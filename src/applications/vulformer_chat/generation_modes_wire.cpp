#include "generation_modes_wire.hpp"

#include "chat_image_input.hpp"
#include "text/utf8/utf8.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace vulformer::web_chat {
namespace {

const char *media_type(GeneratedImageFormat format) {
  switch (format) {
  case GeneratedImageFormat::Png:
    return "image/png";
  case GeneratedImageFormat::Jpeg:
    return "image/jpeg";
  }
  throw std::logic_error("Unknown generated image format");
}

} // namespace

GenerationInput read_generation_input(const GenerationModeInfo &mode,
                                      const nlohmann::ordered_json &content,
                                      std::size_t maximum_bytes) {
  if (!content.is_array())
    throw std::invalid_argument("Input content must be an array");
  for (const auto &part : content) {
    if (!part.is_object() || !part.contains("type"))
      continue;
    if ((part["type"] == "input_text" && !mode.text_input) ||
        (part["type"] == "input_image" && !mode.image_input))
      throw std::invalid_argument("Input modality is unavailable in this mode");
  }

  GenerationInput input;
  parse_user_content_parts(content, UserPartWire::Responses, mode.image_input,
                           maximum_bytes, 0, input.text, input.images);
  return input;
}

nlohmann::json generation_output_json(const GenerationResult &result) {
  auto content = nlohmann::json::array();
  for (const auto &part : result) {
    if (const auto *text = std::get_if<std::string>(&part)) {
      if (!vulformer::text::utf8::visit_scalars(*text, [](auto) {}).valid)
        throw std::logic_error("Invalid UTF-8 output from generation mode");
      content.push_back({{"type", "output_text"}, {"text", *text}});
    } else {
      const auto &image = std::get<GeneratedImage>(part);
      content.push_back(
          {{"type", "output_image"},
           {"media_type", media_type(image.format)},
           {"data", httplib::detail::base64_encode(image.bytes)}});
    }
  }
  return {{"output", std::move(content)}};
}

} // namespace vulformer::web_chat
