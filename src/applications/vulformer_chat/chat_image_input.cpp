#include "chat_image_input.hpp"

#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <png.h>

#include <algorithm>
#include <csetjmp>
#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <jpeglib.h>

namespace vulformer::web_chat {
namespace {

using Json = nlohmann::ordered_json;

std::vector<std::uint8_t> decode_base64_image(std::string_view bytes) {
  if (bytes.empty() || bytes.size() % 4 ||
      bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("image data URL has invalid base64 length");
  std::size_t padding = bytes.back() == '=' ? 1 : 0;
  if (padding && bytes[bytes.size() - 2] == '=')
    ++padding;
  const auto data = bytes.substr(0, bytes.size() - padding);
  if (!std::all_of(data.begin(), data.end(), [](char value) {
        return (value >= 'A' && value <= 'Z') ||
               (value >= 'a' && value <= 'z') ||
               (value >= '0' && value <= '9') || value == '+' || value == '/';
      }))
    throw std::invalid_argument("image data URL has invalid base64 characters");
  std::vector<std::uint8_t> image(bytes.size() / 4 * 3);
  const int decoded = EVP_DecodeBlock(
      image.data(), reinterpret_cast<const unsigned char *>(bytes.data()),
      static_cast<int>(bytes.size()));
  if (decoded < 0 || static_cast<std::size_t>(decoded) != image.size())
    throw std::invalid_argument("image data URL cannot be decoded");
  image.resize(image.size() - padding);
  return image;
}

application::ChatImage read_png(std::span<const std::uint8_t> bytes,
                                std::size_t text_offset,
                                std::size_t bytes_left) {
  struct PngRead {
    png_image image{};
    ~PngRead() { png_image_free(&image); }
  } read;
  auto &image = read.image;
  image.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&image, bytes.data(), bytes.size()))
    throw std::invalid_argument("image_url contains an invalid PNG header");
  constexpr std::uint64_t channels = 3;
  const auto pixels = std::uint64_t{image.width} * image.height;
  if (!pixels || pixels > bytes_left / channels)
    throw std::length_error("decoded image exceeds the CHAT input byte limit");
  image.format = PNG_FORMAT_RGB;
  application::ChatImage result{
      text_offset, image.width, image.height,
      std::vector<std::uint8_t>(pixels * channels)};
  // Keep transparency handling deterministic across clients.
  constexpr png_color background{255, 255, 255};
  if (!png_image_finish_read(&image, &background, result.rgb.data(), 0, nullptr))
    throw std::invalid_argument("image_url contains corrupt PNG pixels");
  return result;
}

struct JpegRead {
  jpeg_decompress_struct decoder{};
  jpeg_error_mgr error{};
  std::jmp_buf failure;
  char message[JMSG_LENGTH_MAX]{};
  std::vector<std::uint8_t> rgb;
  std::vector<std::uint8_t> cmyk_row;

  JpegRead() {
    decoder.err = jpeg_std_error(&error);
    decoder.client_data = this;
    error.error_exit = [](j_common_ptr decoder) {
      auto &state = *static_cast<JpegRead *>(decoder->client_data);
      decoder->err->format_message(decoder, state.message);
      std::longjmp(state.failure, 1);
    };
    error.emit_message = [](j_common_ptr decoder, int level) {
      if (level < 0)
        decoder->err->error_exit(decoder);
    };
  }

  ~JpegRead() { jpeg_destroy_decompress(&decoder); }
};

application::ChatImage read_jpeg(std::span<const std::uint8_t> bytes,
                                 std::size_t text_offset,
                                 std::size_t bytes_left) {
  // Keep mutable decoder state on the heap and C++ owners before setjmp.
  // libjpeg errors can then return without bypassing C++ destructors.
  auto state = std::make_unique<JpegRead>();
  if (setjmp(state->failure))
    throw std::invalid_argument(std::string("invalid JPEG image: ") + state->message);
  auto &decoder = state->decoder;
  jpeg_create_decompress(&decoder);
  jpeg_mem_src(&decoder, bytes.data(), bytes.size());
  jpeg_read_header(&decoder, TRUE);
  constexpr std::uint64_t channels = 3;
  const auto pixels = std::uint64_t{decoder.image_width} * decoder.image_height;
  if (!pixels || pixels > bytes_left / channels)
    throw std::length_error("decoded image exceeds the CHAT input byte limit");
  const bool cmyk = decoder.jpeg_color_space == JCS_CMYK ||
                    decoder.jpeg_color_space == JCS_YCCK;
  decoder.out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
  jpeg_start_decompress(&decoder);
  state->rgb.resize(pixels * channels);
  if (cmyk)
    state->cmyk_row.resize(std::size_t{decoder.output_width} * 4);
  const auto stride = std::size_t{decoder.output_width} * channels;
  while (decoder.output_scanline < decoder.output_height) {
    auto *output = state->rgb.data() + decoder.output_scanline * stride;
    auto *row = cmyk ? state->cmyk_row.data() : output;
    jpeg_read_scanlines(&decoder, &row, 1);
    if (cmyk) {
      constexpr unsigned channel_max = 255;
      for (std::size_t pixel = 0; pixel < decoder.output_width; ++pixel) {
        const auto *ink = row + pixel * 4;
        const unsigned black =
            decoder.saw_Adobe_marker ? ink[3] : channel_max - ink[3];
        for (std::size_t channel = 0; channel < channels; ++channel) {
          const unsigned color = decoder.saw_Adobe_marker
                                     ? ink[channel] : channel_max - ink[channel];
          output[pixel * channels + channel] = color * black / channel_max;
        }
      }
    }
  }
  jpeg_finish_decompress(&decoder);
  return {text_offset, decoder.output_width, decoder.output_height,
          std::move(state->rgb)};
}

application::ChatImage read_image(std::string_view url,
                                  std::size_t text_offset,
                                  std::size_t bytes_left) {
  constexpr std::string_view png = "data:image/png;base64,";
  constexpr std::string_view jpeg = "data:image/jpeg;base64,";
  if (url.starts_with(png))
    return read_png(decode_base64_image(url.substr(png.size())),
                    text_offset, bytes_left);
  if (url.starts_with(jpeg))
    return read_jpeg(decode_base64_image(url.substr(jpeg.size())),
                     text_offset, bytes_left);
  throw std::domain_error("image_url requires an inline base64 PNG or JPEG");
}

const std::string &require_string(const Json &object, const char *field) {
  const auto found = object.find(field);
  if (found == object.end() || !found->is_string())
    throw std::invalid_argument(std::string("user content part needs string ") + field);
  return found->get_ref<const std::string &>();
}

} // namespace

void parse_user_content_parts(const nlohmann::ordered_json &parts,
                              UserPartWire wire, bool image_input,
                              std::size_t maximum_bytes,
                              std::size_t earlier_message_bytes,
                              std::string &text,
                              std::vector<application::ChatImage> &images) {
  if (parts.empty())
    throw std::invalid_argument("user message content is empty");
  if (earlier_message_bytes > maximum_bytes)
    throw std::length_error("CHAT messages exceed the input byte limit");
  auto remaining = maximum_bytes - earlier_message_bytes;
  const bool responses = wire == UserPartWire::Responses;
  const auto *text_kind = responses ? "input_text" : "text";
  const auto *image_kind = responses ? "input_image" : "image_url";
  for (const auto &part : parts) {
    if (!part.is_object())
      throw std::invalid_argument("user content parts must be objects");
    const auto &kind = require_string(part, "type");
    if (kind == text_kind) {
      const auto &value = require_string(part, "text");
      if (value.size() > remaining)
        throw std::length_error("CHAT content exceeds the input byte limit");
      remaining -= value.size();
      text += value;
    } else if (kind == image_kind) {
      if (!image_input)
        throw std::domain_error("image input requires a projector selected with --mmproj");
      const auto found = part.find("image_url");
      if (found == part.end() || (responses ? !found->is_string() : !found->is_object()))
        throw std::invalid_argument("user image part has an invalid image_url");
      const auto &source = responses ? found->get_ref<const std::string &>()
                                     : require_string(*found, "url");
      auto image = read_image(source, text.size(), remaining);
      remaining -= image.rgb.size();
      images.push_back(std::move(image));
    } else {
      throw std::domain_error("unsupported user message content type: " + kind);
    }
  }
}

} // namespace vulformer::web_chat
