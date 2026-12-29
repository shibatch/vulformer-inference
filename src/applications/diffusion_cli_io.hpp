#pragma once

#include <png.h>

#include <charconv>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vulformer::diffusion_cli {

template <class Integer>
Integer parse_integer(std::string_view value, std::string_view option) {
  Integer parsed{};
  const auto end = value.data() + value.size();
  const auto result = std::from_chars(value.data(), end, parsed);
  if (result.ec != std::errc{} || result.ptr != end)
    throw std::invalid_argument("Invalid integer for " + std::string(option));
  return parsed;
}

inline void write_png(const char *path, int width, int height,
                      png_uint_32 format,
                      std::span<const std::uint8_t> pixels) {
  png_image png{};
  png.version = PNG_IMAGE_VERSION;
  png.width = static_cast<png_uint_32>(width);
  png.height = static_cast<png_uint_32>(height);
  png.format = format;
  const int written =
      png_image_write_to_file(&png, path, 0, pixels.data(), 0, nullptr);
  const std::string diagnostic = png.message;
  png_image_free(&png);
  if (written == 0)
    throw std::runtime_error("Cannot write PNG '" + std::string(path) +
                             "': " + diagnostic);
}

} // namespace vulformer::diffusion_cli
