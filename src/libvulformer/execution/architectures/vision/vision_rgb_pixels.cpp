#include "execution/architectures/vision/vision_rgb_pixels.hpp"

#include "core/checked/checked.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

constexpr std::int64_t rgb_channels = 3;

std::size_t vision_rgb_element_count(std::int64_t height, std::int64_t width) {
  if (height <= 0 || width <= 0)
    throw std::invalid_argument("Vision RGB dimensions must be positive");
  const auto area = checked::try_multiply(height, width);
  const auto total = area ? checked::try_multiply(area.value(), rgb_channels)
                          : checked::Result<std::int64_t>::failure();
  if (!total || total.value() <= 0 ||
      !checked::try_narrow<std::size_t>(total.value()))
    throw std::invalid_argument("Vision RGB image extent is invalid");
  return static_cast<std::size_t>(total.value());
}

namespace {

float cubic_weight(float distance) noexcept {
  // Keys bicubic with the Pillow/antialiased processor coefficient.
  constexpr float a = -0.5f;
  const float x = std::abs(distance);
  if (x < 1.0f)
    return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
  if (x < 2.0f)
    return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
  return 0.0f;
}

struct Filter {
  std::int64_t first;
  std::vector<float> weights;
};

std::vector<Filter> resize_filters(std::int64_t input, std::int64_t output) {
  const double scale = double(input) / double(output);
  const double dilation = std::max(1.0, scale);
  const double radius = 2.0 * dilation;
  std::vector<Filter> result;
  result.reserve(output);
  for (std::int64_t index = 0; index < output; ++index) {
    const double center = (double(index) + 0.5) * scale - 0.5;
    const auto begin =
        static_cast<std::int64_t>(std::max(0.0, std::ceil(center - radius)));
    const auto end = static_cast<std::int64_t>(
        std::min(double(input - 1), std::floor(center + radius)));
    auto &filter = result.emplace_back(Filter{begin, {}});
    filter.weights.reserve(end - begin + 1);
    float sum = 0;
    for (std::int64_t sample = begin; sample <= end; ++sample) {
      const float weight = cubic_weight(float((sample - center) / dilation));
      filter.weights.push_back(weight);
      sum += weight;
    }
    for (auto &weight : filter.weights)
      weight /= sum;
  }
  return result;
}

} // namespace

TensorHandle resize_vision_rgb_pixels(std::span<const std::uint8_t> rgb,
                                      std::int64_t height, std::int64_t width,
                                      std::int64_t output_height,
                                      std::int64_t output_width) {
  if (rgb.size() != vision_rgb_element_count(height, width))
    throw std::invalid_argument(
        "Vision RGB input size differs from its dimensions");
  constexpr auto channels = rgb_channels;
  const auto output_plane =
      vision_rgb_element_count(output_height, output_width) / channels;
  const auto desc =
      TensorDesc::f32({rgb_channels, output_height, output_width});
  auto storage = TensorStorage::make_host_for_overwrite(
      Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
  auto *output = reinterpret_cast<float *>(storage->host_ptr());

  const auto x_filters = resize_filters(width, output_width);
  const auto y_filters = resize_filters(height, output_height);
  constexpr float rgb_max = 255.0f;
  // Accumulate horizontal samples into the final rows. This avoids a
  // source-height times target-width intermediate for extreme aspect ratios.
  for (std::int64_t y = 0; y < output_height; ++y) {
    const auto &vertical = y_filters[y];
    for (std::int64_t channel = 0; channel < channels; ++channel)
      std::fill_n(output + channel * output_plane + y * output_width,
                  output_width, 0.0f);
    for (std::size_t sy = 0; sy < vertical.weights.size(); ++sy) {
      const auto source_y = vertical.first + static_cast<std::int64_t>(sy);
      for (std::int64_t x = 0; x < output_width; ++x) {
        const auto &filter = x_filters[x];
        for (std::int64_t channel = 0; channel < channels; ++channel) {
          const auto *pixel = rgb.data() +
                              (source_y * width + filter.first) * channels +
                              channel;
          float value = 0;
          for (std::size_t sx = 0; sx < filter.weights.size(); ++sx)
            value += float(pixel[sx * channels]) * filter.weights[sx];
          output[channel * output_plane + y * output_width + x] +=
              value * vertical.weights[sy];
        }
      }
    }
    for (std::int64_t channel = 0; channel < channels; ++channel) {
      auto *line = output + channel * output_plane + y * output_width;
      for (std::int64_t x = 0; x < output_width; ++x)
        line[x] = std::clamp(line[x] / rgb_max, 0.0f, 1.0f);
    }
  }
  return {desc, std::move(storage), 0, desc.byte_size};
}

} // namespace vulformer
