#include "execution/architectures/vision/gemma4_vision_transformer.hpp"
#include "execution/architectures/vision/vision_rgb_pixels.hpp"

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {

std::size_t multiply(std::size_t left, std::size_t right) {
  const auto value = checked::try_multiply(left, right);
  if (!value)
    throw std::overflow_error("Gemma 4 vision activation extent overflows");
  return value.value();
}

std::int64_t dimension(std::size_t width) {
  const auto value = checked::try_narrow<std::int64_t>(width);
  if (!value || !width)
    throw std::invalid_argument(
        "Gemma 4 vision activation dimension is invalid");
  return value.value();
}

TensorHandle rows(std::size_t count, std::size_t width) {
  const auto desc = TensorDesc::f32({dimension(count), dimension(width)});
  return TensorHandle(
      desc,
      TensorStorage::make_host_for_overwrite(
          Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size));
}

std::span<float> host_values(const TensorHandle &value) {
  return {reinterpret_cast<float *>(value.storage()->host_ptr() +
                                    value.offset_bytes()),
          value.desc().element_count};
}

using Binding = ModelExecutionTensorBinding;

class VisionCpuOperations {
public:
  explicit VisionCpuOperations(float epsilon) : epsilon_(epsilon) {}

  void project(const TensorHandle &source,
               const TransformerWeightParameter &weight,
               const TensorHandle &destination) const {
    cpu_.execute(PreparedCpuFloat32LinearProjection(
        Binding::input(source), weight, {}, Binding::output(destination)));
  }

  void normalize(const TensorHandle &source, const Binding &weight,
                 const TensorHandle &destination, std::size_t heads = 1) const {
    cpu_.execute(PreparedCpuFloat32RmsNorm(Binding::input(source), weight,
                                           Binding::output(destination),
                                           epsilon_, heads));
  }

  void normalize_unweighted(const TensorHandle &values,
                            std::size_t head_width) const {
    const auto desc =
        TensorDesc::f32({dimension(values.desc().element_count / head_width),
                         dimension(head_width)});
    const TensorHandle heads(desc, values.storage(), values.offset_bytes(),
                             desc.byte_size);
    cpu_.execute(PreparedCpuFloat32RmsNorm(Binding::input(heads),
                                           Binding::output(heads), epsilon_));
  }

  void add(const TensorHandle &values, const TensorHandle &residual,
           const TensorHandle &destination) const {
    cpu_.execute(PreparedCpuFloat32ResidualAdd(Binding::input(residual),
                                               Binding::input(values),
                                               Binding::output(destination)));
  }

  void activate(const TensorHandle &gate, const TensorHandle &up,
                const TensorHandle &product) const {
    cpu_.execute(PreparedCpuFloat32GatedMultiply(
        Binding::input(gate), Binding::input(up), Binding::output(product),
        CpuGatedActivationKind::GeluPytorchTanh));
  }

  void attend(const TensorHandle &query, const TensorHandle &key,
              const TensorHandle &value, const TensorHandle &output,
              const Gemma4VisionTransformerGeometry &geometry) const {
    constexpr float attention_scale = 1.0f;
    cpu_.execute(PreparedCpuFloat32BidirectionalAttention(
        Binding::input(query), Binding::input(key), Binding::input(value),
        Binding::output(output), geometry.query_heads, {}, attention_scale,
        geometry.kv_heads));
  }

private:
  CpuFloat32DensePrimitiveExecutor cpu_;
  float epsilon_;
};

class SpatialRotations {
public:
  SpatialRotations(std::size_t height, std::size_t width,
                   const Gemma4VisionTransformerGeometry &geometry)
      : head_width_(geometry.head_width), rows_(multiply(height, width)),
        angles_(multiply(rows_, head_width_ / 2)) {
    const auto quarter = head_width_ / 4;
    std::vector<float> frequency(quarter);
    for (std::size_t i = 0; i < quarter; ++i)
      frequency[i] =
          1.0f / std::pow(geometry.rope_theta, static_cast<float>(i) / quarter);
    for (std::size_t row = 0; row < rows_; ++row) {
      const std::array positions{row % width, row / width};
      for (std::size_t axis = 0; axis < positions.size(); ++axis)
        for (std::size_t i = 0; i < quarter; ++i) {
          const float angle =
              static_cast<float>(positions[axis]) * frequency[i];
          angles_[row * (head_width_ / 2) + axis * quarter + i] = {
              std::cos(angle), std::sin(angle)};
        }
    }
  }

  void apply(const TensorHandle &tensor, std::size_t heads) const {
    auto values = host_values(tensor);
    const auto quarter = head_width_ / 4;
    for (std::size_t row = 0; row < rows_; ++row)
      for (std::size_t head = 0; head < heads; ++head) {
        auto *position = values.data() + (row * heads + head) * head_width_;
        for (std::size_t axis = 0; axis < 2; ++axis)
          for (std::size_t i = 0; i < quarter; ++i) {
            const auto angle =
                angles_[row * (head_width_ / 2) + axis * quarter + i];
            const auto first = axis * 2 * quarter + i;
            const auto second = first + quarter;
            const auto x = position[first];
            const auto y = position[second];
            position[first] = x * angle.cosine - y * angle.sine;
            position[second] = y * angle.cosine + x * angle.sine;
          }
      }
  }

private:
  struct Angle {
    float cosine, sine;
  };
  std::size_t head_width_, rows_;
  std::vector<Angle> angles_;
};

} // namespace

Gemma4VisionPatchInput
prepare_gemma4_vision_rgb(const Gemma4VisionTransformerGeometry &geometry,
                          std::span<const std::uint8_t> rgb, std::size_t height,
                          std::size_t width, std::size_t maximum_soft_tokens) {
  const auto pool = geometry.pool_edge;
  if (!pool || pool > geometry.positions_per_axis || !geometry.patch_edge ||
      !height || !width || !maximum_soft_tokens)
    throw std::invalid_argument("Gemma 4 vision resize dimensions are invalid");
  const auto axis_limit =
      std::min(maximum_soft_tokens, geometry.positions_per_axis / pool);
  const auto ideal = [&](std::size_t a, std::size_t b) {
    return static_cast<std::size_t>(
        std::min(std::floor(std::sqrt(
                     static_cast<long double>(maximum_soft_tokens) * a / b)),
                 static_cast<long double>(axis_limit)));
  };
  auto pooled_height = ideal(height, width);
  auto pooled_width = ideal(width, height);
  if (!pooled_height) {
    pooled_height = 1;
    pooled_width = std::min(width / height, axis_limit);
  } else if (!pooled_width) {
    pooled_width = 1;
    pooled_height = std::min(height / width, axis_limit);
  }
  if (!pooled_height || !pooled_width ||
      pooled_height > maximum_soft_tokens / pooled_width)
    throw std::invalid_argument(
        "Gemma 4 vision resize exceeds the patch budget");
  const auto grid_height = multiply(pooled_height, pool);
  const auto grid_width = multiply(pooled_width, pool);
  const auto edge = geometry.patch_edge;
  const auto output_height = multiply(grid_height, edge);
  const auto output_width = multiply(grid_width, edge);
  const auto resized = resize_vision_rgb_pixels(
      rgb, dimension(height), dimension(width), dimension(output_height),
      dimension(output_width));
  const auto plane = multiply(output_height, output_width);
  const auto patch_width = multiply(multiply(edge, edge), geometry.channels);
  auto patches = rows(multiply(grid_height, grid_width), patch_width);
  auto source = host_values(resized);
  auto target = host_values(patches);
  auto next = target.begin();
  for (std::size_t y = 0; y < grid_height; ++y)
    for (std::size_t x = 0; x < grid_width; ++x)
      for (std::size_t dy = 0; dy < edge; ++dy)
        for (std::size_t dx = 0; dx < edge; ++dx) {
          const auto pixel = (y * edge + dy) * output_width + x * edge + dx;
          for (std::size_t channel = 0; channel < geometry.channels; ++channel)
            *next++ = source[channel * plane + pixel];
        }
  return {std::move(patches), grid_height, grid_width};
}

TensorHandle project_gemma4_vision_patches_cpu(
    const Gemma4VisionTransformerPackage &model, const TensorHandle &patches,
    std::size_t height, std::size_t width, std::stop_token cancellation) {
  const auto &geometry = model.geometry;
  if (!height || !width || height > geometry.positions_per_axis ||
      width > geometry.positions_per_axis || height % geometry.pool_edge ||
      width % geometry.pool_edge)
    throw std::invalid_argument("Gemma 4 vision patch grid is invalid");
  const auto count = multiply(height, width);
  const auto patch_width = multiply(
      multiply(geometry.patch_edge, geometry.patch_edge), geometry.channels);
  const auto patch_shape =
      std::vector<std::int64_t>{dimension(count), dimension(patch_width)};
  if (!patches.is_valid() || patches.place() != Place::local_cpu() ||
      patches.desc().dtype != TensorDType::Float32 ||
      patches.desc().shape != patch_shape)
    throw std::invalid_argument("Gemma 4 vision patch tensor is invalid");
  if (cancellation.stop_requested())
    return {};
  const VisionCpuOperations cpu(geometry.rms_epsilon);
  auto input = rows(count, patch_width);
  const auto source = host_values(patches);
  auto scaled = host_values(input);
  for (std::size_t i = 0; i < source.size(); ++i)
    scaled[i] = 2.0f * source[i] - 1.0f;
  auto hidden = rows(count, geometry.hidden_width);
  cpu.project(input, model.patch_projection, hidden);
  input = {};
  const auto axes = host_values(model.axes.tensor());
  auto hidden_rows = host_values(hidden);
  for (std::size_t row = 0; row < count; ++row) {
    const auto x = (row % width) * geometry.hidden_width;
    const auto y =
        (geometry.positions_per_axis + row / width) * geometry.hidden_width;
    for (std::size_t i = 0; i < geometry.hidden_width; ++i)
      hidden_rows[row * geometry.hidden_width + i] += axes[x + i] + axes[y + i];
  }

  const SpatialRotations rotary(height, width, geometry);
  const auto query_width = multiply(geometry.query_heads, geometry.head_width);
  const auto kv_width = multiply(geometry.kv_heads, geometry.head_width);
  auto normalized = rows(count, geometry.hidden_width);
  const auto query = rows(count, query_width);
  const auto key = rows(count, kv_width);
  const auto value = rows(count, kv_width);
  const auto context = rows(count, query_width);
  const auto attention = rows(count, geometry.hidden_width);
  const auto gate = rows(count, geometry.mlp_width);
  const auto up = rows(count, geometry.mlp_width);
  const auto product = rows(count, geometry.mlp_width);
  const auto down = rows(count, geometry.hidden_width);
  for (const auto &layer : model.layers) {
    if (cancellation.stop_requested())
      return {};
    cpu.normalize(hidden, layer.input_norm, normalized);
    cpu.project(normalized, layer.query, query);
    cpu.project(normalized, layer.key, key);
    cpu.project(normalized, layer.value, value);
    cpu.normalize(query, layer.query_norm, query, geometry.query_heads);
    cpu.normalize(key, layer.key_norm, key, geometry.kv_heads);
    cpu.normalize_unweighted(value, geometry.head_width);
    rotary.apply(query, geometry.query_heads);
    rotary.apply(key, geometry.kv_heads);
    cpu.attend(query, key, value, context, geometry);
    cpu.project(context, layer.attention_output, attention);
    cpu.normalize(attention, layer.attention_norm, attention);
    cpu.add(attention, hidden, normalized);
    std::swap(hidden, normalized);
    cpu.normalize(hidden, layer.mlp_input_norm, normalized);
    cpu.project(normalized, layer.gate, gate);
    cpu.project(normalized, layer.up, up);
    cpu.activate(gate, up, product);
    cpu.project(product, layer.down, down);
    cpu.normalize(down, layer.mlp_output_norm, down);
    cpu.add(down, hidden, normalized);
    std::swap(hidden, normalized);
  }
  if (cancellation.stop_requested())
    return {};

  hidden_rows = host_values(hidden);
  const auto pool = geometry.pool_edge;
  const auto output_height = height / pool;
  const auto output_width = width / pool;
  const auto output_count = multiply(output_height, output_width);
  auto pooled = rows(output_count, geometry.hidden_width);
  auto pooled_values = host_values(pooled);
  std::fill(pooled_values.begin(), pooled_values.end(), 0.0f);
  for (std::size_t patch = 0; patch < count; ++patch) {
    const auto output_row =
        (patch / width / pool) * output_width + (patch % width) / pool;
    for (std::size_t i = 0; i < geometry.hidden_width; ++i)
      pooled_values[output_row * geometry.hidden_width + i] +=
          hidden_rows[patch * geometry.hidden_width + i];
  }
  const float factor = std::sqrt(static_cast<float>(geometry.hidden_width)) /
                       static_cast<float>(multiply(pool, pool));
  for (auto &value : pooled_values)
    value *= factor;
  if (model.standardization_scale.tensor().is_valid()) {
    const auto bias = host_values(model.standardization_bias.tensor());
    const auto scale = host_values(model.standardization_scale.tensor());
    for (std::size_t row = 0; row < output_count; ++row)
      for (std::size_t i = 0; i < geometry.hidden_width; ++i) {
        auto &value = pooled_values[row * geometry.hidden_width + i];
        value = (value - bias[i]) * scale[i];
      }
  }
  cpu.normalize_unweighted(pooled, geometry.hidden_width);
  auto output = rows(output_count, model.text_projection.logical_n());
  cpu.project(pooled, model.text_projection, output);
  return output;
}

} // namespace vulformer
