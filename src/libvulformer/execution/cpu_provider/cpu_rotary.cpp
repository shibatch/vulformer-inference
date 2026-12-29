#include "execution/cpu_provider/cpu_rotary.hpp"

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"

#include <cmath>
#include <stdexcept>

namespace vulformer {
namespace {

std::size_t validate(const CpuRotaryGeometry &g, std::size_t frequency_count,
                     std::span<const int> positions, bool split_half) {
  const auto row_width = checked::try_multiply(g.heads, g.head_width);
  const auto elements = row_width
                            ? checked::try_multiply(g.rows, row_width.value())
                            : checked::Result<std::size_t>::failure();
  const auto pair_span =
      g.split_half_pair_span ? g.split_half_pair_span : g.rotary_width;
  if (!elements || !elements.value() || g.rotary_width > g.head_width ||
      g.rotary_width % 2 || frequency_count != g.rotary_width / 2 ||
      (split_half && (pair_span % 2 || pair_span < g.rotary_width ||
                      pair_span > g.head_width)) ||
      (!positions.empty() && positions.size() != g.rows) ||
      !checked::try_add(g.first_position, g.rows))
    throw std::invalid_argument("invalid CPU rotary geometry");
  return elements.value();
}

// Pair layout and frequency source are caller policy. One ordered F32
// rotation serves raw reference spans and typed retained activation storage.
template <typename Load, typename Store, typename Frequency>
void rotate(Load load, Store store, const CpuRotaryGeometry &g,
            Frequency frequency, float magnitude, bool split_half,
            std::span<const int> positions) {
  const auto pair_span =
      g.split_half_pair_span ? g.split_half_pair_span : g.rotary_width;
  for (std::size_t row = 0; row < g.rows; ++row) {
    const float position = positions.empty()
                               ? static_cast<float>(g.first_position + row)
                               : static_cast<float>(positions[row]);
    for (std::size_t head = 0; head < g.heads; ++head) {
      const auto base = (row * g.heads + head) * g.head_width;
      for (std::size_t pair = 0; pair < g.rotary_width / 2; ++pair) {
        const auto left_index = base + (split_half ? pair : 2 * pair);
        const auto right_index =
            base + (split_half ? pair + pair_span / 2 : 2 * pair + 1);
        const float angle = position * frequency(pair);
        const float cosine = std::cos(angle) * magnitude;
        const float sine = std::sin(angle) * magnitude;
        const float left = load(left_index);
        const float right = load(right_index);
        store(left_index, left * cosine - right * sine);
        store(right_index, right * cosine + left * sine);
      }
      // Copy unrotated coordinates rather than multiplying by an identity
      // rotation, preserving values and signed zero for either partial layout.
      if (split_half)
        for (std::size_t column = g.rotary_width / 2; column < pair_span / 2;
             ++column)
          store(base + column, load(base + column));
      const auto tail =
          split_half ? pair_span / 2 + g.rotary_width / 2 : g.rotary_width;
      for (std::size_t column = tail; column < g.head_width; ++column)
        store(base + column, load(base + column));
    }
  }
}

// Raw and typed entries keep their existing extent/overlap contracts while
// frequency policy selects only the accessor used by the common rotation.
template <typename Frequency>
void execute_raw(std::span<const float> input, std::span<float> output,
                 const CpuRotaryGeometry &g, Frequency frequency,
                 std::size_t frequency_count, float magnitude, bool split_half,
                 std::span<const int> positions) {
  const auto elements = validate(g, frequency_count, positions, split_half);
  if (input.size() < elements || output.size() < elements)
    throw std::invalid_argument("CPU rotary span is too small");
  rotate([&](std::size_t i) { return input[i]; },
         [&](std::size_t i, float value) { output[i] = value; }, g, frequency,
         magnitude, split_half, positions);
}

// Exact in-place rotation is valid: both values of a pair are read before
// either write. Partial overlap would destroy a later pair and rejects first.
template <typename Frequency>
void execute_typed(const ModelExecutionTensorBinding &input,
                   const ModelExecutionTensorBinding &output,
                   const CpuRotaryGeometry &g, Frequency frequency,
                   std::size_t frequency_count, float magnitude,
                   bool split_half, std::span<const int> positions) {
  const auto elements = validate(g, frequency_count, positions, split_half);
  validate_cpu_activation_binding(
      input, ModelExecutionTensorBindingRole::Input,
      activation_storage_mode_from_dtype(input.tensor().desc().dtype),
      input.tensor().desc().shape, "invalid CPU rotary input");
  validate_cpu_activation_binding(
      output, ModelExecutionTensorBindingRole::Output,
      activation_storage_mode_from_dtype(output.tensor().desc().dtype),
      output.tensor().desc().shape, "invalid CPU rotary output");
  if (input.tensor().desc().element_count < elements ||
      output.tensor().desc().element_count < elements)
    throw std::invalid_argument("CPU rotary binding is too small");
  if (model_execution_tensor_views_overlap(input.tensor(), output.tensor()) &&
      !same_model_execution_tensor_view(input.tensor(), output.tensor()))
    throw std::invalid_argument("CPU rotary bindings partially overlap");
  rotate([&](std::size_t i) { return load_cpu_activation(input, i); },
         [&](std::size_t i, float value) {
           store_cpu_activation(output, i, value);
         },
         g, frequency, magnitude, split_half, positions);
}

// This named source policy preserves ordinary F32 theta arithmetic; resolved
// YaRN or container tables continue to supply their original values directly.
auto power_frequency(const CpuRotaryGeometry &g, float theta, float divisor) {
  if (!std::isfinite(theta) || theta <= 0.0f)
    throw std::invalid_argument("invalid CPU rotary theta");
  if (!std::isfinite(divisor) || divisor < 1.0f)
    throw std::invalid_argument("invalid CPU rotary frequency divisor");
  return [theta, divisor, width = g.head_width](std::size_t pair) {
    return std::pow(theta,
                    -static_cast<float>(pair * 2) / static_cast<float>(width)) /
           divisor;
  };
}

} // namespace

void execute_cpu_rotary(std::span<const float> input, std::span<float> output,
                        const CpuRotaryGeometry &g,
                        std::span<const float> frequencies, float magnitude,
                        bool split_half, std::span<const int> positions) {
  execute_raw(
      input, output, g,
      [frequencies](std::size_t pair) { return frequencies[pair]; },
      frequencies.size(), magnitude, split_half, positions);
}

void execute_cpu_rotary(const ModelExecutionTensorBinding &input,
                        const ModelExecutionTensorBinding &output,
                        const CpuRotaryGeometry &g,
                        std::span<const float> frequencies, float magnitude,
                        bool split_half, std::span<const int> positions) {
  execute_typed(
      input, output, g,
      [frequencies](std::size_t pair) { return frequencies[pair]; },
      frequencies.size(), magnitude, split_half, positions);
}

void execute_cpu_power_rotary(std::span<const float> input,
                              std::span<float> output,
                              const CpuRotaryGeometry &g, float theta,
                              float magnitude, bool split_half,
                              std::span<const int> positions,
                              float frequency_divisor) {
  execute_raw(input, output, g, power_frequency(g, theta, frequency_divisor),
              g.rotary_width / 2, magnitude, split_half, positions);
}

void execute_cpu_power_rotary(const ModelExecutionTensorBinding &input,
                              const ModelExecutionTensorBinding &output,
                              const CpuRotaryGeometry &g, float theta,
                              float magnitude, bool split_half,
                              std::span<const int> positions,
                              float frequency_divisor) {
  execute_typed(input, output, g, power_frequency(g, theta, frequency_divisor),
                g.rotary_width / 2, magnitude, split_half, positions);
}

} // namespace vulformer
