#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_cpu_indexer.hpp"

#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_rotary.hpp"
#include "model_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vulformer {
namespace {

using Binding = ModelExecutionTensorBinding;

void normalize(std::span<float> values, const Binding &weight, float epsilon,
               RmsNormWeightKind kind) {
  float squares = 0.0F;
  for (const auto value : values)
    squares += value * value;
  const auto inverse = 1.0F / std::sqrt(squares / static_cast<float>(values.size()) + epsilon);
  for (std::size_t column = 0; column < values.size(); ++column) {
    const auto gamma = load_cpu_activation(weight, column);
    values[column] = (values[column] * inverse) *
                     (kind == RmsNormWeightKind::OnePlusWeight ? 1.0F + gamma : gamma);
  }
}

} // namespace

PreparedQwen4CpuIndexer::PreparedQwen4CpuIndexer(
    Qwen4IndexerParameters parameters, float epsilon, Binding input, Binding projected,
    std::optional<Binding> projected_key)
    : parameters_(std::move(parameters)), projected_(std::move(projected)),
      projected_key_(std::move(projected_key)), epsilon_(epsilon),
      query_width_(checked_mul(parameters_.query_heads, parameters_.head_width)),
      selection_(parameters_.query_heads, parameters_.head_width,
                 parameters_.group_size, parameters_.token_budget),
      project_(input, parameters_.query_projection, std::nullopt, projected_) {
  if (parameters_.key_projection.has_value() != projected_key_.has_value())
    throw std::invalid_argument("Qwen 4 indexer is missing its separate key projection");
  const auto width = to_int64_checked(projected_key_ ? query_width_ :
                                        checked_add(query_width_, parameters_.head_width));
  const auto rows = projected_.tensor().desc().shape.at(0);
  validate_cpu_activation_binding(
      projected_, ModelExecutionTensorBindingRole::Output, ActivationStorageMode::Float32,
      std::array{rows, width}, "Invalid Qwen 4 indexer projection");
  if (projected_key_) {
    validate_cpu_activation_binding(
        *projected_key_, ModelExecutionTensorBindingRole::Output, ActivationStorageMode::Float32,
        std::array{rows, to_int64_checked(parameters_.head_width)}, "Invalid Qwen 4 indexer key projection");
    if (model_execution_tensor_views_overlap(projected_.tensor(), projected_key_->tensor()))
      throw std::invalid_argument("Qwen 4 indexer projection outputs overlap");
    project_key_.emplace(std::move(input), *parameters_.key_projection, std::nullopt, *projected_key_);
  }
  for (const auto *weight : {&parameters_.query_norm, &parameters_.key_norm})
    validate_cpu_activation_binding(
        *weight, ModelExecutionTensorBindingRole::Parameter, ActivationStorageMode::Float32,
        std::array{to_int64_checked(parameters_.head_width)}, "Invalid Qwen 4 indexer norm");
  if (!std::isfinite(epsilon_) || epsilon_ <= 0.0F)
    throw std::invalid_argument("Invalid Qwen 4 indexer epsilon");
}

std::size_t PreparedQwen4CpuIndexer::selection_stride() const {
  return selection_.capacity();
}

std::size_t PreparedQwen4CpuIndexer::selected_count(std::size_t visible) const noexcept {
  return selection_.selected_count(visible);
}

std::size_t PreparedQwen4CpuIndexer::scratch_count(std::size_t visible) const noexcept {
  return selection_.scratch_count(visible);
}

void PreparedQwen4CpuIndexer::execute(
    std::size_t first_position, std::span<const float> frequencies, bool split_half,
    Qwen4CpuIndexerBuffers buffers) const {
  const auto rows = static_cast<std::size_t>(projected_.tensor().desc().shape[0]);
  const auto width = parameters_.head_width;
  const auto group = parameters_.group_size;
  const auto group_divisor = static_cast<float>(group);
  const auto stride = selection_stride();
  const auto end = checked_add(first_position, rows);
  if (frequencies.size() > width / 2 || buffers.tail_sum.size() != width ||
      buffers.pooled_keys.size() % width != 0 || buffers.pooled_keys.size() / width < end / group ||
      buffers.query.size() != query_width_ || buffers.candidates.size() < scratch_count(end) ||
      buffers.selected.size() != checked_mul(rows, stride) ||
      (!buffers.tail_checkpoints.empty() &&
       buffers.tail_checkpoints.size() != checked_mul(rows - 1, width)))
    throw std::invalid_argument("Invalid Qwen 4 indexer buffer extents");
  CpuFloat32DensePrimitiveExecutor{}.execute(project_);
  if (project_key_)
    CpuFloat32DensePrimitiveExecutor{}.execute(*project_key_);
  const auto projection_width = projected_key_ ? query_width_ : query_width_ + width;
  const auto &key_projection = projected_key_ ? *projected_key_ : projected_;
  const auto key_stride = projected_key_ ? width : projection_width;
  const auto key_offset = projected_key_ ? 0 : query_width_;
  for (std::size_t row = 0; row < rows; ++row) {
    const auto position = first_position + row;
    const auto first = row * projection_width;
    load_cpu_activation_range(projected_, first, buffers.query);
    for (std::size_t head = 0; head < parameters_.query_heads; ++head)
      normalize(buffers.query.subspan(head * width, width), parameters_.query_norm,
                epsilon_, parameters_.normalization_kind);
    execute_cpu_rotary(buffers.query, buffers.query,
                       {1, parameters_.query_heads, width, frequencies.size() * 2, position},
                       frequencies, 1.0F, split_half);

    if (position % group == 0)
      std::ranges::fill(buffers.tail_sum, 0.0F);
    const auto key_begin = row * key_stride + key_offset;
    for (std::size_t column = 0; column < width; ++column)
      buffers.tail_sum[column] += load_cpu_activation(key_projection, key_begin + column);
    if ((position + 1) % group == 0) {
      const auto group_index = position / group;
      auto key = buffers.pooled_keys.subspan(group_index * width, width);
      for (std::size_t column = 0; column < width; ++column)
        key[column] = buffers.tail_sum[column] / group_divisor;
      normalize(key, parameters_.key_norm, epsilon_, parameters_.normalization_kind);
      execute_cpu_rotary(key, key, {1, 1, width, frequencies.size() * 2, group_index * group},
                         frequencies, 1.0F, split_half);
    }
    if (!buffers.tail_checkpoints.empty() && row + 1 < rows)
      std::ranges::copy(buffers.tail_sum, buffers.tail_checkpoints.begin() + row * width);
    const auto visible = position + 1;
    selection_.select(visible, buffers.query, buffers.pooled_keys, buffers.candidates,
                       buffers.selected.subspan(row * stride, selected_count(visible)));
  }
}

} // namespace vulformer
