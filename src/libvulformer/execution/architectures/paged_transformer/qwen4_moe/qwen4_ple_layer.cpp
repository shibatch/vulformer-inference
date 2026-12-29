#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_ple_layer.hpp"

#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "model_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vulformer {
namespace {

using Binding = ModelExecutionTensorBinding;
using Role = ModelExecutionTensorBindingRole;

Binding input(const Binding &binding) {
  return Binding::input(binding.tensor());
}

void require_matrix(const Binding &binding, Role role, std::int64_t rows,
                    std::int64_t width) {
  validate_cpu_activation_binding(binding, role, ActivationStorageMode::Float32,
                                  std::array{rows, width},
                                  "Invalid Qwen 4 PLE layer binding");
}

} // namespace

PreparedQwen4CpuPleLayer::PreparedQwen4CpuPleLayer(
    std::size_t streams, std::size_t dilation, float epsilon, Binding residual,
    Binding embedding, Qwen4PleParameters parameters, Qwen4PleWorkspace workspace,
    Binding history, Binding output)
    : streams_(streams), residual_(std::move(residual)), output_(std::move(output)),
      workspace_(std::move(workspace)),
      key_projection_(embedding, std::move(parameters.key), std::nullopt, workspace_.key),
      value_projection_(embedding, std::move(parameters.value), std::nullopt, workspace_.value),
      key_norm_(input(workspace_.key), parameters.key_norm, workspace_.key,
                epsilon, streams_, parameters.normalization_kind,
                PreparedCpuFloat32RmsNorm::HeadWeights::PerHead),
      query_norm_(residual_, parameters.query_norm, workspace_.normalized_query,
                  epsilon, streams_, parameters.normalization_kind,
                  PreparedCpuFloat32RmsNorm::HeadWeights::PerHead),
      convolution_norm_(input(workspace_.gated_value), parameters.convolution_norm,
                        workspace_.normalized_value, epsilon, streams_,
                        parameters.normalization_kind,
                        PreparedCpuFloat32RmsNorm::HeadWeights::PerHead),
      convolution_(input(workspace_.normalized_value), parameters.convolution,
                   history, workspace_.convolved, dilation) {
  const auto &value = workspace_.value.tensor().desc().shape;
  const auto width = to_int64_checked(
      checked_mul(static_cast<std::size_t>(value[1]), streams_));
  require_matrix(residual_, Role::Input, value[0], width);
  require_matrix(output_, Role::Output, value[0], width);
  require_matrix(workspace_.value, Role::Output, value[0], value[1]);
  const std::array all_outputs{
      &workspace_.key, &workspace_.value, &workspace_.normalized_query,
      &workspace_.gated_value, &workspace_.normalized_value, &workspace_.convolved,
      &history, &output_};
  for (const auto *binding : {&workspace_.key, &workspace_.normalized_query,
                              &workspace_.gated_value, &workspace_.normalized_value,
                              &workspace_.convolved})
    require_matrix(*binding, Role::Output, value[0], width);
  for (auto current = all_outputs.begin(); current != all_outputs.end(); ++current) {
    for (const auto *source : {&embedding, &residual_})
      if (model_execution_tensor_views_overlap((*current)->tensor(), source->tensor()))
        throw std::invalid_argument("Qwen 4 PLE output overlaps its input");
    for (auto previous = all_outputs.begin(); previous != current; ++previous)
      if (model_execution_tensor_views_overlap((*current)->tensor(), (*previous)->tensor()))
        throw std::invalid_argument("Qwen 4 PLE output overlaps its workspace");
  }
}

void PreparedQwen4CpuPleLayer::execute(std::span<float> prefix_checkpoints) const noexcept {
  const CpuFloat32DensePrimitiveExecutor cpu;
  cpu.execute(key_projection_);
  cpu.execute(value_projection_);
  cpu.execute(key_norm_);
  cpu.execute(query_norm_);
  const auto &shape = workspace_.value.tensor().desc().shape;
  const auto rows = static_cast<std::size_t>(shape[0]);
  const auto hidden = static_cast<std::size_t>(shape[1]);
  const auto scale = std::sqrt(static_cast<float>(hidden));
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t stream = 0; stream < streams_; ++stream) {
      const auto first = (row * streams_ + stream) * hidden;
      float dot = 0.0F;
      for (std::size_t column = 0; column < hidden; ++column) {
        const auto index = first + column;
        dot += load_cpu_activation(workspace_.key, index) *
               load_cpu_activation(workspace_.normalized_query, index);
      }
      const auto scaled = dot / scale;
      const auto gate = scaled == 0.0F
          ? 0.0F : std::copysign(std::sqrt(std::max(std::abs(scaled), 1.0e-6F)), scaled);
      const auto activated = cpu_float32_sigmoid(gate);
      for (std::size_t column = 0; column < hidden; ++column)
        store_cpu_activation(workspace_.gated_value, first + column,
                             activated * load_cpu_activation(workspace_.value,
                                                             row * hidden + column));
    }
  }
  cpu.execute(convolution_norm_);
  convolution_.execute(prefix_checkpoints);
  for (std::size_t index = 0; index < output_.tensor().desc().element_count; ++index) {
    const auto conditioning = load_cpu_activation(workspace_.gated_value, index) +
        cpu_float32_silu(load_cpu_activation(workspace_.convolved, index));
    store_cpu_activation(output_, index, load_cpu_activation(residual_, index) + conditioning);
  }
}

} // namespace vulformer
