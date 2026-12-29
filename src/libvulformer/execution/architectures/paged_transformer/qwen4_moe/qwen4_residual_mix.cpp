#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_residual_mix.hpp"

#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "model_utils.hpp"

#include <array>
#include <stdexcept>

namespace vulformer {
namespace {

using Binding = ModelExecutionTensorBinding;
using Role = ModelExecutionTensorBindingRole;

void validate(const Binding &binding, Role role, std::int64_t rows,
              std::int64_t width) {
  validate_cpu_activation_binding(binding, role, ActivationStorageMode::Float32,
                                  std::array{rows, width},
                                  "Invalid Qwen 4 residual mix binding");
}

bool overlaps(const Binding &left, const Binding &right) {
  return model_execution_tensor_views_overlap(left.tensor(), right.tensor());
}

void validate_scratch(const Binding &residual,
                      const Qwen4ResidualMixWorkspace &workspace,
                      const Binding &result) {
  const auto *injection = workspace.injection ? &*workspace.injection : nullptr;
  const std::array outputs{&workspace.normalized, &workspace.low_rank,
                           &workspace.mix_gates, injection, &result};
  for (std::size_t index = 0; index < outputs.size(); ++index) {
    const auto *output = outputs[index];
    if (!output)
      continue;
    if (overlaps(residual, *output))
      throw std::invalid_argument("Qwen 4 mix overwrites its residual input");
    for (std::size_t other = 0; other < index; ++other)
      if (outputs[other] && overlaps(*output, *outputs[other]))
        throw std::invalid_argument("Qwen 4 mix outputs overlap");
  }
}

std::int64_t residual_width(std::int64_t width, std::size_t streams) {
  if (width <= 0 || streams == 0)
    throw std::invalid_argument("Invalid Qwen 4 residual stream geometry");
  return to_int64_checked(checked_mul(static_cast<std::size_t>(width), streams));
}

} // namespace

PreparedQwen4CpuResidualMix::PreparedQwen4CpuResidualMix(
    std::size_t streams, float epsilon, Binding residual,
    Qwen4ResidualMixParameters parameters, Qwen4ResidualMixWorkspace workspace,
    Binding mixed)
    : streams_(streams), workspace_(std::move(workspace)), mixed_(std::move(mixed)),
      normalize_(residual, parameters.normalization, workspace_.normalized,
                 epsilon, streams_, parameters.normalization_kind,
                 PreparedCpuFloat32RmsNorm::HeadWeights::PerHead),
      down_(Binding::input(workspace_.normalized.tensor()),
            std::move(parameters.down), std::nullopt, workspace_.low_rank),
      up_(Binding::input(workspace_.low_rank.tensor()), std::move(parameters.up),
          std::nullopt, workspace_.mix_gates) {
  const auto &shape = mixed_.tensor().desc().shape;
  if (shape.size() != 2 || parameters.injection.has_value() != workspace_.injection.has_value())
    throw std::invalid_argument("Invalid Qwen 4 residual mix geometry");
  const auto rows = shape[0];
  const auto width = residual_width(shape[1], streams_);
  const auto rank = workspace_.low_rank.tensor().desc().shape.at(1);
  validate(residual, Role::Input, rows, width);
  validate(workspace_.normalized, Role::Output, rows, width);
  validate(workspace_.low_rank, Role::Output, rows, rank);
  validate(workspace_.mix_gates, Role::Output, rows, width);
  validate(mixed_, Role::Output, rows, shape[1]);
  if (workspace_.injection) {
    validate(*workspace_.injection, Role::Output, rows, to_int64_checked(streams_));
    inject_.emplace(Binding::input(workspace_.normalized.tensor()),
                    std::move(*parameters.injection), std::nullopt,
                    *workspace_.injection);
  }
  validate_scratch(residual, workspace_, mixed_);
}

void PreparedQwen4CpuResidualMix::execute() const noexcept {
  const CpuFloat32DensePrimitiveExecutor cpu;
  const auto stream_divisor = static_cast<float>(streams_);
  cpu.execute(normalize_);
  cpu.execute(down_);
  for (std::size_t index = 0; index < workspace_.low_rank.tensor().desc().element_count; ++index) {
    const auto value = load_cpu_activation(workspace_.low_rank, index);
    store_cpu_activation(workspace_.low_rank, index, cpu_float32_silu(value / stream_divisor));
  }
  cpu.execute(up_);
  const auto hidden = static_cast<std::size_t>(mixed_.tensor().desc().shape[1]);
  const auto rows = static_cast<std::size_t>(mixed_.tensor().desc().shape[0]);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < hidden; ++column) {
      float sum = 0.0F;
      for (std::size_t stream = 0; stream < streams_; ++stream) {
        const auto index = (row * streams_ + stream) * hidden + column;
        sum += load_cpu_activation(workspace_.normalized, index) *
               cpu_float32_sigmoid(load_cpu_activation(workspace_.mix_gates, index));
      }
      store_cpu_activation(mixed_, row * hidden + column, sum / stream_divisor);
    }
  }
  if (inject_) {
    cpu.execute(*inject_);
    for (std::size_t index = 0; index < rows * streams_; ++index) {
      const auto value = load_cpu_activation(*workspace_.injection, index);
      store_cpu_activation(*workspace_.injection, index,
                           2.0F * cpu_float32_sigmoid(value / stream_divisor));
    }
  }
}

void apply_qwen4_cpu_residual_injection(
    std::size_t streams, const Binding &residual, const Binding &block_output,
    const Binding &injection, const Binding &result) {
  const auto &shape = block_output.tensor().desc().shape;
  if (shape.size() != 2)
    throw std::invalid_argument("Invalid Qwen 4 block output rank");
  const auto width = residual_width(shape[1], streams);
  validate(residual, Role::Input, shape[0], width);
  validate(block_output, Role::Input, shape[0], shape[1]);
  validate(injection, Role::Input, shape[0], to_int64_checked(streams));
  validate(result, Role::Output, shape[0], width);
  if (overlaps(result, block_output) || overlaps(result, injection) ||
      (overlaps(result, residual) &&
       !same_model_execution_tensor_view(result.tensor(), residual.tensor())))
    throw std::invalid_argument("Qwen 4 injection output overlaps an operand");

  const auto hidden = static_cast<std::size_t>(shape[1]);
  const auto rows = static_cast<std::size_t>(shape[0]);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t stream = 0; stream < streams; ++stream) {
      const auto gate = load_cpu_activation(injection, row * streams + stream);
      const auto first = (row * streams + stream) * hidden;
      for (std::size_t column = 0; column < hidden; ++column) {
        const auto index = first + column;
        store_cpu_activation(
            result, index,
            load_cpu_activation(residual, index) +
                gate * load_cpu_activation(block_output, row * hidden + column));
      }
    }
  }
}

} // namespace vulformer
