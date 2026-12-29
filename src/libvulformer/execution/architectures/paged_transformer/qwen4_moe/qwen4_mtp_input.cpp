#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_mtp_input.hpp"

#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "model_utils.hpp"

#include <array>
#include <stdexcept>

namespace vulformer {
namespace {

using Binding = ModelExecutionTensorBinding;
using Role = ModelExecutionTensorBindingRole;

Binding stream_rows(const Binding &binding, std::size_t streams, Role role) {
  const auto &tensor = binding.tensor();
  const auto &shape = tensor.desc().shape;
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 || streams == 0 ||
      static_cast<std::size_t>(shape[1]) % streams != 0)
    throw std::invalid_argument("Invalid Qwen 4 MTP residual stream shape");
  validate_cpu_activation_binding(binding, Role::Output, ActivationStorageMode::Float32,
                                  shape, "Invalid Qwen 4 MTP residual workspace");
  const auto count = checked_mul(static_cast<std::size_t>(shape[0]), streams);
  const auto width = static_cast<std::size_t>(shape[1]) / streams;
  const auto view = TensorDesc::f32({to_int64_checked(count), to_int64_checked(width)});
  auto handle = TensorHandle(view, tensor.storage(), tensor.offset_bytes(), view.byte_size);
  return role == Role::Input ? Binding::input(std::move(handle))
                             : Binding::output(std::move(handle));
}

} // namespace

PreparedQwen4CpuMtpInput::PreparedQwen4CpuMtpInput(
    std::size_t streams, float epsilon, Binding token, Binding residual,
    Qwen4MtpInputParameters parameters, Qwen4MtpInputWorkspace workspace, Binding output)
    : streams_(streams), workspace_(std::move(workspace)), output_(std::move(output)),
      token_norm_(token, parameters.token_norm, workspace_.normalized_token,
                  epsilon, parameters.normalization_kind),
      residual_norm_(residual, parameters.residual_norm, workspace_.normalized_residual,
                     epsilon, parameters.normalization_kind) {
  const auto &token_shape = token.tensor().desc().shape;
  const auto width = checked_mul(static_cast<std::size_t>(token_shape[1]), streams_);
  const std::array shape{token_shape[0], to_int64_checked(width)};
  validate_cpu_activation_binding(token, Role::Input, ActivationStorageMode::Float32,
                                  token_shape, "Invalid Qwen 4 MTP token input");
  validate_cpu_activation_binding(residual, Role::Input, ActivationStorageMode::Float32,
                                  shape, "Invalid Qwen 4 MTP hidden input");
  validate_cpu_activation_binding(output_, Role::Output, ActivationStorageMode::Float32,
                                  shape, "Invalid Qwen 4 MTP input output");
  if (auto *split = std::get_if<Qwen4SplitMtpProjection>(&parameters.projection)) {
    if (!workspace_.projected_token || !workspace_.projected_residual || workspace_.joined_input)
      throw std::invalid_argument("Missing Qwen 4 MTP split projection workspace");
    validate_cpu_activation_binding(*workspace_.projected_token, Role::Output,
                                    ActivationStorageMode::Float32, token_shape,
                                    "Invalid Qwen 4 MTP token projection");
    validate_cpu_activation_binding(*workspace_.projected_residual, Role::Output,
                                    ActivationStorageMode::Float32, shape,
                                    "Invalid Qwen 4 MTP hidden projection");
    token_projection_.emplace(Binding::input(workspace_.normalized_token.tensor()),
                              std::move(split->token), std::nullopt, *workspace_.projected_token);
    residual_projection_.emplace(
        stream_rows(workspace_.normalized_residual, streams_, Role::Input),
        std::move(split->residual), std::nullopt,
        stream_rows(*workspace_.projected_residual, streams_, Role::Output));
  } else {
    if (!workspace_.joined_input || workspace_.projected_token || workspace_.projected_residual)
      throw std::invalid_argument("Missing Qwen 4 MTP joined projection workspace");
    validate_cpu_activation_binding(
        *workspace_.joined_input, Role::Output, ActivationStorageMode::Float32,
        std::array{shape[0], to_int64_checked(checked_mul(std::size_t{2}, width))},
        "Invalid Qwen 4 MTP joined input");
    joined_projection_.emplace(
        stream_rows(*workspace_.joined_input, streams_, Role::Input),
        std::move(std::get<TransformerWeightParameter>(parameters.projection)), std::nullopt,
        stream_rows(output_, streams_, Role::Output));
  }
  const std::array outputs{&workspace_.normalized_token, &workspace_.normalized_residual,
                           workspace_.projected_token ? &*workspace_.projected_token : nullptr,
                           workspace_.projected_residual ? &*workspace_.projected_residual : nullptr,
                           workspace_.joined_input ? &*workspace_.joined_input : nullptr,
                           &output_};
  for (auto current = outputs.begin(); current != outputs.end(); ++current) {
    if (!*current)
      continue;
    for (const auto *binding : {&token, &residual})
      if (model_execution_tensor_views_overlap((*current)->tensor(), binding->tensor()))
        throw std::invalid_argument("Qwen 4 MTP output overlaps its input");
    for (auto previous = outputs.begin(); previous != current; ++previous)
      if (*previous && model_execution_tensor_views_overlap((*current)->tensor(), (*previous)->tensor()))
        throw std::invalid_argument("Qwen 4 MTP workspace ranges overlap");
  }
}

void PreparedQwen4CpuMtpInput::execute() const noexcept {
  const CpuFloat32DensePrimitiveExecutor cpu;
  cpu.execute(token_norm_);
  cpu.execute(residual_norm_);
  const auto &shape = workspace_.normalized_token.tensor().desc().shape;
  const auto rows = static_cast<std::size_t>(shape[0]);
  const auto width = static_cast<std::size_t>(shape[1]);
  if (joined_projection_) {
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t stream = 0; stream < streams_; ++stream)
        for (std::size_t column = 0; column < width; ++column) {
          const auto index = (row * streams_ + stream) * width;
          store_cpu_activation(*workspace_.joined_input, 2 * index + column,
              load_cpu_activation(workspace_.normalized_token, row * width + column));
          store_cpu_activation(*workspace_.joined_input, 2 * index + width + column,
              load_cpu_activation(workspace_.normalized_residual, index + column));
        }
    cpu.execute(*joined_projection_);
    return;
  }
  cpu.execute(*token_projection_);
  cpu.execute(*residual_projection_);
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t stream = 0; stream < streams_; ++stream)
      for (std::size_t column = 0; column < width; ++column) {
        const auto index = (row * streams_ + stream) * width + column;
        store_cpu_activation(
            output_, index,
            load_cpu_activation(*workspace_.projected_token, row * width + column) +
                load_cpu_activation(*workspace_.projected_residual, index));
      }
}

} // namespace vulformer
