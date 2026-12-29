#include "cpu_float32_gemma4_ple.hpp"

#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {
std::int64_t dimension(std::size_t value, const char *message) {
  const auto narrowed = checked::try_narrow<std::int64_t>(value);
  if (!value || !narrowed)
    throw std::runtime_error(message);
  return narrowed.value();
}
std::size_t dense_ple_row_width_bytes(std::size_t ple_width,
                                      std::size_t element_size) {
  const auto bytes = checked::try_multiply(ple_width, element_size);
  if (!bytes)
    throw std::runtime_error("PLE conditioning row width overflow");
  return bytes.value();
}
} // namespace

class PreparedCpuFloat32Gemma4Ple::Impl {
public:
  Impl(std::size_t rows, std::size_t hidden, std::size_t ple, float epsilon,
       ModelExecutionTensorBinding hidden_input,
       ModelExecutionTensorBinding ple_input, std::size_t ple_layer_index,
       std::size_t ple_layer_count, std::size_t ple_row_stride_bytes,
       std::size_t ple_row_width_bytes,
       CpuFloat32Gemma4PleParameters parameters,
       CpuFloat32Gemma4PleWorkspace workspace,
       ModelExecutionTensorBinding output)
      : rows(rows), hidden(hidden), ple(ple), epsilon(epsilon),
        ple_layer_index(ple_layer_index), ple_layer_count(ple_layer_count),
        ple_row_stride_bytes(ple_row_stride_bytes),
        ple_row_width_bytes(ple_row_width_bytes),
        hidden_input(std::move(hidden_input)), ple_input(std::move(ple_input)),
        parameters(std::move(parameters)), workspace(std::move(workspace)),
        output(std::move(output)),
        gate_projection(this->hidden_input, this->parameters.gate_weight,
                        std::nullopt, this->workspace.gate),
        projection(ModelExecutionTensorBinding::input(
                       this->workspace.gated_input.tensor()),
                   this->parameters.projection_weight, std::nullopt,
                   this->workspace.projected),
        post_norm(ModelExecutionTensorBinding::input(
                      this->workspace.projected.tensor()),
                  this->parameters.post_norm_weight, this->workspace.post_norm,
                  epsilon, RmsNormWeightKind::Direct),
        residual(this->hidden_input,
                 ModelExecutionTensorBinding::input(
                     this->workspace.post_norm.tensor()),
                 this->workspace.residual_sum) {
    const auto row_dim = dimension(rows, "PLE rows must be positive");
    const auto hidden_dim =
        dimension(hidden, "PLE hidden width must be positive");
    const auto ple_dim = dimension(ple, "PLE width must be positive");
    if (!std::isfinite(epsilon) || epsilon <= 0.0f)
      throw std::runtime_error("PLE epsilon is invalid");
    this->ple_input.validate();
    const auto mode = activation_storage_mode_from_dtype(
        this->hidden_input.tensor().desc().dtype);
    const auto dtype = activation_tensor_dtype(mode);
    const auto expected =
        ple_layer_count == 1 &&
                this->ple_input.tensor().desc().shape.size() == 2
            ? TensorDesc(dtype, {row_dim, ple_dim})
            : TensorDesc(dtype, {row_dim,
                                 dimension(ple_layer_count, "PLE layer count"),
                                 ple_dim});
    const auto expected_row_width =
        checked::try_multiply(ple, activation_storage_size(mode));
    if (!expected_row_width)
      throw std::runtime_error("PLE conditioning row width overflow");
    const auto expected_row_stride =
        checked::try_multiply(ple_layer_count, expected_row_width.value());
    if (!expected_row_stride)
      throw std::runtime_error("PLE conditioning row stride overflow");
    if (this->ple_input.role() != ModelExecutionTensorBindingRole::Input ||
        this->ple_input.tensor().desc() != expected || ple_layer_count == 0 ||
        ple_layer_index >= ple_layer_count ||
        ple_row_width_bytes != expected_row_width.value() ||
        ple_row_stride_bytes != expected_row_stride.value() ||
        this->ple_input.tensor().place() != Place::local_cpu() ||
        this->ple_input.tensor().memory_kind() !=
            TensorMemoryKind::HostPageable ||
        !this->ple_input.tensor().storage()->is_host_visible())
      throw std::runtime_error("PLE conditioning input is invalid");
    const auto layer_offset =
        checked::try_multiply(ple_layer_index, ple_row_width_bytes);
    if (!layer_offset)
      throw std::runtime_error("PLE conditioning layer offset overflow");
    const auto last_row_offset =
        checked::try_multiply(rows - 1, ple_row_stride_bytes);
    if (!last_row_offset)
      throw std::runtime_error("PLE conditioning row offset overflow");
    const auto row_and_layer =
        checked::try_add(last_row_offset.value(), layer_offset.value());
    const auto addressed_end =
        row_and_layer
            ? checked::try_add(row_and_layer.value(), ple_row_width_bytes)
            : checked::Result<std::size_t>::failure();
    if (!addressed_end || addressed_end.value() >
                              this->ple_input.tensor().accessible_size_bytes())
      throw std::runtime_error("PLE conditioning addressed range is invalid");
    validate_cpu_activation_binding(this->parameters.layer_scalar,
                                    ModelExecutionTensorBindingRole::Parameter,
                                    ActivationStorageMode::Float32,
                                    std::array<std::int64_t, 1>{1},
                                    "PLE layer scalar is invalid");
    if (!std::isfinite(load_cpu_activation(this->parameters.layer_scalar, 0)))
      throw std::runtime_error("PLE layer scalar must be finite");
    validate_cpu_activation_binding(
        this->workspace.activated_gate, ModelExecutionTensorBindingRole::Output,
        mode, std::array<std::int64_t, 2>{row_dim, ple_dim},
        "PLE activation workspace is invalid");
    for (const auto *binding : {&this->workspace.gated_input})
      validate_cpu_activation_binding(
          *binding, ModelExecutionTensorBindingRole::Output, mode,
          std::array<std::int64_t, 2>{row_dim, ple_dim},
          "PLE gated workspace is invalid");
    validate_cpu_activation_binding(
        this->workspace.residual_sum, ModelExecutionTensorBindingRole::Output,
        mode, std::array<std::int64_t, 2>{row_dim, hidden_dim},
        "PLE residual workspace is invalid");
    validate_cpu_activation_binding(
        this->output, ModelExecutionTensorBindingRole::Output, mode,
        std::array<std::int64_t, 2>{row_dim, hidden_dim},
        "PLE output is invalid");
    const std::vector<const ModelExecutionTensorBinding *> all{
        &this->hidden_input,
        &this->ple_input,
        &this->parameters.gate_weight,
        &this->parameters.projection_weight,
        &this->parameters.post_norm_weight,
        &this->parameters.layer_scalar,
        &this->workspace.gate,
        &this->workspace.activated_gate,
        &this->workspace.gated_input,
        &this->workspace.projected,
        &this->workspace.post_norm,
        &this->workspace.residual_sum,
        &this->output};
    for (std::size_t index = 0; index < all.size(); ++index)
      for (std::size_t other = index + 1; other < all.size(); ++other)
        if (model_execution_tensor_views_overlap(all[index]->tensor(),
                                                 all[other]->tensor()))
          throw std::runtime_error("PLE tensor views overlap");
  }

  std::size_t rows, hidden, ple;
  float epsilon;
  std::size_t ple_layer_index, ple_layer_count, ple_row_stride_bytes,
      ple_row_width_bytes;
  ModelExecutionTensorBinding hidden_input, ple_input;
  CpuFloat32Gemma4PleParameters parameters;
  CpuFloat32Gemma4PleWorkspace workspace;
  ModelExecutionTensorBinding output;
  PreparedCpuFloat32LinearProjection gate_projection, projection;
  PreparedCpuFloat32RmsNorm post_norm;
  PreparedCpuFloat32ResidualAdd residual;
};

PreparedCpuFloat32Gemma4Ple::PreparedCpuFloat32Gemma4Ple(
    std::size_t packed_rows, std::size_t hidden_width, std::size_t ple_width,
    float epsilon, ModelExecutionTensorBinding hidden_input,
    ModelExecutionTensorBinding ple_input,
    CpuFloat32Gemma4PleParameters parameters,
    CpuFloat32Gemma4PleWorkspace workspace, ModelExecutionTensorBinding output)
    : PreparedCpuFloat32Gemma4Ple(
          packed_rows, hidden_width, ple_width, epsilon,
          std::move(hidden_input), std::move(ple_input), 0, 1,
          dense_ple_row_width_bytes(ple_width, sizeof(float)),
          dense_ple_row_width_bytes(ple_width, sizeof(float)),
          std::move(parameters), std::move(workspace), std::move(output)) {}
PreparedCpuFloat32Gemma4Ple::PreparedCpuFloat32Gemma4Ple(
    std::size_t packed_rows, std::size_t hidden_width, std::size_t ple_width,
    float epsilon, ModelExecutionTensorBinding hidden_input,
    ModelExecutionTensorBinding ple_parent, std::size_t layer_index,
    std::size_t layer_count, std::size_t row_stride_bytes,
    std::size_t row_width_bytes, CpuFloat32Gemma4PleParameters parameters,
    CpuFloat32Gemma4PleWorkspace workspace, ModelExecutionTensorBinding output)
    : impl_(std::make_unique<Impl>(
          packed_rows, hidden_width, ple_width, epsilon,
          std::move(hidden_input), std::move(ple_parent), layer_index,
          layer_count, row_stride_bytes, row_width_bytes, std::move(parameters),
          std::move(workspace), std::move(output))) {}
PreparedCpuFloat32Gemma4Ple::~PreparedCpuFloat32Gemma4Ple() = default;
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4Ple::hidden_input() const noexcept {
  return impl_->hidden_input;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4Ple::ple_input() const noexcept {
  return impl_->ple_input;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4Ple::output() const noexcept {
  return impl_->output;
}
std::size_t PreparedCpuFloat32Gemma4Ple::packed_rows() const noexcept {
  return impl_->rows;
}
std::size_t PreparedCpuFloat32Gemma4Ple::hidden_width() const noexcept {
  return impl_->hidden;
}
std::size_t PreparedCpuFloat32Gemma4Ple::ple_width() const noexcept {
  return impl_->ple;
}
std::size_t PreparedCpuFloat32Gemma4Ple::ple_layer_index() const noexcept {
  return impl_->ple_layer_index;
}
std::size_t PreparedCpuFloat32Gemma4Ple::ple_layer_count() const noexcept {
  return impl_->ple_layer_count;
}
std::size_t PreparedCpuFloat32Gemma4Ple::ple_row_stride_bytes() const noexcept {
  return impl_->ple_row_stride_bytes;
}
std::size_t PreparedCpuFloat32Gemma4Ple::ple_row_width_bytes() const noexcept {
  return impl_->ple_row_width_bytes;
}
float PreparedCpuFloat32Gemma4Ple::epsilon() const noexcept {
  return impl_->epsilon;
}
const CpuFloat32Gemma4PleParameters &
PreparedCpuFloat32Gemma4Ple::parameters() const noexcept {
  return impl_->parameters;
}
const CpuFloat32Gemma4PleWorkspace &
PreparedCpuFloat32Gemma4Ple::workspace() const noexcept {
  return impl_->workspace;
}
void CpuFloat32Gemma4PleExecutor::execute(
    const PreparedCpuFloat32Gemma4Ple &prepared) const noexcept {
  auto &state = *prepared.impl_;
  CpuFloat32DensePrimitiveExecutor dense;
  dense.execute(state.gate_projection);
  const auto conditioning_row_elements = state.ple_layer_count * state.ple;
  for (std::size_t row = 0; row < state.rows; ++row) {
    for (std::size_t column = 0; column < state.ple; ++column) {
      const auto index = row * state.ple + column;
      const float x = load_cpu_activation(state.workspace.gate, index);
      const float activated =
          0.5f * x *
          (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
      store_cpu_activation(state.workspace.activated_gate, index, activated);
      store_cpu_activation(
          state.workspace.gated_input, index,
          activated * load_cpu_activation(
                          state.ple_input,
                          row * conditioning_row_elements +
                              state.ple_layer_index * state.ple + column));
    }
  }
  dense.execute(state.projection);
  dense.execute(state.post_norm);
  const float scalar = load_cpu_activation(state.parameters.layer_scalar, 0);
  const auto count = state.rows * state.hidden;
  if (state.output.tensor().desc().dtype == TensorDType::Float32) {
    dense.execute(state.residual);
    for (std::size_t index = 0; index < count; ++index)
      store_cpu_activation(
          state.output, index,
          load_cpu_activation(state.workspace.residual_sum, index) * scalar);
  } else {
    for (std::size_t index = 0; index < count; ++index)
      store_cpu_activation_scaled_sum(state.output, index, state.hidden_input,
                                      index, state.workspace.post_norm, index,
                                      scalar);
  }
}

} // namespace vulformer
