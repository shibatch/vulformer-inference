#include "execution/architectures/paged_transformer/common/cpu_float32_dense_ffn.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {

std::size_t checked_mul(std::size_t left, std::size_t right,
                        const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::runtime_error(message);
  return result.value();
}

int64_t dimension(std::size_t value, const char *message) {
  const auto result = checked::try_narrow<std::int64_t>(value);
  if (value == 0 || !result)
    throw std::runtime_error(message);
  return result.value();
}

bool overlaps(const TensorHandle &left, const TensorHandle &right) noexcept {
  if (left.storage() != right.storage())
    return false;
  const auto left_begin = left.offset_bytes();
  const auto right_begin = right.offset_bytes();
  return left_begin < right_begin + right.desc().byte_size &&
         right_begin < left_begin + left.desc().byte_size;
}

const float *read(const ModelExecutionTensorBinding &binding) noexcept {
  const auto &storage = std::as_const(*binding.tensor().storage());
  return reinterpret_cast<const float *>(storage.host_ptr() +
                                         binding.tensor().offset_bytes());
}

float *write(const ModelExecutionTensorBinding &binding) noexcept {
  return reinterpret_cast<float *>(binding.tensor().storage()->host_ptr() +
                                   binding.tensor().offset_bytes());
}

void require_output(const ModelExecutionTensorBinding &binding,
                    ActivationStorageMode mode,
                    std::vector<std::int64_t> shape) {
  validate_cpu_activation_binding(binding,
                                  ModelExecutionTensorBindingRole::Output, mode,
                                  shape, "FFN workspace is invalid");
}

} // namespace

CpuFloat32DenseFfnConfig::CpuFloat32DenseFfnConfig(
    std::size_t packed_rows, std::size_t hidden_width,
    std::size_t intermediate_width, float epsilon,
    CpuFloat32DenseFfnActivation activation)
    : packed_rows_(packed_rows), hidden_width_(hidden_width),
      intermediate_width_(intermediate_width), epsilon_(epsilon),
      activation_(activation) {
  dimension(packed_rows_, "FFN packed rows must be positive");
  dimension(hidden_width_, "FFN hidden width must be positive");
  dimension(intermediate_width_, "FFN intermediate width must be positive");
  checked_mul(packed_rows_, hidden_width_, "FFN hidden size overflow");
  checked_mul(packed_rows_, intermediate_width_,
              "FFN intermediate size overflow");
  checked_mul(hidden_width_, intermediate_width_, "FFN weight size overflow");
  if (!std::isfinite(epsilon_) || epsilon_ <= 0.0f)
    throw std::runtime_error("FFN RMSNorm epsilon must be finite and positive");
  if (activation_ != CpuFloat32DenseFfnActivation::GeluPytorchTanh)
    throw std::runtime_error("FFN activation is unsupported");
}

std::size_t CpuFloat32DenseFfnConfig::packed_rows() const noexcept {
  return packed_rows_;
}
std::size_t CpuFloat32DenseFfnConfig::hidden_width() const noexcept {
  return hidden_width_;
}
std::size_t CpuFloat32DenseFfnConfig::intermediate_width() const noexcept {
  return intermediate_width_;
}
float CpuFloat32DenseFfnConfig::epsilon() const noexcept { return epsilon_; }

class PreparedCpuFloat32DenseFfn::Impl {
public:
  Impl(CpuFloat32DenseFfnConfig config, ModelExecutionTensorBinding input,
       CpuFloat32DenseFfnParameters parameters,
       CpuFloat32DenseFfnWorkspace workspace,
       ModelExecutionTensorBinding output)
      : config(std::move(config)), input(std::move(input)),
        parameters(std::move(parameters)), workspace(std::move(workspace)),
        output(std::move(output)),
        pre_norm(this->input, this->parameters.pre_norm_weight,
                 this->workspace.pre_norm, this->config.epsilon(),
                 RmsNormWeightKind::Direct),
        gate_projection(prepare_transformer_cpu_gemm(
            this->parameters.gate_weight, this->parameters.gate_bias,
            "dense FFN gate")),
        up_projection(prepare_transformer_cpu_gemm(this->parameters.up_weight,
                                                   this->parameters.up_bias,
                                                   "dense FFN up")),
        down_projection(prepare_transformer_cpu_gemm(
            this->parameters.down_weight, this->parameters.down_bias,
            "dense FFN down")),
        post_norm(
            ModelExecutionTensorBinding::input(this->workspace.down.tensor()),
            this->parameters.post_norm_weight, this->workspace.post_norm,
            this->config.epsilon(), RmsNormWeightKind::Direct),
        residual(this->input,
                 ModelExecutionTensorBinding::input(
                     this->workspace.post_norm.tensor()),
                 this->output) {
    const auto rows = dimension(this->config.packed_rows(), "FFN row overflow");
    const auto hidden =
        dimension(this->config.hidden_width(), "FFN hidden width overflow");
    const auto intermediate = dimension(this->config.intermediate_width(),
                                        "FFN intermediate width overflow");
    const auto mode =
        activation_storage_mode_from_dtype(this->input.tensor().desc().dtype);
    const std::vector<std::int64_t> hidden_shape{rows, hidden};
    validate_cpu_activation_binding(this->input,
                                    ModelExecutionTensorBindingRole::Input,
                                    mode, hidden_shape, "FFN input is invalid");
    validate_cpu_activation_binding(
        this->output, ModelExecutionTensorBindingRole::Output, mode,
        hidden_shape, "FFN output is invalid");
    require_output(this->workspace.pre_norm, mode, {rows, hidden});
    require_output(this->workspace.gate, mode, {rows, intermediate});
    require_output(this->workspace.up, mode, {rows, intermediate});
    require_output(this->workspace.activated_gate, mode, {rows, intermediate});
    require_output(this->workspace.gated_product, mode, {rows, intermediate});
    require_output(this->workspace.down, mode, {rows, hidden});
    require_output(this->workspace.post_norm, mode, {rows, hidden});

    if (this->parameters.gate_weight.logical_k() !=
            this->config.hidden_width() ||
        this->parameters.gate_weight.logical_n() !=
            this->config.intermediate_width() ||
        this->parameters.up_weight.logical_k() != this->config.hidden_width() ||
        this->parameters.up_weight.logical_n() !=
            this->config.intermediate_width() ||
        this->parameters.down_weight.logical_k() !=
            this->config.intermediate_width() ||
        this->parameters.down_weight.logical_n() != this->config.hidden_width())
      throw std::runtime_error("FFN physical weight geometry is invalid");
    std::vector<const ModelExecutionTensorBinding *> parameters_list{
        &this->parameters.pre_norm_weight, &this->parameters.post_norm_weight};
    if (this->parameters.output_scalar) {
      this->parameters.output_scalar->validate();
      if (this->parameters.output_scalar->role() !=
              ModelExecutionTensorBindingRole::Parameter ||
          this->parameters.output_scalar->tensor().desc() !=
              TensorDesc::f32({1}))
        throw std::runtime_error("FFN output scalar is invalid");
      const auto scalar = read(*this->parameters.output_scalar)[0];
      if (!std::isfinite(scalar))
        throw std::runtime_error("FFN output scalar is not finite");
      parameters_list.push_back(&*this->parameters.output_scalar);
    }
    for (const auto *weight :
         {&this->parameters.gate_weight, &this->parameters.up_weight,
          &this->parameters.down_weight})
      if (const auto *binding = weight->float32_binding_if())
        parameters_list.push_back(binding);
    for (const auto *bias :
         {&this->parameters.gate_bias, &this->parameters.up_bias,
          &this->parameters.down_bias})
      if (*bias)
        parameters_list.push_back(&bias->value());
    const std::vector<const ModelExecutionTensorBinding *> workspaces{
        &this->workspace.pre_norm,
        &this->workspace.gate,
        &this->workspace.up,
        &this->workspace.activated_gate,
        &this->workspace.gated_product,
        &this->workspace.down,
        &this->workspace.post_norm};
    if (overlaps(this->input.tensor(), this->output.tensor()))
      throw std::runtime_error("FFN input overlaps output");
    for (const auto *parameter : parameters_list) {
      parameter->validate();
      if (parameter->role() != ModelExecutionTensorBindingRole::Parameter)
        throw std::runtime_error("FFN parameter has the wrong role");
      if (overlaps(parameter->tensor(), this->output.tensor()))
        throw std::runtime_error("FFN parameter overlaps output");
    }
    for (std::size_t index = 0; index < workspaces.size(); ++index) {
      if (overlaps(workspaces[index]->tensor(), this->input.tensor()) ||
          overlaps(workspaces[index]->tensor(), this->output.tensor()))
        throw std::runtime_error("FFN workspace overlaps input or output");
      for (const auto *parameter : parameters_list)
        if (overlaps(workspaces[index]->tensor(), parameter->tensor()))
          throw std::runtime_error("FFN workspace overlaps parameter");
      for (std::size_t other = index + 1; other < workspaces.size(); ++other)
        if (overlaps(workspaces[index]->tensor(), workspaces[other]->tensor()))
          throw std::runtime_error("FFN workspaces overlap");
    }
  }

  CpuFloat32DenseFfnConfig config;
  ModelExecutionTensorBinding input;
  CpuFloat32DenseFfnParameters parameters;
  CpuFloat32DenseFfnWorkspace workspace;
  ModelExecutionTensorBinding output;
  PreparedCpuFloat32RmsNorm pre_norm;
  PreparedGemm gate_projection;
  PreparedGemm up_projection;
  PreparedGemm down_projection;
  PreparedCpuFloat32RmsNorm post_norm;
  PreparedCpuFloat32ResidualAdd residual;
};

PreparedCpuFloat32DenseFfn::PreparedCpuFloat32DenseFfn(
    CpuFloat32DenseFfnConfig config, ModelExecutionTensorBinding input,
    CpuFloat32DenseFfnParameters parameters,
    CpuFloat32DenseFfnWorkspace workspace, ModelExecutionTensorBinding output)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(input),
                                   std::move(parameters), std::move(workspace),
                                   std::move(output))) {}
PreparedCpuFloat32DenseFfn::~PreparedCpuFloat32DenseFfn() = default;
const CpuFloat32DenseFfnConfig &
PreparedCpuFloat32DenseFfn::config() const noexcept {
  return impl_->config;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32DenseFfn::input() const noexcept {
  return impl_->input;
}
const CpuFloat32DenseFfnParameters &
PreparedCpuFloat32DenseFfn::parameters() const noexcept {
  return impl_->parameters;
}
const CpuFloat32DenseFfnWorkspace &
PreparedCpuFloat32DenseFfn::workspace() const noexcept {
  return impl_->workspace;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32DenseFfn::output() const noexcept {
  return impl_->output;
}

void CpuFloat32DenseFfnExecutor::execute(
    const PreparedCpuFloat32DenseFfn &prepared) const noexcept {
  ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::DenseFfn);
  const auto &state = *prepared.impl_;
  // Reduced tensors are consumed by their physical owner, whose bounded
  // Float32 gather/scatter staging surrounds the GEMMs below.
  if (state.input.tensor().desc().dtype != TensorDType::Float32)
    process_fatal_invariant(
        "direct dense FFN execution received reduced activation storage");
  CpuFloat32DensePrimitiveExecutor dense;
  dense.execute(state.pre_norm);
  state.gate_projection.execute({write(state.workspace.gate),
                                 read(state.workspace.pre_norm),
                                 static_cast<int>(state.config.packed_rows()),
                                 {}});
  state.up_projection.execute({write(state.workspace.up),
                               read(state.workspace.pre_norm),
                               static_cast<int>(state.config.packed_rows()),
                               {}});
  const auto count =
      state.config.packed_rows() * state.config.intermediate_width();
  const auto *gate = read(state.workspace.gate);
  const auto *up = read(state.workspace.up);
  auto *activated = write(state.workspace.activated_gate);
  auto *product = write(state.workspace.gated_product);
  for (std::size_t index = 0; index < count; ++index) {
    const float x = gate[index];
    activated[index] =
        0.5f * x *
        (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    product[index] = activated[index] * up[index];
  }
  state.down_projection.execute({write(state.workspace.down),
                                 read(state.workspace.gated_product),
                                 static_cast<int>(state.config.packed_rows()),
                                 {}});
  dense.execute(state.post_norm);
  dense.execute(state.residual);
  if (state.parameters.output_scalar) {
    const auto scalar = read(*state.parameters.output_scalar)[0];
    auto *output = write(state.output);
    const auto count = state.config.packed_rows() * state.config.hidden_width();
    for (std::size_t index = 0; index < count; ++index)
      output[index] *= scalar;
  }
}

} // namespace vulformer
