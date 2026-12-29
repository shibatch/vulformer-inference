#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

namespace vulformer {
float cpu_float32_silu(float value) noexcept {
  return value / (1.0F + std::exp(-value));
}
float cpu_float32_sigmoid(float value) noexcept {
  return 1.0F / (1.0F + std::exp(-value));
}
namespace {

// One Float32 expression order for split and interleaved source storage.
std::pair<float, float> clipped_swiglu(float gate, float up, float alpha,
                                       float limit) noexcept {
  gate = std::min(gate, limit);
  up = std::clamp(up, -limit, limit);
  const float activated = gate / (1.0f + std::exp(-alpha * gate));
  const float product = (up + 1.0f) * activated;
  if (!std::isfinite(activated) || !std::isfinite(product))
    ::vulformer::process_fatal_invariant("cpu float32 dense primitives invariant");
  return {activated, product};
}

void require_role(const ModelExecutionTensorBinding &binding,
                  ModelExecutionTensorBindingRole role, const char *message) {
  binding.validate();
  if (binding.role() != role)
    throw std::runtime_error(message);
}

void require_local_host_float32(const ModelExecutionTensorBinding &binding,
                                const char *message) {
  const auto &tensor = binding.tensor();
  const auto *readable = std::as_const(*tensor.storage()).host_ptr();
  const auto *writable = tensor.storage()->host_ptr();
  if (tensor.desc().dtype != TensorDType::Float32 ||
      tensor.place() != Place::local_cpu() ||
      !tensor.storage()->is_host_storage() ||
      !tensor.storage()->is_host_visible() || !readable ||
      (binding.role() == ModelExecutionTensorBindingRole::Output && !writable))
    throw std::runtime_error(message);
}

// Validates one supported retained activation and returns its storage mode.
ActivationStorageMode
require_local_host_activation(const ModelExecutionTensorBinding &binding,
                              const char *message) {
  const auto mode =
      activation_storage_mode_from_dtype(binding.tensor().desc().dtype);
  validate_cpu_activation_binding(binding, binding.role(), mode,
                                  binding.tensor().desc().shape, message);
  return mode;
}

void require_rank(const TensorHandle &tensor, std::size_t rank,
                  const char *message) {
  if (tensor.desc().shape.size() != rank)
    throw std::runtime_error(message);
}

bool overlaps(const TensorHandle &left, const TensorHandle &right) noexcept {
  if (left.storage() != right.storage())
    return false;
  const auto left_begin = left.offset_bytes();
  const auto right_begin = right.offset_bytes();
  return left_begin < right_begin + right.desc().byte_size &&
         right_begin < left_begin + left.desc().byte_size;
}

const float *read_data(const ModelExecutionTensorBinding &binding) noexcept {
  const auto &storage = std::as_const(*binding.tensor().storage());
  return reinterpret_cast<const float *>(storage.host_ptr() +
                                         binding.tensor().offset_bytes());
}

std::size_t positive_dimension(const TensorHandle &tensor, std::size_t index,
                               const char *message) {
  const auto value = tensor.desc().shape.at(index);
  if (value <= 0)
    throw std::runtime_error(message);
  return static_cast<std::size_t>(value);
}

// Head normalization is ordinary row RMSNorm over borrowed subrows. Keep the
// exact storage/range and binding role; no activation copy or scratch is owned
// by this preparation, including for reduced activation representations.
ModelExecutionTensorBinding
head_rows(const ModelExecutionTensorBinding &binding,
          ModelExecutionTensorBindingRole role, std::size_t heads) {
  require_role(binding, role, "head RMSNorm binding has the wrong role");
  const auto &tensor = binding.tensor();
  const auto rank = tensor.desc().shape.size();
  if (rank != 2 && rank != 3)
    throw std::runtime_error(
        "head RMSNorm requires flattened or explicit heads");
  const auto rows =
      positive_dimension(tensor, 0, "head RMSNorm rows must be positive");
  std::size_t head_width = 0;
  if (rank == 3) {
    if (!heads ||
        positive_dimension(tensor, 1, "head RMSNorm heads must be positive") !=
            heads)
      throw std::runtime_error("head RMSNorm declared head count mismatch");
    head_width = positive_dimension(tensor, 2,
                                    "head RMSNorm head width must be positive");
  } else {
    const auto width =
        positive_dimension(tensor, 1, "head RMSNorm width must be positive");
    if (!heads || width % heads)
      throw std::runtime_error("head RMSNorm head count must divide row width");
    head_width = width / heads;
  }
  const auto subrows = checked::try_multiply(rows, heads);
  const auto logical_rows =
      subrows ? checked::try_narrow<std::int64_t>(subrows.value())
              : checked::Result<std::int64_t>::failure();
  if (!logical_rows)
    throw std::runtime_error("head RMSNorm row extent is not representable");
  TensorHandle view(
      TensorDesc(tensor.desc().dtype,
                 {logical_rows.value(), static_cast<std::int64_t>(head_width)}),
      tensor.storage(), tensor.offset_bytes(), tensor.accessible_size_bytes());
  return role == ModelExecutionTensorBindingRole::Input
             ? ModelExecutionTensorBinding::input(std::move(view))
             : ModelExecutionTensorBinding::output(std::move(view));
}

} // namespace

// All source representations share one token lookup. Packed preparation owns
// the token view and delegates decoding to the existing direct gather owner.
PreparedCpuFloat32EmbeddingLookup::PreparedCpuFloat32EmbeddingLookup(
    std::vector<std::int64_t> tokens, TransformerWeightParameter embedding,
    ModelExecutionTensorBinding output, float decoded_value_scale,
    std::vector<CpuProjectedEmbeddingRows> projected_rows)
    : token_ids_(std::move(tokens)), embedding_(std::move(embedding)),
      output_(std::move(output)), projected_rows_(std::move(projected_rows)),
      decoded_value_scale_(decoded_value_scale) {
  if (!std::isfinite(decoded_value_scale_) || decoded_value_scale_ <= 0.0F)
    throw std::invalid_argument("embedding scale must be finite and positive");
  output_.validate();
  if (const auto *floating = embedding_.float32_binding_if()) {
    floating->validate();
    require_local_host_float32(*floating,
                               "embedding table must be local host Float32");
    if (floating->role() != ModelExecutionTensorBindingRole::Parameter)
      throw std::runtime_error("invalid Float32 embedding lookup");
    if (overlaps(floating->tensor(), output_.tensor()))
      throw std::runtime_error("embedding output overlaps embedding table");
  }
  const auto output_mode = require_local_host_activation(
      output_, "embedding output must be local host activation storage");
  vocabulary_size_ = embedding_.logical_n();
  hidden_width_ = embedding_.logical_k();
  const auto rows = checked::try_narrow<std::int64_t>(token_ids_.size());
  const auto width = checked::try_narrow<std::int64_t>(hidden_width_);
  if (output_.role() != ModelExecutionTensorBindingRole::Output ||
      token_ids_.empty() || !rows || !width ||
      output_.tensor().desc() !=
          TensorDesc(activation_tensor_dtype(output_mode),
                     {rows.value(), width.value()}))
    throw std::runtime_error("invalid Float32 embedding lookup");
  std::size_t previous_end = 0;
  for (const auto &projected : projected_rows_) {
    projected.rows.validate();
    require_role(projected.rows, ModelExecutionTensorBindingRole::Input,
                 "projected embedding has the wrong role");
    require_local_host_float32(projected.rows,
                               "projected embedding must be local Float32");
    const auto &source = projected.rows.tensor();
    const auto &shape = source.desc().shape;
    if (shape.size() != 2 || shape.front() <= 0 || shape[1] != width.value() ||
        projected.first_row < previous_end ||
        projected.first_row > token_ids_.size() ||
        static_cast<std::size_t>(shape.front()) >
            token_ids_.size() - projected.first_row ||
        overlaps(source, output_.tensor()))
      throw std::invalid_argument("projected embedding row range is invalid");
    previous_end = projected.first_row + static_cast<std::size_t>(shape.front());
  }
  for (auto token : token_ids_)
    if (token < 0 || static_cast<std::size_t>(token) >= vocabulary_size_)
      throw std::runtime_error("embedding token is out of range");
  if (embedding_.is_packed()) {
    auto owner =
        std::make_shared<std::vector<std::int64_t>>(std::move(token_ids_));
    const auto bytes =
        checked::try_multiply(owner->size(), sizeof(std::int64_t));
    if (!bytes)
      throw std::overflow_error("embedding token storage extent overflows");
    auto storage = TensorStorage::make_host_read_only_external_view(
        Place::local_cpu(), TensorMemoryKind::HostPageable, owner,
        reinterpret_cast<const std::byte *>(owner->data()), bytes.value());
    packed_embedding_ =
        std::make_shared<const PreparedDirectPackedCpuEmbeddingGather>(
            prepare_direct_packed_cpu_embedding_gather(
                embedding_.packed_binding(),
                {DirectPackedCpuTokenIdBinding(std::move(storage), 0,
                                               owner->size()),
                 output_, hidden_width_, decoded_value_scale_}));
  }
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32EmbeddingLookup::output() const noexcept {
  return output_;
}
void CpuFloat32DensePrimitiveExecutor::execute(
    const PreparedCpuFloat32EmbeddingLookup &p) const noexcept {
  gather_token_embeddings(p);
  for (const auto &projected : p.projected_rows_) {
    const auto offset = projected.first_row * p.hidden_width_;
    store_cpu_activation_range(
        p.output_, offset,
        {read_data(projected.rows), projected.rows.tensor().desc().element_count});
  }
}

void CpuFloat32DensePrimitiveExecutor::gather_token_embeddings(
    const PreparedCpuFloat32EmbeddingLookup &p) const noexcept {
  if (p.packed_embedding_) {
    p.packed_embedding_->execute();
    return;
  }
  if (p.embedding_.is_bf16()) {
    const auto &weight = p.embedding_.bf16_binding();
    for (std::size_t row = 0; row < p.token_ids_.size(); ++row)
      for (std::size_t column = 0; column < p.hidden_width_; ++column)
        store_cpu_activation(
            p.output_, row * p.hidden_width_ + column,
            weight.value(static_cast<std::size_t>(p.token_ids_[row]) *
                             p.hidden_width_ +
                         column) *
                p.decoded_value_scale_);
    return;
  }
  const auto *weights = read_data(p.embedding_.float32_binding());
  if (p.decoded_value_scale_ == 1.0F) {
    for (std::size_t row = 0; row < p.token_ids_.size(); ++row)
      store_cpu_activation_range(
          p.output_, row * p.hidden_width_,
          {weights +
               static_cast<std::size_t>(p.token_ids_[row]) * p.hidden_width_,
           p.hidden_width_});
    return;
  }
  for (std::size_t row = 0; row < p.token_ids_.size(); ++row)
    for (std::size_t column = 0; column < p.hidden_width_; ++column)
      store_cpu_activation(p.output_, row * p.hidden_width_ + column,
                           weights[static_cast<std::size_t>(p.token_ids_[row]) *
                                       p.hidden_width_ +
                                   column] *
                               p.decoded_value_scale_);
}

PreparedCpuFloat32RmsNorm::PreparedCpuFloat32RmsNorm(
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding weight,
    ModelExecutionTensorBinding output, float epsilon,
    RmsNormWeightKind weight_kind)
    : PreparedCpuFloat32RmsNorm(
          std::move(input),
          std::optional<ModelExecutionTensorBinding>(std::move(weight)),
          std::move(output), epsilon, weight_kind) {}

PreparedCpuFloat32RmsNorm::PreparedCpuFloat32RmsNorm(
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding output,
    float epsilon)
    : PreparedCpuFloat32RmsNorm(std::move(input), std::nullopt,
                                std::move(output), epsilon,
                                RmsNormWeightKind::Direct) {}

PreparedCpuFloat32RmsNorm::PreparedCpuFloat32RmsNorm(
    ModelExecutionTensorBinding input,
    std::optional<ModelExecutionTensorBinding> weight,
    ModelExecutionTensorBinding output, float epsilon,
    RmsNormWeightKind weight_kind, std::size_t weight_groups)
    : input_(std::move(input)), weight_(std::move(weight)),
      output_(std::move(output)), packed_rows_(0), width_(0),
      weight_groups_(weight_groups), epsilon_(epsilon), weight_kind_(weight_kind) {
  require_role(input_, ModelExecutionTensorBindingRole::Input,
               "RMSNorm input binding has the wrong role");
  if (weight_)
    require_role(*weight_, ModelExecutionTensorBindingRole::Parameter,
                 "RMSNorm weight binding has the wrong role");
  require_role(output_, ModelExecutionTensorBindingRole::Output,
               "RMSNorm output binding has the wrong role");
  require_local_host_activation(
      input_, "RMSNorm input must be local host activation storage");
  if (weight_)
    require_local_host_float32(*weight_,
                               "RMSNorm weight must be local host Float32");
  require_local_host_activation(
      output_, "RMSNorm output must be local host activation storage");
  require_rank(input_.tensor(), 2, "RMSNorm input must have rank two");
  require_rank(output_.tensor(), 2, "RMSNorm output must have rank two");
  if (weight_)
    require_rank(weight_->tensor(), 1, "RMSNorm weight must have rank one");
  // Input and output storage may differ at an architecture boundary. The
  // executor expands the input, completes normalization in Float32, and
  // performs exactly one store in the output representation.
  if (input_.tensor().desc().shape != output_.tensor().desc().shape)
    throw std::runtime_error("RMSNorm input and output shapes must match");
  packed_rows_ = positive_dimension(input_.tensor(), 0,
                                    "RMSNorm packed rows must be positive");
  width_ =
      positive_dimension(input_.tensor(), 1, "RMSNorm width must be positive");
  const auto weighted_width = checked::try_multiply(width_, weight_groups_);
  if (!weighted_width || weight_groups_ == 0 ||
      (weight_ && positive_dimension(weight_->tensor(), 0,
                    "RMSNorm weight width must be positive") != weighted_width.value()))
    throw std::runtime_error("RMSNorm weight width mismatch");
  if (!std::isfinite(epsilon_) || epsilon_ <= 0.0f)
    throw std::runtime_error("RMSNorm epsilon must be finite and positive");
  if (weight_kind_ != RmsNormWeightKind::Direct &&
      weight_kind_ != RmsNormWeightKind::OnePlusWeight)
    throw std::runtime_error("RMSNorm weight kind is unknown");
  // Exact in-place normalization is safe: the reduction finishes before the
  // elementwise pass, and that pass reads each element before replacing it.
  // A shifted partial overlap would change a later input and remains invalid.
  if (overlaps(input_.tensor(), output_.tensor()) &&
      !same_model_execution_tensor_view(input_.tensor(), output_.tensor()))
    throw std::runtime_error("RMSNorm output overlaps input");
  if (weight_ && overlaps(weight_->tensor(), output_.tensor()))
    throw std::runtime_error("RMSNorm output overlaps weight");
}

PreparedCpuFloat32RmsNorm::PreparedCpuFloat32RmsNorm(
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding weight,
    ModelExecutionTensorBinding output, float epsilon, std::size_t heads,
    RmsNormWeightKind weight_kind, HeadWeights head_weights)
    : PreparedCpuFloat32RmsNorm(
          head_rows(input, ModelExecutionTensorBindingRole::Input, heads),
          std::optional<ModelExecutionTensorBinding>(std::move(weight)),
          head_rows(output, ModelExecutionTensorBindingRole::Output, heads),
          epsilon, weight_kind,
          head_weights == HeadWeights::PerHead ? heads : 1) {}

const ModelExecutionTensorBinding &
PreparedCpuFloat32RmsNorm::input() const noexcept {
  return input_;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32RmsNorm::output() const noexcept {
  return output_;
}

PreparedCpuFloat32LinearProjection::PreparedCpuFloat32LinearProjection(
    ModelExecutionTensorBinding input, TransformerWeightParameter weight,
    std::optional<ModelExecutionTensorBinding> bias,
    ModelExecutionTensorBinding output)
    : input_(std::move(input)), weight_(std::move(weight)),
      bias_(std::move(bias)), output_(std::move(output)), packed_rows_(0),
      input_width_(0), output_width_(0) {
  require_role(input_, ModelExecutionTensorBindingRole::Input,
               "linear input binding has the wrong role");
  if (const auto *floating = weight_.float32_binding_if()) {
    require_role(*floating, ModelExecutionTensorBindingRole::Parameter,
                 "linear weight binding has the wrong role");
    require_local_host_float32(*floating,
                               "linear weight must be local host Float32");
    require_rank(floating->tensor(), 2, "linear weight must have rank two");
  }
  require_role(output_, ModelExecutionTensorBindingRole::Output,
               "linear output binding has the wrong role");
  require_local_host_activation(input_,
                                "linear input must be local host activation");
  require_local_host_activation(output_,
                                "linear output must be local host activation");
  require_rank(input_.tensor(), 2, "linear input must have rank two");
  require_rank(output_.tensor(), 2, "linear output must have rank two");
  packed_rows_ = positive_dimension(input_.tensor(), 0,
                                    "linear packed rows must be positive");
  input_width_ = positive_dimension(input_.tensor(), 1,
                                    "linear input width must be positive");
  const auto *floating = weight_.float32_binding_if();
  output_width_ =
      floating ? positive_dimension(floating->tensor(), 0,
                                    "linear output width must be positive")
               : weight_.logical_n();
  const auto weight_input_width =
      floating
          ? positive_dimension(floating->tensor(), 1,
                               "linear weight input width must be positive")
          : weight_.logical_k();
  if (weight_input_width != input_width_)
    throw std::runtime_error("linear weight input width mismatch");
  if (positive_dimension(output_.tensor(), 0,
                         "linear output rows must be positive") !=
          packed_rows_ ||
      positive_dimension(output_.tensor(), 1,
                         "linear output width must be positive") !=
          output_width_)
    throw std::runtime_error("linear output shape mismatch");
  if (bias_) {
    require_role(*bias_, ModelExecutionTensorBindingRole::Parameter,
                 "linear bias binding has the wrong role");
    require_local_host_float32(*bias_,
                               "linear bias must be local host Float32");
    require_rank(bias_->tensor(), 1, "linear bias must have rank one");
    if (positive_dimension(bias_->tensor(), 0,
                           "linear bias width must be positive") !=
        output_width_)
      throw std::runtime_error("linear bias width mismatch");
  }
  if (overlaps(input_.tensor(), output_.tensor()))
    throw std::runtime_error("linear output overlaps input");
  if (const auto *floating = weight_.float32_binding_if())
    if (overlaps(floating->tensor(), output_.tensor()))
      throw std::runtime_error("linear output overlaps weight");
  if (bias_ && overlaps(bias_->tensor(), output_.tensor()))
    throw std::runtime_error("linear output overlaps bias");
  // The shared packed/BF16 GEMM consumes contiguous F32 projection banks.
  // Retained activation conversion stays with the caller's normalization;
  // reject an unimplemented direct storage pair before any computation.
  if (!weight_.float32_binding_if()) {
    require_local_host_float32(input_, "packed linear input must be Float32");
    require_local_host_float32(output_, "packed linear output must be Float32");
    if (!checked::try_narrow<int>(packed_rows_))
      throw std::overflow_error("packed linear row count is unrepresentable");
    retained_weight_gemm_.emplace(prepare_transformer_cpu_gemm(weight_, bias_));
  }
}

const ModelExecutionTensorBinding &
PreparedCpuFloat32LinearProjection::output() const noexcept {
  return output_;
}

PreparedCpuFloat32ResidualAdd::PreparedCpuFloat32ResidualAdd(
    ModelExecutionTensorBinding lhs, ModelExecutionTensorBinding rhs,
    ModelExecutionTensorBinding output)
    : lhs_(std::move(lhs)), rhs_(std::move(rhs)), output_(std::move(output)),
      packed_rows_(0), width_(0) {
  require_role(lhs_, ModelExecutionTensorBindingRole::Input,
               "residual left binding has the wrong role");
  require_role(rhs_, ModelExecutionTensorBindingRole::Input,
               "residual right binding has the wrong role");
  require_role(output_, ModelExecutionTensorBindingRole::Output,
               "residual output binding has the wrong role");
  require_local_host_activation(
      lhs_, "residual left input must be local host activation");
  require_local_host_activation(
      rhs_, "residual right input must be local host activation");
  require_local_host_activation(
      output_, "residual output must be local host activation");
  require_rank(lhs_.tensor(), 2, "residual left input must have rank two");
  require_rank(rhs_.tensor(), 2, "residual right input must have rank two");
  require_rank(output_.tensor(), 2, "residual output must have rank two");
  // Mixed retained representations are legal here because both operands are
  // expanded before one completed Float32 sum is stored to the output.
  if (lhs_.tensor().desc().shape != rhs_.tensor().desc().shape ||
      lhs_.tensor().desc().shape != output_.tensor().desc().shape)
    throw std::runtime_error("residual tensor shapes must match");
  packed_rows_ = positive_dimension(lhs_.tensor(), 0,
                                    "residual packed rows must be positive");
  width_ =
      positive_dimension(lhs_.tensor(), 1, "residual width must be positive");
  if (overlaps(lhs_.tensor(), output_.tensor()))
    throw std::runtime_error("residual output overlaps left input");
  if (overlaps(rhs_.tensor(), output_.tensor()))
    throw std::runtime_error("residual output overlaps right input");
}

const ModelExecutionTensorBinding &
PreparedCpuFloat32ResidualAdd::output() const noexcept {
  return output_;
}

void CpuFloat32DensePrimitiveExecutor::execute(
    const PreparedCpuFloat32RmsNorm &prepared) const noexcept {
  const auto *weights =
      prepared.weight_ ? read_data(*prepared.weight_) : nullptr;
  for (std::size_t row = 0; row < prepared.packed_rows_; ++row) {
    const auto *weight = weights
        ? weights + (row % prepared.weight_groups_) * prepared.width_
        : nullptr;
    float mean_square = 0.0f;
    const auto row_offset = row * prepared.width_;
    for (std::size_t column = 0; column < prepared.width_; ++column) {
      const float value =
          load_cpu_activation(prepared.input_, row_offset + column);
      mean_square += value * value;
    }
    mean_square /= static_cast<float>(prepared.width_);
    const float inv_rms = 1.0f / std::sqrt(mean_square + prepared.epsilon_);
    for (std::size_t column = 0; column < prepared.width_; ++column) {
      float value =
          load_cpu_activation(prepared.input_, row_offset + column) * inv_rms;
      if (weight)
        value *= prepared.weight_kind_ == RmsNormWeightKind::Direct
                     ? weight[column]
                     : 1.0f + weight[column];
      store_cpu_activation(prepared.output_, row_offset + column, value);
    }
  }
}

void CpuFloat32DensePrimitiveExecutor::execute(
    const PreparedCpuFloat32LinearProjection &prepared) const noexcept {
  ExecutionDiagnosticTimingScope timing(ExecutionDiagnosticStage::Projection);
  if (prepared.retained_weight_gemm_) {
    auto *output = reinterpret_cast<float *>(
        prepared.output_.tensor().storage()->host_ptr() +
        prepared.output_.tensor().offset_bytes());
    prepared.retained_weight_gemm_->execute(
        {output, read_data(prepared.input_),
         static_cast<int>(prepared.packed_rows_)});
    return;
  }
  const auto *weight = read_data(prepared.weight_.float32_binding());
  const float *bias = prepared.bias_ ? read_data(*prepared.bias_) : nullptr;
  for (std::size_t row = 0; row < prepared.packed_rows_; ++row) {
    for (std::size_t out = 0; out < prepared.output_width_; ++out) {
      float value = bias ? bias[out] : 0.0f;
      for (std::size_t in = 0; in < prepared.input_width_; ++in)
        value += load_cpu_activation(prepared.input_,
                                     row * prepared.input_width_ + in) *
                 weight[out * prepared.input_width_ + in];
      store_cpu_activation(prepared.output_, row * prepared.output_width_ + out,
                           value);
    }
  }
}

void CpuFloat32DensePrimitiveExecutor::execute(
    const PreparedCpuFloat32ResidualAdd &prepared) const noexcept {
  const auto count = prepared.packed_rows_ * prepared.width_;
  for (std::size_t index = 0; index < count; ++index)
    store_cpu_activation(prepared.output_, index,
                         load_cpu_activation(prepared.lhs_, index) +
                             load_cpu_activation(prepared.rhs_, index));
}

PreparedCpuFloat32RowSigmoidMultiply::PreparedCpuFloat32RowSigmoidMultiply(
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding gates,
    ModelExecutionTensorBinding output)
    : input_(std::move(input)), gates_(std::move(gates)),
      output_(std::move(output)), rows_(0), width_(0) {
  require_role(input_, ModelExecutionTensorBindingRole::Input,
               "row sigmoid input binding has the wrong role");
  require_role(gates_, ModelExecutionTensorBindingRole::Input,
               "row sigmoid gates binding has the wrong role");
  require_role(output_, ModelExecutionTensorBindingRole::Output,
               "row sigmoid output binding has the wrong role");
  require_local_host_activation(input_, "invalid row sigmoid input storage");
  require_local_host_activation(gates_, "invalid row sigmoid gate storage");
  require_local_host_activation(output_, "invalid row sigmoid output storage");
  require_rank(input_.tensor(), 2, "row sigmoid input must have rank two");
  rows_ = positive_dimension(input_.tensor(), 0,
                             "row sigmoid rows must be positive");
  width_ = positive_dimension(input_.tensor(), 1,
                              "row sigmoid width must be positive");
  if (output_.tensor().desc().shape != input_.tensor().desc().shape ||
      gates_.tensor().desc().shape !=
          std::vector<std::int64_t>{static_cast<std::int64_t>(rows_), 1})
    throw std::runtime_error("row sigmoid shape mismatch");
  // Exact input replacement reads each element before its single output store.
  // A broadcast scalar remains live until every element of its row is read.
  if ((overlaps(input_.tensor(), output_.tensor()) &&
       !same_model_execution_tensor_view(input_.tensor(), output_.tensor())) ||
      overlaps(gates_.tensor(), output_.tensor()))
    throw std::runtime_error("row sigmoid output aliases live input");
}

void CpuFloat32DensePrimitiveExecutor::execute(
    const PreparedCpuFloat32RowSigmoidMultiply &prepared) const noexcept {
  for (std::size_t row = 0; row < prepared.rows_; ++row) {
    const auto scale =
        cpu_float32_sigmoid(load_cpu_activation(prepared.gates_, row));
    for (std::size_t column = 0; column < prepared.width_; ++column) {
      const auto index = row * prepared.width_ + column;
      store_cpu_activation(prepared.output_, index,
                           load_cpu_activation(prepared.input_, index) * scale);
    }
  }
}

PreparedCpuFloat32GatedMultiply::PreparedCpuFloat32GatedMultiply(
    ModelExecutionTensorBinding gate, ModelExecutionTensorBinding up,
    ModelExecutionTensorBinding output, CpuGatedActivationKind activation,
    float alpha, float limit)
    : gate_(std::move(gate)), up_(std::move(up)), output_(std::move(output)),
      elements_(output_.tensor().desc().element_count), activation_(activation),
      alpha_(alpha), limit_(limit) {
  if (activation_ != CpuGatedActivationKind::Silu &&
      activation_ != CpuGatedActivationKind::Sigmoid &&
      activation_ != CpuGatedActivationKind::GeluPytorchTanh &&
      activation_ != CpuGatedActivationKind::ClippedSwiGlu)
    throw std::invalid_argument("unknown gated activation");
  if (activation_ == CpuGatedActivationKind::ClippedSwiGlu &&
      (!std::isfinite(alpha_) || !std::isfinite(limit_) || limit_ <= 0.0f))
    throw std::invalid_argument("invalid clipped activation parameters");
  require_role(output_, ModelExecutionTensorBindingRole::Output,
               "SiLU output binding has the wrong role");
  require_local_host_activation(output_, "invalid SiLU output storage");
  for (const auto *input : {&gate_, &up_}) {
    require_role(*input, ModelExecutionTensorBindingRole::Input,
                 "SiLU input binding has the wrong role");
    require_local_host_activation(*input, "invalid SiLU input storage");
    if (input->tensor().desc().shape != output_.tensor().desc().shape ||
        overlaps(input->tensor(), output_.tensor()))
      throw std::runtime_error("SiLU output shape or alias mismatch");
  }
}

void CpuFloat32DensePrimitiveExecutor::execute(
    const PreparedCpuFloat32GatedMultiply &prepared) const noexcept {
  for (std::size_t index = 0; index < prepared.elements_; ++index) {
    const float gate = load_cpu_activation(prepared.gate_, index);
    if (prepared.activation_ == CpuGatedActivationKind::ClippedSwiGlu) {
      store_cpu_activation(
          prepared.output_, index,
          clipped_swiglu(gate, load_cpu_activation(prepared.up_, index),
                         prepared.alpha_, prepared.limit_)
              .second);
      continue;
    }
    float activated;
    switch (prepared.activation_) {
    case CpuGatedActivationKind::GeluPytorchTanh:
      activated = cpu_float32_gelu_pytorch_tanh(gate);
      break;
    case CpuGatedActivationKind::Sigmoid:
      activated = cpu_float32_sigmoid(gate);
      break;
    default:
      activated = cpu_float32_silu(gate);
      break;
    }
    store_cpu_activation(prepared.output_, index,
                         activated * load_cpu_activation(prepared.up_, index));
  }
}

PreparedCpuFloat32LayerNorm::PreparedCpuFloat32LayerNorm(
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding weight,
    ModelExecutionTensorBinding bias, ModelExecutionTensorBinding output,
    float epsilon)
    : PreparedCpuFloat32LayerNorm(
          std::move(input), std::optional(std::move(weight)),
          std::optional(std::move(bias)), std::move(output), epsilon) {}

PreparedCpuFloat32LayerNorm::PreparedCpuFloat32LayerNorm(
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding output,
    float epsilon)
    : PreparedCpuFloat32LayerNorm(std::move(input), std::nullopt, std::nullopt,
                                  std::move(output), epsilon) {}

PreparedCpuFloat32LayerNorm::PreparedCpuFloat32LayerNorm(
    ModelExecutionTensorBinding input,
    std::optional<ModelExecutionTensorBinding> weight,
    std::optional<ModelExecutionTensorBinding> bias,
    ModelExecutionTensorBinding output, float epsilon)
    : input_(std::move(input)), output_(std::move(output)),
      weight_(std::move(weight)), bias_(std::move(bias)), rows_(0), width_(0),
      epsilon_(epsilon) {
  const auto &shape = input_.tensor().desc().shape;
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
      !std::isfinite(epsilon_) || epsilon_ <= 0)
    throw std::invalid_argument("Invalid Float32 LayerNorm geometry");
  const std::array affine_shape{shape[1]};
  using Role = ModelExecutionTensorBindingRole;
  using Mode = ActivationStorageMode;
  validate_cpu_activation_binding(input_, Role::Input, Mode::Float32, shape,
                                  "Invalid Float32 LayerNorm input");
  validate_cpu_activation_binding(output_, Role::Output, Mode::Float32, shape,
                                  "Invalid Float32 LayerNorm output");
  if (model_execution_tensor_views_overlap(input_.tensor(), output_.tensor()))
    throw std::invalid_argument("Float32 LayerNorm output overlaps input");
  if (weight_) {
    for (const auto *affine : {&*weight_, &*bias_}) {
      validate_cpu_activation_binding(
          *affine, Role::Parameter, Mode::Float32, affine_shape,
          "Invalid Float32 LayerNorm affine tensor");
      if (model_execution_tensor_views_overlap(affine->tensor(),
                                               output_.tensor()))
        throw std::invalid_argument(
            "Float32 LayerNorm output overlaps a parameter");
    }
  }
  rows_ = static_cast<std::size_t>(shape[0]);
  width_ = static_cast<std::size_t>(shape[1]);
}

void CpuFloat32DensePrimitiveExecutor::execute(
    const PreparedCpuFloat32LayerNorm &p) const noexcept {
  const auto *input = read_data(p.input_);
  const auto *weight = p.weight_ ? read_data(*p.weight_) : nullptr;
  const auto *bias = p.bias_ ? read_data(*p.bias_) : nullptr;
  auto *output =
      reinterpret_cast<float *>(p.output_.tensor().storage()->host_ptr() +
                                p.output_.tensor().offset_bytes());
  const auto width = static_cast<float>(p.width_);
  for (std::size_t row = 0; row < p.rows_; ++row) {
    const auto offset = row * p.width_;
    float mean = 0;
    for (std::size_t i = 0; i < p.width_; ++i)
      mean += input[offset + i];
    mean /= width;
    float variance = 0;
    for (std::size_t i = 0; i < p.width_; ++i) {
      const float centered = input[offset + i] - mean;
      variance += centered * centered;
    }
    const float inverse = 1.0f / std::sqrt(variance / width + p.epsilon_);
    for (std::size_t i = 0; i < p.width_; ++i) {
      const float normalized = (input[offset + i] - mean) * inverse;
      output[offset + i] =
          weight ? normalized * weight[i] + bias[i] : normalized;
    }
  }
}

PreparedCpuFloat32BidirectionalAttention::
    PreparedCpuFloat32BidirectionalAttention(ModelExecutionTensorBinding query,
                                             ModelExecutionTensorBinding key,
                                             ModelExecutionTensorBinding value,
                                             ModelExecutionTensorBinding output,
                                             std::size_t heads,
                                             std::span<const float> key_bias,
                                             std::optional<float> scale,
                                             std::optional<std::size_t> kv_heads)
    : query_(std::move(query)), key_(std::move(key)), value_(std::move(value)),
      output_(std::move(output)), query_rows_(0), key_rows_(0), width_(0),
      kv_width_(0), head_width_(0), kv_group_(0), scale_(0) {
  const auto key_value_heads = kv_heads.value_or(heads);
  const auto &shape = query_.tensor().desc().shape;
  const auto &key_shape = key_.tensor().desc().shape;
  if (shape.size() != 2 || !heads || !key_value_heads ||
      heads % key_value_heads || shape[0] <= 0 || shape[1] <= 0 ||
      static_cast<std::size_t>(shape[1]) % heads || key_shape.size() != 2 ||
      key_shape[0] <= 0 ||
      key_shape[1] != shape[1] / static_cast<std::int64_t>(heads / key_value_heads) ||
      (scale && (!std::isfinite(*scale) || *scale <= 0.0f)) ||
      (!key_bias.empty() &&
       key_bias.size() != static_cast<std::size_t>(key_shape[0])) ||
      !std::ranges::all_of(key_bias,
                           [](float value) { return std::isfinite(value); }))
    throw std::invalid_argument(
        "Invalid Float32 bidirectional attention geometry");
  using Role = ModelExecutionTensorBindingRole;
  using Mode = ActivationStorageMode;
  for (const auto *read : {&query_, &key_, &value_}) {
    validate_cpu_activation_binding(*read, Role::Input, Mode::Float32,
                                    read == &query_ ? shape : key_shape,
                                    "Invalid Float32 attention source");
    if (model_execution_tensor_views_overlap(read->tensor(), output_.tensor()))
      throw std::invalid_argument("Float32 attention output overlaps a source");
  }
  validate_cpu_activation_binding(output_, Role::Output, Mode::Float32, shape,
                                  "Invalid Float32 attention output");
  query_rows_ = static_cast<std::size_t>(shape[0]);
  key_rows_ = static_cast<std::size_t>(key_shape[0]);
  width_ = static_cast<std::size_t>(shape[1]);
  kv_width_ = static_cast<std::size_t>(key_shape[1]);
  head_width_ = width_ / heads;
  kv_group_ = heads / key_value_heads;
  scale_ = scale.value_or(1.0f / std::sqrt(static_cast<float>(head_width_)));
  if (!key_bias.empty())
    key_bias_.assign(key_bias.begin(), key_bias.end());
  scores_.resize(key_rows_);
}

void CpuFloat32DensePrimitiveExecutor::execute(
    const PreparedCpuFloat32BidirectionalAttention &p) const noexcept {
  const auto *query = read_data(p.query_);
  const auto *key = read_data(p.key_);
  const auto *value = read_data(p.value_);
  auto *output =
      reinterpret_cast<float *>(p.output_.tensor().storage()->host_ptr() +
                                p.output_.tensor().offset_bytes());
  for (std::size_t row = 0; row < p.query_rows_; ++row) {
    for (std::size_t head = 0; head < p.width_; head += p.head_width_) {
      const auto *q = query + row * p.width_ + head;
      const auto kv_head = (head / p.head_width_ / p.kv_group_) * p.head_width_;
      for (std::size_t source = 0; source < p.key_rows_; ++source) {
        const auto *k = key + source * p.kv_width_ + kv_head;
        float dot = 0;
        for (std::size_t i = 0; i < p.head_width_; ++i)
          dot += q[i] * k[i];
        p.scores_[source] = dot * p.scale_;
      }
      if (!p.key_bias_.empty())
        std::ranges::transform(p.scores_, p.key_bias_, p.scores_.begin(),
                               std::plus<float>{});
      const float maximum =
          *std::max_element(p.scores_.begin(), p.scores_.end());
      float sum = 0;
      for (auto &score : p.scores_) {
        score = std::exp(score - maximum);
        sum += score;
      }
      auto *out = output + row * p.width_ + head;
      std::fill_n(out, p.head_width_, 0.0f);
      for (std::size_t source = 0; source < p.key_rows_; ++source) {
        const auto *v = value + source * p.kv_width_ + kv_head;
        const float probability = p.scores_[source] / sum;
        for (std::size_t i = 0; i < p.head_width_; ++i)
          out[i] += probability * v[i];
      }
    }
  }
}

void apply_cpu_float32_clipped_swiglu(std::span<const float> gate_up,
                                      std::size_t selected_rows,
                                      std::size_t intermediate_width,
                                      float gate_alpha, float gate_limit,
                                      std::span<float> activated_gate,
                                      std::span<float> gated_product) noexcept {
  const auto row_intermediate =
      checked::try_multiply(selected_rows, intermediate_width);
  const auto gate_up_elements =
      row_intermediate
          ? checked::try_multiply(row_intermediate.value(), std::size_t{2})
          : checked::Result<std::size_t>::failure();
  if (!selected_rows || !intermediate_width || !std::isfinite(gate_alpha) ||
      !std::isfinite(gate_limit) || gate_limit <= 0 || !row_intermediate ||
      !gate_up_elements || gate_up.size() != gate_up_elements.value() ||
      (!activated_gate.empty() &&
       activated_gate.size() != row_intermediate.value()) ||
      gated_product.size() != row_intermediate.value())
    ::vulformer::process_fatal_invariant("cpu float32 dense primitives invariant");
  for (std::size_t choice = 0; choice < selected_rows; ++choice)
    for (std::size_t x = 0; x < intermediate_width; ++x) {
      const auto gate_up_base = choice * intermediate_width * 2;
      const auto output = choice * intermediate_width + x;
      const auto [activated, product] = clipped_swiglu(
          gate_up[gate_up_base + 2 * x], gate_up[gate_up_base + 2 * x + 1],
          gate_alpha, gate_limit);
      if (!activated_gate.empty())
        activated_gate[output] = activated;
      gated_product[output] = product;
    }
}

} // namespace vulformer
