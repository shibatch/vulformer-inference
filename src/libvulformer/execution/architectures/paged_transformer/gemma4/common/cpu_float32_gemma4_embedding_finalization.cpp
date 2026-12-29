#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_embedding_finalization.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {
void require_float32(const ModelExecutionTensorBinding &binding,
                     ModelExecutionTensorBindingRole role,
                     const std::vector<int64_t> &shape, const char *name) {
  binding.validate();
  const auto &tensor = binding.tensor();
  const auto *readable = std::as_const(*tensor.storage()).host_ptr();
  const auto *writable = tensor.storage()->host_ptr();
  if (binding.role() != role || tensor.desc().dtype != TensorDType::Float32 ||
      tensor.desc().shape != shape || tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !tensor.storage()->is_host_storage() ||
      !tensor.storage()->is_host_visible() || !readable ||
      (role == ModelExecutionTensorBindingRole::Output && !writable) ||
      tensor.offset_bytes() % alignof(float) ||
      tensor.accessible_size_bytes() < tensor.desc().byte_size)
    throw std::runtime_error(std::string("invalid Gemma 4 ") + name);
}

ActivationStorageMode
require_activation(const ModelExecutionTensorBinding &binding,
                   ModelExecutionTensorBindingRole role,
                   const std::vector<int64_t> &shape, const char *name) {
  const auto mode = activation_storage_mode_from_dtype(binding.tensor().desc().dtype);
  validate_cpu_activation_binding(binding, role, mode, shape, name);
  return mode;
}
struct Range {
  const TensorStorage *storage;
  std::size_t begin;
  std::size_t end;
};
Range range(const ModelExecutionTensorBinding &binding) {
  const auto &tensor = binding.tensor();
  const auto end =
      checked::try_add(tensor.offset_bytes(), tensor.desc().byte_size);
  if (!end)
    throw std::runtime_error("Gemma 4 unit range overflow");
  return {tensor.storage().get(), tensor.offset_bytes(), end.value()};
}
bool overlaps(const ModelExecutionTensorBinding &a,
              const ModelExecutionTensorBinding &b) {
  const auto left = range(a), right = range(b);
  return left.storage == right.storage && left.begin < right.end &&
         right.begin < left.end;
}
const float *read(const ModelExecutionTensorBinding &b) noexcept {
  const auto &storage = std::as_const(*b.tensor().storage());
  return reinterpret_cast<const float *>(storage.host_ptr() +
                                         b.tensor().offset_bytes());
}
float *write(const ModelExecutionTensorBinding &b) noexcept {
  return reinterpret_cast<float *>(b.tensor().storage()->host_ptr() +
                                   b.tensor().offset_bytes());
}
} // namespace

PreparedCpuFloat32Gemma4Embedding::PreparedCpuFloat32Gemma4Embedding(
    std::vector<std::int64_t> tokens, TransformerWeightParameter embedding,
    ModelExecutionTensorBinding output, std::size_t vocabulary,
    std::size_t hidden)
    : owned_token_ids_(std::move(tokens)), token_ids_(owned_token_ids_),
      token_embedding_(std::move(embedding)), output_(std::move(output)),
      vocabulary_size_(vocabulary), hidden_width_(hidden) {
  const auto output_elements = checked::try_multiply(token_ids_.size(), hidden);
  if (token_ids_.empty() || !vocabulary || !hidden || !output_elements)
    throw std::runtime_error("invalid Gemma 4 embedding configuration");
  for (auto token : token_ids_)
    if (token < 0 || static_cast<std::size_t>(token) >= vocabulary)
      throw std::runtime_error("Gemma 4 embedding token is out of range");
  if (token_embedding_.logical_n() != vocabulary ||
      token_embedding_.logical_k() != hidden)
    throw std::runtime_error("invalid Gemma 4 embedding geometry");
  if (const auto *binding = token_embedding_.float32_binding_if())
    require_float32(
        *binding, ModelExecutionTensorBindingRole::Parameter,
        {static_cast<int64_t>(vocabulary), static_cast<int64_t>(hidden)},
        "embedding parameter");
  require_activation(
      output_, ModelExecutionTensorBindingRole::Output,
      {static_cast<int64_t>(token_ids_.size()), static_cast<int64_t>(hidden)},
      "embedding output");
  if (const auto *binding = token_embedding_.float32_binding_if();
      binding && overlaps(*binding, output_))
    throw std::runtime_error("Gemma 4 embedding output overlaps parameter");
}
PreparedCpuFloat32Gemma4Embedding::PreparedCpuFloat32Gemma4Embedding(
    BorrowedTokenIds, std::span<const std::int64_t> tokens,
    TransformerWeightParameter embedding, ModelExecutionTensorBinding output,
    std::size_t vocabulary, std::size_t hidden)
    : token_ids_(tokens), token_embedding_(std::move(embedding)),
      output_(std::move(output)), vocabulary_size_(vocabulary),
      hidden_width_(hidden) {
  const auto output_elements = checked::try_multiply(token_ids_.size(), hidden);
  if (token_ids_.empty() || !vocabulary || !hidden || !output_elements)
    throw std::runtime_error("invalid Gemma 4 embedding configuration");
  for (auto token : token_ids_)
    if (token < 0 || static_cast<std::size_t>(token) >= vocabulary)
      throw std::runtime_error("Gemma 4 embedding token is out of range");
  if (token_embedding_.logical_n() != vocabulary ||
      token_embedding_.logical_k() != hidden)
    throw std::runtime_error("invalid Gemma 4 embedding geometry");
  if (const auto *binding = token_embedding_.float32_binding_if())
    require_float32(
        *binding, ModelExecutionTensorBindingRole::Parameter,
        {static_cast<int64_t>(vocabulary), static_cast<int64_t>(hidden)},
        "embedding parameter");
  require_activation(
      output_, ModelExecutionTensorBindingRole::Output,
      {static_cast<int64_t>(token_ids_.size()), static_cast<int64_t>(hidden)},
      "embedding output");
  if (const auto *binding = token_embedding_.float32_binding_if();
      binding && overlaps(*binding, output_))
    throw std::runtime_error("Gemma 4 embedding output overlaps parameter");
}
std::span<const std::int64_t>
PreparedCpuFloat32Gemma4Embedding::token_ids() const noexcept {
  return token_ids_;
}
const TransformerWeightParameter &
PreparedCpuFloat32Gemma4Embedding::token_embedding() const noexcept {
  return token_embedding_;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4Embedding::output() const noexcept {
  return output_;
}
std::size_t PreparedCpuFloat32Gemma4Embedding::packed_rows() const noexcept {
  return token_ids_.size();
}
std::size_t PreparedCpuFloat32Gemma4Embedding::hidden_width() const noexcept {
  return hidden_width_;
}
void CpuFloat32Gemma4EmbeddingExecutor::execute(
    const PreparedCpuFloat32Gemma4Embedding &p) const noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::EmbeddingAndFinalization);
  for (std::size_t row = 0; row < p.token_ids_.size(); ++row)
    execute_row(p, row);
}

// A full F32 destination or caller-retained pre-narrowing row can receive the
// decoded row directly. Reduced storage without such a consumer uses bounded
// chunks, so source representation never creates a full activation mirror.
void CpuFloat32Gemma4EmbeddingExecutor::execute_row(
    const PreparedCpuFloat32Gemma4Embedding &p, std::size_t row,
    std::span<float> before_narrowing) const {
  if (row >= p.token_ids_.size() ||
      (!before_narrowing.empty() && before_narrowing.size() != p.hidden_width_))
    throw std::invalid_argument("Gemma 4 embedding row extent is invalid");
  const auto token = static_cast<std::size_t>(p.token_ids_[row]);
  const auto offset = row * p.hidden_width_;
  const auto scale = std::sqrt(static_cast<float>(p.hidden_width_));
  auto values = before_narrowing;
  if (values.empty() && p.output_.tensor().desc().dtype == TensorDType::Float32)
    values = {write(p.output_) + offset, p.hidden_width_};
  if (!values.empty()) {
    copy_transformer_cpu_weight_row(p.token_embedding_, token, values);
    for (std::size_t column = 0; column < p.hidden_width_; ++column) {
      values[column] *= scale;
      store_cpu_activation(p.output_, offset + column, values[column]);
    }
    return;
  }
  std::array<float, 256> decoded;
  for (std::size_t begin = 0; begin < p.hidden_width_;
       begin += decoded.size()) {
    const auto count = std::min(decoded.size(), p.hidden_width_ - begin);
    copy_transformer_cpu_weight_columns(p.token_embedding_, token, begin,
                                        std::span(decoded).first(count));
    for (std::size_t column = 0; column < count; ++column)
      store_cpu_activation(p.output_, offset + begin + column,
                           decoded[column] * scale);
  }
}

PreparedCpuFloat32Gemma4Finalization::PreparedCpuFloat32Gemma4Finalization(
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding norm_weight,
    TransformerWeightParameter lm_head, ModelExecutionTensorBinding scratch,
    ModelExecutionTensorBinding logits, float epsilon, RmsNormWeightKind kind,
    float final_logit_softcap)
    : input_(std::move(input)), final_norm_weight_(std::move(norm_weight)),
      tied_lm_head_(std::move(lm_head)),
      final_norm_scratch_(std::move(scratch)), output_(std::move(logits)),
      normalization_epsilon_(epsilon),
      final_logit_softcap_(final_logit_softcap) {
  if (kind != RmsNormWeightKind::Direct || !std::isfinite(epsilon) ||
      epsilon <= 0.0f || !std::isfinite(final_logit_softcap_) ||
      final_logit_softcap_ < 0.0f)
    throw std::runtime_error("invalid Gemma 4 finalization normalization");
  const auto &input_shape = input_.tensor().desc().shape;
  if (input_shape.size() != 2 || input_shape[0] <= 0 || input_shape[1] <= 0 ||
      tied_lm_head_.logical_n() == 0 ||
      tied_lm_head_.logical_k() != static_cast<std::size_t>(input_shape[1]))
    throw std::runtime_error("invalid Gemma 4 finalization input shape");
  const auto rows = input_shape[0];
  const auto hidden = input_shape[1];
  const auto vocabulary = static_cast<std::int64_t>(tied_lm_head_.logical_n());
  const auto input_mode =
      require_activation(input_, ModelExecutionTensorBindingRole::Input,
                         {rows, hidden}, "finalization input");
  require_float32(final_norm_weight_,
                  ModelExecutionTensorBindingRole::Parameter, {hidden},
                  "final norm parameter");
  if (const auto *binding = tied_lm_head_.float32_binding_if())
    require_float32(*binding, ModelExecutionTensorBindingRole::Parameter,
                    {vocabulary, hidden}, "tied LM-head parameter");
  const auto scratch_mode = require_activation(
      final_norm_scratch_, ModelExecutionTensorBindingRole::Output,
      {rows, hidden}, "final norm scratch");
  if (scratch_mode != input_mode)
    throw std::runtime_error("Gemma 4 final norm storage mode mismatch");
  require_float32(output_, ModelExecutionTensorBindingRole::Output,
                  {rows, vocabulary}, "final logits");
  norm_ = std::make_unique<PreparedCpuFloat32RmsNorm>(
      input_, final_norm_weight_, final_norm_scratch_, epsilon, kind);
  projection_ =
      prepare_transformer_cpu_gemm(tied_lm_head_, "Gemma 4 final projection");
  std::vector<const ModelExecutionTensorBinding *> readonly{
      &input_, &final_norm_weight_};
  if (const auto *binding = tied_lm_head_.float32_binding_if())
    readonly.push_back(binding);
  const std::array<const ModelExecutionTensorBinding *, 2> writable{
      &final_norm_scratch_, &output_};
  for (const auto *write_binding : writable)
    for (const auto *read_binding : readonly)
      if (overlaps(*write_binding, *read_binding))
        throw std::runtime_error(
            "Gemma 4 finalization writable overlaps input/parameter");
  if (overlaps(final_norm_scratch_, output_))
    throw std::runtime_error("Gemma 4 finalization writable views overlap");
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4Finalization::input() const noexcept {
  return input_;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4Finalization::final_norm_weight() const noexcept {
  return final_norm_weight_;
}
const TransformerWeightParameter &
PreparedCpuFloat32Gemma4Finalization::tied_lm_head() const noexcept {
  return tied_lm_head_;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4Finalization::final_norm_scratch() const noexcept {
  return final_norm_scratch_;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4Finalization::output() const noexcept {
  return output_;
}
float PreparedCpuFloat32Gemma4Finalization::normalization_epsilon()
    const noexcept {
  return normalization_epsilon_;
}
void PreparedCpuFloat32Gemma4Finalization::apply_final_logit_softcap()
    const noexcept {
  apply_cpu_gemma4_final_logit_softcap(output_, final_logit_softcap_);
}

// Callers have already validated the source policy and F32 terminal binding.
void apply_cpu_gemma4_final_logit_softcap(
    const ModelExecutionTensorBinding &output, float softcap) noexcept {
  if (softcap <= 0.0f)
    return;
  auto *logits = write(output);
  for (std::size_t index = 0; index < output.tensor().desc().element_count;
       ++index)
    logits[index] = softcap * std::tanh(logits[index] / softcap);
}
void CpuFloat32Gemma4FinalizationExecutor::execute(
    const PreparedCpuFloat32Gemma4Finalization &p) const noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::EmbeddingAndFinalization);
  CpuFloat32DensePrimitiveExecutor executor;
  executor.execute(*p.norm_);
  p.projection_.execute({write(p.output_),
                         read(p.final_norm_scratch_),
                         static_cast<int>(p.input_.tensor().desc().shape[0]),
                         {}});
  p.apply_final_logit_softcap();
}
} // namespace vulformer
