#include "execution/cpu_provider/cpu_float32_gemma4_ple_conditioning.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

std::size_t checked_product(std::initializer_list<std::size_t> values) {
  std::size_t result = 1;
  for (const auto value : values) {
    const auto product = checked::try_multiply(result, value);
    if (!product)
      throw std::runtime_error("Gemma 4 PLE shape overflow");
    result = product.value();
  }
  return result;
}

void require_float32(const ModelExecutionTensorBinding &binding,
                     ModelExecutionTensorBindingRole role,
                     const std::vector<int64_t> &shape, const char *name) {
  validate_cpu_activation_binding(binding, role, ActivationStorageMode::Float32,
                                  shape, name);
}

void require_activation(const ModelExecutionTensorBinding &binding,
                        ModelExecutionTensorBindingRole role,
                        ActivationStorageMode mode,
                        const std::vector<int64_t> &shape, const char *name) {
  validate_cpu_activation_binding(binding, role, mode, shape, name);
}

const float *read(const ModelExecutionTensorBinding &binding) noexcept {
  const auto &storage = std::as_const(*binding.tensor().storage());
  return reinterpret_cast<const float *>(storage.host_ptr() +
                                         binding.tensor().offset_bytes());
}

} // namespace

PreparedCpuFloat32Gemma4PleConditioning::
    PreparedCpuFloat32Gemma4PleConditioning(
        std::vector<std::int64_t> token_ids,
        ModelExecutionTensorBinding scaled_model_input,
        TransformerWeightParameter token_embedding,
        ModelExecutionTensorBinding model_projection,
        ModelExecutionTensorBinding projection_norm,
        CpuFloat32Gemma4PleConditioningWorkspace workspace,
        ModelExecutionTensorBinding output, std::size_t layer_count,
        std::size_t hidden_width, std::size_t ple_width,
        std::size_t ple_vocabulary_size, float epsilon,
        std::optional<CpuPleUnroundedModelInput> unrounded)
    : token_ids_(std::move(token_ids)),
      scaled_model_input_(std::move(scaled_model_input)),
      token_embedding_(std::move(token_embedding)),
      model_projection_(std::move(model_projection)),
      projection_norm_(std::move(projection_norm)),
      workspace_(std::move(workspace)), output_(std::move(output)),
      packed_rows_(token_ids_.size()), layer_count_(layer_count),
      hidden_width_(hidden_width), ple_width_(ple_width),
      packed_ple_width_(checked_product({layer_count, ple_width})),
      epsilon_(epsilon), unrounded_(std::move(unrounded)) {
  if (!packed_rows_ || !layer_count_ || !hidden_width_ || !ple_width_ ||
      !ple_vocabulary_size || !std::isfinite(epsilon_) || epsilon_ <= 0.0f)
    throw std::runtime_error("invalid Gemma 4 PLE configuration");
  const auto mode = activation_storage_mode_from_dtype(
      scaled_model_input_.tensor().desc().dtype);
  checked_product(
      {packed_rows_, packed_ple_width_, activation_storage_size(mode)});
  for (const auto token : token_ids_)
    if (token < 0 || static_cast<std::size_t>(token) >= ple_vocabulary_size)
      throw std::runtime_error("Gemma 4 PLE token ID is out of range");
  const auto rows = static_cast<int64_t>(packed_rows_);
  const auto hidden = static_cast<int64_t>(hidden_width_);
  const auto layers = static_cast<int64_t>(layer_count_);
  const auto ple = static_cast<int64_t>(ple_width_);
  const auto packed = static_cast<int64_t>(packed_ple_width_);
  const auto vocab = static_cast<int64_t>(ple_vocabulary_size);
  require_activation(scaled_model_input_,
                     ModelExecutionTensorBindingRole::Input, mode,
                     {rows, hidden}, "scaled model input");
  if (token_embedding_.logical_n() != ple_vocabulary_size ||
      token_embedding_.logical_k() != packed_ple_width_)
    throw std::runtime_error("invalid Gemma 4 PLE token embedding");
  if (const auto *binding = token_embedding_.float32_binding_if())
    require_float32(*binding, ModelExecutionTensorBindingRole::Parameter,
                    {vocab, packed}, "token embedding");
  require_float32(model_projection_, ModelExecutionTensorBindingRole::Parameter,
                  {packed, hidden}, "model projection");
  require_float32(projection_norm_, ModelExecutionTensorBindingRole::Parameter,
                  {ple}, "projection norm");
  require_activation(output_, ModelExecutionTensorBindingRole::Output, mode,
                     {rows, layers, ple}, "output");
  if (unrounded_) {
    const auto &source = *unrounded_;
    if (source.embedding.logical_k() != hidden_width_ ||
        !std::isfinite(source.embedding_scale))
      throw std::invalid_argument("invalid unrounded PLE embedding");
    for (const auto token : token_ids_)
      if (static_cast<std::size_t>(token) >= source.embedding.logical_n())
        throw std::invalid_argument(
            "unrounded PLE embedding token out of range");
    std::vector<const ModelExecutionTensorBinding *> writes{&output_};
    if (mode != ActivationStorageMode::Float32) {
      require_float32(source.embedding_row,
                      ModelExecutionTensorBindingRole::Output, {1, hidden},
                      "unrounded PLE embedding row");
      require_float32(source.projection_row,
                      ModelExecutionTensorBindingRole::Output, {1, ple},
                      "unrounded PLE projection row");
      writes.push_back(&source.embedding_row);
      writes.push_back(&source.projection_row);
    }
    std::vector<const ModelExecutionTensorBinding *> parameters{
        &scaled_model_input_, &model_projection_, &projection_norm_};
    for (const auto *weight : std::array<const TransformerWeightParameter *, 2>{
             &source.embedding, &token_embedding_})
      if (const auto *binding = weight->float32_binding_if())
        parameters.push_back(binding);
    for (std::size_t left = 0; left < writes.size(); ++left) {
      for (std::size_t right = left + 1; right < writes.size(); ++right)
        if (model_execution_tensor_views_overlap(writes[left]->tensor(),
                                                 writes[right]->tensor()))
          throw std::invalid_argument("unrounded PLE writable views overlap");
      for (const auto *parameter : parameters)
        if (model_execution_tensor_views_overlap(writes[left]->tensor(),
                                                 parameter->tensor()))
          throw std::invalid_argument("unrounded PLE writable overlaps input");
    }
    const TransformerWeightParameter projection(model_projection_);
    layer_projections_.reserve(layer_count_);
    for (std::size_t layer = 0; layer < layer_count_; ++layer)
      layer_projections_.push_back(prepare_transformer_cpu_gemm(
          projection.row_subrange(layer * ple_width_, ple_width_)));
    return;
  }
  require_activation(workspace_.token_identity_scaled,
                     ModelExecutionTensorBindingRole::Output, mode,
                     {rows, layers, ple}, "token scratch");
  require_activation(workspace_.context_projection_raw,
                     ModelExecutionTensorBindingRole::Output, mode,
                     {rows, packed}, "raw projection scratch");
  require_activation(workspace_.context_projection_scaled,
                     ModelExecutionTensorBindingRole::Output, mode,
                     {rows, packed}, "scaled projection scratch");
  require_activation(workspace_.context_projection_normalized,
                     ModelExecutionTensorBindingRole::Output, mode,
                     {rows, layers, ple}, "normalized projection scratch");
  require_activation(output_, ModelExecutionTensorBindingRole::Output, mode,
                     {rows, layers, ple}, "output");
  std::vector<const ModelExecutionTensorBinding *> parameters{
      &scaled_model_input_, &model_projection_, &projection_norm_};
  if (const auto *binding = token_embedding_.float32_binding_if())
    parameters.push_back(binding);
  const std::array<const ModelExecutionTensorBinding *, 5> writable{
      &workspace_.token_identity_scaled, &workspace_.context_projection_raw,
      &workspace_.context_projection_scaled,
      &workspace_.context_projection_normalized, &output_};
  for (const auto *write_binding : writable) {
    for (const auto *parameter : parameters)
      if (model_execution_tensor_views_overlap(write_binding->tensor(),
                                               parameter->tensor()))
        throw std::runtime_error(
            "Gemma 4 PLE writable overlaps input/parameter");
  }
  for (std::size_t left = 0; left < writable.size(); ++left)
    for (std::size_t right = left + 1; right < writable.size(); ++right)
      if (model_execution_tensor_views_overlap(writable[left]->tensor(),
                                               writable[right]->tensor()))
        throw std::runtime_error("Gemma 4 PLE writable views overlap");
  if (token_embedding_.is_packed()) {
    const auto token_bytes =
        checked_product({token_ids_.size(), sizeof(std::int64_t)});
    auto token_storage = TensorStorage::make_host(
        Place::local_cpu(), TensorMemoryKind::HostPageable, token_bytes);
    std::memcpy(token_storage->host_ptr(), token_ids_.data(), token_bytes);
    packed_gather_.emplace(prepare_direct_packed_cpu_embedding_gather(
        token_embedding_.packed_binding(),
        {DirectPackedCpuTokenIdBinding(std::move(token_storage), 0,
                                       token_ids_.size()),
         ModelExecutionTensorBinding::output(
             workspace_.token_identity_scaled.tensor()),
         packed_ple_width_, std::sqrt(static_cast<float>(ple_width_))}));
  }
}

const std::vector<std::int64_t> &
PreparedCpuFloat32Gemma4PleConditioning::token_ids() const noexcept {
  return token_ids_;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4PleConditioning::scaled_model_input() const noexcept {
  return scaled_model_input_;
}
const TransformerWeightParameter &
PreparedCpuFloat32Gemma4PleConditioning::token_embedding() const noexcept {
  return token_embedding_;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4PleConditioning::model_projection() const noexcept {
  return model_projection_;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4PleConditioning::projection_norm() const noexcept {
  return projection_norm_;
}
const CpuFloat32Gemma4PleConditioningWorkspace &
PreparedCpuFloat32Gemma4PleConditioning::workspace() const noexcept {
  return workspace_;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4PleConditioning::output() const noexcept {
  return output_;
}
std::size_t
PreparedCpuFloat32Gemma4PleConditioning::packed_rows() const noexcept {
  return packed_rows_;
}
std::size_t
PreparedCpuFloat32Gemma4PleConditioning::layer_count() const noexcept {
  return layer_count_;
}
std::size_t
PreparedCpuFloat32Gemma4PleConditioning::hidden_width() const noexcept {
  return hidden_width_;
}
std::size_t
PreparedCpuFloat32Gemma4PleConditioning::ple_width() const noexcept {
  return ple_width_;
}
float PreparedCpuFloat32Gemma4PleConditioning::epsilon() const noexcept {
  return epsilon_;
}

void PreparedCpuFloat32Gemma4PleConditioning::materialize_token_embedding()
    const noexcept {
  if (packed_gather_) {
    packed_gather_->execute();
    return;
  }
  const float scale = std::sqrt(static_cast<float>(ple_width_));
  const float *float32 = nullptr;
  if (const auto *binding = token_embedding_.float32_binding_if())
    float32 = read(*binding);
  for (std::size_t row = 0; row < packed_rows_; ++row) {
    const auto token = static_cast<std::size_t>(token_ids_[row]);
    for (std::size_t column = 0; column < packed_ple_width_; ++column) {
      const auto source = token * packed_ple_width_ + column;
      store_cpu_activation(
          workspace_.token_identity_scaled, row * packed_ple_width_ + column,
          (float32 ? float32[source]
                   : token_embedding_.bf16_binding().value(source)) *
              scale);
    }
  }
}

// Keep ordered projection, division and one final selected-storage write.
// Materializing intermediate reduced values would change this source policy.
void execute_cpu_final_store_ple_conditioning_layer(
    const PreparedGemm &projection, std::span<const float> input,
    std::span<float> projected,
    const TransformerWeightParameter &token_embedding,
    std::span<const float> norm, std::size_t token, std::size_t layer,
    const ModelExecutionTensorBinding &output, std::size_t output_offset,
    float epsilon) {
  const auto ple = projected.size();
  projection.execute_n_range({projected.data(), input.data(), 1, ple, 0, ple});
  const float hidden_scale = std::sqrt(static_cast<float>(input.size()));
  const float ple_scale = std::sqrt(static_cast<float>(ple));
  float mean_square = 0.0f;
  for (auto &value : projected) {
    value /= hidden_scale;
    mean_square += value * value;
  }
  const float scale =
      1.0f / std::sqrt(mean_square / static_cast<float>(ple) + epsilon);
  for (std::size_t dim = 0; dim < ple; ++dim) {
    float token_value;
    copy_transformer_cpu_weight_columns(token_embedding, token,
                                        layer * ple + dim,
                                        std::span<float>(&token_value, 1));
    const float normalized = projected[dim] * scale * norm[dim];
    store_cpu_activation(output, output_offset + dim,
                         (normalized + token_value * ple_scale) *
                             0.7071067811865476f);
  }
}

void CpuFloat32Gemma4PleConditioningExecutor::execute(
    const PreparedCpuFloat32Gemma4PleConditioning &prepared) const noexcept {
  if (prepared.unrounded_) {
    const auto &source = *prepared.unrounded_;
    const auto values = [](const ModelExecutionTensorBinding &binding) {
      return std::span<float>(
          reinterpret_cast<float *>(binding.tensor().storage()->host_ptr() +
                                    binding.tensor().offset_bytes()),
          binding.tensor().desc().element_count);
    };
    const bool reduced = prepared.scaled_model_input_.tensor().desc().dtype !=
                         TensorDType::Float32;
    for (std::size_t row = 0; row < prepared.packed_rows_; ++row) {
      std::span<const float> input;
      if (reduced) {
        auto scratch = values(source.embedding_row);
        copy_transformer_cpu_weight_row(source.embedding,
                                        prepared.token_ids_[row], scratch);
        for (auto &value : scratch)
          value *= source.embedding_scale;
        input = scratch;
      } else {
        input = {read(prepared.scaled_model_input_) +
                     row * prepared.hidden_width_,
                 prepared.hidden_width_};
      }
      for (std::size_t layer = 0; layer < prepared.layer_count_; ++layer) {
        const auto base =
            (row * prepared.layer_count_ + layer) * prepared.ple_width_;
        // F32 output can hold its own projection until normalization completes;
        // reduced output requires the one declared F32 projection row.
        auto projected =
            reduced
                ? values(source.projection_row)
                : values(prepared.output_).subspan(base, prepared.ple_width_);
        execute_cpu_final_store_ple_conditioning_layer(
            prepared.layer_projections_[layer], input, projected,
            prepared.token_embedding_,
            {read(prepared.projection_norm_), prepared.ple_width_},
            prepared.token_ids_[row], layer, prepared.output_, base,
            prepared.epsilon_);
      }
    }
    return;
  }
  const auto *projection = read(prepared.model_projection_);
  const auto *norm = read(prepared.projection_norm_);
  const float projection_scale =
      1.0f / std::sqrt(static_cast<float>(prepared.hidden_width_));
  constexpr float combine_scale = 0.7071067811865475244f;
  prepared.materialize_token_embedding();
  for (std::size_t row = 0; row < prepared.packed_rows_; ++row) {
    for (std::size_t out = 0; out < prepared.packed_ple_width_; ++out) {
      float value = 0.0f;
      for (std::size_t in = 0; in < prepared.hidden_width_; ++in)
        value += load_cpu_activation(prepared.scaled_model_input_,
                                     row * prepared.hidden_width_ + in) *
                 projection[out * prepared.hidden_width_ + in];
      store_cpu_activation(prepared.workspace_.context_projection_raw,
                           row * prepared.packed_ple_width_ + out, value);
      store_cpu_activation(prepared.workspace_.context_projection_scaled,
                           row * prepared.packed_ple_width_ + out,
                           value * projection_scale);
    }
    for (std::size_t layer = 0; layer < prepared.layer_count_; ++layer) {
      const auto base =
          row * prepared.packed_ple_width_ + layer * prepared.ple_width_;
      float mean_square = 0.0f;
      for (std::size_t column = 0; column < prepared.ple_width_; ++column) {
        const float value = load_cpu_activation(
            prepared.workspace_.context_projection_scaled, base + column);
        mean_square += value * value;
      }
      mean_square /= static_cast<float>(prepared.ple_width_);
      const float inv_rms = 1.0f / std::sqrt(mean_square + prepared.epsilon_);
      for (std::size_t column = 0; column < prepared.ple_width_; ++column)
        store_cpu_activation(
            prepared.workspace_.context_projection_normalized, base + column,
            load_cpu_activation(prepared.workspace_.context_projection_scaled,
                                base + column) *
                inv_rms * norm[column]);
    }
  }
  const auto count = prepared.packed_rows_ * prepared.packed_ple_width_;
  for (std::size_t index = 0; index < count; ++index)
    store_cpu_activation(
        prepared.output_, index,
        (load_cpu_activation(prepared.workspace_.token_identity_scaled, index) +
         load_cpu_activation(prepared.workspace_.context_projection_normalized,
                             index)) *
            combine_scale);
}

} // namespace vulformer
