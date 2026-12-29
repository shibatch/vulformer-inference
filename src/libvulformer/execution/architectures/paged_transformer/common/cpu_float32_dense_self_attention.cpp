#include "execution/architectures/paged_transformer/common/cpu_float32_dense_self_attention.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_rotary.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include <algorithm>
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

std::size_t admitted_index_mul(std::size_t left, std::size_t right) noexcept {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    ::vulformer::process_fatal_invariant("cpu float32 dense self attention invariant");
  return result.value();
}

std::size_t admitted_index_add(std::size_t left, std::size_t right) noexcept {
  const auto result = checked::try_add(left, right);
  if (!result)
    ::vulformer::process_fatal_invariant("cpu float32 dense self attention invariant");
  return result.value();
}

int64_t dimension(std::size_t value, const char *message) {
  if (value == 0 || value > static_cast<std::size_t>(INT64_MAX))
    throw std::runtime_error(message);
  return static_cast<int64_t>(value);
}

TensorHandle view(const TensorHandle &tensor, std::vector<int64_t> shape) {
  return TensorHandle(TensorDesc::f32(std::move(shape)), tensor.storage(),
                      tensor.offset_bytes(), tensor.accessible_size_bytes());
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
                    const TensorDesc &expected, const char *message) {
  binding.validate();
  if (binding.role() != ModelExecutionTensorBindingRole::Output ||
      binding.tensor().desc() != expected ||
      binding.tensor().place() != Place::local_cpu() ||
      !binding.tensor().storage()->is_host_storage() ||
      !binding.tensor().storage()->is_host_visible() ||
      !binding.tensor().storage()->host_ptr())
    throw std::runtime_error(message);
}

void require_input(const ModelExecutionTensorBinding &binding,
                   const TensorDesc &expected, const char *message) {
  binding.validate();
  if (binding.role() != ModelExecutionTensorBindingRole::Input ||
      binding.tensor().desc() != expected ||
      binding.tensor().place() != Place::local_cpu() ||
      !binding.tensor().storage()->is_host_storage() ||
      !binding.tensor().storage()->is_host_visible() ||
      !binding.tensor().storage()->host_ptr())
    throw std::runtime_error(message);
}

std::vector<const ModelExecutionTensorBinding *>
parameter_bindings(const CpuFloat32DenseSelfAttentionParameters &parameters) {
  std::vector<const ModelExecutionTensorBinding *> result{
      &parameters.query_norm_weight, &parameters.key_norm_weight};
  for (const auto *weight :
       {&parameters.query_weight, &parameters.key_weight,
        &parameters.value_weight, &parameters.output_weight})
    if (const auto *binding = weight->float32_binding_if())
      result.push_back(binding);
  for (const auto *optional : {&parameters.query_bias, &parameters.key_bias,
                               &parameters.value_bias, &parameters.output_bias})
    if (*optional)
      result.push_back(&optional->value());
  return result;
}

std::vector<const ModelExecutionTensorBinding *>
workspace_bindings(const CpuFloat32DenseSelfAttentionWorkspace &workspace) {
  return {&workspace.query_projected, &workspace.key_projected,
          &workspace.value_projected, &workspace.query_post_norm,
          &workspace.key_post_norm,   &workspace.value_post_norm,
          &workspace.query_post_rope, &workspace.key_post_rope,
          &workspace.raw_scores,      &workspace.scaled_scores,
          &workspace.masked_scores,   &workspace.probabilities,
          &workspace.context};
}

} // namespace

CpuFloat32DenseSelfAttentionConfig::CpuFloat32DenseSelfAttentionConfig(
    std::size_t sequence_length, std::size_t hidden_width,
    std::size_t query_head_count, std::size_t kv_head_count,
    std::size_t head_dimension, float partial_rotary_factor, float rope_theta,
    float rms_norm_epsilon, float score_scale,
    CpuFloat32DenseRotaryLayout rotary_layout,
    CpuFloat32DenseCausalVisibility visibility, std::size_t sliding_window,
    std::vector<float> rope_inverse_frequencies)
    : sequence_length_(sequence_length), hidden_width_(hidden_width),
      query_head_count_(query_head_count), kv_head_count_(kv_head_count),
      head_dimension_(head_dimension), rotary_dimension_(0),
      partial_rotary_factor_(partial_rotary_factor), rope_theta_(rope_theta),
      rope_inverse_frequencies_(std::move(rope_inverse_frequencies)),
      rms_norm_epsilon_(rms_norm_epsilon), score_scale_(score_scale),
      rotary_layout_(rotary_layout), visibility_(visibility),
      sliding_window_(sliding_window) {
  dimension(sequence_length_, "attention sequence length must be positive");
  dimension(hidden_width_, "attention hidden width must be positive");
  dimension(query_head_count_, "attention query head count must be positive");
  dimension(kv_head_count_, "attention KV head count must be positive");
  dimension(head_dimension_, "attention head dimension must be positive");
  if (query_head_count_ % kv_head_count_ != 0)
    throw std::runtime_error(
        "attention query heads must be divisible by KV heads");
  checked_mul(query_head_count_, head_dimension_,
              "attention query width overflow");
  checked_mul(kv_head_count_, head_dimension_, "attention KV width overflow");
  checked_mul(sequence_length_, hidden_width_, "attention input size overflow");
  checked_mul(checked_mul(query_head_count_, sequence_length_,
                          "attention score size overflow"),
              sequence_length_, "attention score size overflow");
  if (!std::isfinite(partial_rotary_factor_) ||
      partial_rotary_factor_ <= 0.0f || partial_rotary_factor_ > 1.0f)
    throw std::runtime_error("attention partial rotary factor is invalid");
  const double rotary = static_cast<double>(head_dimension_) *
                        static_cast<double>(partial_rotary_factor_);
  if (rotary != std::floor(rotary) || rotary > static_cast<double>(SIZE_MAX))
    throw std::runtime_error("attention rotary dimension is not integral");
  rotary_dimension_ = static_cast<std::size_t>(rotary);
  if (rotary_dimension_ == 0 || rotary_dimension_ % 2 != 0)
    throw std::runtime_error(
        "attention rotary dimension must be positive and even");
  if (!rope_inverse_frequencies_.empty() &&
      (rope_inverse_frequencies_.size() != rotary_dimension_ / 2 ||
       std::any_of(
           rope_inverse_frequencies_.begin(), rope_inverse_frequencies_.end(),
           [](float value) { return !std::isfinite(value) || value <= 0.0F; })))
    throw std::runtime_error(
        "attention materialized RoPE frequencies are invalid");
  if (head_dimension_ % 2 != 0)
    throw std::runtime_error(
        "attention split-half head dimension must be even");
  if (!std::isfinite(rope_theta_) || rope_theta_ <= 0.0f)
    throw std::runtime_error(
        "attention RoPE theta must be finite and positive");
  if (!std::isfinite(rms_norm_epsilon_) || rms_norm_epsilon_ <= 0.0f)
    throw std::runtime_error(
        "attention RMSNorm epsilon must be finite and positive");
  if (!std::isfinite(score_scale_) || score_scale_ <= 0.0f)
    throw std::runtime_error(
        "attention score scale must be finite and positive");
  if (rotary_layout_ != CpuFloat32DenseRotaryLayout::SplitHalfProportional)
    throw std::runtime_error("attention rotary layout is unsupported");
  if (visibility_ == CpuFloat32DenseCausalVisibility::Full) {
    if (sliding_window_ != 0)
      throw std::runtime_error("full attention must not specify a window");
  } else if (visibility_ == CpuFloat32DenseCausalVisibility::Sliding) {
    if (sliding_window_ == 0)
      throw std::runtime_error("sliding attention window is invalid");
  } else {
    throw std::runtime_error("attention visibility is unsupported");
  }
}

std::size_t
CpuFloat32DenseSelfAttentionConfig::sequence_length() const noexcept {
  return sequence_length_;
}
std::size_t CpuFloat32DenseSelfAttentionConfig::hidden_width() const noexcept {
  return hidden_width_;
}
std::size_t
CpuFloat32DenseSelfAttentionConfig::query_head_count() const noexcept {
  return query_head_count_;
}
std::size_t CpuFloat32DenseSelfAttentionConfig::kv_head_count() const noexcept {
  return kv_head_count_;
}
std::size_t
CpuFloat32DenseSelfAttentionConfig::head_dimension() const noexcept {
  return head_dimension_;
}
std::size_t
CpuFloat32DenseSelfAttentionConfig::rotary_dimension() const noexcept {
  return rotary_dimension_;
}
float CpuFloat32DenseSelfAttentionConfig::partial_rotary_factor()
    const noexcept {
  return partial_rotary_factor_;
}
float CpuFloat32DenseSelfAttentionConfig::rope_theta() const noexcept {
  return rope_theta_;
}
std::span<const float>
CpuFloat32DenseSelfAttentionConfig::rope_inverse_frequencies() const noexcept {
  return rope_inverse_frequencies_;
}
float CpuFloat32DenseSelfAttentionConfig::rms_norm_epsilon() const noexcept {
  return rms_norm_epsilon_;
}
float CpuFloat32DenseSelfAttentionConfig::score_scale() const noexcept {
  return score_scale_;
}
CpuFloat32DenseCausalVisibility
CpuFloat32DenseSelfAttentionConfig::visibility() const noexcept {
  return visibility_;
}
std::size_t
CpuFloat32DenseSelfAttentionConfig::sliding_window() const noexcept {
  return sliding_window_;
}
bool CpuFloat32DenseSelfAttentionConfig::key_is_visible(
    std::size_t query_position, std::size_t key_position) const noexcept {
  if (key_position > query_position)
    return false;
  return visibility_ == CpuFloat32DenseCausalVisibility::Full ||
         query_position - key_position < sliding_window_;
}

class PreparedCpuFloat32DenseSelfAttention::Impl {
public:
  Impl(CpuFloat32DenseSelfAttentionConfig config,
       ModelExecutionTensorBinding input,
       CpuFloat32DenseSelfAttentionParameters parameters,
       CpuFloat32DenseSelfAttentionWorkspace workspace,
       ModelExecutionTensorBinding output)
      : config(std::move(config)), input(std::move(input)),
        parameters(std::move(parameters)), workspace(std::move(workspace)),
        output(std::move(output)),
        query_projection(prepare_transformer_cpu_gemm(
            this->parameters.query_weight, this->parameters.query_bias,
            "dense attention query")),
        key_projection(prepare_transformer_cpu_gemm(this->parameters.key_weight,
                                                    this->parameters.key_bias,
                                                    "dense attention key")),
        value_projection(prepare_transformer_cpu_gemm(
            this->parameters.value_weight, this->parameters.value_bias,
            "dense attention value")),
        query_norm(ModelExecutionTensorBinding::input(view(
                       this->workspace.query_projected.tensor(),
                       {dimension(this->config.sequence_length() *
                                      this->config.query_head_count(),
                                  "attention query norm rows overflow"),
                        dimension(this->config.head_dimension(),
                                  "attention query norm width overflow")})),
                   this->parameters.query_norm_weight,
                   ModelExecutionTensorBinding::output(view(
                       this->workspace.query_post_norm.tensor(),
                       {dimension(this->config.sequence_length() *
                                      this->config.query_head_count(),
                                  "attention query norm rows overflow"),
                        dimension(this->config.head_dimension(),
                                  "attention query norm width overflow")})),
                   this->config.rms_norm_epsilon(), RmsNormWeightKind::Direct),
        key_norm(ModelExecutionTensorBinding::input(
                     view(this->workspace.key_projected.tensor(),
                          {dimension(this->config.sequence_length() *
                                         this->config.kv_head_count(),
                                     "attention key norm rows overflow"),
                           dimension(this->config.head_dimension(),
                                     "attention key norm width overflow")})),
                 this->parameters.key_norm_weight,
                 ModelExecutionTensorBinding::output(
                     view(this->workspace.key_post_norm.tensor(),
                          {dimension(this->config.sequence_length() *
                                         this->config.kv_head_count(),
                                     "attention key norm rows overflow"),
                           dimension(this->config.head_dimension(),
                                     "attention key norm width overflow")})),
                 this->config.rms_norm_epsilon(), RmsNormWeightKind::Direct),
        output_projection(prepare_transformer_cpu_gemm(
            this->parameters.output_weight, this->parameters.output_bias,
            "dense attention output")) {
    const auto sequence = dimension(this->config.sequence_length(),
                                    "attention sequence length overflow");
    const auto hidden = dimension(this->config.hidden_width(),
                                  "attention hidden width overflow");
    const auto query_width = dimension(this->config.query_head_count() *
                                           this->config.head_dimension(),
                                       "attention query width overflow");
    const auto kv_width =
        dimension(this->config.kv_head_count() * this->config.head_dimension(),
                  "attention KV width overflow");
    const auto score_rows = dimension(this->config.query_head_count() *
                                          this->config.sequence_length(),
                                      "attention score rows overflow");
    require_input(this->input, TensorDesc::f32({sequence, hidden}),
                  "attention input is invalid");
    require_output(this->output, TensorDesc::f32({sequence, hidden}),
                   "attention output is invalid");
    if (this->parameters.query_weight.logical_k() !=
            this->config.hidden_width() ||
        this->parameters.query_weight.logical_n() !=
            static_cast<std::size_t>(query_width) ||
        this->parameters.key_weight.logical_k() !=
            this->config.hidden_width() ||
        this->parameters.key_weight.logical_n() !=
            static_cast<std::size_t>(kv_width) ||
        this->parameters.value_weight.logical_k() !=
            this->config.hidden_width() ||
        this->parameters.value_weight.logical_n() !=
            static_cast<std::size_t>(kv_width) ||
        this->parameters.output_weight.logical_k() !=
            static_cast<std::size_t>(query_width) ||
        this->parameters.output_weight.logical_n() !=
            this->config.hidden_width())
      throw std::runtime_error("attention physical weight geometry is invalid");
    require_output(this->workspace.query_projected,
                   TensorDesc::f32({sequence, query_width}),
                   "attention query projection workspace is invalid");
    require_output(this->workspace.key_projected,
                   TensorDesc::f32({sequence, kv_width}),
                   "attention key projection workspace is invalid");
    require_output(this->workspace.value_projected,
                   TensorDesc::f32({sequence, kv_width}),
                   "attention value projection workspace is invalid");
    require_output(this->workspace.query_post_norm,
                   TensorDesc::f32({sequence, query_width}),
                   "attention query norm workspace is invalid");
    require_output(this->workspace.key_post_norm,
                   TensorDesc::f32({sequence, kv_width}),
                   "attention key norm workspace is invalid");
    require_output(this->workspace.value_post_norm,
                   TensorDesc::f32({sequence, kv_width}),
                   "attention value norm workspace is invalid");
    require_output(this->workspace.query_post_rope,
                   TensorDesc::f32({sequence, query_width}),
                   "attention query RoPE workspace is invalid");
    require_output(this->workspace.key_post_rope,
                   TensorDesc::f32({sequence, kv_width}),
                   "attention key RoPE workspace is invalid");
    for (const auto *binding :
         {&this->workspace.raw_scores, &this->workspace.scaled_scores,
          &this->workspace.masked_scores, &this->workspace.probabilities})
      require_output(*binding, TensorDesc::f32({score_rows, sequence}),
                     "attention score workspace is invalid");
    require_output(this->workspace.context,
                   TensorDesc::f32({sequence, query_width}),
                   "attention context workspace is invalid");

    const auto parameters_list = parameter_bindings(this->parameters);
    const auto workspaces = workspace_bindings(this->workspace);
    for (const auto *parameter : parameters_list) {
      parameter->validate();
      if (parameter->role() != ModelExecutionTensorBindingRole::Parameter)
        throw std::runtime_error("attention parameter has the wrong role");
      if (overlaps(parameter->tensor(), this->output.tensor()))
        throw std::runtime_error("attention parameter overlaps output");
    }
    if (overlaps(this->input.tensor(), this->output.tensor()))
      throw std::runtime_error("attention input overlaps output");
    for (std::size_t index = 0; index < workspaces.size(); ++index) {
      if (overlaps(workspaces[index]->tensor(), this->input.tensor()) ||
          overlaps(workspaces[index]->tensor(), this->output.tensor()))
        throw std::runtime_error(
            "attention workspace overlaps input or output");
      for (const auto *parameter : parameters_list)
        if (overlaps(workspaces[index]->tensor(), parameter->tensor()))
          throw std::runtime_error("attention workspace overlaps parameter");
      for (std::size_t other = index + 1; other < workspaces.size(); ++other)
        if (overlaps(workspaces[index]->tensor(), workspaces[other]->tensor()))
          throw std::runtime_error("attention workspaces overlap");
    }
  }

  CpuFloat32DenseSelfAttentionConfig config;
  ModelExecutionTensorBinding input;
  CpuFloat32DenseSelfAttentionParameters parameters;
  CpuFloat32DenseSelfAttentionWorkspace workspace;
  ModelExecutionTensorBinding output;
  PreparedGemm query_projection;
  PreparedGemm key_projection;
  PreparedGemm value_projection;
  PreparedCpuFloat32RmsNorm query_norm;
  PreparedCpuFloat32RmsNorm key_norm;
  PreparedGemm output_projection;
};

PreparedCpuFloat32DenseSelfAttention::PreparedCpuFloat32DenseSelfAttention(
    CpuFloat32DenseSelfAttentionConfig config,
    ModelExecutionTensorBinding input,
    CpuFloat32DenseSelfAttentionParameters parameters,
    CpuFloat32DenseSelfAttentionWorkspace workspace,
    ModelExecutionTensorBinding output)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(input),
                                   std::move(parameters), std::move(workspace),
                                   std::move(output))) {}

PreparedCpuFloat32DenseSelfAttention::~PreparedCpuFloat32DenseSelfAttention() =
    default;
const CpuFloat32DenseSelfAttentionConfig &
PreparedCpuFloat32DenseSelfAttention::config() const noexcept {
  return impl_->config;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32DenseSelfAttention::input() const noexcept {
  return impl_->input;
}
const CpuFloat32DenseSelfAttentionParameters &
PreparedCpuFloat32DenseSelfAttention::parameters() const noexcept {
  return impl_->parameters;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32DenseSelfAttention::output() const noexcept {
  return impl_->output;
}

void CpuFloat32DenseSelfAttentionExecutor::execute(
    const PreparedCpuFloat32DenseSelfAttention &prepared) const noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::CpuAttentionContinuation);
  const auto &state = *prepared.impl_;
  CpuFloat32DensePrimitiveExecutor dense;
  state.query_projection.execute(
      {write(state.workspace.query_projected),
       read(state.input),
       static_cast<int>(state.config.sequence_length()),
       {}});
  state.key_projection.execute(
      {write(state.workspace.key_projected),
       read(state.input),
       static_cast<int>(state.config.sequence_length()),
       {}});
  state.value_projection.execute(
      {write(state.workspace.value_projected),
       read(state.input),
       static_cast<int>(state.config.sequence_length()),
       {}});
  dense.execute(state.query_norm);
  dense.execute(state.key_norm);

  const auto sequence = state.config.sequence_length();
  const auto query_heads = state.config.query_head_count();
  const auto kv_heads = state.config.kv_head_count();
  const auto head_dimension = state.config.head_dimension();
  const auto query_width = query_heads * head_dimension;
  const auto kv_width = kv_heads * head_dimension;
  const auto *value_projected = read(state.workspace.value_projected);
  auto *value_norm = write(state.workspace.value_post_norm);
  for (std::size_t row = 0; row < sequence * kv_heads; ++row) {
    float mean_square = 0.0f;
    for (std::size_t column = 0; column < head_dimension; ++column) {
      const float value = value_projected[row * head_dimension + column];
      mean_square += value * value;
    }
    mean_square /= static_cast<float>(head_dimension);
    const float inverse =
        1.0f / std::sqrt(mean_square + state.config.rms_norm_epsilon());
    for (std::size_t column = 0; column < head_dimension; ++column)
      value_norm[row * head_dimension + column] =
          value_projected[row * head_dimension + column] * inverse;
  }

  // Proportional partial RoPE pairs across the full source head. Explicit
  // source tables and ordinary power frequencies share the canonical rotation.
  for (const auto pair : {std::pair{&state.workspace.query_post_norm,
                                    &state.workspace.query_post_rope},
                          std::pair{&state.workspace.key_post_norm,
                                    &state.workspace.key_post_rope}}) {
    const auto heads =
        pair.first == &state.workspace.query_post_norm ? query_heads : kv_heads;
    const auto elements = sequence * heads * head_dimension;
    const std::span<const float> source(read(*pair.first), elements);
    const std::span<float> destination(write(*pair.second), elements);
    const CpuRotaryGeometry geometry{sequence,
                                     heads,
                                     head_dimension,
                                     state.config.rotary_dimension(),
                                     0,
                                     head_dimension};
    const auto frequencies = state.config.rope_inverse_frequencies();
    if (frequencies.empty())
      execute_cpu_power_rotary(source, destination, geometry,
                               state.config.rope_theta(), 1.0f, true);
    else
      execute_cpu_rotary(source, destination, geometry, frequencies, 1.0f,
                         true);
  }

  const auto *query = read(state.workspace.query_post_rope);
  const auto *key = read(state.workspace.key_post_rope);
  auto *raw = write(state.workspace.raw_scores);
  auto *scaled = write(state.workspace.scaled_scores);
  auto *masked = write(state.workspace.masked_scores);
  auto *probability = write(state.workspace.probabilities);
  for (std::size_t head = 0; head < query_heads; ++head) {
    const auto kv_head = head / (query_heads / kv_heads);
    for (std::size_t query_row = 0; query_row < sequence; ++query_row) {
      float maximum = -std::numeric_limits<float>::infinity();
      for (std::size_t key_row = 0; key_row < sequence; ++key_row) {
        float score = 0.0f;
        const auto query_base =
            admitted_index_add(admitted_index_mul(query_row, query_width),
                               admitted_index_mul(head, head_dimension));
        const auto key_base =
            admitted_index_add(admitted_index_mul(key_row, kv_width),
                               admitted_index_mul(kv_head, head_dimension));
        for (std::size_t column = 0; column < head_dimension; ++column)
          score += query[query_base + column] * key[key_base + column];
        const auto index = admitted_index_add(
            admitted_index_mul(
                admitted_index_add(admitted_index_mul(head, sequence),
                                   query_row),
                sequence),
            key_row);
        raw[index] = score;
        scaled[index] = score * state.config.score_scale();
        const bool visible = state.config.key_is_visible(query_row, key_row);
        masked[index] =
            visible ? scaled[index] : -std::numeric_limits<float>::max();
        if (visible)
          maximum = std::max(maximum, masked[index]);
      }
      float denominator = 0.0f;
      for (std::size_t key_row = 0; key_row < sequence; ++key_row) {
        const auto index = admitted_index_add(
            admitted_index_mul(
                admitted_index_add(admitted_index_mul(head, sequence),
                                   query_row),
                sequence),
            key_row);
        if (state.config.key_is_visible(query_row, key_row)) {
          probability[index] = std::exp(masked[index] - maximum);
          denominator += probability[index];
        }
      }
      for (std::size_t key_row = 0; key_row < sequence; ++key_row) {
        const auto index = admitted_index_add(
            admitted_index_mul(
                admitted_index_add(admitted_index_mul(head, sequence),
                                   query_row),
                sequence),
            key_row);
        probability[index] = state.config.key_is_visible(query_row, key_row)
                                 ? probability[index] / denominator
                                 : 0.0f;
      }
    }
  }

  const auto *value = read(state.workspace.value_post_norm);
  auto *context = write(state.workspace.context);
  for (std::size_t row = 0; row < sequence; ++row)
    for (std::size_t head = 0; head < query_heads; ++head) {
      const auto kv_head = head / (query_heads / kv_heads);
      for (std::size_t column = 0; column < head_dimension; ++column) {
        float result = 0.0f;
        for (std::size_t key_row = 0; key_row < sequence; ++key_row) {
          const auto probability_index =
              (head * sequence + row) * sequence + key_row;
          const auto value_index =
              key_row * kv_width + kv_head * head_dimension + column;
          result += probability[probability_index] * value[value_index];
        }
        context[row * query_width + head * head_dimension + column] = result;
      }
    }
  state.output_projection.execute(
      {write(state.output),
       read(state.workspace.context),
       static_cast<int>(state.config.sequence_length()),
       {}});
}

} // namespace vulformer
