#include "execution/cpu_provider/cpu_gated_delta.hpp"
#include "execution/protocol/causal_convolution.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

// TensorDesc and the common activation validator own extent arithmetic and
// host-layout validation. This owner adds only operation-specific rank/roles.
void require_tensor(const ModelExecutionTensorBinding &binding,
                    ModelExecutionTensorBindingRole role, std::size_t rank) {
  const auto &shape = binding.tensor().desc().shape;
  if (shape.size() != rank ||
      std::any_of(shape.begin(), shape.end(), [](auto x) { return x <= 0; }))
    throw std::invalid_argument("gated delta requires positive tensor dimensions");
  validate_cpu_activation_binding(binding, role, ActivationStorageMode::Float32,
                                  shape, "gated delta requires host Float32 tensors");
}

// Mutable history must not overwrite input/parameters or an output while it is
// still consumed. The canonical view owner handles storage/range aliasing.
void require_disjoint(const ModelExecutionTensorBinding &writable,
                      const ModelExecutionTensorBinding &other) {
  if (model_execution_tensor_views_overlap(writable.tensor(), other.tensor()))
    throw std::invalid_argument("gated delta writable tensor overlaps another operand");
}

const float *read(const ModelExecutionTensorBinding &binding) noexcept {
  const auto &tensor = binding.tensor();
  return reinterpret_cast<const float *>(
      std::as_const(*tensor.storage()).host_ptr() + tensor.offset_bytes());
}

float *write(const ModelExecutionTensorBinding &binding) noexcept {
  const auto &tensor = binding.tensor();
  return reinterpret_cast<float *>(tensor.storage()->host_ptr() +
                                   tensor.offset_bytes());
}

} // namespace

PreparedCpuFloat32GatedDeltaGates::PreparedCpuFloat32GatedDeltaGates(
    ModelExecutionTensorBinding a, ModelExecutionTensorBinding b,
    ModelExecutionTensorBinding time_bias,
    ModelExecutionTensorBinding decay_log,
    ModelExecutionTensorBinding log_decay, ModelExecutionTensorBinding beta)
    : a_(std::move(a)), b_(std::move(b)), time_bias_(std::move(time_bias)),
      decay_log_(std::move(decay_log)), log_decay_(std::move(log_decay)),
      beta_(std::move(beta)) {
  for (const auto *binding : {&a_, &b_})
    require_tensor(*binding, ModelExecutionTensorBindingRole::Input, 2);
  for (const auto *binding : {&time_bias_, &decay_log_})
    require_tensor(*binding, ModelExecutionTensorBindingRole::Parameter, 1);
  for (const auto *binding : {&log_decay_, &beta_})
    require_tensor(*binding, ModelExecutionTensorBindingRole::Output, 2);
  const auto &shape = a_.tensor().desc().shape;
  if (b_.tensor().desc().shape != shape ||
      log_decay_.tensor().desc().shape != shape ||
      beta_.tensor().desc().shape != shape ||
      time_bias_.tensor().desc().shape[0] != shape[1] ||
      decay_log_.tensor().desc().shape[0] != shape[1])
    throw std::invalid_argument("gated delta gate tensor shapes disagree");
  rows_ = shape[0];
  heads_ = shape[1];
  for (const auto *destination : {&log_decay_, &beta_})
    for (const auto *operand :
         {&a_, &b_, &time_bias_, &decay_log_, &log_decay_, &beta_})
      if (destination != operand)
        require_disjoint(*destination, *operand);
}

void PreparedCpuFloat32GatedDeltaGates::execute() const noexcept {
  constexpr float kSoftplusLinearThreshold = 20.0F;
  const auto *a = read(a_), *b = read(b_);
  const auto *bias = read(time_bias_), *decay_log = read(decay_log_);
  auto *g = write(log_decay_), *beta = write(beta_);
  for (std::size_t row = 0; row < rows_; ++row)
    for (std::size_t head = 0; head < heads_; ++head) {
      const auto index = row * heads_ + head;
      const float time = a[index] + bias[head];
      const float softplus =
          time > kSoftplusLinearThreshold ? time : std::log1p(std::exp(time));
      g[index] = -std::exp(decay_log[head]) * softplus;
      beta[index] = cpu_float32_sigmoid(b[index]);
    }
}

PreparedCpuFloat32CausalDepthwiseConv1d::PreparedCpuFloat32CausalDepthwiseConv1d(
    ModelExecutionTensorBinding input, ModelExecutionTensorBinding weight,
    ModelExecutionTensorBinding history, ModelExecutionTensorBinding output,
    std::size_t dilation)
    : input_(std::move(input)), weight_(std::move(weight)),
      history_(std::move(history)), output_(std::move(output)), dilation_(dilation) {
  require_tensor(input_, ModelExecutionTensorBindingRole::Input, 2);
  require_tensor(weight_, ModelExecutionTensorBindingRole::Parameter, 2);
  require_tensor(history_, ModelExecutionTensorBindingRole::Output, 2);
  require_tensor(output_, ModelExecutionTensorBindingRole::Output, 2);
  const auto &shape = input_.tensor().desc().shape;
  const auto &weights = weight_.tensor().desc().shape;
  const auto &history_shape = history_.tensor().desc().shape;
  if (causal_convolution_history_width(static_cast<std::size_t>(weights[1]), dilation_) !=
          static_cast<std::size_t>(history_shape[1]) ||
      shape[1] != weights[0] || shape[1] != history_shape[0] ||
      output_.tensor().desc().shape != shape)
    throw std::invalid_argument("causal convolution tensor shapes disagree");
  rows_ = shape[0];
  channels_ = shape[1];
  kernel_ = weights[1];
  history_width_ = history_shape[1];
  for (const auto *destination : {&history_, &output_})
    for (const auto *operand : {&input_, &weight_, &history_, &output_})
      if (destination != operand)
        require_disjoint(*destination, *operand);
}

void PreparedCpuFloat32CausalDepthwiseConv1d::execute(
    std::span<float> prefix_checkpoints) const noexcept {
  const auto *input = read(input_);
  const auto *weight = read(weight_);
  auto *history = write(history_);
  auto *output = write(output_);
  // Keep the source history even for a one-token invocation.
  const auto history_size = channels_ * history_width_;
  if (!prefix_checkpoints.empty() &&
      (prefix_checkpoints.size() / history_size != rows_ - 1 ||
       prefix_checkpoints.size() % history_size))
    process_fatal_invariant("causal convolution prefix checkpoint extent");
  for (std::size_t row = 0; row < rows_; ++row) {
    for (std::size_t channel = 0; channel < channels_; ++channel) {
      auto *head = history + channel * history_width_;
      std::move(head + 1, head + history_width_, head);
      head[history_width_ - 1] = input[row * channels_ + channel];
      float result = 0.0F;
      for (std::size_t tap = 0; tap < kernel_; ++tap)
        result += head[tap * dilation_] * weight[channel * kernel_ + tap];
      output[row * channels_ + channel] = result;
    }
    if (!prefix_checkpoints.empty() && row + 1 < rows_)
      std::copy_n(history, history_size, prefix_checkpoints.data() + row * history_size);
  }
}

PreparedCpuFloat32GatedDeltaRule::PreparedCpuFloat32GatedDeltaRule(
    ModelExecutionTensorBinding query, ModelExecutionTensorBinding key,
    ModelExecutionTensorBinding value, ModelExecutionTensorBinding log_decay,
    ModelExecutionTensorBinding beta, ModelExecutionTensorBinding state,
    ModelExecutionTensorBinding output, GatedDeltaHeadOrder head_order)
    : head_order_(head_order), query_(std::move(query)), key_(std::move(key)),
      value_(std::move(value)),
      log_decay_(std::move(log_decay)), beta_(std::move(beta)),
      state_(std::move(state)), output_(std::move(output)) {
  for (const auto *binding : {&query_, &key_, &value_})
    require_tensor(*binding, ModelExecutionTensorBindingRole::Input, 3);
  for (const auto *binding : {&log_decay_, &beta_})
    require_tensor(*binding, ModelExecutionTensorBindingRole::Input, 2);
  require_tensor(state_, ModelExecutionTensorBindingRole::Output, 3);
  require_tensor(output_, ModelExecutionTensorBindingRole::Output, 3);
  const auto &q = query_.tensor().desc().shape;
  const auto &v = value_.tensor().desc().shape;
  const auto &g = log_decay_.tensor().desc().shape;
  const auto &s = state_.tensor().desc().shape;
  if (key_.tensor().desc().shape != q || output_.tensor().desc().shape != v ||
      beta_.tensor().desc().shape != g || q[0] != v[0] ||
      g[0] != v[0] || g[1] != v[1] || v[1] % q[1] != 0 ||
      s[0] != v[1] || s[1] != q[2] || s[2] != v[2])
    throw std::invalid_argument("gated delta tensor shapes disagree");
  rows_ = q[0];
  key_heads_ = q[1];
  value_heads_ = v[1];
  key_dim_ = q[2];
  value_dim_ = v[2];
  for (const auto *destination : {&state_, &output_})
    for (const auto *operand :
         {&query_, &key_, &value_, &log_decay_, &beta_, &state_, &output_})
      if (destination != operand)
        require_disjoint(*destination, *operand);
}

void PreparedCpuFloat32GatedDeltaRule::execute(
    std::span<float> prefix_checkpoints) const noexcept {
  const auto *query = read(query_);
  const auto *key = read(key_);
  const auto *value = read(value_);
  const auto *g = read(log_decay_);
  const auto *beta = read(beta_);
  auto *state = write(state_);
  auto *output = write(output_);
  const float query_scale = 1.0F / std::sqrt(static_cast<float>(key_dim_));
  // O(rows * value_heads * key_dim * value_dim), allocation-free and without
  // SIMD divisibility requirements. State decay precedes prediction, and the
  // output consumes the updated state, matching the recurrent delta rule.
  const auto state_size = value_heads_ * key_dim_ * value_dim_;
  if (!prefix_checkpoints.empty() &&
      (prefix_checkpoints.size() / state_size != rows_ - 1 ||
       prefix_checkpoints.size() % state_size))
    process_fatal_invariant("gated delta prefix checkpoint extent");
  for (std::size_t row = 0; row < rows_; ++row) {
    for (std::size_t head = 0; head < value_heads_; ++head) {
      const auto key_offset =
          (row * key_heads_ +
           gated_delta_key_head(head, key_heads_, value_heads_, head_order_)) *
          key_dim_;
      const auto value_offset = (row * value_heads_ + head) * value_dim_;
      auto *memory = state + head * key_dim_ * value_dim_;
      float query_squared = 0.0F, key_squared = 0.0F;
      for (std::size_t d = 0; d < key_dim_; ++d) {
        query_squared += query[key_offset + d] * query[key_offset + d];
        key_squared += key[key_offset + d] * key[key_offset + d];
      }
      const float query_inverse = 1.0F / std::sqrt(query_squared + kQueryKeyL2Epsilon);
      const float key_inverse = 1.0F / std::sqrt(key_squared + kQueryKeyL2Epsilon);
      const float decay = std::exp(g[row * value_heads_ + head]);
      for (std::size_t d = 0; d < key_dim_ * value_dim_; ++d)
        memory[d] *= decay;
      for (std::size_t column = 0; column < value_dim_; ++column) {
        float prediction = 0.0F;
        for (std::size_t d = 0; d < key_dim_; ++d)
          prediction += memory[d * value_dim_ + column] *
                        (key[key_offset + d] * key_inverse);
        const float delta = (value[value_offset + column] - prediction) *
                            beta[row * value_heads_ + head];
        float result = 0.0F;
        for (std::size_t d = 0; d < key_dim_; ++d) {
          auto &cell = memory[d * value_dim_ + column];
          cell += (key[key_offset + d] * key_inverse) * delta;
          result += cell * ((query[key_offset + d] * query_inverse) * query_scale);
        }
        output[value_offset + column] = result;
      }
    }
    if (!prefix_checkpoints.empty() && row + 1 < rows_)
      std::copy_n(state, state_size, prefix_checkpoints.data() + row * state_size);
  }
}

} // namespace vulformer
