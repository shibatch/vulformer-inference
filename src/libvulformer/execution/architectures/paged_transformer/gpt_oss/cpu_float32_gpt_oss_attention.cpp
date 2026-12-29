#include "execution/architectures/paged_transformer/gpt_oss/cpu_float32_gpt_oss_attention.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {
std::size_t admitted_index_mul(std::size_t left, std::size_t right) noexcept {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    ::vulformer::process_fatal_invariant("cpu float32 gpt oss attention invariant");
  return result.value();
}
std::size_t admitted_index_add(std::size_t left, std::size_t right) noexcept {
  const auto result = checked::try_add(left, right);
  if (!result)
    ::vulformer::process_fatal_invariant("cpu float32 gpt oss attention invariant");
  return result.value();
}
const float *read(const ModelExecutionTensorBinding &b) noexcept {
  return reinterpret_cast<const float *>(b.tensor().storage()->host_ptr() +
                                         b.tensor().offset_bytes());
}
float *write(const ModelExecutionTensorBinding &b) noexcept {
  return reinterpret_cast<float *>(b.tensor().storage()->host_ptr() +
                                   b.tensor().offset_bytes());
}
void require(const ModelExecutionTensorBinding &b,
             ModelExecutionTensorBindingRole role, std::vector<int64_t> shape,
             const char *name) {
  b.validate();
  if (!is_local_host_pageable_float32_binding(
          b, role, TensorDesc::f32(std::move(shape))))
    throw std::runtime_error(std::string("invalid GPT-OSS ") + name);
}
bool overlaps(const TensorHandle &a, const TensorHandle &b) noexcept {
  return a.storage() == b.storage() &&
         a.offset_bytes() < b.offset_bytes() + b.desc().byte_size &&
         b.offset_bytes() < a.offset_bytes() + a.desc().byte_size;
}
std::size_t checked_rows(std::size_t rows, std::size_t head_dimension) {
  const auto rope_elements = checked::try_multiply(rows, head_dimension / 2);
  if (!rows || rows > static_cast<std::size_t>(INT64_MAX) ||
      head_dimension < 2 || head_dimension % 2 || !rope_elements)
    throw std::runtime_error("GPT-OSS row count is invalid");
  return rows;
}

} // namespace

class PreparedCpuFloat32GptOssAttention::Impl {
public:
  Impl(CpuFloat32GptOssAttentionConfig config, std::size_t rows,
       ModelExecutionTensorBinding input,
       CpuFloat32GptOssAttentionParameters parameters,
       CpuFloat32GptOssAttentionWorkspace workspace,
       ModelExecutionTensorBinding output)
      : config(validate_gpt_oss_attention_config(config)),
        rows(checked_rows(rows, this->config.head_dimension)),
        input(std::move(input)), parameters(std::move(parameters)),
        workspace(std::move(workspace)), output(std::move(output)),
        cosine(this->rows * (config.head_dimension / 2)),
        sine(this->rows * (config.head_dimension / 2)) {
    const auto H = static_cast<std::int64_t>(config.hidden_width);
    const auto QH = static_cast<std::int64_t>(config.query_head_count);
    const auto KVH = static_cast<std::int64_t>(config.kv_head_count);
    const auto D = static_cast<std::int64_t>(config.head_dimension);
    const auto r = static_cast<int64_t>(rows);
    require(this->input, ModelExecutionTensorBindingRole::Input, {r, H},
            "input");
    require(this->output, ModelExecutionTensorBindingRole::Output, {r, H},
            "output");
    const std::vector<
        std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
        parameter_shapes{{&this->parameters.query_weight, {QH * D, H}},
                         {&this->parameters.query_bias, {QH * D}},
                         {&this->parameters.key_weight, {KVH * D, H}},
                         {&this->parameters.key_bias, {KVH * D}},
                         {&this->parameters.value_weight, {KVH * D, H}},
                         {&this->parameters.value_bias, {KVH * D}},
                         {&this->parameters.output_weight, {H, QH * D}},
                         {&this->parameters.output_bias, {H}},
                         {&this->parameters.sinks, {QH}}};
    for (const auto &[binding, shape] : parameter_shapes)
      require(*binding, ModelExecutionTensorBindingRole::Parameter, shape,
              "parameter");
    const std::vector<
        std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
        workspace_shapes{{&this->workspace.query_projected, {r, QH, D}},
                         {&this->workspace.key_projected, {r, KVH, D}},
                         {&this->workspace.value_projected, {r, KVH, D}},
                         {&this->workspace.query_post_rope, {r, QH, D}},
                         {&this->workspace.key_post_rope, {r, KVH, D}},
                         {&this->workspace.raw_scores, {QH, r, r}},
                         {&this->workspace.scaled_scores, {QH, r, r}},
                         {&this->workspace.masked_scores, {QH, r, r}},
                         {&this->workspace.probabilities, {QH, r, r}},
                         {&this->workspace.context, {r, QH, D}},
                         {&this->workspace.merged, {r, QH * D}}};
    std::vector<ModelExecutionTensorBinding *> writable{&this->output};
    for (const auto &[binding, shape] : workspace_shapes) {
      require(*binding, ModelExecutionTensorBindingRole::Output, shape,
              "workspace");
      writable.push_back(binding);
    }
    std::vector<const ModelExecutionTensorBinding *> immutable{&this->input};
    for (const auto &[binding, _] : parameter_shapes)
      immutable.push_back(binding);
    for (std::size_t i = 0; i < writable.size(); ++i) {
      for (const auto *binding : immutable)
        if (overlaps(writable[i]->tensor(), binding->tensor()))
          throw std::runtime_error(
              "GPT-OSS writable tensor overlaps immutable tensor");
      for (std::size_t j = i + 1; j < writable.size(); ++j)
        if (overlaps(writable[i]->tensor(), writable[j]->tensor()))
          throw std::runtime_error("GPT-OSS writable tensors overlap");
    }
    const auto rope = resolve_gpt_oss_rope_authority(config);
    const auto rope_width = this->config.head_dimension / 2;
    for (std::size_t pair = 0; pair < rope_width; ++pair) {
      for (std::size_t row = 0; row < rows; ++row) {
        const float angle =
            static_cast<float>(row) * rope.inverse_frequencies[pair];
        cosine[row * rope_width + pair] = std::cos(angle) * rope.magnitude;
        sine[row * rope_width + pair] = std::sin(angle) * rope.magnitude;
      }
    }
  }
  CpuFloat32GptOssAttentionConfig config;
  std::size_t rows;
  ModelExecutionTensorBinding input;
  CpuFloat32GptOssAttentionParameters parameters;
  CpuFloat32GptOssAttentionWorkspace workspace;
  ModelExecutionTensorBinding output;
  std::vector<float> cosine, sine;
};

PreparedCpuFloat32GptOssAttention::PreparedCpuFloat32GptOssAttention(
    std::size_t rows, ModelExecutionTensorBinding input,
    CpuFloat32GptOssAttentionParameters parameters,
    CpuFloat32GptOssAttentionWorkspace workspace,
    ModelExecutionTensorBinding output)
    : PreparedCpuFloat32GptOssAttention(
          CpuFloat32GptOssAttentionConfig{}, rows, std::move(input),
          std::move(parameters), std::move(workspace), std::move(output)) {}

PreparedCpuFloat32GptOssAttention::PreparedCpuFloat32GptOssAttention(
    CpuFloat32GptOssAttentionConfig config, std::size_t rows,
    ModelExecutionTensorBinding input,
    CpuFloat32GptOssAttentionParameters parameters,
    CpuFloat32GptOssAttentionWorkspace workspace,
    ModelExecutionTensorBinding output)
    : impl_(std::make_unique<Impl>(config, rows, std::move(input),
                                   std::move(parameters), std::move(workspace),
                                   std::move(output))) {}
PreparedCpuFloat32GptOssAttention::~PreparedCpuFloat32GptOssAttention() =
    default;
const ModelExecutionTensorBinding &
PreparedCpuFloat32GptOssAttention::input() const noexcept {
  return impl_->input;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32GptOssAttention::output() const noexcept {
  return impl_->output;
}
const CpuFloat32GptOssAttentionParameters &
PreparedCpuFloat32GptOssAttention::parameters() const noexcept {
  return impl_->parameters;
}
const CpuFloat32GptOssAttentionWorkspace &
PreparedCpuFloat32GptOssAttention::workspace() const noexcept {
  return impl_->workspace;
}

void CpuFloat32GptOssAttentionExecutor::execute(
    const PreparedCpuFloat32GptOssAttention &prepared) const noexcept {
  auto &s = *prepared.impl_;
  const auto H = s.config.hidden_width, QH = s.config.query_head_count,
             KVH = s.config.kv_head_count, D = s.config.head_dimension;
  const auto linear = [&](const ModelExecutionTensorBinding &input,
                          const ModelExecutionTensorBinding &weight,
                          const ModelExecutionTensorBinding &bias,
                          ModelExecutionTensorBinding &output,
                          std::size_t in_width, std::size_t out_width) {
    const float *x = read(input), *w = read(weight), *b = read(bias);
    float *y = write(output);
    for (std::size_t row = 0; row < s.rows; ++row)
      for (std::size_t out = 0; out < out_width; ++out) {
        float sum = b[out];
        for (std::size_t in = 0; in < in_width; ++in)
          sum += x[row * in_width + in] * w[out * in_width + in];
        y[row * out_width + out] = sum;
      }
  };
  linear(s.input, s.parameters.query_weight, s.parameters.query_bias,
         s.workspace.query_projected, H, QH * D);
  linear(s.input, s.parameters.key_weight, s.parameters.key_bias,
         s.workspace.key_projected, H, KVH * D);
  linear(s.input, s.parameters.value_weight, s.parameters.value_bias,
         s.workspace.value_projected, H, KVH * D);
  const float *q = read(s.workspace.query_projected);
  const float *k = read(s.workspace.key_projected);
  float *qr = write(s.workspace.query_post_rope);
  float *kr = write(s.workspace.key_post_rope);
  for (std::size_t row = 0; row < s.rows; ++row)
    for (std::size_t head = 0; head < QH; ++head)
      for (std::size_t pair = 0; pair < D / 2; ++pair) {
        const auto base = (row * QH + head) * D;
        const float c = s.cosine[row * (D / 2) + pair];
        const float z = s.sine[row * (D / 2) + pair];
        qr[base + pair] = q[base + pair] * c - q[base + pair + D / 2] * z;
        qr[base + pair + D / 2] =
            q[base + pair + D / 2] * c + q[base + pair] * z;
      }
  for (std::size_t row = 0; row < s.rows; ++row)
    for (std::size_t head = 0; head < KVH; ++head)
      for (std::size_t pair = 0; pair < D / 2; ++pair) {
        const auto base = (row * KVH + head) * D;
        const float c = s.cosine[row * (D / 2) + pair];
        const float z = s.sine[row * (D / 2) + pair];
        kr[base + pair] = k[base + pair] * c - k[base + pair + D / 2] * z;
        kr[base + pair + D / 2] =
            k[base + pair + D / 2] * c + k[base + pair] * z;
      }
  float *raw = write(s.workspace.raw_scores),
        *scaled = write(s.workspace.scaled_scores);
  float *masked = write(s.workspace.masked_scores),
        *prob = write(s.workspace.probabilities);
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const float *sinks = read(s.parameters.sinks);
  for (std::size_t head = 0; head < QH; ++head)
    for (std::size_t row = 0; row < s.rows; ++row) {
      float maximum = sinks[head];
      for (std::size_t key = 0; key < s.rows; ++key) {
        const auto index = admitted_index_add(
            admitted_index_mul(
                admitted_index_add(admitted_index_mul(head, s.rows), row),
                s.rows),
            key);
        const auto kv_head = head / (QH / KVH);
        float sum = 0.0f;
        for (std::size_t d = 0; d < D; ++d)
          sum +=
              qr[admitted_index_add(
                  admitted_index_mul(
                      admitted_index_add(admitted_index_mul(row, QH), head), D),
                  d)] *
              kr[admitted_index_add(
                  admitted_index_mul(
                      admitted_index_add(admitted_index_mul(key, KVH), kv_head),
                      D),
                  d)];
        raw[index] = sum;
        scaled[index] = sum * scale;
        const bool visible =
            key <= row &&
            (!s.config.sliding_window ||
             admitted_index_add(key, s.config.sliding_window) > row);
        masked[index] =
            visible ? scaled[index] : -std::numeric_limits<float>::infinity();
        maximum = std::max(maximum, masked[index]);
      }
      float denominator = std::exp(sinks[head] - maximum);
      const auto key_begin =
          s.config.sliding_window && row >= s.config.sliding_window
              ? row - s.config.sliding_window + 1
              : 0;
      for (std::size_t key = key_begin; key <= row; ++key) {
        const auto index = admitted_index_add(
            admitted_index_mul(
                admitted_index_add(admitted_index_mul(head, s.rows), row),
                s.rows),
            key);
        denominator += std::exp(masked[index] - maximum);
      }
      for (std::size_t key = 0; key < s.rows; ++key) {
        const auto index = admitted_index_add(
            admitted_index_mul(
                admitted_index_add(admitted_index_mul(head, s.rows), row),
                s.rows),
            key);
        prob[index] = key >= key_begin && key <= row
                          ? std::exp(masked[index] - maximum) / denominator
                          : 0.0f;
      }
    }
  const float *v = read(s.workspace.value_projected);
  float *context = write(s.workspace.context),
        *merged = write(s.workspace.merged);
  for (std::size_t row = 0; row < s.rows; ++row)
    for (std::size_t head = 0; head < QH; ++head)
      for (std::size_t d = 0; d < D; ++d) {
        const auto kv_head = head / (QH / KVH);
        float sum = 0.0f;
        const auto key_begin =
            s.config.sliding_window && row >= s.config.sliding_window
                ? row - s.config.sliding_window + 1
                : 0;
        for (std::size_t key = key_begin; key <= row; ++key)
          sum += prob[(head * s.rows + row) * s.rows + key] *
                 v[(key * KVH + kv_head) * D + d];
        context[(row * QH + head) * D + d] = sum;
        merged[row * (QH * D) + head * D + d] = sum;
      }
  linear(s.workspace.merged, s.parameters.output_weight,
         s.parameters.output_bias, s.output, QH * D, H);
}

} // namespace vulformer
