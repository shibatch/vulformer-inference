#include "execution/architectures/paged_transformer/gpt_oss/cpu_float32_gpt_oss_sliding_attention.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {
CpuFloat32GptOssAttentionConfig tiny_config(int sliding_window) {
  CpuFloat32GptOssAttentionConfig config;
  config.sliding_window = static_cast<std::size_t>(sliding_window);
  return config;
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
    throw std::runtime_error(std::string("invalid GPT-OSS sliding ") + name);
}
bool overlap(const TensorHandle &a, const TensorHandle &b) {
  const auto a_end = checked::try_add(a.offset_bytes(), a.desc().byte_size);
  const auto b_end = checked::try_add(b.offset_bytes(), b.desc().byte_size);
  if (!a_end || !b_end)
    throw std::runtime_error("GPT-OSS sliding tensor range overflows");
  return a.storage() == b.storage() && a.offset_bytes() < b_end.value() &&
         b.offset_bytes() < a_end.value();
}
} // namespace

class PreparedCpuFloat32GptOssSlidingAttention::Impl {
public:
  Impl(CpuFloat32GptOssAttentionConfig config,
       RequestPagedKvLayerAuthorization authorization,
       std::span<const int> positions, ModelExecutionTensorBinding input,
       CpuFloat32GptOssAttentionParameters parameters,
       CpuFloat32GptOssSlidingAttentionWorkspace workspace,
       ModelExecutionTensorBinding output,
       PagedCachedAttentionVisibility visibility, int layer, int tile_tokens
#ifdef VULFORMER_ENABLE_VULKAN
       , std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
       std::optional<RequestPagedKvLayerAuthorization> gpu_reader
#endif
       )
      : config(config), positions(positions.begin(), positions.end()),
        input(std::move(input)), parameters(std::move(parameters)),
        workspace(std::move(workspace)), output(std::move(output)) {
    const auto hidden = config.hidden_width;
    const auto query_heads = config.query_head_count;
    const auto kv_heads = config.kv_head_count;
    const auto head_dimension = config.head_dimension;
    const auto query_width = checked::try_multiply(query_heads, head_dimension);
    const auto kv_width = checked::try_multiply(kv_heads, head_dimension);
    const auto hidden_bytes = checked::try_multiply(hidden, sizeof(float));
    const auto input_bytes = hidden_bytes
                                 ? checked::try_multiply(this->positions.size(),
                                                         hidden_bytes.value())
                                 : checked::Result<std::size_t>::failure();
    if (!authorization.live_for_preparation() ||
        authorization.layer() != layer || layer < 0 ||
        (visibility == PagedCachedAttentionVisibility::SlidingCausal
             ? config.sliding_window == 0
             : config.sliding_window != 0) ||
        !hidden || !query_heads || !kv_heads || !head_dimension ||
        head_dimension % 2 || query_heads % kv_heads ||
        hidden > static_cast<std::size_t>(INT64_MAX) ||
        query_heads > static_cast<std::size_t>(INT64_MAX) ||
        kv_heads > static_cast<std::size_t>(INT64_MAX) ||
        head_dimension > static_cast<std::size_t>(INT64_MAX) || !query_width ||
        query_width.value() > static_cast<std::size_t>(INT64_MAX) ||
        !kv_width || kv_width.value() > static_cast<std::size_t>(INT64_MAX) ||
        !hidden_bytes ||
        config.sliding_window > static_cast<std::size_t>(INT_MAX) ||
        !std::isfinite(config.rope_theta) || config.rope_theta <= 0.0f ||
        !std::isfinite(config.rope_factor) || config.rope_factor < 1.0f ||
        !std::isfinite(config.rope_beta_fast) ||
        !std::isfinite(config.rope_beta_slow) ||
        config.rope_beta_fast <= config.rope_beta_slow ||
        config.rope_beta_slow <= 0.0f || !config.original_context_length ||
        tile_tokens <= 0 || this->positions.empty() ||
        this->positions.size() > static_cast<size_t>(INT_MAX) || !input_bytes)
      throw std::runtime_error(
          "invalid GPT-OSS sliding authorization/configuration");
    const int64_t r = static_cast<int64_t>(this->positions.size());
    const int64_t H = static_cast<int64_t>(hidden);
    const int64_t QH = static_cast<int64_t>(query_heads);
    const int64_t KVH = static_cast<int64_t>(kv_heads);
    const int64_t D = static_cast<int64_t>(head_dimension);
    require(this->input, ModelExecutionTensorBindingRole::Input, {r, H},
            "input");
    require(this->output, ModelExecutionTensorBindingRole::Output, {r, H},
            "output");
    const std::vector<
        std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
        ps{{&this->parameters.query_weight, {QH * D, H}},
           {&this->parameters.query_bias, {QH * D}},
           {&this->parameters.key_weight, {KVH * D, H}},
           {&this->parameters.key_bias, {KVH * D}},
           {&this->parameters.value_weight, {KVH * D, H}},
           {&this->parameters.value_bias, {KVH * D}},
           {&this->parameters.output_weight, {H, QH * D}},
           {&this->parameters.output_bias, {H}},
           {&this->parameters.sinks, {QH}}};
    for (const auto &[p, shape] : ps)
      require(*p, ModelExecutionTensorBindingRole::Parameter, shape,
              "parameter");
    const auto activation_mode = activation_storage_mode_from_dtype(
        this->workspace.query_projected.tensor().desc().dtype);
    const std::vector<
        std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
        activation_ws{{&this->workspace.query_projected, {r, QH, D}},
                      {&this->workspace.key_projected, {r, KVH, D}},
                      {&this->workspace.value_projected, {r, KVH, D}},
                      {&this->workspace.query_post_rope, {r, QH, D}},
                      {&this->workspace.key_post_rope, {r, KVH, D}}};
    const std::vector<
        std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
        float32_ws{{&this->workspace.paged_context, {r, QH, D}},
                   {&this->workspace.merged, {r, QH * D}}};
    std::vector<const ModelExecutionTensorBinding *> immutable{&this->input};
    for (const auto &[p, _] : ps)
      immutable.push_back(p);
    std::vector<ModelExecutionTensorBinding *> writable{&this->output};
    for (const auto &[w, shape] : activation_ws) {
      validate_cpu_activation_binding(*w,
                                      ModelExecutionTensorBindingRole::Output,
                                      activation_mode, shape,
                                      "invalid GPT-OSS sliding workspace");
      writable.push_back(w);
    }
    for (const auto &[w, shape] : float32_ws) {
      require(*w, ModelExecutionTensorBindingRole::Output, shape, "workspace");
      writable.push_back(w);
    }
    writable.push_back(&this->workspace.paged.weighted_values);
    writable.push_back(&this->workspace.paged.maxima);
    writable.push_back(&this->workspace.paged.denominators);
    if (this->workspace.paged.reduced_maxima)
      writable.push_back(&*this->workspace.paged.reduced_maxima);
    if (this->workspace.paged.reduced_denominators)
      writable.push_back(&*this->workspace.paged.reduced_denominators);
    if (this->workspace.paged.candidate_keys_float32)
      writable.push_back(&*this->workspace.paged.candidate_keys_float32);
    if (this->workspace.paged.candidate_values_float32)
      writable.push_back(&*this->workspace.paged.candidate_values_float32);
    for (size_t i = 0; i < writable.size(); ++i) {
      for (const auto *v : immutable)
        if (overlap(writable[i]->tensor(), v->tensor()))
          throw std::runtime_error(
              "GPT-OSS sliding writable aliases immutable");
      for (size_t j = i + 1; j < writable.size(); ++j)
        if (overlap(writable[i]->tensor(), writable[j]->tensor()))
          throw std::runtime_error("GPT-OSS sliding writable tensors overlap");
    }
    for (size_t i = 0; i < immutable.size(); ++i)
      for (size_t j = i + 1; j < immutable.size(); ++j)
        if (overlap(immutable[i]->tensor(), immutable[j]->tensor()))
          throw std::runtime_error("GPT-OSS sliding immutable roles overlap");
    cosine.resize(this->positions.size() * (D / 2));
    sine.resize(this->positions.size() * (D / 2));
    const auto rope = resolve_gpt_oss_rope_authority(config);
    for (int pair = 0; pair < D / 2; ++pair) {
      for (size_t row = 0; row < this->positions.size(); ++row) {
        const float angle = static_cast<float>(this->positions[row]) *
                            rope.inverse_frequencies[static_cast<size_t>(pair)];
        cosine[row * (D / 2) + pair] = std::cos(angle) * rope.magnitude;
        sine[row * (D / 2) + pair] = std::sin(angle) * rope.magnitude;
      }
    }
    CpuFloat32PagedCachedAttentionConfig paged_config{
        static_cast<int>(r),
        static_cast<int>(QH),
        static_cast<int>(KVH),
        static_cast<int>(D),
        static_cast<int>(D),
        visibility,
        static_cast<int>(this->config.sliding_window),
        1.0f / std::sqrt(float(D)),
        AttentionScoreTransform::None,
        0.0f,
        tile_tokens};
    request = authorization.request();
    transaction = authorization.transaction();
#ifdef VULFORMER_ENABLE_VULKAN
    if (static_cast<bool>(gpu_reservation) != gpu_reader.has_value())
      throw std::invalid_argument("GPT-OSS attention provider ownership mismatch");
    if (gpu_reservation) {
      if (!authorization.binds_reservation(*gpu_reservation) ||
          authorization.candidate_end() - authorization.candidate_begin() != r)
        throw std::invalid_argument("GPT-OSS GPU attention geometry mismatch");
      gpu.emplace(GpuResidentTransformerAttentionPlan{
          std::make_shared<RequestPagedKvLayerGrants>(
              std::move(authorization), std::move(*gpu_reader),
              *gpu_reservation),
          std::move(gpu_reservation), paged_config});
    } else
#endif
      paged = std::make_shared<const PreparedCpuFloat32PagedCachedAttention>(
          std::move(authorization), paged_config, this->positions,
          ModelExecutionTensorBinding::input(
              this->workspace.query_post_rope.tensor()),
          ModelExecutionTensorBinding::input(
              this->workspace.key_post_rope.tensor()),
          ModelExecutionTensorBinding::input(
              this->workspace.value_projected.tensor()),
          this->workspace.paged, this->workspace.paged_context,
          this->parameters.sinks);
  }
  CpuFloat32GptOssAttentionConfig config;
  std::vector<int> positions;
  ModelExecutionTensorBinding input;
  CpuFloat32GptOssAttentionParameters parameters;
  CpuFloat32GptOssSlidingAttentionWorkspace workspace;
  ModelExecutionTensorBinding output;
  std::vector<float> cosine, sine;
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> paged;
  RequestId request;
  std::uint64_t transaction = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  std::optional<GpuResidentTransformerAttentionPlan> gpu;
#endif
};

PreparedCpuFloat32GptOssSlidingAttention::
    PreparedCpuFloat32GptOssSlidingAttention(
        RequestPagedKvLayerAuthorization a, std::span<const int> p,
        ModelExecutionTensorBinding i,
        CpuFloat32GptOssAttentionParameters parameters,
        CpuFloat32GptOssSlidingAttentionWorkspace w,
        ModelExecutionTensorBinding o, int window, int tile)
    : impl_(std::make_unique<Impl>(
          tiny_config(window), std::move(a), p, std::move(i),
          std::move(parameters), std::move(w), std::move(o),
          PagedCachedAttentionVisibility::SlidingCausal, 0, tile
#ifdef VULFORMER_ENABLE_VULKAN
          , std::shared_ptr<VulkanKvRequestReservation>{},
          std::optional<RequestPagedKvLayerAuthorization>{}
#endif
          )) {}
PreparedCpuFloat32GptOssSlidingAttention::
    PreparedCpuFloat32GptOssSlidingAttention(
        RequestPagedKvLayerAuthorization a, std::span<const int> p,
        ModelExecutionTensorBinding i,
        CpuFloat32GptOssAttentionParameters parameters,
        CpuFloat32GptOssSlidingAttentionWorkspace w,
        ModelExecutionTensorBinding o,
        PagedCachedAttentionVisibility visibility, int window, int layer,
        int tile)
    : impl_(std::make_unique<Impl>(tiny_config(window), std::move(a), p,
                                   std::move(i), std::move(parameters),
                                   std::move(w), std::move(o), visibility,
                                   layer, tile
#ifdef VULFORMER_ENABLE_VULKAN
                                   , std::shared_ptr<VulkanKvRequestReservation>{},
                                   std::optional<RequestPagedKvLayerAuthorization>{}
#endif
                                   )) {}
PreparedCpuFloat32GptOssSlidingAttention::
    PreparedCpuFloat32GptOssSlidingAttention(
        CpuFloat32GptOssAttentionConfig config,
        RequestPagedKvLayerAuthorization a, std::span<const int> p,
        ModelExecutionTensorBinding i,
        CpuFloat32GptOssAttentionParameters parameters,
        CpuFloat32GptOssSlidingAttentionWorkspace w,
        ModelExecutionTensorBinding o,
        PagedCachedAttentionVisibility visibility, int layer, int tile)
#ifdef VULFORMER_ENABLE_VULKAN
    : PreparedCpuFloat32GptOssSlidingAttention(
          config, std::move(a), p, std::move(i), std::move(parameters),
          std::move(w), std::move(o), visibility, layer, tile, {}, {}) {}
#else
    : impl_(std::make_unique<Impl>(config, std::move(a), p, std::move(i),
                                   std::move(parameters), std::move(w),
                                   std::move(o), visibility, layer, tile)) {}
#endif

#ifdef VULFORMER_ENABLE_VULKAN
PreparedCpuFloat32GptOssSlidingAttention::
    PreparedCpuFloat32GptOssSlidingAttention(
        CpuFloat32GptOssAttentionConfig config,
        RequestPagedKvLayerAuthorization a, std::span<const int> p,
        ModelExecutionTensorBinding i,
        CpuFloat32GptOssAttentionParameters parameters,
        CpuFloat32GptOssSlidingAttentionWorkspace w,
        ModelExecutionTensorBinding o,
        PagedCachedAttentionVisibility visibility, int layer, int tile,
        std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
        std::optional<RequestPagedKvLayerAuthorization> gpu_reader)
    : impl_(std::make_unique<Impl>(config, std::move(a), p, std::move(i),
                                   std::move(parameters), std::move(w),
                                   std::move(o), visibility, layer, tile,
                                   std::move(gpu_reservation),
                                   std::move(gpu_reader)
                                   )) {}
#endif
PreparedCpuFloat32GptOssSlidingAttention::
    ~PreparedCpuFloat32GptOssSlidingAttention() = default;
const ModelExecutionTensorBinding &
PreparedCpuFloat32GptOssSlidingAttention::input() const noexcept {
  return impl_->input;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32GptOssSlidingAttention::output() const noexcept {
  return impl_->output;
}
const CpuFloat32GptOssSlidingAttentionWorkspace &
PreparedCpuFloat32GptOssSlidingAttention::workspace() const noexcept {
  return impl_->workspace;
}
RequestId PreparedCpuFloat32GptOssSlidingAttention::request() const noexcept {
  return impl_->request;
}
std::uint64_t
PreparedCpuFloat32GptOssSlidingAttention::transaction() const noexcept {
  return impl_->transaction;
}
const std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> &
PreparedCpuFloat32GptOssSlidingAttention::paged_attention() const noexcept {
  return impl_->paged;
}
#ifdef VULFORMER_ENABLE_VULKAN
const GpuResidentTransformerAttentionPlan *
PreparedCpuFloat32GptOssSlidingAttention::gpu_attention() const noexcept {
  return impl_->gpu ? &*impl_->gpu : nullptr;
}
#endif

void PreparedCpuFloat32GptOssSlidingAttention::apply_prepared_rope()
    const noexcept {
  const auto &s = *impl_;
  const auto QH = s.config.query_head_count;
  const auto KVH = s.config.kv_head_count;
  const auto D = s.config.head_dimension;
  for (size_t row = 0; row < s.positions.size(); ++row) {
    for (std::size_t head = 0; head < QH; ++head)
      for (std::size_t pair = 0; pair < D / 2; ++pair) {
        const size_t base = (row * QH + head) * D;
        const float c = s.cosine[row * (D / 2) + pair];
        const float z = s.sine[row * (D / 2) + pair];
        const float first = load_cpu_activation(s.workspace.query_projected,
                                                base + pair);
        const float second = load_cpu_activation(
            s.workspace.query_projected, base + pair + D / 2);
        store_cpu_activation(s.workspace.query_post_rope, base + pair,
                             first * c - second * z);
        store_cpu_activation(s.workspace.query_post_rope,
                             base + pair + D / 2,
                             second * c + first * z);
      }
    for (std::size_t head = 0; head < KVH; ++head)
      for (std::size_t pair = 0; pair < D / 2; ++pair) {
        const size_t base = (row * KVH + head) * D;
        const float c = s.cosine[row * (D / 2) + pair];
        const float z = s.sine[row * (D / 2) + pair];
        const float first = load_cpu_activation(s.workspace.key_projected,
                                                base + pair);
        const float second = load_cpu_activation(
            s.workspace.key_projected, base + pair + D / 2);
        store_cpu_activation(s.workspace.key_post_rope, base + pair,
                             first * c - second * z);
        store_cpu_activation(s.workspace.key_post_rope,
                             base + pair + D / 2,
                             second * c + first * z);
      }
  }
}

void PreparedCpuFloat32GptOssSlidingAttention::merge_prepared_context()
    const noexcept {
  const auto width =
      impl_->config.query_head_count * impl_->config.head_dimension;
  std::copy_n(read(impl_->workspace.paged_context),
              impl_->positions.size() * width, write(impl_->workspace.merged));
}

void PreparedCpuFloat32GptOssSlidingAttention::validate_prepared_output()
    const noexcept {
  const float *candidate = read(impl_->output);
  for (size_t i = 0; i < impl_->positions.size() * impl_->config.hidden_width;
       ++i)
    if (!std::isfinite(candidate[i]))
      ::vulformer::process_fatal_invariant("cpu float32 gpt oss sliding attention invariant");
}

void CpuFloat32GptOssSlidingAttentionExecutor::execute(
    const PreparedCpuFloat32GptOssSlidingAttention &prepared) const noexcept {
  const auto &s = *prepared.impl_;
  const auto H = s.config.hidden_width;
  const auto QH = s.config.query_head_count;
  const auto KVH = s.config.kv_head_count;
  const auto D = s.config.head_dimension;
  const auto linear = [&](const ModelExecutionTensorBinding &input,
                          const ModelExecutionTensorBinding &weight,
                          const ModelExecutionTensorBinding &bias,
                          const ModelExecutionTensorBinding &output,
                          std::size_t in_width,
                          std::size_t out_width) noexcept {
    const float *w = read(weight), *b = read(bias);
    for (size_t row = 0; row < s.positions.size(); ++row)
      for (std::size_t out = 0; out < out_width; ++out) {
        float sum = b[out];
        for (std::size_t in = 0; in < in_width; ++in)
          sum += load_cpu_activation(input, row * in_width + in) *
                 w[out * in_width + in];
        store_cpu_activation(output, row * out_width + out, sum);
      }
  };
  linear(s.input, s.parameters.query_weight, s.parameters.query_bias,
         s.workspace.query_projected, H, QH * D);
  linear(s.input, s.parameters.key_weight, s.parameters.key_bias,
         s.workspace.key_projected, H, KVH * D);
  linear(s.input, s.parameters.value_weight, s.parameters.value_bias,
         s.workspace.value_projected, H, KVH * D);
  prepared.apply_prepared_rope();
  CpuFloat32PagedCachedAttentionExecutor paged;
  paged.compute(*s.paged);
  prepared.merge_prepared_context();
  linear(s.workspace.merged, s.parameters.output_weight,
         s.parameters.output_bias, s.output, QH * D, H);
  prepared.validate_prepared_output();
  paged.publish(*s.paged);
}

} // namespace vulformer
