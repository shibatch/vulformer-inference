#include "execution/architectures/paged_transformer/gemma4/common/cpu_float32_gemma4_paged_attention.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {
namespace {
const float *read(const ModelExecutionTensorBinding &b) noexcept {
  const auto &storage = std::as_const(*b.tensor().storage());
  return reinterpret_cast<const float *>(storage.host_ptr() +
                                         b.tensor().offset_bytes());
}
float *write(const ModelExecutionTensorBinding &b) noexcept {
  return reinterpret_cast<float *>(b.tensor().storage()->host_ptr() +
                                   b.tensor().offset_bytes());
}
void require_float32(const ModelExecutionTensorBinding &b,
                     ModelExecutionTensorBindingRole role,
                     std::vector<int64_t> shape, const char *name) {
  b.validate();
  const auto &t = b.tensor();
  const auto *readable = std::as_const(*t.storage()).host_ptr();
  const auto *writable = t.storage()->host_ptr();
  if (b.role() != role || t.desc() != TensorDesc::f32(std::move(shape)) ||
      t.place() != Place::local_cpu() || !t.storage()->is_host_visible() ||
      !readable ||
      (role == ModelExecutionTensorBindingRole::Output && !writable) ||
      t.offset_bytes() % alignof(float))
    throw std::runtime_error(std::string("invalid Gemma 4 paged ") + name);
}
void require_activation(const ModelExecutionTensorBinding &binding,
                        ModelExecutionTensorBindingRole role,
                        ActivationStorageMode mode, std::vector<int64_t> shape,
                        const char *name) {
  validate_cpu_activation_binding(binding, role, mode, shape, name);
}
bool overlap(const TensorHandle &a, const TensorHandle &b) {
  const auto a_end = checked::try_add(a.offset_bytes(), a.desc().byte_size);
  const auto b_end = checked::try_add(b.offset_bytes(), b.desc().byte_size);
  if (!a_end || !b_end)
    throw std::runtime_error("Gemma 4 paged tensor range overflows");
  return a.storage() == b.storage() && a.offset_bytes() < b_end.value() &&
         b.offset_bytes() < a_end.value();
}
} // namespace

class PreparedCpuFloat32Gemma4PagedAttentionEnvelope::Impl {
public:
  Impl(std::optional<RequestPagedKvLayerAuthorization> authorization,
       CpuFloat32DenseSelfAttentionConfig config,
       std::span<const int> positions, ModelExecutionTensorBinding input,
       CpuFloat32Gemma4AttentionEnvelopeParameters parameters,
       CpuFloat32Gemma4PagedAttentionWorkspace workspace,
       ModelExecutionTensorBinding output, int layer, int tile_tokens
#ifdef VULFORMER_ENABLE_VULKAN
       ,
       std::optional<GpuResidentTransformerAttentionPlan> gpu_attention = {},
       bool gpu_candidate_page_resident = false
#endif
       )
      : config(std::move(config)),
        positions(positions.begin(), positions.end()), input(std::move(input)),
        parameters(std::move(parameters)), workspace(std::move(workspace)),
        output(std::move(output)), candidate_page_resident(
#ifdef VULFORMER_ENABLE_VULKAN
                                       gpu_candidate_page_resident
#else
                                       false
#endif
                                       ),
        query_projection(prepare_transformer_cpu_gemm(
            this->parameters.attention.query_weight,
            this->parameters.attention.query_bias, "Gemma 4 query")),
        output_projection(prepare_transformer_cpu_gemm(
            this->parameters.attention.output_weight,
            this->parameters.attention.output_bias, "Gemma 4 output"))
#ifdef VULFORMER_ENABLE_VULKAN
        ,
        gpu(std::move(gpu_attention))
#endif
  {
#ifdef VULFORMER_ENABLE_VULKAN
    if (authorization.has_value() == gpu.has_value())
      throw std::invalid_argument("Gemma 4 attention provider is ambiguous");
#endif
    if (authorization)
      candidate_page_resident = authorization->candidate_is_page_resident();
    if (!candidate_page_resident) {
      key_projection.emplace(prepare_transformer_cpu_gemm(
          this->parameters.attention.key_weight,
          this->parameters.attention.key_bias, "Gemma 4 key"));
      value_projection.emplace(prepare_transformer_cpu_gemm(
          this->parameters.attention.value_weight,
          this->parameters.attention.value_bias, "Gemma 4 value"));
    }
    const auto r = static_cast<int64_t>(this->positions.size());
    const auto h = static_cast<int64_t>(this->config.hidden_width());
    const auto qh = static_cast<int64_t>(this->config.query_head_count());
    const auto kh = static_cast<int64_t>(this->config.kv_head_count());
    const auto d = static_cast<int64_t>(this->config.head_dimension());
    const auto mode =
        activation_storage_mode_from_dtype(this->input.tensor().desc().dtype);
    require_activation(this->input, ModelExecutionTensorBindingRole::Input,
                       mode, {r, h}, "input");
    require_activation(this->output, ModelExecutionTensorBindingRole::Output,
                       mode, {r, h}, "output");
    const std::vector<
        std::pair<const ModelExecutionTensorBinding *, std::vector<int64_t>>>
        ps{{&this->parameters.input_norm_weight, {h}},
           {&this->parameters.attention.query_norm_weight, {d}},
           {&this->parameters.attention.key_norm_weight, {d}},
           {&this->parameters.post_attention_norm_weight, {h}}};
    for (const auto &[p, shape] : ps)
      require_float32(*p, ModelExecutionTensorBindingRole::Parameter, shape,
                      "parameter");
    const auto &a = this->parameters.attention;
    if (a.query_weight.logical_n() != static_cast<std::size_t>(qh * d) ||
        a.query_weight.logical_k() != static_cast<std::size_t>(h) ||
        a.key_weight.logical_n() != static_cast<std::size_t>(kh * d) ||
        a.key_weight.logical_k() != static_cast<std::size_t>(h) ||
        a.value_weight.logical_n() != static_cast<std::size_t>(kh * d) ||
        a.value_weight.logical_k() != static_cast<std::size_t>(h) ||
        a.output_weight.logical_n() != static_cast<std::size_t>(h) ||
        a.output_weight.logical_k() != static_cast<std::size_t>(qh * d))
      throw std::runtime_error("Gemma 4 paged physical weight is invalid");
    for (const auto *bias : {&this->parameters.attention.query_bias,
                             &this->parameters.attention.key_bias,
                             &this->parameters.attention.value_bias,
                             &this->parameters.attention.output_bias})
      if (*bias)
        throw std::runtime_error(
            "Gemma 4 pinned paged attention has unexpected bias");
    const std::vector<
        std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
        ws{{&this->workspace.attention_pre_norm, {r, h}},
           {&this->workspace.query_projected, {r, qh, d}},
           {&this->workspace.key_projected, {r, kh, d}},
           {&this->workspace.value_projected, {r, kh, d}},
           {&this->workspace.query_post_norm, {r, qh, d}},
           {&this->workspace.key_post_norm, {r, kh, d}},
           {&this->workspace.value_post_norm, {r, kh, d}},
           {&this->workspace.query_post_rope, {r, qh, d}},
           {&this->workspace.key_post_rope, {r, kh, d}},
           {&this->workspace.paged_context, {r, qh, d}},
           {&this->workspace.merged, {r, qh * d}},
           {&this->workspace.attention_projection, {r, h}},
           {&this->workspace.attention_post_norm, {r, h}}};
    std::vector<const ModelExecutionTensorBinding *> immutable{&this->input};
    for (const auto &[p, _] : ps)
      immutable.push_back(p);
    for (const auto *weight :
         {&a.query_weight, &a.key_weight, &a.value_weight, &a.output_weight})
      if (const auto *binding = weight->float32_binding_if())
        immutable.push_back(binding);
    std::vector<ModelExecutionTensorBinding *> writable{&this->output};
    for (const auto &[w, shape] : ws) {
      if (w == &this->workspace.paged_context)
        require_float32(*w, ModelExecutionTensorBindingRole::Output, shape,
                        "workspace");
      else
        require_activation(*w, ModelExecutionTensorBindingRole::Output, mode,
                           shape, "workspace");
      writable.push_back(w);
    }
    writable.insert(writable.end(), {&this->workspace.paged.weighted_values,
                                     &this->workspace.paged.maxima,
                                     &this->workspace.paged.denominators});
    if (this->workspace.paged.reduced_maxima)
      writable.push_back(&*this->workspace.paged.reduced_maxima);
    if (this->workspace.paged.reduced_denominators)
      writable.push_back(&*this->workspace.paged.reduced_denominators);
    for (std::size_t i = 0; i < writable.size(); ++i) {
      for (const auto *v : immutable)
        if (overlap(writable[i]->tensor(), v->tensor()))
          throw std::runtime_error("Gemma 4 paged writable aliases immutable");
      for (std::size_t j = i + 1; j < writable.size(); ++j)
        if (overlap(writable[i]->tensor(), writable[j]->tensor()))
          throw std::runtime_error("Gemma 4 paged writable roles overlap");
    }
    const auto rotary = this->config.rotary_dimension();
    cosine.resize(static_cast<std::size_t>(r) * rotary / 2);
    sine.resize(cosine.size());
    for (std::size_t row = 0; row < static_cast<std::size_t>(r); ++row)
      for (std::size_t pair = 0; pair < rotary / 2; ++pair) {
        const auto frequencies = this->config.rope_inverse_frequencies();
        const float inverse =
            frequencies.empty()
                ? std::pow(
                      this->config.rope_theta(),
                      -2.0f * static_cast<float>(pair) /
                          static_cast<float>(this->config.head_dimension()))
                : frequencies[pair];
        const float angle = static_cast<float>(this->positions[row]) * inverse;
        cosine[row * rotary / 2 + pair] = std::cos(angle);
        sine[row * rotary / 2 + pair] = std::sin(angle);
      }
    if (authorization)
      paged = std::make_shared<PreparedCpuFloat32PagedCachedAttention>(
        std::move(*authorization),
        CpuFloat32PagedCachedAttentionConfig{
            static_cast<int>(r), static_cast<int>(qh), static_cast<int>(kh),
            static_cast<int>(d), static_cast<int>(d),
            this->config.visibility() ==
                    CpuFloat32DenseCausalVisibility::Sliding
                ? PagedCachedAttentionVisibility::SlidingCausal
                : PagedCachedAttentionVisibility::FullCausal,
            static_cast<int>(this->config.sliding_window()),
            this->config.score_scale(), AttentionScoreTransform::None, 0.0f,
            tile_tokens},
        this->positions,
        ModelExecutionTensorBinding::input(
            this->workspace.query_post_rope.tensor()),
        ModelExecutionTensorBinding::input(
            this->workspace.key_post_rope.tensor()),
        ModelExecutionTensorBinding::input(
            this->workspace.value_post_norm.tensor()),
        this->workspace.paged, this->workspace.paged_context);
  }
  CpuFloat32DenseSelfAttentionConfig config;
  std::vector<int> positions;
  ModelExecutionTensorBinding input;
  CpuFloat32Gemma4AttentionEnvelopeParameters parameters;
  CpuFloat32Gemma4PagedAttentionWorkspace workspace;
  ModelExecutionTensorBinding output;
  std::vector<float> cosine, sine;
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> paged;
#ifdef VULFORMER_ENABLE_VULKAN
  std::optional<GpuResidentTransformerAttentionPlan> gpu;
#endif
  bool candidate_page_resident = false;
  PreparedGemm query_projection, output_projection;
  std::optional<PreparedGemm> key_projection, value_projection;
};

PreparedCpuFloat32Gemma4PagedAttentionEnvelope::
    PreparedCpuFloat32Gemma4PagedAttentionEnvelope(
        RequestPagedKvLayerAuthorization a,
        CpuFloat32DenseSelfAttentionConfig c, std::span<const int> p,
        ModelExecutionTensorBinding i,
        CpuFloat32Gemma4AttentionEnvelopeParameters parameters,
        CpuFloat32Gemma4PagedAttentionWorkspace w,
        ModelExecutionTensorBinding o, int layer, int tile)
    : impl_(std::make_unique<Impl>(
                                   std::optional<RequestPagedKvLayerAuthorization>(
                                       std::move(a)),
                                   std::move(c), p, std::move(i),
                                   std::move(parameters), std::move(w),
                                   std::move(o), layer, tile)) {}
#ifdef VULFORMER_ENABLE_VULKAN
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::
    PreparedCpuFloat32Gemma4PagedAttentionEnvelope(
        GpuResidentTransformerAttentionPlan attention,
        bool candidate_page_resident, CpuFloat32DenseSelfAttentionConfig c,
        std::span<const int> p, ModelExecutionTensorBinding i,
        CpuFloat32Gemma4AttentionEnvelopeParameters parameters,
        CpuFloat32Gemma4PagedAttentionWorkspace w,
        ModelExecutionTensorBinding o, int layer)
    : impl_(std::make_unique<Impl>(
          std::nullopt, std::move(c), p, std::move(i), std::move(parameters),
          std::move(w), std::move(o), layer, kCpuPagedCachedAttentionTileTokens,
          std::move(attention), candidate_page_resident)) {}
#endif
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::
    ~PreparedCpuFloat32Gemma4PagedAttentionEnvelope() = default;
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::input() const noexcept {
  return impl_->input;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::output() const noexcept {
  return impl_->output;
}
const CpuFloat32DenseSelfAttentionConfig &
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::config() const noexcept {
  return impl_->config;
}
const CpuFloat32Gemma4AttentionEnvelopeParameters &
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::parameters() const noexcept {
  return impl_->parameters;
}
const CpuFloat32Gemma4PagedAttentionWorkspace &
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::workspace() const noexcept {
  return impl_->workspace;
}
const std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> &
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::paged_attention()
    const noexcept {
  return impl_->paged;
}
std::span<const int>
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::positions() const noexcept {
  return impl_->positions;
}
#ifdef VULFORMER_ENABLE_VULKAN
const GpuResidentTransformerAttentionPlan *
PreparedCpuFloat32Gemma4PagedAttentionEnvelope::gpu_attention()
    const noexcept {
  return impl_->gpu ? &*impl_->gpu : nullptr;
}
#endif
bool PreparedCpuFloat32Gemma4PagedAttentionEnvelope::uses_resident_kv()
    const noexcept {
  return impl_->candidate_page_resident;
}

void CpuFloat32Gemma4PagedAttentionEnvelopeExecutor::execute_before_paged(
    const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &prepared)
    const noexcept {
  const auto &s = *prepared.impl_;
  const auto rows = s.positions.size(), h = s.config.hidden_width();
  const auto qh = s.config.query_head_count(), kh = s.config.kv_head_count();
  const auto d = s.config.head_dimension(),
             rotary = s.config.rotary_dimension();
  const auto norm = [&](const float *x, float *y, std::size_t count,
                        std::size_t width, const float *weight) noexcept {
    for (std::size_t row = 0; row < count; ++row) {
      float sum = 0.0f;
      for (std::size_t col = 0; col < width; ++col)
        sum += x[row * width + col] * x[row * width + col];
      const float scale = 1.0f / std::sqrt(sum / static_cast<float>(width) +
                                           s.config.rms_norm_epsilon());
      for (std::size_t col = 0; col < width; ++col)
        y[row * width + col] =
            x[row * width + col] * scale * (weight ? weight[col] : 1.0f);
    }
  };
  norm(read(s.input), write(s.workspace.attention_pre_norm), rows, h,
       read(s.parameters.input_norm_weight));
  s.query_projection.execute({write(s.workspace.query_projected),
                              read(s.workspace.attention_pre_norm),
                              static_cast<int>(rows),
                              {}});
  if (!s.candidate_page_resident) {
    s.key_projection->execute({write(s.workspace.key_projected),
                               read(s.workspace.attention_pre_norm),
                               static_cast<int>(rows),
                               {}});
    if (s.parameters.value_from_key_projection) {
      std::memcpy(write(s.workspace.value_projected),
                  read(s.workspace.key_projected),
                  rows * kh * d * sizeof(float));
    } else {
      s.value_projection->execute({write(s.workspace.value_projected),
                                   read(s.workspace.attention_pre_norm),
                                   static_cast<int>(rows),
                                   {}});
    }
  }
  norm(read(s.workspace.query_projected), write(s.workspace.query_post_norm),
       rows * qh, d, read(s.parameters.attention.query_norm_weight));
  if (!s.candidate_page_resident) {
    norm(read(s.workspace.key_projected), write(s.workspace.key_post_norm),
         rows * kh, d, read(s.parameters.attention.key_norm_weight));
    norm(read(s.workspace.value_projected), write(s.workspace.value_post_norm),
         rows * kh, d, nullptr);
  }
  const std::array pairs{
      std::pair{&s.workspace.query_post_norm, &s.workspace.query_post_rope},
      std::pair{&s.workspace.key_post_norm, &s.workspace.key_post_rope}};
  const auto pair_count = s.candidate_page_resident ? 1U : pairs.size();
  for (std::size_t pair_index = 0; pair_index < pair_count; ++pair_index) {
    const auto pair = pairs[pair_index];
    const std::size_t heads =
        pair.first == &s.workspace.query_post_norm ? qh : kh;
    const float *source = read(*pair.first);
    float *dest = write(*pair.second);
    std::copy_n(source, rows * heads * d, dest);
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t head = 0; head < heads; ++head)
        for (std::size_t index = 0; index < rotary / 2; ++index) {
          const auto base = (row * heads + head) * d;
          const float c = s.cosine[row * rotary / 2 + index],
                      z = s.sine[row * rotary / 2 + index];
          const float left = source[base + index],
                      right = source[base + d / 2 + index];
          dest[base + index] = left * c - right * z;
          dest[base + d / 2 + index] = right * c + left * z;
        }
  }
}

void CpuFloat32Gemma4PagedAttentionEnvelopeExecutor::execute_after_paged(
    const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &prepared)
    const noexcept {
  const auto &s = *prepared.impl_;
  const auto rows = s.positions.size(), h = s.config.hidden_width();
  const auto qh = s.config.query_head_count();
  const auto d = s.config.head_dimension();
  const auto norm = [&](const float *x, float *y, std::size_t count,
                        std::size_t width, const float *weight) noexcept {
    for (std::size_t row = 0; row < count; ++row) {
      float sum = 0.0f;
      for (std::size_t col = 0; col < width; ++col)
        sum += x[row * width + col] * x[row * width + col];
      const float scale = 1.0f / std::sqrt(sum / static_cast<float>(width) +
                                           s.config.rms_norm_epsilon());
      for (std::size_t col = 0; col < width; ++col)
        y[row * width + col] =
            x[row * width + col] * scale * (weight ? weight[col] : 1.0f);
    }
  };
  std::memcpy(write(s.workspace.merged), write(s.workspace.paged_context),
              rows * qh * d * sizeof(float));
  s.output_projection.execute({write(s.workspace.attention_projection),
                               read(s.workspace.merged),
                               static_cast<int>(rows),
                               {}});
  norm(read(s.workspace.attention_projection),
       write(s.workspace.attention_post_norm), rows, h,
       read(s.parameters.post_attention_norm_weight));
  const float *input = read(s.input),
              *post = read(s.workspace.attention_post_norm);
  float *output = write(s.output);
  for (std::size_t i = 0; i < rows * h; ++i)
    output[i] = input[i] + post[i];
}

void CpuFloat32Gemma4PagedAttentionEnvelopeExecutor::execute_qkv_norm_and_rope(
    const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &prepared)
    const noexcept {
  const auto &s = *prepared.impl_;
  const auto rows = s.positions.size();
  const auto qh = s.config.query_head_count(), kh = s.config.kv_head_count();
  const auto d = s.config.head_dimension(),
             rotary = s.config.rotary_dimension();
  const auto norm = [&](const ModelExecutionTensorBinding &source,
                        const ModelExecutionTensorBinding &destination,
                        std::size_t count, const float *weight) noexcept {
    for (std::size_t row = 0; row < count; ++row) {
      float sum = 0.0f;
      for (std::size_t col = 0; col < d; ++col)
        sum += load_cpu_activation(source, row * d + col) *
               load_cpu_activation(source, row * d + col);
      const float scale = 1.0f / std::sqrt(sum / static_cast<float>(d) +
                                           s.config.rms_norm_epsilon());
      for (std::size_t col = 0; col < d; ++col)
        store_cpu_activation(destination, row * d + col,
                             load_cpu_activation(source, row * d + col) *
                                 scale * (weight ? weight[col] : 1.0f));
    }
  };
  norm(s.workspace.query_projected, s.workspace.query_post_norm, rows * qh,
       read(s.parameters.attention.query_norm_weight));
  if (!s.candidate_page_resident) {
    norm(s.workspace.key_projected, s.workspace.key_post_norm, rows * kh,
         read(s.parameters.attention.key_norm_weight));
    norm(s.workspace.value_projected, s.workspace.value_post_norm, rows * kh,
         nullptr);
  }
  const std::array pairs{
      std::pair{&s.workspace.query_post_norm, &s.workspace.query_post_rope},
      std::pair{&s.workspace.key_post_norm, &s.workspace.key_post_rope}};
  const auto pair_count = s.candidate_page_resident ? 1U : pairs.size();
  for (std::size_t pair_index = 0; pair_index < pair_count; ++pair_index) {
    const auto pair = pairs[pair_index];
    const std::size_t heads =
        pair.first == &s.workspace.query_post_norm ? qh : kh;
    for (std::size_t index = 0; index < rows * heads * d; ++index)
      store_cpu_activation(*pair.second, index,
                           load_cpu_activation(*pair.first, index));
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t head = 0; head < heads; ++head)
        for (std::size_t index = 0; index < rotary / 2; ++index) {
          const auto base = (row * heads + head) * d;
          const float c = s.cosine[row * rotary / 2 + index];
          const float z = s.sine[row * rotary / 2 + index];
          const float left = load_cpu_activation(*pair.first, base + index);
          const float right =
              load_cpu_activation(*pair.first, base + d / 2 + index);
          store_cpu_activation(*pair.second, base + index,
                               left * c - right * z);
          store_cpu_activation(*pair.second, base + d / 2 + index,
                               right * c + left * z);
        }
  }
}

void CpuFloat32Gemma4PagedAttentionEnvelopeExecutor::execute(
    const PreparedCpuFloat32Gemma4PagedAttentionEnvelope &prepared)
    const noexcept {
  execute_before_paged(prepared);
  CpuFloat32PagedCachedAttentionExecutor{}.execute(*prepared.paged_attention());
  execute_after_paged(prepared);
}

} // namespace vulformer
