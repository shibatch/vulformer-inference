#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_complete_model_execution.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_physical_rendezvous_internal.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_request_transaction_internal.hpp"
#include "execution/vulkan_provider/vulkan_expert_batch.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#endif

#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_packed_cpu_model_package.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_paged_cached_attention_runnables.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "execution/cpu_provider/prepared_mxfp4_physical_gemm.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "scheduler/serving_scheduler_core.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

GptOssServiceExecutionCapability::GptOssServiceExecutionCapability(
    CpuAsyncExecutionRuntime &runtime, CpuExecutionProducer &producer,
    ServingSchedulerCore &scheduler, PhysicalGemmReadyBuckets &physical_ready,
    CpuPhysicalBatcher &physical_batcher, std::mutex &scheduler_mutex,
    std::mutex &producer_mutex
#ifdef VULFORMER_ENABLE_VULKAN
    ,
    TransformerVulkanBackend *vulkan_backend,
    std::shared_ptr<CpuAsyncExecutionRuntime> shared_cpu_runtime
#endif
    ) noexcept
    : runtime_(runtime), producer_(producer), scheduler_(scheduler),
      physical_ready_(physical_ready), physical_batcher_(physical_batcher),
      scheduler_mutex_(scheduler_mutex), producer_mutex_(producer_mutex)
#ifdef VULFORMER_ENABLE_VULKAN
      ,
      vulkan_backend_(vulkan_backend),
      shared_cpu_runtime_(std::move(shared_cpu_runtime))
#endif
{
}

CpuAsyncExecutionRuntime &
GptOssServiceExecutionCapability::runtime() const noexcept {
  return runtime_;
}

CpuExecutionProducer &
GptOssServiceExecutionCapability::producer() const noexcept {
  return producer_;
}

ServingSchedulerCore &
GptOssServiceExecutionCapability::scheduler() const noexcept {
  return scheduler_;
}

PhysicalGemmReadyBuckets &
GptOssServiceExecutionCapability::physical_ready() const noexcept {
  return physical_ready_;
}

CpuPhysicalBatcher &
GptOssServiceExecutionCapability::physical_batcher() const noexcept {
  return physical_batcher_;
}

std::unique_lock<std::mutex>
GptOssServiceExecutionCapability::lock_scheduler() const {
  return std::unique_lock<std::mutex>(scheduler_mutex_);
}

std::unique_lock<std::mutex>
GptOssServiceExecutionCapability::lock_producer() const {
  return std::unique_lock<std::mutex>(producer_mutex_);
}

#ifdef VULFORMER_ENABLE_VULKAN
TransformerVulkanBackend *
GptOssServiceExecutionCapability::vulkan_backend() const noexcept {
  return vulkan_backend_;
}

const std::shared_ptr<CpuAsyncExecutionRuntime> &
GptOssServiceExecutionCapability::shared_cpu_runtime() const noexcept {
  return shared_cpu_runtime_;
}
#endif

namespace {

using GptOssBoundCompletionRoute = gpt_oss_detail::BoundCompletionRoute;
using PreparedGptOssPhysicalProjection =
    gpt_oss_detail::PreparedPhysicalProjection;
using EmbeddingPlan = gpt_oss_detail::EmbeddingPlan;
using LayerPlan = gpt_oss_detail::LayerPlan;
using FinalizationPlan = gpt_oss_detail::FinalizationPlan;
using gpt_oss_detail::activate_expert_range;
using gpt_oss_detail::execute_physical_projection;
using gpt_oss_detail::make_physical_operation;
using gpt_oss_detail::physical_range;
using gpt_oss_detail::prepare_expert_order;
using gpt_oss_detail::scatter_weight_and_merge_experts;

std::size_t checked_multiply(std::size_t left, std::size_t right,
                             const char *diagnostic) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(diagnostic);
  return result.value();
}

std::size_t checked_add(std::size_t left, std::size_t right,
                        const char *diagnostic) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(diagnostic);
  return result.value();
}

const float *read(const ModelExecutionTensorBinding &binding) noexcept {
  return reinterpret_cast<const float *>(
      binding.tensor().storage()->host_ptr() + binding.tensor().offset_bytes());
}

std::uint64_t
storage_identity(const ModelExecutionTensorBinding &binding) noexcept {
  return static_cast<std::uint64_t>(
      reinterpret_cast<std::uintptr_t>(binding.tensor().storage().get()));
}

std::uint64_t semantic_identity(const ModelExecutionTensorBinding &weight,
                                std::size_t unit, PhysicalGemmSemantic semantic,
                                std::uint64_t discriminator = 0) noexcept {
  std::uint64_t result = 1469598103934665603ULL;
  const auto add = [&](std::uint64_t value) {
    result ^= value;
    result *= 1099511628211ULL;
  };
  add(storage_identity(weight));
  add(weight.tensor().offset_bytes());
  add(unit);
  add(static_cast<std::uint64_t>(semantic));
  add(discriminator);
  return result ? result : 1;
}

bool overlaps(const ModelExecutionTensorBinding &left,
              const ModelExecutionTensorBinding &right) noexcept {
  const auto &a = left.tensor();
  const auto &b = right.tensor();
  if (a.storage() != b.storage())
    return false;
  return a.offset_bytes() < b.offset_bytes() + b.desc().byte_size &&
         b.offset_bytes() < a.offset_bytes() + a.desc().byte_size;
}

void add_attention_parameters(
    std::vector<const ModelExecutionTensorBinding *> &all,
    const CpuFloat32GptOssAttentionParameters &p) {
  all.insert(all.end(), {&p.query_weight, &p.query_bias, &p.key_weight,
                         &p.key_bias, &p.value_weight, &p.value_bias,
                         &p.output_weight, &p.output_bias, &p.sinks});
}

void add_mlp_parameters(std::vector<const ModelExecutionTensorBinding *> &all,
                        const CpuFloat32RoutedExpertsParameters &p) {
  all.insert(all.end(),
             {&p.router_weight, &p.router_bias, &p.gate_up_bias, &p.down_bias});
  if (p.gate_up_weight.tensor().is_valid())
    all.push_back(&p.gate_up_weight);
  if (p.down_weight.tensor().is_valid())
    all.push_back(&p.down_weight);
}

void add_attention_workspace(
    std::vector<const ModelExecutionTensorBinding *> &all,
    const CpuFloat32GptOssSlidingAttentionWorkspace &w) {
  all.insert(all.end(),
             {&w.query_projected, &w.key_projected, &w.value_projected,
              &w.query_post_rope, &w.key_post_rope, &w.paged.weighted_values,
              &w.paged.maxima, &w.paged.denominators, &w.paged_context,
              &w.merged});
  if (w.paged.reduced_maxima)
    all.push_back(&*w.paged.reduced_maxima);
  if (w.paged.reduced_denominators)
    all.push_back(&*w.paged.reduced_denominators);
  if (w.paged.candidate_keys_float32)
    all.push_back(&*w.paged.candidate_keys_float32);
  if (w.paged.candidate_values_float32)
    all.push_back(&*w.paged.candidate_values_float32);
}

void add_routed_workspace(std::vector<const ModelExecutionTensorBinding *> &all,
                          const CpuFloat32RoutedExpertsWorkspace &w) {
  all.insert(all.end(), {&w.router_logits, &w.selected_weights, &w.gate_up,
                         &w.activated_gate, &w.gated_product, &w.expert_output,
                         &w.weighted_output});
}

void validate_complete_overlap(const GptOssModelPackage &model,
                               const GptOssCompleteRequestTensors &tensors) {
  std::vector<const ModelExecutionTensorBinding *> immutable{
      &model.global().token_embedding, &model.global().final_norm_weight,
      &model.global().lm_head};
  for (std::size_t layer = 0; layer < model.config().layer_count; ++layer) {
    const auto &p = model.layer(layer);
    immutable.push_back(&p.input_norm_weight);
    immutable.push_back(&p.post_attention_norm_weight);
    add_attention_parameters(immutable, p.attention);
    add_mlp_parameters(immutable, p.mlp);
  }
  std::vector<const ModelExecutionTensorBinding *> writable{
      &tensors.embedding_output, &tensors.final_norm, &tensors.logits};
  for (const auto &layer : tensors.layers) {
    writable.insert(writable.end(),
                    {&layer.input_norm, &layer.attention_output,
                     &layer.attention_residual, &layer.post_attention_norm,
                     &layer.routed_output, &layer.output});
    add_attention_workspace(writable, layer.attention);
    add_routed_workspace(writable, layer.routed);
  }
  for (const auto *binding : immutable)
    binding->validate();
  for (const auto *binding : writable)
    binding->validate();
  for (const auto *output : writable)
    for (const auto *parameter : immutable)
      if (overlaps(*output, *parameter))
        throw std::runtime_error(
            "GPT-OSS complete writable overlaps immutable parameter");
  for (std::size_t left = 0; left < writable.size(); ++left)
    for (std::size_t right = left + 1; right < writable.size(); ++right)
      if (overlaps(*writable[left], *writable[right]))
        throw std::runtime_error("GPT-OSS complete writable roles overlap");
}

void require_complete_output(const ModelExecutionTensorBinding &binding,
                             std::vector<std::int64_t> shape,
                             const char *name) {
  binding.validate();
  if (!is_local_host_pageable_float32_binding(
          binding, ModelExecutionTensorBindingRole::Output,
          TensorDesc::f32(std::move(shape))))
    throw std::invalid_argument(std::string("invalid GPT-OSS output: ") + name);
}

// Validates one retained GPT-OSS output in the package-selected representation.
void require_activation_output(const ModelExecutionTensorBinding &binding,
                               ActivationStorageMode mode,
                               std::vector<std::int64_t> shape,
                               const char *name) {
  try {
    validate_cpu_activation_binding(
        binding, ModelExecutionTensorBindingRole::Output, mode, shape, name);
  } catch (const std::exception &) {
    throw std::invalid_argument(std::string("invalid GPT-OSS output: ") + name);
  }
}

void validate_complete_request_preflight(
    const GptOssModelPackage &model, const RequestPagedKvState &paged,
    std::span<const std::int64_t> tokens,
    const GptOssCompleteRequestTensors &tensors, std::span<const int> mapping,
    bool continuing_prefill) {
  const auto &geometry = model.config();
  const auto rows = tokens.size();
  const auto committed = static_cast<std::size_t>(paged.committed_tokens());
  if ((continuing_prefill && !committed) ||
      (committed && rows != 1 && !continuing_prefill))
    throw std::invalid_argument(
        "GPT-OSS cached step kind or row count is invalid");
  if (committed > model.config().maximum_sequence_length ||
      rows > model.config().maximum_sequence_length - committed)
    throw std::invalid_argument("GPT-OSS sequence length is unsupported");
  for (const auto token : tokens)
    if (token < 0 ||
        static_cast<std::size_t>(token) >= model.config().vocabulary_size)
      throw std::invalid_argument("GPT-OSS token ID is out of range");
  if (mapping.size() != geometry.expert_count ||
      tensors.layers.size() != geometry.layer_count)
    throw std::invalid_argument("GPT-OSS dynamic inventory is incomplete");
  std::vector<bool> seen(geometry.expert_count);
  for (const int physical : mapping) {
    if (physical < 0 ||
        static_cast<std::size_t>(physical) >= geometry.expert_count ||
        seen[static_cast<std::size_t>(physical)])
      throw std::invalid_argument(
          "GPT-OSS expert mapping is not a permutation");
    seen[static_cast<std::size_t>(physical)] = true;
  }

  const auto r = static_cast<std::int64_t>(rows);
  const auto h = static_cast<std::int64_t>(geometry.hidden_width);
  const auto q = static_cast<std::int64_t>(geometry.query_head_count);
  const auto kv = static_cast<std::int64_t>(geometry.kv_head_count);
  const auto d = static_cast<std::int64_t>(geometry.head_dimension);
  const auto e = static_cast<std::int64_t>(geometry.expert_count);
  const auto k = static_cast<std::int64_t>(geometry.experts_per_token);
  const auto i = static_cast<std::int64_t>(geometry.intermediate_width);
  const auto v = static_cast<std::int64_t>(geometry.vocabulary_size);
  require_activation_output(tensors.embedding_output,
                            model.activation_storage(), {r, h}, "embedding");
  require_activation_output(tensors.final_norm, model.activation_storage(),
                            {r, h}, "final norm");
  require_complete_output(tensors.logits, {r, v}, "logits");
  std::vector<int> positions(rows);
  for (std::size_t row = 0; row < rows; ++row)
    positions[row] = static_cast<int>(committed + row);
  for (std::size_t index = 0; index < tensors.layers.size(); ++index) {
    const auto &layer = tensors.layers[index];
    for (const auto *binding :
         {&layer.input_norm, &layer.attention_output, &layer.attention_residual,
          &layer.post_attention_norm, &layer.routed_output})
      require_complete_output(*binding, {r, h}, "layer activation");
    require_activation_output(layer.output, model.activation_storage(), {r, h},
                              "layer output");
    const auto &attention = layer.attention;
    require_activation_output(attention.query_projected,
                              model.activation_storage(), {r, q, d}, "query");
    require_activation_output(attention.key_projected,
                              model.activation_storage(), {r, kv, d}, "key");
    require_activation_output(attention.value_projected,
                              model.activation_storage(), {r, kv, d}, "value");
    require_activation_output(attention.query_post_rope,
                              model.activation_storage(), {r, q, d},
                              "query RoPE");
    require_activation_output(attention.key_post_rope,
                              model.activation_storage(), {r, kv, d},
                              "key RoPE");
    require_complete_output(attention.paged_context, {r, q, d},
                            "paged context");
    require_complete_output(attention.merged, {r, q * d}, "attention merge");
    const bool sliding =
        geometry.layer_kinds[index] == GptOssAttentionKind::Sliding;
    const CpuFloat32PagedCachedAttentionConfig paged_config{
        static_cast<int>(rows),
        static_cast<int>(geometry.query_head_count),
        static_cast<int>(geometry.kv_head_count),
        static_cast<int>(geometry.head_dimension),
        static_cast<int>(geometry.head_dimension),
        sliding ? PagedCachedAttentionVisibility::SlidingCausal
                : PagedCachedAttentionVisibility::FullCausal,
        sliding ? static_cast<int>(geometry.sliding_window) : 0,
        1.0f / std::sqrt(static_cast<float>(geometry.head_dimension)),
        AttentionScoreTransform::None,
        0.0f,
        32};
    const auto tasks = static_cast<std::int64_t>(
        paged_cached_attention_task_count(paged_config, positions));
    require_complete_output(attention.paged.weighted_values, {tasks, d},
                            "attention weighted values");
    require_complete_output(attention.paged.maxima, {tasks},
                            "attention maxima");
    require_complete_output(attention.paged.denominators, {tasks},
                            "attention denominators");
    if (attention.paged.reduced_maxima.has_value() !=
        attention.paged.reduced_denominators.has_value())
      throw std::invalid_argument(
          "GPT-OSS attention reduced summaries are incomplete");
    if (attention.paged.reduced_maxima)
      require_complete_output(*attention.paged.reduced_maxima, {r, q},
                              "attention reduced maxima");
    if (attention.paged.reduced_denominators)
      require_complete_output(*attention.paged.reduced_denominators, {r, q},
                              "attention reduced denominators");
    const bool reduced_storage =
        model.activation_storage() != ActivationStorageMode::Float32;
    if (attention.paged.candidate_keys_float32.has_value() != reduced_storage ||
        attention.paged.candidate_values_float32.has_value() != reduced_storage)
      throw std::invalid_argument(
          "GPT-OSS attention conversion scratch is incomplete");
    if (attention.paged.candidate_keys_float32)
      require_complete_output(*attention.paged.candidate_keys_float32,
                              {r, kv, d}, "attention key conversion");
    if (attention.paged.candidate_values_float32)
      require_complete_output(*attention.paged.candidate_values_float32,
                              {r, kv, d}, "attention value conversion");
    const auto &routed = layer.routed;
    require_complete_output(routed.router_logits, {r, e}, "router logits");
    if (routed.selected_logical_experts.values().size() !=
        checked_multiply(rows, geometry.experts_per_token,
                         "GPT-OSS selected workspace overflows"))
      throw std::invalid_argument("invalid GPT-OSS selected-expert workspace");
    require_complete_output(routed.selected_weights, {r, k},
                            "selected weights");
    require_complete_output(routed.gate_up, {r, k, 2 * i}, "gate/up");
    for (const auto *binding : {&routed.activated_gate, &routed.gated_product})
      require_complete_output(*binding, {r, k, i}, "expert workspace");
    require_complete_output(routed.expert_output, {r, k, h}, "expert output");
    require_complete_output(routed.weighted_output, {r, k, h},
                            "weighted expert output");
  }
  validate_complete_overlap(model, tensors);
}

} // namespace

GptOssCompleteRequestTensors
make_gpt_oss_complete_request_tensors(std::size_t rows,
                                      std::size_t committed_tokens) {
  GptOssResolvedConfig config{
      128,
      6,
      4,
      1,
      32,
      4096,
      128,
      {GptOssAttentionKind::Sliding, GptOssAttentionKind::Full,
       GptOssAttentionKind::Sliding, GptOssAttentionKind::Full,
       GptOssAttentionKind::Sliding, GptOssAttentionKind::Full},
      1.0e-5f,
      150000.0f,
      4.0f,
      32.0f,
      1.0f,
      1024,
      false,
      true,
      8,
      4,
      128,
      7.0f,
      1024,
      false};
  return make_gpt_oss_complete_request_tensors(config, rows, committed_tokens);
}

GptOssCompleteRequestTensors make_gpt_oss_complete_request_tensors(
    const GptOssResolvedConfig &config, std::size_t rows,
    std::size_t committed_tokens, ActivationStorageMode storage_mode) {
  if (!rows || rows > config.maximum_sequence_length ||
      committed_tokens > config.maximum_sequence_length - rows ||
      config.layer_kinds.size() != config.layer_count)
    throw std::invalid_argument("invalid GPT-OSS request tensor geometry");
  const auto output = [](std::vector<std::int64_t> shape) {
    const auto desc = TensorDesc::f32(std::move(shape));
    auto storage = TensorStorage::make_host(
        Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
    std::memset(storage->host_ptr(), 0, storage->capacity_bytes());
    return ModelExecutionTensorBinding::output(
        TensorHandle(desc, std::move(storage), 0, desc.byte_size));
  };
  const auto activation = [storage_mode](std::vector<std::int64_t> shape) {
    const auto desc =
        TensorDesc(activation_tensor_dtype(storage_mode), std::move(shape));
    auto storage = TensorStorage::make_host(
        Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
    std::memset(storage->host_ptr(), 0, storage->capacity_bytes());
    return ModelExecutionTensorBinding::output(
        TensorHandle(desc, std::move(storage), 0, desc.byte_size));
  };
  const auto attention_workspace =
      [&](bool sliding) -> CpuFloat32GptOssSlidingAttentionWorkspace {
    std::vector<int> positions(rows);
    for (std::size_t row = 0; row < rows; ++row)
      positions[row] = static_cast<int>(committed_tokens + row);
    const CpuFloat32PagedCachedAttentionConfig paged_config{
        static_cast<int>(rows),
        static_cast<int>(config.query_head_count),
        static_cast<int>(config.kv_head_count),
        static_cast<int>(config.head_dimension),
        static_cast<int>(config.head_dimension),
        sliding ? PagedCachedAttentionVisibility::SlidingCausal
                : PagedCachedAttentionVisibility::FullCausal,
        sliding ? static_cast<int>(config.sliding_window) : 0,
        1.0f / std::sqrt(static_cast<float>(config.head_dimension)),
        AttentionScoreTransform::None,
        0.0f,
        32};
    const auto tasks = static_cast<std::int64_t>(
        paged_cached_attention_task_count(paged_config, positions));
    const auto q = static_cast<std::int64_t>(config.query_head_count);
    const auto kv = static_cast<std::int64_t>(config.kv_head_count);
    const auto d = static_cast<std::int64_t>(config.head_dimension);
    const bool reduced = storage_mode != ActivationStorageMode::Float32;
    return {activation({static_cast<std::int64_t>(rows), q, d}),
            activation({static_cast<std::int64_t>(rows), kv, d}),
            activation({static_cast<std::int64_t>(rows), kv, d}),
            activation({static_cast<std::int64_t>(rows), q, d}),
            activation({static_cast<std::int64_t>(rows), kv, d}),
            {output({tasks, d}), output({tasks}), output({tasks}),
             output({static_cast<std::int64_t>(rows), q}),
             output({static_cast<std::int64_t>(rows), q}),
             reduced ? std::optional<ModelExecutionTensorBinding>(
                           output({static_cast<std::int64_t>(rows), kv, d}))
                     : std::nullopt,
             reduced ? std::optional<ModelExecutionTensorBinding>(
                           output({static_cast<std::int64_t>(rows), kv, d}))
                     : std::nullopt},
            output({static_cast<std::int64_t>(rows), q, d}),
            output({static_cast<std::int64_t>(rows), q * d})};
  };
  const auto routed_workspace = [&]() -> CpuFloat32RoutedExpertsWorkspace {
    const auto selected =
        checked_multiply(rows, config.experts_per_token,
                         "GPT-OSS selected-index workspace overflow");
    auto ids = std::make_shared<CpuInt32Workspace::Storage>(selected);
    const auto r = static_cast<std::int64_t>(rows);
    const auto e = static_cast<std::int64_t>(config.expert_count);
    const auto k = static_cast<std::int64_t>(config.experts_per_token);
    const auto i = static_cast<std::int64_t>(config.intermediate_width);
    const auto h = static_cast<std::int64_t>(config.hidden_width);
    return {output({r, e}),    CpuInt32Workspace(ids, 0, selected),
            output({r, k}),    output({r, k, 2 * i}),
            output({r, k, i}), output({r, k, i}),
            output({r, k, h}), output({r, k, h})};
  };
  const auto layer_workspace =
      [&](bool sliding) -> GptOssCompleteLayerWorkspace {
    const auto h = static_cast<std::int64_t>(config.hidden_width);
    return {output({static_cast<std::int64_t>(rows), h}),
            attention_workspace(sliding),
            output({static_cast<std::int64_t>(rows), h}),
            output({static_cast<std::int64_t>(rows), h}),
            output({static_cast<std::int64_t>(rows), h}),
            routed_workspace(),
            output({static_cast<std::int64_t>(rows), h}),
            activation({static_cast<std::int64_t>(rows), h})};
  };
  std::vector<GptOssCompleteLayerWorkspace> layers;
  layers.reserve(config.layer_count);
  for (const auto kind : config.layer_kinds)
    layers.push_back(layer_workspace(kind == GptOssAttentionKind::Sliding));
  const auto r = static_cast<std::int64_t>(rows);
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto v = static_cast<std::int64_t>(config.vocabulary_size);
  return {activation({r, h}), std::move(layers), activation({r, h}),
          output({r, v})};
}

GptOssM17CompleteRequirements
plan_gpt_oss_m17_complete_model(const RequestPagedKvState &paged_kv,
                                const GptOssCompleteRequestTensors &tensors,
                                std::size_t rows) {
  GptOssResolvedConfig config{
      128,
      6,
      4,
      1,
      32,
      4096,
      128,
      {GptOssAttentionKind::Sliding, GptOssAttentionKind::Full,
       GptOssAttentionKind::Sliding, GptOssAttentionKind::Full,
       GptOssAttentionKind::Sliding, GptOssAttentionKind::Full},
      1.0e-5f,
      150000.0f,
      4.0f,
      32.0f,
      1.0f,
      1024,
      false,
      true,
      8,
      4,
      128,
      7.0f,
      1024,
      false};
  return plan_gpt_oss_m17_complete_model(config, paged_kv, tensors, rows);
}

GptOssM17CompleteRequirements plan_gpt_oss_m17_complete_model(
    const GptOssResolvedConfig &model, const RequestPagedKvState &paged_kv,
    const GptOssCompleteRequestTensors &tensors, std::size_t rows) {
  const auto &kv = paged_kv.config();
  if (!rows || rows > model.maximum_sequence_length ||
      kv.layer_count != static_cast<int>(model.layer_count) ||
      kv.tokens_per_page <= 0 || tensors.layers.size() != model.layer_count)
    throw std::invalid_argument("invalid GPT-OSS R3.1 capacity input");
  const auto committed = static_cast<std::size_t>(paged_kv.committed_tokens());
  const auto end = checked_add(committed, rows, "GPT-OSS token overflow");
  std::vector<int> positions;
  positions.reserve(rows);
  for (std::size_t row = 0; row < rows; ++row) {
    const auto position =
        checked_add(committed, row, "GPT-OSS position overflow");
    if (position > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::overflow_error("GPT-OSS position exceeds int");
    positions.push_back(static_cast<int>(position));
  }
  std::size_t maximum_attention_tasks = 0;
  std::size_t request_floats = 0;
  const auto add_binding = [&](const ModelExecutionTensorBinding &binding) {
    request_floats =
        checked_add(request_floats, binding.tensor().desc().element_count,
                    "GPT-OSS request tensor overflow");
  };
  add_binding(tensors.embedding_output);
  add_binding(tensors.final_norm);
  for (std::size_t layer = 0; layer < model.layer_count; ++layer) {
    const bool sliding =
        model.layer_kinds[layer] == GptOssAttentionKind::Sliding;
    const CpuFloat32PagedCachedAttentionConfig config{
        static_cast<int>(rows),
        static_cast<int>(model.query_head_count),
        static_cast<int>(model.kv_head_count),
        static_cast<int>(model.head_dimension),
        static_cast<int>(model.head_dimension),
        sliding ? PagedCachedAttentionVisibility::SlidingCausal
                : PagedCachedAttentionVisibility::FullCausal,
        sliding ? static_cast<int>(model.sliding_window) : 0,
        1.0f / std::sqrt(static_cast<float>(model.head_dimension)),
        AttentionScoreTransform::None,
        0.0f,
        32};
    const auto tasks = paged_cached_attention_task_count(config, positions);
    maximum_attention_tasks = std::max(maximum_attention_tasks, tasks);
    const auto &workspace = tensors.layers[layer];
    for (const auto *binding : {&workspace.input_norm,
                                &workspace.attention_output,
                                &workspace.attention_residual,
                                &workspace.post_attention_norm,
                                &workspace.routed_output,
                                &workspace.output,
                                &workspace.attention.query_projected,
                                &workspace.attention.key_projected,
                                &workspace.attention.value_projected,
                                &workspace.attention.query_post_rope,
                                &workspace.attention.key_post_rope,
                                &workspace.attention.paged.weighted_values,
                                &workspace.attention.paged.maxima,
                                &workspace.attention.paged.denominators,
                                &workspace.attention.paged_context,
                                &workspace.attention.merged,
                                &workspace.routed.router_logits,
                                &workspace.routed.selected_weights,
                                &workspace.routed.gate_up,
                                &workspace.routed.activated_gate,
                                &workspace.routed.gated_product,
                                &workspace.routed.expert_output,
                                &workspace.routed.weighted_output})
      add_binding(*binding);
    if (workspace.attention.paged.reduced_maxima)
      add_binding(*workspace.attention.paged.reduced_maxima);
    if (workspace.attention.paged.reduced_denominators)
      add_binding(*workspace.attention.paged.reduced_denominators);
    if (workspace.attention.paged.candidate_keys_float32)
      add_binding(*workspace.attention.paged.candidate_keys_float32);
    if (workspace.attention.paged.candidate_values_float32)
      add_binding(*workspace.attention.paged.candidate_values_float32);
  }
  const auto selected = checked_multiply(rows, model.experts_per_token,
                                         "GPT-OSS routed selection overflow");
  const auto physical_workspace = checked_multiply(
      selected,
      gpt_oss_physical_gemm_geometry(model).workspace_floats_per_row,
      "GPT-OSS physical workspace overflow");
  const auto pages_per_layer =
      checked_add(end, static_cast<std::size_t>(kv.tokens_per_page) - 1,
                  "GPT-OSS page rounding overflow") /
      static_cast<std::size_t>(kv.tokens_per_page);
  return {
      request_floats,
      checked_multiply(rows, model.vocabulary_size, "GPT-OSS logits overflow"),
      1,
      1,
      checked_add(model.layer_count, 2, "GPT-OSS unit capacity overflows"),
      checked_add(model.layer_count, 2, "GPT-OSS operation capacity overflows"),
      1,
      1,
      maximum_attention_tasks,
      maximum_attention_tasks,
      selected,
      selected,
      physical_workspace,
      pages_per_layer,
      pages_per_layer,
      1,
      1,
      1,
      1};
}

// Count the same tensor extents as the concrete GPT-OSS step planner without
// allocating future-step tensor storage during request admission.
static GptOssM17CompleteRequirements
plan_gpt_oss_m17_step_shape(const GptOssResolvedConfig &model,
                            const RequestPagedKvConfig &kv,
                            ActivationStorageMode storage_mode,
                            std::size_t rows, std::size_t committed) {
  if (!rows || rows > model.maximum_sequence_length ||
      committed > model.maximum_sequence_length - rows ||
      kv.layer_count != static_cast<int>(model.layer_count) ||
      kv.tokens_per_page <= 0 || model.layer_kinds.size() != model.layer_count)
    throw std::invalid_argument("invalid GPT-OSS R3.1 capacity input");
  const auto end = checked_add(committed, rows, "GPT-OSS token overflow");
  std::vector<int> positions;
  positions.reserve(rows);
  for (std::size_t row = 0; row < rows; ++row) {
    const auto position =
        checked_add(committed, row, "GPT-OSS position overflow");
    if (position >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::overflow_error("GPT-OSS position exceeds int");
    positions.push_back(static_cast<int>(position));
  }
  const auto add = [](std::size_t left, std::size_t right) {
    return checked_add(left, right, "GPT-OSS request tensor overflow");
  };
  const auto mul = [](std::size_t left, std::size_t right) {
    return checked_multiply(left, right, "GPT-OSS request tensor overflow");
  };
  const auto qd = mul(model.query_head_count, model.head_dimension);
  const auto kd = mul(model.kv_head_count, model.head_dimension);
  const auto selected = mul(rows, model.experts_per_token);
  std::size_t row_width = mul(6, model.hidden_width);
  row_width = add(row_width, mul(4, qd));
  row_width = add(row_width, mul(3, kd));
  row_width = add(row_width, mul(2, model.query_head_count));
  if (storage_mode != ActivationStorageMode::Float32)
    row_width = add(row_width, mul(2, kd));
  row_width = add(row_width, model.expert_count);
  row_width = add(row_width, model.experts_per_token);
  row_width =
      add(row_width,
          mul(4, mul(model.experts_per_token, model.intermediate_width)));
  row_width =
      add(row_width, mul(2, mul(model.experts_per_token, model.hidden_width)));
  std::size_t request_floats = mul(rows, mul(2, model.hidden_width));
  std::size_t maximum_tasks = 0;
  for (const auto kind : model.layer_kinds) {
    const bool sliding = kind == GptOssAttentionKind::Sliding;
    const CpuFloat32PagedCachedAttentionConfig attention{
        static_cast<int>(rows),
        static_cast<int>(model.query_head_count),
        static_cast<int>(model.kv_head_count),
        static_cast<int>(model.head_dimension),
        static_cast<int>(model.head_dimension),
        sliding ? PagedCachedAttentionVisibility::SlidingCausal
                : PagedCachedAttentionVisibility::FullCausal,
        sliding ? static_cast<int>(model.sliding_window) : 0,
        1.0f / std::sqrt(static_cast<float>(model.head_dimension)),
        AttentionScoreTransform::None,
        0.0f,
        32};
    const auto tasks = paged_cached_attention_task_count(attention, positions);
    maximum_tasks = std::max(maximum_tasks, tasks);
    request_floats = add(request_floats, mul(rows, row_width));
    request_floats =
        add(request_floats, mul(tasks, add(model.head_dimension, 2)));
  }
  const auto pages_per_layer =
      checked_add(end, static_cast<std::size_t>(kv.tokens_per_page) - 1,
                  "GPT-OSS page rounding overflow") /
      static_cast<std::size_t>(kv.tokens_per_page);
  return {
      request_floats,
      mul(rows, model.vocabulary_size),
      1,
      1,
      checked_add(model.layer_count, 2, "GPT-OSS unit capacity overflows"),
      checked_add(model.layer_count, 2, "GPT-OSS operation capacity overflows"),
      1,
      1,
      maximum_tasks,
      maximum_tasks,
      selected,
      selected,
      mul(selected,
          gpt_oss_physical_gemm_geometry(model).workspace_floats_per_row),
      pages_per_layer,
      pages_per_layer,
      1,
      1,
      1,
      1};
}

GptOssM17RequestPeakRequirements plan_gpt_oss_m17_request_peak(
    const GptOssResolvedConfig &config, const RequestPagedKvConfig &kv,
    ActivationStorageMode storage_mode, std::size_t prompt_tokens,
    std::size_t generation_tokens, std::size_t prefill_chunk_tokens) {
  if (!prompt_tokens || !generation_tokens || !prefill_chunk_tokens ||
      generation_tokens - 1 > config.maximum_sequence_length ||
      prompt_tokens > config.maximum_sequence_length - (generation_tokens - 1))
    throw std::invalid_argument("invalid GPT-OSS request capacity geometry");
  GptOssM17RequestPeakRequirements peak;
  const auto consider = [&](std::size_t committed, std::size_t rows) {
    const auto step =
        plan_gpt_oss_m17_step_shape(config, kv, storage_mode, rows, committed);
    const auto provisional = checked_add(
        step.request_tensor_float_capacity, step.terminal_logit_float_capacity,
        "GPT-OSS provisional tensor capacity overflows");
    peak.provisional_float_capacity =
        std::max(peak.provisional_float_capacity, provisional);
    auto &maximum = peak.step;
#define VULFORMER_MAX_GPT_OSS_STEP(field)                                      \
  maximum.field = std::max(maximum.field, step.field)
    VULFORMER_MAX_GPT_OSS_STEP(request_tensor_float_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(terminal_logit_float_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(scheduler_request_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(scheduler_job_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(scheduler_unit_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(scheduler_operation_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(scheduler_ready_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(scheduler_completion_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(attention_root_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(continuation_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(routed_selection_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(physical_packed_row_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(physical_workspace_float_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(kv_page_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(kv_slot_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(group_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(completion_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(producer_capacity);
    VULFORMER_MAX_GPT_OSS_STEP(worker_capacity);
#undef VULFORMER_MAX_GPT_OSS_STEP
  };
  // For fixed rows, full and sliding attention tile counts never decrease
  // as the absolute prefix grows. Only the last full chunk, the final tail,
  // and the last reachable one-token decode can therefore set a peak.
  if (prompt_tokens >= prefill_chunk_tokens)
    consider(((prompt_tokens / prefill_chunk_tokens) - 1) *
                 prefill_chunk_tokens,
             prefill_chunk_tokens);
  const auto final_begin =
      ((prompt_tokens - 1) / prefill_chunk_tokens) * prefill_chunk_tokens;
  consider(final_begin, prompt_tokens - final_begin);
  if (generation_tokens > 1)
    consider(prompt_tokens + generation_tokens - 2, 1);
  return peak;
}

void validate_gpt_oss_request_transaction_input(
    const GptOssModelPackage &model, const RequestPagedKvState &paged,
    std::span<const std::int64_t> tokens,
    const GptOssCompleteRequestTensors &tensors, std::span<const int> mapping,
    bool continuing_prefill) {
  if (tokens.empty() ||
      tokens.size() > model.config().maximum_sequence_length ||
      paged.config().layer_count !=
          static_cast<int>(model.config().layer_count) ||
      paged.config().kv_head_count !=
          static_cast<int>(model.config().kv_head_count) ||
      paged.config().key_head_dim !=
          static_cast<int>(model.config().head_dimension) ||
      paged.config().value_head_dim !=
          static_cast<int>(model.config().head_dimension))
    throw std::runtime_error("invalid GPT-OSS complete request association");
  validate_complete_request_preflight(model, paged, tokens, tensors, mapping,
                                      continuing_prefill);
}

void validate_gpt_oss_request_physical_capacity(
    const GptOssModelPackage &model, const RequestPagedKvState &paged,
    const GptOssCompleteRequestTensors &tensors, std::size_t rows,
    const std::optional<GptOssM17CompleteLimits> &limits,
    GptOssTransactionPreparationContext &preparation_context) {
  const auto requirements =
      plan_gpt_oss_m17_complete_model(model.config(), paged, tensors, rows);
  if (limits) {
#define VULFORMER_REQUIRE_GPT_OSS_CAPACITY(field)                              \
  if (limits->field < requirements.field)                                      \
  throw std::runtime_error("GPT-OSS R3.1 " #field " exhausted")
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(request_tensor_float_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(terminal_logit_float_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(scheduler_request_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(scheduler_job_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(scheduler_unit_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(scheduler_operation_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(scheduler_ready_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(scheduler_completion_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(attention_root_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(continuation_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(routed_selection_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(physical_packed_row_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(physical_workspace_float_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(kv_page_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(kv_slot_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(group_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(completion_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(producer_capacity);
    VULFORMER_REQUIRE_GPT_OSS_CAPACITY(worker_capacity);
#undef VULFORMER_REQUIRE_GPT_OSS_CAPACITY
  }
  std::size_t attention_roots = 0;
  for (const auto &layer : tensors.layers) {
    const auto tasks = static_cast<std::size_t>(
        layer.attention.paged.weighted_values.tensor().desc().shape.at(0));
    attention_roots = std::max(attention_roots, tasks);
  }
  if (!attention_roots ||
      attention_roots != requirements.attention_root_capacity)
    throw std::runtime_error("GPT-OSS attention capacity is zero");
  const auto runtime_snapshot = preparation_context.runtime.snapshot();
  if (runtime_snapshot.lifecycle != CpuAsyncRuntimeLifecycle::Running ||
      runtime_snapshot.external_capacity < attention_roots ||
      runtime_snapshot.internal_capacity < attention_roots ||
      runtime_snapshot.completion_capacity < 1 ||
      runtime_snapshot.max_admitted_groups < 1 ||
      runtime_snapshot.producer_capacity < 1)
    throw std::runtime_error("GPT-OSS R3.1 runtime capacity mismatch");
}

void prepare_gpt_oss_request_physical_state(
    GptOssRequestPhysicalCapability state,
    GptOssTransactionPreparationContext &preparation_context) {
  const auto rows = state.rows;
  auto &layers = state.layers;
  auto &finalization = state.finalization;
  auto &layer_projections = state.layer_projections;
  auto &layer_packed_row_maps = state.layer_packed_row_maps;
  auto &final_projections = state.final_projections;
  layer_projections.resize(layers.size());
  layer_packed_row_maps.resize(layers.size());
  for (std::size_t index = 0; index < layers.size(); ++index)
    layer_packed_row_maps[index].resize(layers[index]->packed_choices.size());

  const auto model_identity = static_cast<std::uint64_t>(
      reinterpret_cast<std::uintptr_t>(state.model.get()));
  auto &planning_ready = preparation_context.physical_ready;
  auto &planning_batcher = preparation_context.physical_batcher;
  const auto physical_limits = preparation_context.physical_limits;
  const auto make_projection = [&](std::size_t unit,
                                   const ModelExecutionTensorBinding &weight,
                                   const ModelExecutionTensorBinding *bias,
                                   const ModelExecutionTensorBinding &input,
                                   const ModelExecutionTensorBinding &output,
                                   PhysicalGemmSemantic semantic,
                                   PreparedGemm gemm, std::size_t k,
                                   std::size_t n,
                                   std::uint64_t discriminator = 0,
                                   std::size_t weight_element_offset = 0,
                                   std::size_t bias_element_offset = 0) {
    PhysicalGemmCompatibilityKey key;
    key.model_package_identity = model_identity;
    key.execution_unit = unit;
    key.semantic = semantic;
    key.k = k;
    key.n = n;
    key.input_dtype =
        physical_gemm_activation_dtype(input.tensor().desc().dtype);
    key.output_dtype =
        physical_gemm_activation_dtype(output.tensor().desc().dtype);
    key.weight = physical_range(weight);
    const auto weight_offset_bytes =
        checked_multiply(weight_element_offset, sizeof(float),
                         "GPT-OSS physical weight offset overflow");
    const auto weight_elements =
        checked_multiply(k, n, "GPT-OSS physical weight overflow");
    if (weight_element_offset > weight.tensor().desc().element_count ||
        weight_elements >
            weight.tensor().desc().element_count - weight_element_offset)
      throw std::runtime_error("GPT-OSS physical weight slice is out of range");
    key.weight.offset_bytes =
        checked_add(key.weight.offset_bytes, weight_offset_bytes,
                    "GPT-OSS physical weight offset overflow");
    key.weight.host_data += weight_offset_bytes;
    key.weight.size_bytes = checked_multiply(
        weight_elements, sizeof(float), "GPT-OSS physical weight overflow");
    if (bias)
      key.bias = physical_range(*bias);
    if (key.bias) {
      if (bias_element_offset > bias->tensor().desc().element_count ||
          n > bias->tensor().desc().element_count - bias_element_offset)
        throw std::runtime_error("GPT-OSS physical bias slice is out of range");
      const auto bias_offset_bytes =
          checked_multiply(bias_element_offset, sizeof(float),
                           "GPT-OSS physical bias offset overflow");
      key.bias->offset_bytes =
          checked_add(key.bias->offset_bytes, bias_offset_bytes,
                      "GPT-OSS physical bias offset overflow");
      key.bias->host_data += bias_offset_bytes;
      key.bias->size_bytes =
          checked_multiply(n, sizeof(float), "GPT-OSS physical bias overflow");
    }
    key.n_split_alignment = 1;
    key.target_n_job_width = n;
    key.max_n_jobs = 1;
    key.prepared_semantic_identity =
        semantic_identity(weight, unit, semantic, discriminator);
    auto backend = std::make_shared<CpuPhysicalGemmBinding>(
        std::move(gemm), key.prepared_semantic_identity);
    auto route = std::make_shared<GptOssBoundCompletionRoute>();
    const auto direct_limits =
        physical_limits.max_members
            ? physical_limits
            : PhysicalGemmCandidateLimits{
                  1, checked_multiply(rows,
                                      state.model->config().experts_per_token,
                                      "GPT-OSS claim row capacity overflows")};
    auto direct = planning_ready.prepare_direct_claim(key, direct_limits);
    auto round = planning_batcher.prepare_round(key, backend);
    return PreparedGptOssPhysicalProjection{
        std::move(key),        std::move(backend), std::move(route),
        std::move(direct),     std::move(round),   physical_range(input),
        physical_range(output)};
  };
  const auto packed_projection =
      [&](std::size_t unit, Mxfp4WeightBinding weight,
          const ModelExecutionTensorBinding &bias,
          const ModelExecutionTensorBinding &input,
          const ModelExecutionTensorBinding &output) {
        auto bias_storage = bias.tensor().storage();
        const auto *bias_data = read(bias);
        std::shared_ptr<const float> bias_owner(bias_storage, bias_data);
        auto prepared =
            prepare_mxfp4_physical_gemm(PreparedMxfp4PhysicalGemmRequest{
                std::move(weight), std::move(bias_owner),
                static_cast<std::size_t>(bias.tensor().desc().element_count),
                storage_identity(bias), unit,
                PhysicalGemmSemantic::FfnProjection, 1,
                static_cast<std::size_t>(bias.tensor().desc().element_count),
                1});
        auto route = std::make_shared<GptOssBoundCompletionRoute>();
        const auto direct_limits =
            physical_limits.max_members
                ? physical_limits
                : PhysicalGemmCandidateLimits{
                      1, checked_multiply(
                             rows, state.model->config().experts_per_token,
                             "GPT-OSS packed claim capacity overflows")};
        auto direct = planning_ready.prepare_direct_claim(
            prepared.compatibility, direct_limits);
        auto round = planning_batcher.prepare_round(prepared.compatibility,
                                                    prepared.backend);
        return PreparedGptOssPhysicalProjection{
            std::move(prepared.compatibility),
            std::move(prepared.backend),
            std::move(route),
            std::move(direct),
            std::move(round),
            physical_range(input),
            physical_range(output)};
      };
  const auto standard_projection =
      [&](std::size_t unit, const ModelExecutionTensorBinding &weight,
          const ModelExecutionTensorBinding *bias,
          const ModelExecutionTensorBinding &input,
          const ModelExecutionTensorBinding &output,
          PhysicalGemmSemantic semantic) {
        const auto k =
            static_cast<std::size_t>(weight.tensor().desc().shape.at(1));
        const auto n =
            static_cast<std::size_t>(weight.tensor().desc().shape.at(0));
        PreparedGemmSpec spec;
        spec.place = Place::local_cpu();
        spec.backend_kind = GemmBackendKind::Cpu;
        spec.weight_source = WeightSource::borrowed_host_pointer(read(weight));
        spec.bias_source =
            bias ? WeightSource::borrowed_host_pointer(read(*bias))
                 : WeightSource::none();
        spec.input_dim = static_cast<int>(k);
        spec.output_dim = static_cast<int>(n);
        return make_projection(unit, weight, bias, input, output, semantic,
                               PreparedGemm::prepare(spec), k, n);
      };
  for (std::size_t index = 0; index < layers.size(); ++index) {
    auto layer = std::const_pointer_cast<LayerPlan>(layers[index]);
    auto &projections = layer_projections[index];
    const auto &p = state.model->layer(index);
    const auto &a = layer->attention->workspace();
    projections.reserve(checked_add(
        5,
        checked_multiply(state.model->config().expert_count, std::size_t{2},
                         "GPT-OSS projection count overflows"),
        "GPT-OSS projection count overflows"));
    projections.push_back(standard_projection(
        index + 1, p.attention.query_weight, &p.attention.query_bias,
        layer->input_norm->output(), a.query_projected,
        PhysicalGemmSemantic::AttentionProjection));
    projections.push_back(standard_projection(
        index + 1, p.attention.key_weight, &p.attention.key_bias,
        layer->input_norm->output(), a.key_projected,
        PhysicalGemmSemantic::AttentionProjection));
    projections.push_back(standard_projection(
        index + 1, p.attention.value_weight, &p.attention.value_bias,
        layer->input_norm->output(), a.value_projected,
        PhysicalGemmSemantic::AttentionProjection));
    projections.push_back(standard_projection(
        index + 1, p.attention.output_weight, &p.attention.output_bias,
        a.merged, layer->attention->output(),
        PhysicalGemmSemantic::AttentionProjection));
    const auto &r = layer->routed->workspace();
    projections.push_back(standard_projection(
        index + 1, p.mlp.router_weight, &p.mlp.router_bias,
        layer->post_attention_norm->output(), r.router_logits,
        PhysicalGemmSemantic::FfnProjection));
    for (std::size_t expert = 0; expert < state.model->config().expert_count;
         ++expert) {
      if (const auto *packed = state.model->packed_cpu_authority()) {
        const auto &weights = packed->layer(index);
        const auto gate_bias_offset = checked_multiply(
            expert,
            checked_multiply(state.model->config().intermediate_width,
                             std::size_t{2},
                             "GPT-OSS packed bias width overflows"),
            "GPT-OSS packed bias offset overflows");
        const auto down_bias_offset =
            checked_multiply(expert, state.model->config().hidden_width,
                             "GPT-OSS packed bias offset overflows");
        auto gate_bias = ModelExecutionTensorBinding::parameter(TensorHandle(
            TensorDesc::f32({static_cast<std::int64_t>(
                2 * state.model->config().intermediate_width)}),
            p.mlp.gate_up_bias.tensor().storage(),
            checked_add(p.mlp.gate_up_bias.tensor().offset_bytes(),
                        checked_multiply(gate_bias_offset, sizeof(float),
                                         "GPT-OSS bias offset overflows"),
                        "GPT-OSS bias offset overflows"),
            checked_multiply(2 * state.model->config().intermediate_width,
                             sizeof(float), "GPT-OSS bias bytes overflow")));
        auto down_bias = ModelExecutionTensorBinding::parameter(TensorHandle(
            TensorDesc::f32({static_cast<std::int64_t>(
                state.model->config().hidden_width)}),
            p.mlp.down_bias.tensor().storage(),
            checked_add(p.mlp.down_bias.tensor().offset_bytes(),
                        checked_multiply(down_bias_offset, sizeof(float),
                                         "GPT-OSS bias offset overflows"),
                        "GPT-OSS bias offset overflows"),
            checked_multiply(state.model->config().hidden_width, sizeof(float),
                             "GPT-OSS bias bytes overflow")));
        projections.push_back(
            packed_projection(index + 1, weights.mlp1.at(expert), gate_bias,
                              r.weighted_output, r.gate_up));
        projections.push_back(
            packed_projection(index + 1, weights.mlp2.at(expert), down_bias,
                              r.gated_product, r.expert_output));
        continue;
      }
      auto gate_up_gemm = gpt_oss_detail::prepare_float32_expert_gemm(
          layer->routed, true, expert, "GPT-OSS gate/up");
      projections.push_back(make_projection(
          index + 1, p.mlp.gate_up_weight, &p.mlp.gate_up_bias,
          r.weighted_output, r.gate_up, PhysicalGemmSemantic::FfnProjection,
          std::move(gate_up_gemm), state.model->config().hidden_width,
          2 * state.model->config().intermediate_width, 100 + expert * 2,
          expert * state.model->config().hidden_width * 2 *
              state.model->config().intermediate_width,
          expert * 2 * state.model->config().intermediate_width));
      auto down_gemm = gpt_oss_detail::prepare_float32_expert_gemm(
          layer->routed, false, expert, "GPT-OSS down");
      projections.push_back(make_projection(
          index + 1, p.mlp.down_weight, &p.mlp.down_bias, r.gated_product,
          r.expert_output, PhysicalGemmSemantic::FfnProjection,
          std::move(down_gemm), state.model->config().intermediate_width,
          state.model->config().hidden_width, 101 + expert * 2,
          expert * state.model->config().intermediate_width *
              state.model->config().hidden_width,
          expert * state.model->config().hidden_width));
    }
  }
  final_projections.push_back(standard_projection(
      state.model->config().layer_count + 1, state.model->global().lm_head,
      nullptr, finalization->norm->output(), finalization->projection->output(),
      PhysicalGemmSemantic::FinalProjection));
}

// This move-only progression retains one call-scoped service capability and
// physical generation while advancing the exact borrowed request transaction.
class GptOssBorrowedTransactionProgression {
public:
  GptOssBorrowedTransactionProgression(
      const std::shared_ptr<GptOssRequestTransaction> &plan,
      GptOssServiceExecutionCapability &capability,
      GptOssPhysicalExecutionMembership membership,
#ifdef VULFORMER_ENABLE_VULKAN
      std::optional<ProviderOperationResumption> resumption,
#endif
      const GptOssCompleteCancellationCheck &cancellation_requested,
      const GptOssCompleteAdmittedHook &after_begin_step,
      const GptOssM17BeforeSettlementHook &before_settlement) noexcept
      : plan_(plan), capability_(capability),
        membership_(std::move(membership)),
#ifdef VULFORMER_ENABLE_VULKAN
        resumption_(std::move(resumption)),
#endif
        cancellation_requested_(cancellation_requested),
        after_begin_step_(after_begin_step),
        before_settlement_(before_settlement) {
  }
  GptOssBorrowedTransactionProgression(
      const GptOssBorrowedTransactionProgression &) = delete;
  GptOssBorrowedTransactionProgression &
  operator=(const GptOssBorrowedTransactionProgression &) = delete;
  GptOssBorrowedTransactionProgression(
      GptOssBorrowedTransactionProgression &&) = delete;
  GptOssBorrowedTransactionProgression &
  operator=(GptOssBorrowedTransactionProgression &&) = delete;

#ifdef VULFORMER_ENABLE_VULKAN
  GptOssBorrowedExecutionOutcome run();
  static std::optional<std::vector<GptOssBorrowedExecutionOutcome>>
  run_compiled_cohort(std::span<const GptOssCompiledCohortMember> members,
                      GptOssServiceExecutionCapability &capability);

#else
  GptOssCompleteModelExecutionResult run();
#endif

private:
  // This value binds one freshly retired provider route, including its exact
  // ready disposition, to the unit that is allowed to consume it.
  struct RetiredProviderSuspension {
#ifdef VULFORMER_ENABLE_VULKAN
    std::optional<ProviderOperationResumption> route;
    std::optional<TransformerVulkanLayerResume> disposition;
#endif
  };

  // This move-only value retains the exact semantic operation and scheduler
  // membership selected for one physical unit execution.
  struct PreparedPhysicalUnit {
    std::size_t unit_index = 0;
    PendingModelOperation pending;
    ServingPreparedCpuUnitClaim scheduler_claim;
    RetiredProviderSuspension retired_provider;

    PreparedPhysicalUnit(std::size_t selected_unit,
                         PendingModelOperation selected_pending,
                         ServingPreparedCpuUnitClaim selected_claim,
                         RetiredProviderSuspension selected_provider) noexcept
        : unit_index(selected_unit), pending(std::move(selected_pending)),
          scheduler_claim(selected_claim),
          retired_provider(std::move(selected_provider)) {}
    PreparedPhysicalUnit(const PreparedPhysicalUnit &) = delete;
    PreparedPhysicalUnit &operator=(const PreparedPhysicalUnit &) = delete;
    PreparedPhysicalUnit(PreparedPhysicalUnit &&) noexcept = default;
    PreparedPhysicalUnit &operator=(PreparedPhysicalUnit &&) = delete;

    // This accessor selects the retained provider operation when resuming and
    // otherwise the exact scheduler claim for the prepared unit.
    const ServingOperation &serving() const noexcept {
#ifdef VULFORMER_ENABLE_VULKAN
      if (retired_provider.route)
        return retired_provider.route->pending.serving;
#endif
      if (!scheduler_claim.operation)
        ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
      return *scheduler_claim.operation;
    }
  };

  // This move-only value associates one validated physical output with the
  // exact prepared unit that alone may settle it.
  struct ExecutedPhysicalUnit {
    PreparedPhysicalUnit prepared;
    const TensorHandle *output = nullptr;

    ExecutedPhysicalUnit(PreparedPhysicalUnit selected,
                         const TensorHandle &selected_output) noexcept
        : prepared(std::move(selected)), output(&selected_output) {}
    ExecutedPhysicalUnit(const ExecutedPhysicalUnit &) = delete;
    ExecutedPhysicalUnit &operator=(const ExecutedPhysicalUnit &) = delete;
    ExecutedPhysicalUnit(ExecutedPhysicalUnit &&) noexcept = default;
    ExecutedPhysicalUnit &operator=(ExecutedPhysicalUnit &&) = delete;
  };

#ifdef VULFORMER_ENABLE_VULKAN
  using PhysicalUnitExecution =
      std::variant<ExecutedPhysicalUnit, ProviderPendingOperation>;
#endif

  void begin_or_validate_transaction();
  RetiredProviderSuspension retire_provider_suspension(std::size_t unit_index);
  std::optional<GptOssCompleteModelExecutionResult>
  discard_cancelled_transaction(
      std::size_t unit_index,
      const RetiredProviderSuspension &retired_provider);
  PreparedPhysicalUnit
  prepare_current_semantic_unit(std::size_t unit_index,
                                RetiredProviderSuspension retired_provider);
#ifdef VULFORMER_ENABLE_VULKAN
  GptOssCompleteModelExecutionResult
  settle_compiled_member(std::optional<std::int64_t> selected);
  PhysicalUnitExecution
  execute_physical_unit_or_suspend(PreparedPhysicalUnit prepared);
#else
  ExecutedPhysicalUnit
  execute_physical_unit_or_suspend(PreparedPhysicalUnit prepared);
#endif
  void settle_completed_physical_unit(ExecutedPhysicalUnit completed);
  void commit_completed_transaction();
  GptOssCompleteModelExecutionResult finish_scheduler_and_extract_result();
  void execute_projection(const ServingOperation &serving, std::size_t rows,
                          PreparedGptOssPhysicalProjection &prepared,
                          GptOssM17SettlementStage stage,
                          std::size_t row_offset = 0);

  const std::shared_ptr<GptOssRequestTransaction> &plan_;
  GptOssServiceExecutionCapability &capability_;
  GptOssPhysicalExecutionMembership membership_;
#ifdef VULFORMER_ENABLE_VULKAN
  std::optional<ProviderOperationResumption> resumption_;
#endif
  const GptOssCompleteCancellationCheck &cancellation_requested_;
  const GptOssCompleteAdmittedHook &after_begin_step_;
  const GptOssM17BeforeSettlementHook &before_settlement_;
  std::optional<GptOssRequestPhysicalCapability> state_;
  std::optional<GptOssTransactionCompletionProof> completion_proof_;
  std::size_t final_unit_ = 0;
  std::size_t unit_count_ = 0;
};

#ifdef VULFORMER_ENABLE_VULKAN
// Cold adoption retains the transaction's typed proof and existing E06 wait.
// Only a completed backend graph permits bypassing the physical layer bodies;
// the same semantic completion and KV commit owner consumes that evidence.
std::optional<std::vector<GptOssBorrowedExecutionOutcome>>
GptOssBorrowedTransactionProgression::run_compiled_cohort(
    std::span<const GptOssCompiledCohortMember> members,
    GptOssServiceExecutionCapability &capability) {
  auto *backend = capability.vulkan_backend();
  if (!backend || members.empty() || !backend->constrained_decode_enabled())
    return std::nullopt;
  const bool resumed = members.front().resumption.has_value();
  for (const auto &member : members) {
    if (!member.transaction || member.resumption.has_value() != resumed)
      return std::nullopt;
    auto state = member.transaction->physical_capability();
    if (state.rows != 1 || state.layers.empty())
      return std::nullopt;
    // Cancelled first-layer routes have already drained their covered layers
    // in resume_layer_batch. Let the ordinary transaction discard consume that
    // evidence; aggregate completion requires every route to be completed.
    if (resumed &&
        (member.resumption->retired_disposition !=
             ProviderCompletionDisposition::Completed ||
         !backend->is_decode_cohort_submission(
             member.resumption->pending.submission)))
      return std::nullopt;
    if (!resumed && member.transaction->physical_execution_active())
      return std::nullopt;
  }

  const GptOssFatalUnwindBoundary fatal_boundary;
  const GptOssCompleteCancellationCheck no_cancellation;
  const GptOssCompleteAdmittedHook no_hook;
  const GptOssM17BeforeSettlementHook no_settlement_hook;
  std::vector<std::unique_ptr<GptOssBorrowedTransactionProgression>> progressions;
  std::vector<std::vector<TransformerVulkanDecodeLayerView>> layers(members.size());
  std::vector<TransformerVulkanDecodeCohortMember> tickets;
  std::vector<ServingOperation> embeddings;
  std::vector<std::int64_t> input_tokens;
  std::vector<PreparedPhysicalUnit> embedding_claims;
  progressions.reserve(members.size());
  tickets.reserve(members.size());
  for (std::size_t index = 0; index < members.size(); ++index) {
    const auto &member = members[index];
    auto progression = std::make_unique<GptOssBorrowedTransactionProgression>(
        member.transaction, capability, GptOssPhysicalExecutionMembership{},
        member.resumption, no_cancellation, no_hook, no_settlement_hook);
    progression->begin_or_validate_transaction();
    auto &state = *progression->state_;
    const auto operations = state.scheduler_plan.planned_operations();
    // Keep the transaction's selected CPU/GPU attention grant; sinks and
    // candidate visibility belong to that preparation, not to KV placement.
    for (std::size_t layer = 0; layer < state.layers.size(); ++layer) {
      const auto &attention = state.layers[layer]->attention;
      const auto *gpu = attention->gpu_attention();
      layers[index].push_back(
          {operations[layer + 1], layer, state.positions,
           gpu ? *gpu : GpuResidentTransformerAttentionPlan{},
           gpu ? nullptr : attention->paged_attention()});
    }
    tickets.push_back({layers[index], operations, &state.finalization->output(),
                       capability.shared_cpu_runtime(),
                       state.layers.front()->attention_group_identity, true});
    if (!resumed) {
      embedding_claims.push_back(progression->prepare_current_semantic_unit(0, {}));
      embeddings.push_back(embedding_claims.back().serving());
      input_tokens.push_back(state.token_ids.front());
    }
    progressions.push_back(std::move(progression));
  }
  if (!resumed) {
    if (!backend->execute_decode_embedding_batch(embeddings, input_tokens))
      for (std::size_t index = 0; index < members.size(); ++index)
        backend->execute_embedding(embeddings[index],
                                    std::span(&input_tokens[index], 1));
    for (std::size_t index = 0; index < members.size(); ++index)
      progressions[index]->settle_completed_physical_unit(
          {std::move(embedding_claims[index]),
           progressions[index]->state_->embedding->output().tensor()});
  }
  const DecodeCohortTicket ticket(tickets);
  std::vector<std::optional<std::int64_t>> selected;
  if (resumed) {
    selected = backend->complete_decode_cohort_evaluation(ticket);
  } else if (auto tokens = backend->try_execute_compiled_decode_cohort(ticket)) {
    for (auto token : *tokens)
      selected.emplace_back(token);
  } else {
    auto submissions = backend->try_begin_decode_cohort_evaluation(ticket);
    if (!submissions)
      return std::nullopt;
    if (submissions->size() != members.size())
      process_fatal_invariant("GPT-OSS compiled cohort submission count");
    std::vector<GptOssBorrowedExecutionOutcome> outcomes;
    for (std::size_t index = 0; index < members.size(); ++index) {
      auto claimed = progressions[index]->prepare_current_semantic_unit(1, {});
      outcomes.emplace_back(ProviderPendingOperation{(*submissions)[index],
                                                     claimed.serving()});
    }
    return outcomes;
  }
  if (selected.size() != members.size())
    process_fatal_invariant("GPT-OSS compiled cohort selection count");
  std::vector<GptOssBorrowedExecutionOutcome> outcomes;
  for (std::size_t index = 0; index < members.size(); ++index)
    outcomes.emplace_back(progressions[index]->settle_compiled_member(selected[index]));
  return outcomes;
}

// The completed graph covers all layers physically. Settle its existing cold
// semantic proof before committing KV, or drain the same transaction without
// publication when E06 reported cancellation. This remains layer-sized work
// until the service enters the request-scale direct compiled API.
GptOssCompleteModelExecutionResult
GptOssBorrowedTransactionProgression::settle_compiled_member(
    std::optional<std::int64_t> selected) {
  auto first_retired = retire_provider_suspension(1);
  if (!selected ||
      first_retired.disposition == TransformerVulkanLayerResume::Cancelled) {
    first_retired.disposition = TransformerVulkanLayerResume::Cancelled;
    auto cancelled = discard_cancelled_transaction(1, first_retired);
    if (!cancelled)
      process_fatal_invariant("GPT-OSS compiled cancellation settlement");
    return std::move(*cancelled);
  }
  for (std::size_t unit = 1; unit < unit_count_; ++unit) {
    auto retired = unit == 1 ? std::move(first_retired)
                             : retire_provider_suspension(unit);
    auto claimed = prepare_current_semantic_unit(unit, std::move(retired));
    const auto &output = unit == final_unit_
        ? state_->finalization->output().tensor()
        : state_->layers[unit - 1]->output().tensor();
    settle_completed_physical_unit({std::move(claimed), output});
  }
  state_->execution_result.device_selected_token = selected;
  commit_completed_transaction();
  return finish_scheduler_and_extract_result();
}

std::optional<std::vector<GptOssBorrowedExecutionOutcome>>
advance_gpt_oss_compiled_cohort(
    std::span<const GptOssCompiledCohortMember> members,
    GptOssServiceExecutionCapability &capability) {
  return GptOssBorrowedTransactionProgression::run_compiled_cohort(members, capability);
}
#endif

// This phase starts a new paged-KV candidate and scheduler plan, or validates
// that an already-active suspended transaction is safe to resume.
void GptOssBorrowedTransactionProgression::begin_or_validate_transaction() {
  if (!plan_)
    throw std::runtime_error("invalid GPT-OSS complete execution input");
  state_.emplace(plan_->physical_capability());
  auto &state = *state_;
  const ModelExecutionRequestId request_id{state.paged.config().request.value};
  const int committed_kv_tokens = state.paged.committed_tokens();
  const bool is_decode = committed_kv_tokens > 0 && !state.continuing_prefill;
  const auto planned_prompt_tokens = checked::try_narrow<int>(checked_add(
      static_cast<std::size_t>(committed_kv_tokens), state.rows,
      "GPT-OSS scheduler prompt extent overflows"));
  if (!planned_prompt_tokens)
    throw std::overflow_error("GPT-OSS scheduler prompt extent overflows");
  auto &scheduler = capability_.scheduler();
  if (!plan_->physical_execution_active()) {
    if (plan_->transaction_settled())
      ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
    const auto pending_operations = plan_->prepare_physical_operations();
    {
      auto lock = capability_.lock_scheduler();
      scheduler.submit(
          {RequestId{request_id.raw_id()},
           is_decode ? committed_kv_tokens : planned_prompt_tokens.value(),
           is_decode ? 1 : 0,
           static_cast<int>(state.model->config().layer_count),
           state.model->identity().model_instance,
           ServingUnitSequenceKind::CanonicalModel,
           ServingKvReleaseOwner::RequestState,
           ServingCompletionControl::ExternallyFinalized});
      if (is_decode) {
        state.scheduler_plan =
            scheduler.prepare_resumed_cpu_decode_request_plan(
                RequestId{request_id.raw_id()}, committed_kv_tokens,
                pending_operations);
      } else if (state.continuing_prefill) {
        state.scheduler_plan =
            scheduler.prepare_resumed_cpu_prefill_request_plan(
                RequestId{request_id.raw_id()}, committed_kv_tokens,
                pending_operations);
      } else {
        state.scheduler_plan = scheduler.prepare_cpu_request_plan(
            RequestId{request_id.raw_id()}, pending_operations);
      }
    }
    state.execution_result = {};
    state.execution_result.logits = state.finalization->output().tensor();
    state.execution_result.publications.reserve(checked_add(
        checked_multiply(state.model->config().layer_count, std::size_t{6},
                         "GPT-OSS publication capacity overflows"),
        std::size_t{3}, "GPT-OSS publication capacity overflows"));
    plan_->begin_physical_candidate();
    if (after_begin_step_)
      after_begin_step_();
  }
  final_unit_ = state.model->config().layer_count + 1;
  unit_count_ = final_unit_ + 1;
}

// This phase consumes one exact fresh provider-ready route and records the
// provider's authoritative resume disposition before semantic progression.
GptOssBorrowedTransactionProgression::RetiredProviderSuspension
GptOssBorrowedTransactionProgression::retire_provider_suspension(
    std::size_t unit_index) {
  RetiredProviderSuspension retired;
#ifdef VULFORMER_ENABLE_VULKAN
  if (!resumption_)
    return retired;
  if (!capability_.vulkan_backend() || !resumption_->is_valid() ||
      resumption_->pending.serving.unit_identity.unit_index != unit_index)
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  if (resumption_->retired_disposition) {
    retired.disposition = *resumption_->retired_disposition ==
                                  ProviderCompletionDisposition::Completed
                              ? TransformerVulkanLayerResume::Completed
                              : TransformerVulkanLayerResume::Cancelled;
  } else {
    retired.disposition =
        capability_.vulkan_backend()->resume_layer(resumption_->ready);
  }
  retired.route.emplace(std::move(*resumption_));
  resumption_.reset();
#else
  (void)unit_index;
#endif
  return retired;
}

// This phase applies the existing unit-boundary cancellation rule, discards
// the uncommitted KV candidate, and drains the exact scheduler request.
std::optional<GptOssCompleteModelExecutionResult>
GptOssBorrowedTransactionProgression::discard_cancelled_transaction(
    std::size_t unit_index, const RetiredProviderSuspension &retired_provider) {
  auto &state = *state_;
  const ModelExecutionRequestId request_id{state.paged.config().request.value};
  const bool cancellation_observed =
      cancellation_requested_ && cancellation_requested_(unit_index);
#ifdef VULFORMER_ENABLE_VULKAN
  const bool cancel_current_unit =
      retired_provider.disposition ? *retired_provider.disposition ==
                                         TransformerVulkanLayerResume::Cancelled
                                   : cancellation_observed;
#else
  const bool cancel_current_unit = cancellation_observed;
#endif
  if (!cancel_current_unit)
    return std::nullopt;

  std::optional<ServingOperation> cancelled_provider_operation;
#ifdef VULFORMER_ENABLE_VULKAN
  if (retired_provider.route)
    cancelled_provider_operation = retired_provider.route->pending.serving;
#endif
  auto &scheduler = capability_.scheduler();
  {
    auto lock = capability_.lock_scheduler();
    if (unit_index == 0) {
      if (!scheduler.cancel(RequestId{request_id.raw_id()}))
        ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
    } else {
      if (cancelled_provider_operation)
        scheduler.complete_prepared_cpu_unit(state.scheduler_plan,
                                             *cancelled_provider_operation);
      scheduler.cancel_prepared_cpu_request_in_place(state.scheduler_plan);
    }
  }
  {
    auto lock = capability_.lock_scheduler();
    if (!scheduler.take_terminal_request(RequestId{request_id.raw_id()}))
      ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  }
  plan_->cancel_physical_execution();
  const auto batcher_snapshot = capability_.physical_batcher().snapshot();
  if (batcher_snapshot.has_prepared_round ||
      batcher_snapshot.has_admitted_round)
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  state.execution_result.authority_drained = true;
  return std::move(state.execution_result);
}

// This phase binds the current E08/E02 operation to the exact scheduler unit
// or freshly retired provider route without advancing either authority.
GptOssBorrowedTransactionProgression::PreparedPhysicalUnit
GptOssBorrowedTransactionProgression::prepare_current_semantic_unit(
    std::size_t unit_index, RetiredProviderSuspension retired_provider) {
  auto &state = *state_;
  if (unit_index == final_unit_ && before_settlement_)
    before_settlement_(GptOssM17SettlementStage::BeforeFinalization,
                       unit_index);
  auto pending = plan_->begin_physical_unit(unit_index);
  ServingPreparedCpuUnitClaim claimed;
#ifdef VULFORMER_ENABLE_VULKAN
  if (retired_provider.route) {
    if (!retired_provider.route->is_valid() ||
        retired_provider.route->pending.serving.unit_identity.unit_index !=
            unit_index)
      ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  } else
#endif
  {
    auto lock = capability_.lock_scheduler();
    claimed =
        capability_.scheduler().claim_prepared_cpu_unit(state.scheduler_plan);
    if (!claimed.unit || !claimed.operation ||
        claimed.unit->unit_identity.unit_index != unit_index ||
        claimed.packed_rows != static_cast<int>(state.rows))
      ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  }
  PreparedPhysicalUnit prepared{unit_index, std::move(pending), claimed,
                                std::move(retired_provider)};
  const auto &serving = prepared.serving();
  auto &result = state.execution_result;
  if (unit_index == 0) {
    result.scheduler_job_kind = serving.job_kind;
    result.scheduler_logical_token_begin = serving.logical_token_begin;
    result.scheduler_token_count = serving.token_count;
    result.scheduler_required_kv_tokens = serving.required_kv_tokens;
  } else if (serving.job_kind != result.scheduler_job_kind ||
             serving.logical_token_begin !=
                 result.scheduler_logical_token_begin ||
             serving.token_count != result.scheduler_token_count ||
             serving.required_kv_tokens !=
                 result.scheduler_required_kv_tokens) {
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  }
  if (prepared.pending.kind != OperationKind::GptOssM17Unit ||
      serving.model_operation != prepared.pending.sequence)
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  return prepared;
}

// This phase executes one already-prepared physical projection through the
// exact direct or transient-cohort membership and records its settlement.
void GptOssBorrowedTransactionProgression::execute_projection(
    const ServingOperation &serving, std::size_t rows,
    PreparedGptOssPhysicalProjection &prepared, GptOssM17SettlementStage stage,
    std::size_t row_offset) {
  auto &result = state_->execution_result;
  if (!membership_.cpu()) {
    if (!rows)
      return;
    execute_physical_projection(
        capability_.physical_ready(), capability_.physical_batcher(), serving,
        rows, prepared, result, stage, before_settlement_, row_offset);
    return;
  }
  std::optional<PhysicalGemmOperation> operation;
  if (rows)
    operation.emplace(
        make_physical_operation(serving, rows, prepared, row_offset));
  membership_.cpu()->arrive(membership_.participant(),
                            membership_.cpu_identity(), std::move(operation),
                            &prepared, result, stage, before_settlement_,
                            serving.unit_identity.unit_index);
}

// This phase delivers one exact physical result to E02 and then settles the
// same scheduler operation, retaining the final one-shot completion proof.
void GptOssBorrowedTransactionProgression::settle_completed_physical_unit(
    ExecutedPhysicalUnit completed) {
  if (!completed.output)
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  const auto unit_index = completed.prepared.unit_index;
  auto proof = plan_->complete_physical_unit(unit_index, *completed.output);
  if (proof) {
    if (unit_index != final_unit_ || completion_proof_)
      ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
    completion_proof_.emplace(std::move(*proof));
  } else if (unit_index == final_unit_) {
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  }
  {
    auto lock = capability_.lock_scheduler();
    capability_.scheduler().complete_prepared_cpu_unit(
        state_->scheduler_plan, completed.prepared.serving());
  }
  ++state_->execution_result.scheduler_units;
}

// This phase consumes the final-unit-only proof and lets the transaction owner
// perform its established successful KV commit exactly once.
void GptOssBorrowedTransactionProgression::commit_completed_transaction() {
  if (!completion_proof_)
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  plan_->settle_completed(std::move(*completion_proof_));
  completion_proof_.reset();
}

// This phase finalizes and removes the exact scheduler request, verifies the
// physical batcher drain, and transfers the transaction-owned result once.
GptOssCompleteModelExecutionResult
GptOssBorrowedTransactionProgression::finish_scheduler_and_extract_result() {
  const ModelExecutionRequestId request_id{
      state_->paged.config().request.value};
  {
    auto lock = capability_.lock_scheduler();
    capability_.scheduler().finish_request_in_place(
        RequestId{request_id.raw_id()}, 1);
    if (!capability_.scheduler().take_terminal_request(
            RequestId{request_id.raw_id()}))
      ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  }
  const auto batcher_snapshot = capability_.physical_batcher().snapshot();
  if (batcher_snapshot.has_prepared_round ||
      batcher_snapshot.has_admitted_round)
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  state_->execution_result.authority_drained = true;
  return std::move(state_->execution_result);
}

// This phase executes one complete prepared semantic unit through the
// already-selected CPU or Vulkan path, or transfers one provider suspension.
#ifdef VULFORMER_ENABLE_VULKAN
GptOssBorrowedTransactionProgression::PhysicalUnitExecution
#else
GptOssBorrowedTransactionProgression::ExecutedPhysicalUnit
#endif
GptOssBorrowedTransactionProgression::execute_physical_unit_or_suspend(
    PreparedPhysicalUnit prepared) {
  auto &state = *state_;
  auto &result = state.execution_result;
  auto &capability = capability_;
  auto &producer = capability_.producer();
  const auto unit_index = prepared.unit_index;
  const auto &serving = prepared.serving();
#ifdef VULFORMER_ENABLE_VULKAN
  auto &resumption = prepared.retired_provider.route;
  auto &provider_resume = prepared.retired_provider.disposition;
#endif
  const TensorHandle *unit_output = nullptr;
#ifdef VULFORMER_ENABLE_VULKAN
  auto *vulkan_backend = capability.vulkan_backend();
  if (vulkan_backend) {
    if (!capability.shared_cpu_runtime())
      throw std::invalid_argument(
          "GPT-OSS Vulkan CPU attention runtime is absent");
    if (unit_index == 0) {
      vulkan_backend->execute_embedding(serving, state.token_ids);
      unit_output = &state.embedding->output().tensor();
    } else if (unit_index == final_unit_) {
      vulkan_backend->execute_finalization(
          serving, ModelExecutionTensorBinding::output(
                       state.finalization->output().tensor()));
      unit_output = &state.finalization->output().tensor();
    } else {
      auto layer =
          std::const_pointer_cast<LayerPlan>(state.layers[unit_index - 1]);
      if (!resumption) {
        const auto *gpu = layer->attention->gpu_attention();
        const auto &cpu = layer->attention->paged_attention();
        if (static_cast<bool>(gpu) == static_cast<bool>(cpu))
          process_fatal_invariant("GPT-OSS attention provider selection");
        auto member = TransformerVulkanLayerBatchMember{
            serving, unit_index - 1, state.positions, cpu,
            capability.shared_cpu_runtime(), layer->attention_group_identity,
            gpu ? std::optional<GpuResidentTransformerAttentionPlan>(*gpu)
                : std::nullopt};
        // This unit owns attention only; its routed continuation consumes
        // the retained residual and normalized input after provider resume.
        member.separate_routed_continuation = true;
        const auto submissions =
            vulkan_backend->begin_retained_layer_batch(std::span(&member, 1));
        if (submissions.size() != 1)
          process_fatal_invariant("GPT-OSS attention submission cardinality");
        const auto submission = submissions.front();
        return ProviderPendingOperation{submission, serving};
      }
      if (resumption->pending.submission.provider !=
              resumption->ready.provider ||
          resumption->pending.submission.request != resumption->ready.request ||
          resumption->pending.submission.request_epoch !=
              resumption->ready.request_epoch ||
          resumption->pending.submission.slot != resumption->ready.slot ||
          !provider_resume ||
          *provider_resume != TransformerVulkanLayerResume::Completed)
        throw std::runtime_error("GPT-OSS Vulkan attention did not complete");
      if (state.model->packed_cpu_authority()) {
        const auto layer_index = unit_index - 1;
        const auto &routed_workspace = layer->routed->workspace();
        vulkan_backend->download_packed_routed_input(
            serving, layer_index,
            ModelExecutionTensorBinding::output(
                layer->post_attention_norm->output().tensor()));
        execute_projection(serving, state.rows,
                           state.layer_projections.at(layer_index).at(4),
                           GptOssM17SettlementStage::RoutedPhysical);
        layer->routed->select_prepared_routes();
        prepare_expert_order(*layer, state.layer_packed_row_maps[layer_index]);
        if (membership_.vulkan()) {
          membership_.vulkan()->arrive_packed(
              membership_.participant(), membership_.vulkan_identity(), serving,
              layer_index, *layer, state.layer_packed_row_maps[layer_index],
              *state.model);
        } else {
          const auto &parameters = state.model->layer(layer_index).mlp;
          bool packed_expert_cancelled = false;
          for (std::size_t expert = 0;
               expert < state.model->config().expert_count; ++expert) {
            const auto begin = layer->expert_offsets[expert];
            const auto end = layer->expert_offsets[expert + 1];
            const auto rows = end - begin;
            const auto gate_bias_offset = checked_multiply(
                expert,
                checked_multiply(state.model->config().intermediate_width,
                                 std::size_t{2},
                                 "GPT-OSS packed bias width overflows"),
                "GPT-OSS packed bias offset overflows");
            const auto down_bias_offset =
                checked_multiply(expert, state.model->config().hidden_width,
                                 "GPT-OSS packed bias offset overflows");
            auto gate_bias =
                ModelExecutionTensorBinding::parameter(TensorHandle(
                    TensorDesc::f32({static_cast<std::int64_t>(
                        2 * state.model->config().intermediate_width)}),
                    parameters.gate_up_bias.tensor().storage(),
                    checked_add(
                        parameters.gate_up_bias.tensor().offset_bytes(),
                        checked_multiply(gate_bias_offset, sizeof(float),
                                         "GPT-OSS bias offset overflows"),
                        "GPT-OSS bias offset overflows"),
                    checked_multiply(
                        2 * state.model->config().intermediate_width,
                        sizeof(float), "GPT-OSS bias bytes overflow")));
            auto down_bias =
                ModelExecutionTensorBinding::parameter(TensorHandle(
                    TensorDesc::f32({static_cast<std::int64_t>(
                        state.model->config().hidden_width)}),
                    parameters.down_bias.tensor().storage(),
                    checked_add(
                        parameters.down_bias.tensor().offset_bytes(),
                        checked_multiply(down_bias_offset, sizeof(float),
                                         "GPT-OSS bias offset overflows"),
                        "GPT-OSS bias offset overflows"),
                    checked_multiply(state.model->config().hidden_width,
                                     sizeof(float),
                                     "GPT-OSS bias bytes overflow")));
            if (!vulkan_backend->execute_packed_expert_projection(
                    serving, layer_index, expert, false, begin, rows,
                    ModelExecutionTensorBinding::input(
                        routed_workspace.weighted_output.tensor()),
                    std::move(gate_bias),
                    ModelExecutionTensorBinding::output(
                        routed_workspace.gate_up.tensor()))) {
              packed_expert_cancelled = true;
              break;
            }
            if (rows)
              activate_expert_range(*layer, begin, end);
            if (!vulkan_backend->execute_packed_expert_projection(
                    serving, layer_index, expert, true, begin, rows,
                    ModelExecutionTensorBinding::input(
                        routed_workspace.gated_product.tensor()),
                    std::move(down_bias),
                    ModelExecutionTensorBinding::output(
                        routed_workspace.expert_output.tensor()))) {
              packed_expert_cancelled = true;
              break;
            }
          }
          if (!packed_expert_cancelled) {
            scatter_weight_and_merge_experts(*layer);
            vulkan_backend->upload_packed_routed_output(
                serving, layer_index,
                ModelExecutionTensorBinding::input(
                    layer->routed->output().tensor()));
          }
        }
      } else {
        if (membership_.vulkan())
          membership_.vulkan()->arrive_float(membership_.participant(),
                                             membership_.vulkan_identity(),
                                             serving, unit_index - 1);
        else
          vulkan_backend->execute_routed_moe(serving, unit_index - 1);
      }
      unit_output = &layer->output().tensor();
      ++result.admitted_groups;
      ++result.completed_groups;
      ++result.acknowledged_groups;
      ++result.attention_groups;
      const auto &geometry = state.model->config();
      const bool sliding =
          geometry.layer_kinds[unit_index - 1] == GptOssAttentionKind::Sliding;
      const CpuFloat32PagedCachedAttentionConfig attention_config{
          static_cast<int>(state.rows),
          static_cast<int>(geometry.query_head_count),
          static_cast<int>(geometry.kv_head_count),
          static_cast<int>(geometry.head_dimension),
          static_cast<int>(geometry.head_dimension),
          sliding ? PagedCachedAttentionVisibility::SlidingCausal
                  : PagedCachedAttentionVisibility::FullCausal,
          sliding ? static_cast<int>(geometry.sliding_window) : 0,
          1.0f / std::sqrt(static_cast<float>(geometry.head_dimension)),
          AttentionScoreTransform::None,
          0.0f,
          32};
      result.attention_tiles +=
          paged_cached_attention_task_count(attention_config, state.positions);
      result.attention_reductions +=
          checked_multiply(state.rows, geometry.query_head_count,
                           "GPT-OSS attention reduction count overflows");
    }
    ++result.physical_claims;
  } else
#endif
      if (unit_index == 0) {
    CpuFloat32DensePrimitiveExecutor{}.execute(*state.embedding->prepared);
    result.publications.push_back(OperationKind::EmbeddingLookup);
    unit_output = &state.embedding->output().tensor();
  } else if (unit_index == final_unit_) {
    CpuFloat32DensePrimitiveExecutor{}.execute(*state.finalization->norm);
    result.publications.push_back(OperationKind::DensePrimitive);
    execute_projection(serving, state.rows, state.final_projections.at(0),
                       GptOssM17SettlementStage::TerminalPhysical);
    result.publications.push_back(OperationKind::DensePrimitive);
    unit_output = &state.finalization->output().tensor();
  } else {
    auto layer =
        std::const_pointer_cast<LayerPlan>(state.layers[unit_index - 1]);
    CpuFloat32DensePrimitiveExecutor{}.execute(*layer->input_norm);
    result.publications.push_back(OperationKind::DensePrimitive);
    for (std::size_t projection = 0; projection < 3; ++projection)
      execute_projection(
          serving, state.rows,
          state.layer_projections.at(unit_index - 1).at(projection),
          GptOssM17SettlementStage::AttentionPhysical);
    layer->attention->apply_prepared_rope();
    if (!layer->attention_submission)
      ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
    auto producer_lock = capability.lock_producer();
    auto publication = layer->attention_submission->take_publication();
    if (admit_cpu_provider(producer, layer->attention_submission->group()) !=
        CpuAdmissionStatus::Admitted)
      ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
    ++result.admitted_groups;
    ++result.attention_groups;
    const auto &geometry = state.model->config();
    const bool sliding =
        geometry.layer_kinds[unit_index - 1] == GptOssAttentionKind::Sliding;
    const CpuFloat32PagedCachedAttentionConfig attention_config{
        static_cast<int>(state.rows),
        static_cast<int>(geometry.query_head_count),
        static_cast<int>(geometry.kv_head_count),
        static_cast<int>(geometry.head_dimension),
        static_cast<int>(geometry.head_dimension),
        sliding ? PagedCachedAttentionVisibility::SlidingCausal
                : PagedCachedAttentionVisibility::FullCausal,
        sliding ? static_cast<int>(geometry.sliding_window) : 0,
        1.0f / std::sqrt(static_cast<float>(geometry.head_dimension)),
        AttentionScoreTransform::None,
        0.0f,
        32};
    result.attention_tiles +=
        paged_cached_attention_task_count(attention_config, state.positions);
    result.attention_reductions +=
        checked_multiply(state.rows, geometry.query_head_count,
                         "GPT-OSS attention reduction count overflows");
    if (before_settlement_)
      before_settlement_(GptOssM17SettlementStage::Attention, unit_index);
    CpuCompletionRecord completion;
    require_paged_attention_completion(
        wait_take_cpu_provider_completion(producer, completion));
    ++result.completed_groups;
    publication.publish_and_acknowledge(producer, completion);
    if (producer_lock.owns_lock())
      producer_lock.unlock();
    ++result.acknowledged_groups;
    result.publications.push_back(OperationKind::GptOssPagedAttention);
    layer->attention->merge_prepared_context();
    execute_projection(serving, state.rows,
                       state.layer_projections.at(unit_index - 1).at(3),
                       GptOssM17SettlementStage::AttentionPhysical);
    layer->attention->validate_prepared_output();
    CpuFloat32DensePrimitiveExecutor{}.execute(*layer->attention_residual);
    result.publications.push_back(OperationKind::DensePrimitive);
    CpuFloat32DensePrimitiveExecutor{}.execute(*layer->post_attention_norm);
    result.publications.push_back(OperationKind::DensePrimitive);
    execute_projection(serving, state.rows,
                       state.layer_projections.at(unit_index - 1).at(4),
                       GptOssM17SettlementStage::RoutedPhysical);
    layer->routed->select_prepared_routes();
    prepare_expert_order(*layer, state.layer_packed_row_maps[unit_index - 1]);
    for (std::size_t expert = 0; expert < state.model->config().expert_count;
         ++expert) {
      const auto begin = layer->expert_offsets[expert];
      const auto end = layer->expert_offsets[expert + 1];
      const auto expert_rows = end - begin;
      execute_projection(
          serving, expert_rows,
          state.layer_projections.at(unit_index - 1).at(5 + expert * 2),
          GptOssM17SettlementStage::RoutedPhysical, begin);
      if (expert_rows)
        activate_expert_range(*layer, begin, end);
      execute_projection(
          serving, expert_rows,
          state.layer_projections.at(unit_index - 1).at(6 + expert * 2),
          GptOssM17SettlementStage::RoutedPhysical, begin);
    }
    scatter_weight_and_merge_experts(*layer);
    result.publications.push_back(OperationKind::RoutedExperts);
    CpuFloat32DensePrimitiveExecutor{}.execute(*layer->output_residual);
    result.publications.push_back(OperationKind::DensePrimitive);
    unit_output = &layer->output().tensor();
  }
  if (!unit_output)
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  return ExecutedPhysicalUnit{std::move(prepared), *unit_output};
}

// This parent advances the borrowed transaction through complete typed phases
// and returns only a terminal result or one move-only provider suspension.
#ifdef VULFORMER_ENABLE_VULKAN
GptOssBorrowedExecutionOutcome GptOssBorrowedTransactionProgression::run() {
#else
GptOssCompleteModelExecutionResult GptOssBorrowedTransactionProgression::run() {
#endif
  if (!plan_)
    throw std::runtime_error("invalid GPT-OSS complete execution input");
  const GptOssFatalUnwindBoundary fatal_boundary;
  try {
    begin_or_validate_transaction();
    for (std::size_t unit_index = plan_->next_physical_unit();
         unit_index < unit_count_; ++unit_index) {
      auto retired_provider = retire_provider_suspension(unit_index);
      if (auto cancelled =
              discard_cancelled_transaction(unit_index, retired_provider))
        return std::move(*cancelled);
      auto prepared = prepare_current_semantic_unit(
          unit_index, std::move(retired_provider));
#ifdef VULFORMER_ENABLE_VULKAN
      auto execution = execute_physical_unit_or_suspend(std::move(prepared));
      if (auto *pending = std::get_if<ProviderPendingOperation>(&execution))
        return std::move(*pending);
      settle_completed_physical_unit(
          std::get<ExecutedPhysicalUnit>(std::move(execution)));
#else
      settle_completed_physical_unit(
          execute_physical_unit_or_suspend(std::move(prepared)));
#endif
    }
    commit_completed_transaction();
    return finish_scheduler_and_extract_result();
  } catch (...) {
    ::vulformer::process_fatal_invariant("gpt oss complete model execution invariant");
  }
}

#ifdef VULFORMER_ENABLE_VULKAN
GptOssBorrowedExecutionOutcome advance_gpt_oss_borrowed_execution(
    const std::shared_ptr<GptOssRequestTransaction> &plan,
    GptOssServiceExecutionCapability &capability,
    GptOssPhysicalExecutionMembership membership,
    std::optional<ProviderOperationResumption> resumption,
    const GptOssCompleteCancellationCheck &cancellation_requested,
    const GptOssCompleteAdmittedHook &after_begin_step,
    const GptOssM17BeforeSettlementHook &before_settlement) {
  return GptOssBorrowedTransactionProgression{plan,
                                              capability,
                                              std::move(membership),
                                              std::move(resumption),
                                              cancellation_requested,
                                              after_begin_step,
                                              before_settlement}
      .run();
}
#else
GptOssCompleteModelExecutionResult execute_gpt_oss_request_transaction(
    const std::shared_ptr<GptOssRequestTransaction> &plan,
    GptOssServiceExecutionCapability &capability,
    GptOssPhysicalExecutionMembership membership,
    const GptOssCompleteCancellationCheck &cancellation_requested,
    const GptOssCompleteAdmittedHook &after_begin_step,
    const GptOssM17BeforeSettlementHook &before_settlement) {
  return GptOssBorrowedTransactionProgression{plan,
                                              capability,
                                              std::move(membership),
                                              cancellation_requested,
                                              after_begin_step,
                                              before_settlement}
      .run();
}
#endif

} // namespace vulformer
