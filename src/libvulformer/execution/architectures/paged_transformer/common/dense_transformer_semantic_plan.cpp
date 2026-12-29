#include "execution/architectures/paged_transformer/common/dense_transformer_semantic_plan.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_capacity.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_prepared_unit_internal.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "execution/request_progression/model_execution_unit_sequence.hpp"
#include "execution/restricted_coroutine/model_execution_task.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {

// Resolve semantic attention geometry once for immediate and ahead preparation.
CpuFloat32PagedCachedAttentionConfig
dense_attention_config(const TransformerExecutionConfig &config,
                       std::size_t rows, std::size_t layer,
                       ComputationMode computation_mode, bool gpu_backing,
                       int tokens_per_page) {
  CpuFloat32PagedCachedAttentionConfig attention_config{
      static_cast<int>(rows),
      static_cast<int>(config.query_heads(layer)),
      static_cast<int>(config.kv_heads(layer)),
      static_cast<int>(config.attention_reader_dimension(layer)),
      static_cast<int>(config.attention_reader_dimension(layer)),
      config.layer_is_sliding(layer)
          ? PagedCachedAttentionVisibility::SlidingCausal
          : PagedCachedAttentionVisibility::FullCausal,
      static_cast<int>(config.attention_sliding_window(layer)),
      config.attention_scale > 0.0f
          ? config.attention_scale
          : 1.0f / std::sqrt(static_cast<float>(
                       config.attention_head_dimension(layer))),
      config.attention_softcap > 0.0f ? AttentionScoreTransform::Softcap
                                      : AttentionScoreTransform::None,
      config.attention_softcap,
      gpu_backing ? tokens_per_page : kCpuPagedCachedAttentionTileTokens};
  attention_config.computation_mode = computation_mode;
  if (config.mla_attention && !gpu_backing)
    attention_config.compact_rotary_head_dim =
        static_cast<int>(config.mla_attention->rotary_width());
  return attention_config;
}

ModelExecutionTensorBinding
make_output(std::vector<std::int64_t> shape,
            TensorDType dtype = TensorDType::Float32,
            bool for_overwrite = false) {
  const auto desc = TensorDesc(dtype, std::move(shape));
  return ModelExecutionTensorBinding::output(TensorHandle(
      desc,
      for_overwrite
          ? TensorStorage::make_host_for_overwrite(
                Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size)
          : TensorStorage::make_host(Place::local_cpu(),
                                     TensorMemoryKind::HostPageable, desc.byte_size),
      0, desc.byte_size));
}

DenseTransformerLayerWorkspace
make_layer_workspace(std::size_t rows, std::size_t tasks,
                     const TransformerExecutionConfig &config,
                     std::size_t layer, ActivationStorageMode storage_mode,
                     bool cpu_attention, bool cpu_feed_forward,
                     const std::shared_ptr<CpuRoutedWorkspace> &cpu_routed,
                     const std::shared_ptr<TransformerMlaCpuWorkspace> &cpu_mla,
                     const std::shared_ptr<TransformerGatedDeltaWorkspace>
                         &cpu_gated_delta = {}) {
  const auto int64_max =
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  if (rows > int64_max || tasks > int64_max ||
      config.residual_width() > int64_max ||
      config.query_heads(layer) > int64_max ||
      config.kv_heads(layer) > int64_max ||
      config.attention_head_dimension(layer) > int64_max ||
      config.dense_feed_forward_width(layer) > int64_max)
    throw std::overflow_error(
        "dense Transformer workspace dimension is not representable");
  const auto r = static_cast<std::int64_t>(rows);
  const auto t = static_cast<std::int64_t>(tasks);
  const auto h = static_cast<std::int64_t>(config.hidden_width);
  const auto residual = static_cast<std::int64_t>(config.residual_width());
  const auto q = static_cast<std::int64_t>(config.query_heads(layer));
  const auto kv = static_cast<std::int64_t>(config.kv_heads(layer));
  const auto d =
      static_cast<std::int64_t>(config.attention_head_dimension(layer));
  const auto f =
      static_cast<std::int64_t>(config.dense_feed_forward_width(layer));
  const auto activation_dtype = activation_tensor_dtype(storage_mode);
  if (!cpu_attention && !cpu_feed_forward) {
    // Device-only semantic delivery borrows one output binding. The selected
    // backend owns QKV, normalization, attention and FFN workspace; reserving
    // CPU replicas here would create unused per-layer request allocations.
    // This is an output binding, never an initialized input. Any host consumer
    // first receives a complete backend readback. Avoid touching an unused CPU
    // mirror during each ahead/chunk plan; CPU workspace keeps zeroed storage.
    return {.output = make_output({r, residual}, activation_dtype, true)};
  }
  const auto activation = [activation_dtype](std::vector<std::int64_t> shape) {
    return make_output(std::move(shape), activation_dtype);
  };
  if (config.mla_attention && (cpu_attention || cpu_feed_forward)) {
    // The compact attention owner consumes only absorbed query, latent/rotary
    // candidates and context. Selected CPU projection adds its own scratch;
    // GPU math retains no CPU projection or FFN replicas.
    const auto latent = static_cast<std::int64_t>(
        config.mla_attention->projection().latent_width);
    const auto rotary =
        static_cast<std::int64_t>(config.mla_attention->rotary_width());
    CpuFloat32PagedCachedAttentionConfig attention_config;
    attention_config.key_head_dim = attention_config.value_head_dim =
        static_cast<int>(latent);
    attention_config.compact_rotary_head_dim = static_cast<int>(rotary);
    const auto query_width = attention_config.query_head_dimension();
    const bool reduced =
        !cpu_feed_forward && storage_mode != ActivationStorageMode::Float32;
    const auto compact = [&](std::vector<std::int64_t> shape) {
      return cpu_feed_forward ? make_output(std::move(shape))
                              : activation(std::move(shape));
    };
    const auto cpu = [&](std::vector<std::int64_t> shape,
                         bool selected = true) {
      return cpu_feed_forward && selected ? make_output(std::move(shape))
                                          : ModelExecutionTensorBinding{};
    };
    const bool dense = config.has_dense_feed_forward(layer);
    return {.input_norm = cpu({r, h}),
            .query = compact({r, q, query_width}),
            .key = compact({r, kv, latent}),
            .value = compact({r, kv, rotary}),
            .paged = cpu_attention
                ? std::optional(CpuFloat32PagedCachedAttentionWorkspace{
                    make_output({t, latent}), make_output({t}),
                    make_output({t}), make_output({r, q}), make_output({r, q}),
                    reduced ? std::optional(make_output({r, kv, latent}))
                            : std::nullopt,
                    reduced ? std::optional(make_output({r, kv, rotary}))
                            : std::nullopt})
                : std::nullopt,
            .context = make_output({r, q, latent}),
            .merged = cpu({r, static_cast<std::int64_t>(
                                  config.attention_output_width(layer))}),
            .projected = cpu({r, h}),
            .attention_residual = cpu({r, h}),
            .ffn_norm = cpu({r, h}),
            .gate = cpu({r, f}, dense),
            .up = cpu({r, f}, dense),
            .product = cpu({r, f}, dense),
            .down = cpu({r, h}, dense),
            .output = activation({r, h}),
            .routed = cpu_feed_forward ? cpu_routed : nullptr,
            .mla = cpu_mla};
  }
  if (config.attention_kind(layer) == TransformerAttentionKind::GatedDelta) {
    if (!cpu_attention || !cpu_feed_forward)
      throw std::invalid_argument(
          "gated delta CPU workspace requires CPU layer execution");
    if (!cpu_gated_delta)
      throw std::invalid_argument(
          "gated delta layer has no prepared workspace");
    const auto &bank = cpu_gated_delta;
    using R = TransformerGatedDeltaRegion;
    const auto dense_activation = [&](std::vector<std::int64_t> shape) {
      return config.has_dense_feed_forward(layer)
                 ? activation(std::move(shape))
                 : ModelExecutionTensorBinding{};
    };
    const auto &gated = bank->binding(R::GatedOutput).tensor();
    const auto merged_desc = TensorDesc::f32(
        {r, to_int64_checked(config.gated_delta->value_width())});
    return {.input_norm = activation({r, h}),
            .query = bank->binding(R::Query),
            .key = bank->binding(R::Key),
            .value = bank->binding(R::Value),
            .context = bank->binding(R::Core),
            .merged = ModelExecutionTensorBinding::output(
                TensorHandle(merged_desc, gated.storage(), gated.offset_bytes(),
                             merged_desc.byte_size)),
            .projected = activation({r, h}),
            .attention_residual = activation({r, residual}),
            .ffn_norm = activation({r, h}),
            .gate = dense_activation({r, f}),
            .up = dense_activation({r, f}),
            .product = dense_activation({r, f}),
            .down = dense_activation({r, h}),
            .output = activation({r, residual}),
            .routed = cpu_routed,
            .gated_delta = bank};
  }
  const bool reduced = storage_mode != ActivationStorageMode::Float32;
  std::optional<CpuFloat32PagedCachedAttentionWorkspace> paged;
  // GPU-backed steps do not allocate CPU page-summary or conversion scratch.
  // The GPU provider will reserve its own device summary workspace at lowering.
  if (cpu_attention)
    paged.emplace(CpuFloat32PagedCachedAttentionWorkspace{
        make_output({t, d}), make_output({t}), make_output({t}),
        make_output({r, q}), make_output({r, q}),
        reduced ? std::optional<ModelExecutionTensorBinding>(
                      make_output({r, kv, d}))
                : std::nullopt,
        reduced ? std::optional<ModelExecutionTensorBinding>(
                      make_output({r, kv, d}))
                : std::nullopt});
  const auto dense_activation = [&](std::vector<std::int64_t> shape) {
    return cpu_feed_forward && config.has_dense_feed_forward(layer)
               ? activation(std::move(shape))
               : ModelExecutionTensorBinding{};
  };
  const auto intermediate = [&](std::vector<std::int64_t> shape) {
    return config.cpu_float32_intermediates ? make_output(std::move(shape))
                                            : activation(std::move(shape));
  };
  DenseTransformerLayerWorkspace result{
      intermediate({r, h}),     activation({r, q, d}),
      activation({r, kv, d}),   activation({r, kv, d}),
      activation({r, q, d}),    activation({r, kv, d}),
      std::move(paged),         make_output({r, q, d}),
      intermediate({r, q, d}),  intermediate({r, h}),
      intermediate({r, residual}), intermediate({r, h}),
      dense_activation({r, f}), dense_activation({r, f}),
      dense_activation({r, f}), dense_activation({r, h}),
      activation({r, residual}), nullptr};
  if (config.attention_query_gate) {
    result.raw_gated_query.emplace(
        make_output({r, to_int64_checked(config.query_weight_width(layer))}));
    result.query_gate.emplace(make_output({r, q, d}));
  }
  // Expert activations belong to CPU lowering only. GPU plans retain their
  // own device FFN ranges and must not allocate this host workspace.
  if (cpu_feed_forward && config.has_routed_experts(layer))
    result.routed = cpu_routed;
  return result;
}

std::shared_ptr<const PreparedDenseTransformerUnit>
make_prepared_unit(std::shared_ptr<PreparedDenseTransformerUnit::Impl> work) {
  return std::make_shared<const PreparedDenseTransformerUnit>(std::move(work));
}

ModelExecutionTask dense_transformer_unit_task(
    std::shared_ptr<const PreparedDenseTransformerUnit> prepared) {
  const auto unit = co_await GetModelUnitContextAwaiter{};
  auto result = co_await unit.execute<OperationKind::DenseTransformerUnit>(
      DenseTransformerUnitRequest{prepared});
  // Both CPU and GPU return here only after the exact numerical operation and
  // any ordered FFN tail finish. This is the one recurrent layer frontier.
  const auto &work = prepared->physical_work();
  if (work.recurrent_step)
    work.recurrent_step->complete_layer(work.index - 1);
  else if (work.qwen4_auxiliary_step)
    work.qwen4_auxiliary_step->complete_layer(work.index - 1);
  co_return unit.finish(std::move(result.output));
}

} // namespace

PreparedDenseTransformerUnit::PreparedDenseTransformerUnit(
    std::shared_ptr<const Impl> implementation)
    : impl_(std::move(implementation)) {
  if (!impl_ || !impl_->request_id.is_valid() || !impl_->rows ||
      !impl_->model || !impl_->result ||
      (impl_->kind == PreparedDenseTransformerUnitKind::Embedding &&
       impl_->index != 0) ||
      (impl_->kind == PreparedDenseTransformerUnitKind::Layer &&
       (!impl_->index || impl_->index > impl_->model->config().layer_count)) ||
      (impl_->kind == PreparedDenseTransformerUnitKind::Finalization &&
       impl_->index != impl_->model->config().layer_count + 1))
    throw std::invalid_argument("invalid prepared dense Transformer unit");
}

PreparedDenseTransformerUnit::~PreparedDenseTransformerUnit() = default;

const ModelExecutionTensorBinding &
PreparedDenseTransformerUnit::output() const noexcept {
  return *impl_->result;
}

std::size_t PreparedDenseTransformerUnit::unit_index() const noexcept {
  return impl_->index;
}

void PreparedDenseTransformerUnit::validate_against(
    const ModelExecutionUnitTensorBindings &bindings) const {
  impl_->validate_against(bindings);
}

const PreparedDenseTransformerUnit::Impl &
PreparedDenseTransformerUnit::physical_work() const noexcept {
  return *impl_;
}

#ifdef VULFORMER_ENABLE_VULKAN
bool PreparedDenseTransformerUnit::prepare_next_gpu_attention_tasks() const {
  if (impl_->kind != PreparedDenseTransformerUnitKind::Layer ||
      !impl_->reusable_gpu_workspace || !impl_->workspace ||
      impl_->positions.size() != 1 ||
      impl_->positions.front() >= std::numeric_limits<int>::max() - 1)
    return false;
  const auto *attention = impl_->gpu_attention();
  if (!attention || attention->config.selected_groups)
    return false;
  const std::array positions{impl_->positions.front() + 1};
  const auto page_tokens = attention->reservation->config().tokens_per_page;
  auto &future = impl_->workspace->gpu_attention_tasks;
  if (future && future->matches(attention->config, positions, page_tokens, true))
    return false;
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::VulkanNextDecodeAttentionTaskPlanning);
  // The physical claim owns this request until settlement. No next semantic
  // plan can read this future pointer before that boundary; the current GPU
  // attention plan already owns its separate immutable task-plan snapshot.
  future = std::make_shared<const ResidentPagedAttentionTaskPlan>(
      attention->config, positions, page_tokens, true);
  return true;
}
#endif

void PreparedDenseTransformerUnit::Impl::validate_against(
    const ModelExecutionUnitTensorBindings &bindings) const {
  bindings.validate();
  if (bindings.unit_identity().unit_index != index ||
      !same_model_execution_tensor_view(bindings.output().tensor(),
                                        result->tensor()))
    throw std::runtime_error("dense Transformer unit binding mismatch");
}

DenseTransformerAheadInput::DenseTransformerAheadInput(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    ModelExecutionRequestId request_id, int logical_begin,
    std::vector<std::int64_t> tokens, bool prepare_layer_bindings,
    std::uint64_t placement_generation, bool defer_layer_binding_preparation,
    int gpu_tokens_per_page)
    : model_(std::move(model)), request_id_(request_id),
      logical_begin_(logical_begin),
      placement_generation_(placement_generation), tokens_(std::move(tokens)),
      gpu_tokens_per_page_(gpu_tokens_per_page) {
  if (!model_ || !request_id_.is_valid() || logical_begin_ < 0 ||
      tokens_.empty() ||
      tokens_.size() > static_cast<std::size_t>(
                           std::numeric_limits<int>::max() - logical_begin_))
    throw std::invalid_argument("invalid ahead Transformer input");
  validate_dense_transformer_step_geometry(*model_, tokens_.size());
  for (const auto token : tokens_)
    if (token < 0 ||
        static_cast<std::size_t>(token) >= model_->config().vocabulary_size)
      throw std::invalid_argument(
          "ahead Transformer embedding token is out of range");
  positions_.resize(tokens_.size());
  std::iota(positions_.begin(), positions_.end(), logical_begin_);
  binding_preparation_.store(prepare_layer_bindings
                                 ? BindingPreparation::Pending
                                 : BindingPreparation::Disabled,
                             std::memory_order_relaxed);
  if (!defer_layer_binding_preparation)
    prepare_pending_layer_bindings();
}

bool DenseTransformerAheadInput::prepare_pending_layer_bindings(
    void *test_only_context,
    void (*test_only_before_publish)(void *) noexcept) {
  auto expected = BindingPreparation::Pending;
  if (!binding_preparation_.compare_exchange_strong(
          expected, BindingPreparation::Preparing, std::memory_order_acq_rel))
    return false;
#ifdef VULFORMER_ENABLE_VULKAN
  const auto diagnostic_begin = execution_diagnostic_timing_enabled()
                                    ? execution_diagnostic_now_nanoseconds() : 0;
  if (diagnostic_begin)
    execution_diagnostic_trace(
        stderr, "diagnostic_prefill_ahead phase=prepare_begin hint=%p request=%llu "
        "first_position=%d rows=%zu timestamp_ns=%llu\n", static_cast<const void *>(this),
        static_cast<unsigned long long>(request_id_.raw_id()), logical_begin_,
        tokens_.size(), static_cast<unsigned long long>(diagnostic_begin));
#endif
  // One producer builds host bindings without touching current activation/KV
  // grants. A concurrent consumer may take immutable input immediately; only
  // acquire-Ready can expose the completed payload to that consumer.
  const auto &config = model_->config();
  std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>> prepared;
  prepared.reserve(config.layer_count);
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    auto workspace =
        std::make_shared<DenseTransformerLayerWorkspace>(make_layer_workspace(
            tokens_.size(), 0, config, layer, model_->activation_storage(),
            false, false, nullptr, nullptr));
#ifdef VULFORMER_ENABLE_VULKAN
    if (gpu_tokens_per_page_ > 0 && !model_->attention_selected_groups(layer) &&
        config.attention_kind(layer) == TransformerAttentionKind::PagedSoftmax)
      workspace->gpu_attention_tasks =
          std::make_shared<const ResidentPagedAttentionTaskPlan>(
              dense_attention_config(config, tokens_.size(), layer,
                                     ComputationMode::Correctness, true,
                                     gpu_tokens_per_page_),
              positions_, gpu_tokens_per_page_, true);
#endif
    prepared.push_back(std::move(workspace));
  }
  if (test_only_before_publish)
    test_only_before_publish(test_only_context);
  host_layer_bindings_ = std::move(prepared);
  expected = BindingPreparation::Preparing;
  const auto published = binding_preparation_.compare_exchange_strong(
      expected, BindingPreparation::Ready, std::memory_order_release,
      std::memory_order_relaxed);
#ifdef VULFORMER_ENABLE_VULKAN
  if (diagnostic_begin) {
    std::uint64_t host_output_bytes = 0;
    for (const auto &workspace : host_layer_bindings_)
      host_output_bytes += workspace->output.tensor().desc().byte_size;
    execution_diagnostic_trace(
        stderr, "diagnostic_prefill_ahead phase=prepare_end hint=%p request=%llu "
        "first_position=%d rows=%zu published=%d host_output_bytes=%llu "
        "device_bytes=0 timestamp_ns=%llu\n", static_cast<const void *>(this),
        static_cast<unsigned long long>(request_id_.raw_id()), logical_begin_,
        tokens_.size(), published, static_cast<unsigned long long>(host_output_bytes),
        static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
  }
#endif
  return published;
}

DenseTransformerAheadInput::Consumed DenseTransformerAheadInput::take_for(
    const DenseTransformerExecutionModel &model,
    ModelExecutionRequestId request_id, const RequestPagedKvState *paged,
    const TransformerRecurrentState *recurrent,
    std::span<const std::int64_t> selected_tokens,
    DenseTransformerStepProgression progression) {
  const bool successor =
      progression == DenseTransformerStepProgression::PrefillSuccessor;
  if (model_.get() != &model || request_id_ != request_id ||
      (!paged && !recurrent) || tokens_.empty() ||
      binding_preparation_.load(std::memory_order_acquire) ==
          BindingPreparation::Consumed ||
      (paged && (paged->execution_request().value != request_id.raw_id() ||
                 (successor ? paged->successor_begin_tokens()
                            : paged->committed_tokens()) != logical_begin_ ||
                 (!successor && (paged->has_active_transaction() ||
                                  paged->has_prepared_step())))) ||
      (recurrent && (recurrent->request() != request_id ||
                     (successor ? recurrent->next_step_begin()
                                : recurrent->committed_tokens()) !=
                         static_cast<std::size_t>(logical_begin_) ||
                     (!successor && recurrent->has_live_steps()))))
    throw std::logic_error(
        "ahead Transformer input differs from authorized preparation frontier");
  // The row allocator owns the new chunk size. Speculative host preparation
  // owns no KV grant, so a shorter matching prefix is a legitimate consumer.
  // Validate the complete request before changing any retained preparation.
  if (selected_tokens.empty() || selected_tokens.size() > tokens_.size() ||
      !std::equal(selected_tokens.begin(), selected_tokens.end(), tokens_.begin()))
    throw std::logic_error("ahead Transformer selected prompt is not its prefix");
  if (selected_tokens.size() != tokens_.size()) {
    discard_layer_bindings();
  }
  if (!paged || placement_generation_ != paged->placement_generation() ||
      !paged->config().all_physical_layers_gpu())
    discard_layer_bindings();
  // Ordinary settled consumption can finish an unclaimed preparation itself.
  // A wavefront consumer never moves future work onto its entrance; if the
  // submitted predecessor has not published the payload, use cold bindings.
  const bool prepared_here = !successor && prepare_pending_layer_bindings();
  const auto state = binding_preparation_.exchange(
      BindingPreparation::Consumed, std::memory_order_acq_rel);
  if (state == BindingPreparation::Consumed)
    throw std::logic_error("ahead Transformer input was already consumed");
  Consumed result;
  result.tokens.assign(selected_tokens.begin(), selected_tokens.end());
  result.positions.assign(positions_.begin(),
                           positions_.begin() + selected_tokens.size());
  if (state == BindingPreparation::Ready)
    result.host_layer_bindings = host_layer_bindings_;
  result.prepared_host_bindings_here = prepared_here;
#ifdef VULFORMER_ENABLE_VULKAN
  if (execution_diagnostic_timing_enabled())
    execution_diagnostic_trace(
        stderr, "diagnostic_prefill_ahead phase=consume hint=%p request=%llu "
        "first_position=%d rows=%zu payload_ready=%d prepared_here=%d "
        "timestamp_ns=%llu\n", static_cast<const void *>(this),
        static_cast<unsigned long long>(request_id_.raw_id()), logical_begin_,
        selected_tokens.size(), state == BindingPreparation::Ready, prepared_here,
        static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()));
#endif
  return result;
}

#ifdef VULFORMER_ENABLE_VULKAN
class DenseTransformerStepPlan::ReusableGpuDecodeStorage final {
public:
  const DenseTransformerExecutionModel *model_identity = nullptr;
  ActivationStorageMode storage_mode = ActivationStorageMode::Float32;
  std::shared_ptr<ModelExecutionTensorBinding> hidden;
  std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>> layers;
  std::shared_ptr<ModelExecutionTensorBinding> final_norm;
  std::shared_ptr<ModelExecutionTensorBinding> final_result;
  // These immutable wrappers and their mutable request-local records are
  // reused only after the preceding step has settled. Dynamic token,
  // position, transaction-grant, and result fields are rebound below before
  // a new semantic program can observe them.
  std::vector<std::shared_ptr<PreparedDenseTransformerUnit::Impl>> unit_work;
  std::vector<std::shared_ptr<const PreparedDenseTransformerUnit>> units;
};
#endif

class DenseTransformerStepPlan::Impl {
public:
  Impl(std::shared_ptr<const DenseTransformerExecutionModel> model,
       std::shared_ptr<RequestPagedKvState> paged,
       ModelExecutionRequestId request_id, std::vector<std::int64_t> tokens,
       bool cpu_feed_forward, bool cpu_embedding,
       DenseTransformerOutputDemand output_demand,
       std::vector<int> prepared_positions,
       std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>
           prepared_host_layer_bindings,
       DenseTransformerStepProgression progression,
       void *test_only_after_kv_prepare_context,
       void (*test_only_after_kv_prepare_hook)(void *) noexcept,
       ComputationMode computation_mode,
       std::shared_ptr<TransformerRecurrentState> recurrent_state
#ifdef VULFORMER_ENABLE_VULKAN
       ,
       std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
       bool enable_reusable_decode_storage,
       std::shared_ptr<ReusableGpuDecodeStorage> reusable_decode_storage,
       std::shared_ptr<VulkanKvWeightReadLease> weight_readers,
       std::vector<FixedWeightPlace> dense_layer_places
#endif
       ,
       std::vector<DenseTransformerImageEmbedding> image_embeddings = {},
       std::optional<TensorHandle> read_only_canvas_embeddings = std::nullopt,
       std::optional<Qwen4MtpIngress> mtp_ingress = std::nullopt)
      : model(std::move(model)), paged(std::move(paged)),
        recurrent_state(std::move(recurrent_state)), request_id(request_id),
        rows(tokens.size()), logical_begin(0),
        successor_chunk(progression ==
                        DenseTransformerStepProgression::PrefillSuccessor),
        read_only_canvas(read_only_canvas_embeddings.has_value()),
        draft_verification(progression ==
                           DenseTransformerStepProgression::DraftVerification) {
    if (!this->model || !request_id.is_valid() || !rows)
      throw std::invalid_argument("invalid dense Transformer step plan");
    if (draft_verification &&
        (!this->paged || (this->recurrent_state && !this->model->qwen4()) || read_only_canvas ||
         !image_embeddings.empty() ||
         output_demand != DenseTransformerOutputDemand::FullLogits))
      throw std::invalid_argument("invalid paged Transformer draft verification");
    const auto paged_layers = this->model->config().paged_attention_layer_count();
    if (static_cast<bool>(this->paged) != (paged_layers != 0) ||
        (this->paged &&
         (this->paged->execution_request().value != request_id.raw_id() ||
          static_cast<std::size_t>(this->paged->config().layer_count) !=
              paged_layers)))
      throw std::invalid_argument(
          "Transformer step paged state differs from selected attention layers");
    // A recurrent-only sequence owns no paged state or synthetic KV geometry.
    // Both state kinds expose the same authorized preparation frontier.
    const auto begin =
        this->paged
            ? static_cast<std::size_t>(
                  successor_chunk ? this->paged->successor_begin_tokens()
                                  : this->paged->committed_tokens())
            : this->recurrent_state
                  ? (successor_chunk ? this->recurrent_state->next_step_begin()
                                     : this->recurrent_state->committed_tokens())
                  : 0;
    const auto narrowed_begin = checked::try_narrow<int>(begin);
    const auto end = checked::try_add(begin, rows);
    if (!narrowed_begin || !end ||
        end.value() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::overflow_error("Transformer step positions are not representable");
    logical_begin = narrowed_begin.value();
    std::vector<CpuProjectedEmbeddingRows> projected_rows;
    std::vector<int> image_block_ends;
    if (read_only_canvas) {
      const auto &configuration = this->model->config();
      const auto &canvas = *read_only_canvas_embeddings;
#ifdef VULFORMER_ENABLE_VULKAN
      if (!cpu_feed_forward &&
          (!gpu_reservation || !this->paged ||
           !this->paged->config().all_physical_layers_gpu() ||
           enable_reusable_decode_storage || reusable_decode_storage))
        throw std::invalid_argument("GPU canvas requires its own resident KV prefix");
#endif
      if (!this->paged || successor_chunk ||
          !prepared_host_layer_bindings.empty() || !image_embeddings.empty() ||
          configuration.ple_width || configuration.gated_delta ||
          configuration.mla_attention ||
          canvas.desc().shape !=
              std::vector<std::int64_t>{
                  static_cast<std::int64_t>(rows),
                  static_cast<std::int64_t>(configuration.hidden_width)})
        throw std::invalid_argument("invalid read-only Transformer canvas");
      if (cpu_feed_forward)
        projected_rows.push_back(
          {0, ModelExecutionTensorBinding::input(std::move(*read_only_canvas_embeddings))});
    }
    if (!image_embeddings.empty()) {
      const auto &configuration = this->model->config();
      if (configuration.ple_width || configuration.gated_delta ||
          configuration.mla_attention || !prepared_host_layer_bindings.empty())
        throw std::invalid_argument(
            "image embeddings require a dense prefill plan without PLE");
      image_block_ends.assign(rows, 0);
      std::size_t previous_end = 0;
      for (auto &image : image_embeddings) {
        const auto &shape = image.rows.desc().shape;
        if (shape.size() != 2 || shape.front() <= 0 ||
            image.first_row < previous_end || image.first_row > rows ||
            static_cast<std::size_t>(shape.front()) > rows - image.first_row)
          throw std::invalid_argument("image embedding range is invalid");
        const auto row_end =
            image.first_row + static_cast<std::size_t>(shape.front());
        const auto logical_end = logical_begin + static_cast<int>(row_end);
        std::fill(image_block_ends.begin() + image.first_row,
                  image_block_ends.begin() + row_end, logical_end);
        if (cpu_embedding)
          projected_rows.push_back(
              {image.first_row, ModelExecutionTensorBinding::input(
                                    std::move(image.rows))});
        previous_end = row_end;
      }
    }
    if (this->model->config().gated_delta || this->model->qwen4()) {
      if (!this->recurrent_state ||
          !this->recurrent_state->usable() ||
          this->recurrent_state->model_instance() !=
              this->model->model_instance() ||
          this->recurrent_state->request() != request_id ||
          this->recurrent_state->next_step_begin() !=
              static_cast<std::size_t>(logical_begin))
        throw std::invalid_argument(
            "hybrid step requires its exact recurrent preparation frontier");
    } else if (this->recurrent_state) {
      throw std::invalid_argument(
          "paged-only model cannot consume recurrent state");
    }
#ifdef VULFORMER_ENABLE_VULKAN
    // A cached mutable prepared unit must not carry a previous weight-read
    // lifetime into a later role generation. Fixed-role jobs use fresh units.
    if (weight_readers) {
      enable_reusable_decode_storage = false;
      reusable_decode_storage.reset();
    }
    if (output_demand != DenseTransformerOutputDemand::FullLogits &&
        (enable_reusable_decode_storage || reusable_decode_storage))
      throw std::invalid_argument(
          "non-logit output cannot reuse decode storage");
    const bool gpu_backing =
        this->paged && this->paged->config().residency == KvPageResidencyTier::Gpu;
    const bool all_gpu_backing =
        this->paged && this->paged->config().all_physical_layers_gpu();
    if (gpu_backing != static_cast<bool>(gpu_reservation) ||
        (gpu_backing && !this->paged->binds_reservation(*gpu_reservation)))
      throw std::invalid_argument(
          "dense Transformer step GPU reservation identity mismatch");
    if (!dense_layer_places.empty()) {
      const auto &config = this->model->config();
      if (dense_layer_places.size() != config.layer_count ||
          (config.ple_enabled &&
           this->model->activation_storage() != ActivationStorageMode::Float32))
        throw std::invalid_argument(
            "selected CPU dense-region preparation is unsupported");
      // A selected placement can consist entirely of GPU spans. Reuse has
      // the same settled request-local lifetime there as on one GPU; only an
      // actual CPU layer requires freshly prepared host compute resources.
      if (std::find(dense_layer_places.begin(), dense_layer_places.end(),
                    FixedWeightPlace::Cpu) != dense_layer_places.end() &&
          (enable_reusable_decode_storage || reusable_decode_storage))
        throw std::invalid_argument(
            "selected CPU dense-region preparation cannot reuse GPU decode");
    }
#else
    if (this->paged &&
        this->paged->config().residency != KvPageResidencyTier::Cpu)
      throw std::invalid_argument(
          "dense Transformer step requires CPU KV without Vulkan");
    constexpr bool gpu_backing = false;
    constexpr bool all_gpu_backing = false;
    const std::vector<FixedWeightPlace> dense_layer_places;
#endif
    const auto *qwen4 = this->model->qwen4();
    if (qwen4 && (read_only_canvas || !image_embeddings.empty() ||
                  (cpu_feed_forward && (gpu_backing || !cpu_embedding ||
                                        !dense_layer_places.empty() ||
                                        !prepared_host_layer_bindings.empty())) ||
                  (!cpu_feed_forward && (cpu_embedding ||
                                         this->model->activation_storage() !=
                                             ActivationStorageMode::Float32))))
      throw std::invalid_argument("Qwen 4 text step has incompatible activation or KV providers");
    if (mtp_ingress.has_value() != (qwen4 && qwen4->draft_input))
      throw std::invalid_argument("Qwen 4 draft step requires its exact pre-head residual");
    validate_dense_transformer_step_geometry(*this->model, rows);
    // Reject the complete embedding input before acquiring a provisional KV
    // transaction, so a malformed step cannot leave request state prepared.
    for (const auto token : tokens)
      if (token < 0 || static_cast<std::size_t>(token) >=
                           this->model->config().vocabulary_size)
        throw std::invalid_argument(
            "dense Transformer embedding token is out of range");
    if (!prepared_positions.empty()) {
      if (prepared_positions.size() != rows)
        throw std::invalid_argument(
            "ahead Transformer position count differs from input");
      for (std::size_t index = 0; index < rows; ++index)
        if (static_cast<std::int64_t>(prepared_positions[index]) !=
            static_cast<std::int64_t>(logical_begin) +
                static_cast<std::int64_t>(index))
          throw std::invalid_argument(
              "ahead Transformer positions differ from committed prefix");
    }
    if (!prepared_host_layer_bindings.empty()) {
      if (prepared_positions.empty() || !all_gpu_backing || cpu_feed_forward ||
          prepared_host_layer_bindings.size() !=
              this->model->config().layer_count)
        throw std::invalid_argument(
            "ahead Transformer host layer bindings do not match selected step");
      for (const auto &workspace : prepared_host_layer_bindings) {
        if (!workspace || !workspace->output.tensor().is_valid())
          throw std::invalid_argument(
              "ahead Transformer host layer bindings have no output");
        const auto &desc = workspace->output.tensor().desc();
        if (desc.dtype !=
                activation_tensor_dtype(this->model->activation_storage()) ||
            desc.shape.size() != 2 ||
            desc.shape[0] != static_cast<std::int64_t>(rows) ||
            desc.shape[1] !=
                static_cast<std::int64_t>(this->model->config().residual_width()))
          throw std::invalid_argument(
              "ahead Transformer GPU workspace shape differs from step");
      }
    }
    // Source validation already owns scalar expert geometry. Retained atlas
    // consumers also require exact split/fused or MXFP4 logical projections.
    if (cpu_feed_forward && this->model->config().has_routed_experts() &&
        this->model->packed_expert_authority()) {
      const auto &c = this->model->config();
      for (std::size_t layer = 0; layer < c.layer_count; ++layer) {
        if (!c.has_routed_experts(layer))
          continue;
        if (c.routing_transform ==
                TransformerRoutingTransform::NormalizedResidualWithScales &&
            (!c.has_dense_feed_forward(layer) || !c.post_feedforward_norm))
          throw std::invalid_argument(
              "common CPU normalized hybrid tail unavailable");
        const auto experts =
            this->model->packed_expert_authority()->expert_layer(layer);
        if (experts.gate_up_interleaved &&
            (c.routed_activation !=
                 TransformerRoutedActivation::ClippedSwiGlu ||
             (!c.cpu_float32_intermediates &&
              this->model->activation_storage() !=
                  ActivationStorageMode::Float32)))
          throw std::invalid_argument(
              "common CPU interleaved activation unavailable");
        // MXFP4 sources currently expose the complete interleaved 2I plane;
        // they have no split-row view factory. Reject before KV preparation.
        if (!experts.mlp1.empty() && !experts.gate_up_interleaved)
          throw std::invalid_argument(
              "common CPU MXFP4 source layout unavailable");
        const bool split = !experts.gguf_up.empty();
        const auto validate = [&](const auto &gate, const auto &down) {
          if (gate.size() != c.expert_count || down.size() != c.expert_count ||
              (split && (experts.gguf_up.size() != c.expert_count ||
                         experts.gate_up_interleaved)))
            throw std::invalid_argument("common CPU expert inventory mismatch");
          for (std::size_t expert = 0; expert < c.expert_count; ++expert)
            if (gate[expert].logical_k() != c.hidden_width ||
                gate[expert].logical_n() !=
                    (split ? c.intermediate_width : 2 * c.intermediate_width) ||
                (split &&
                 (experts.gguf_up[expert].logical_k() != c.hidden_width ||
                  experts.gguf_up[expert].logical_n() !=
                      c.intermediate_width)) ||
                down[expert].logical_k() != c.intermediate_width ||
                down[expert].logical_n() != c.hidden_width)
              throw std::invalid_argument(
                  "common CPU expert geometry mismatch");
        };
        if (!experts.mlp1.empty())
          validate(experts.mlp1, experts.mlp2);
        else
          validate(experts.gguf_mlp1, experts.gguf_mlp2);
      }
    }
    // Only selected CPU PLE work declares this resource. The same inventory
    // supplies admission in dense_transformer_capacity and the allocation
    // below.
    std::optional<CpuPleWorkspacePlan> cpu_ple_plan;
    if (cpu_feed_forward && this->model->config().ple_enabled) {
      const auto &c = this->model->config();
      cpu_ple_plan.emplace(rows, c.layer_count, c.hidden_width, c.ple_width,
                           this->model->activation_storage(),
                           c.ple_conditioning_final_store_only);
    }
    struct PreparedSuccessorRollback {
      RequestPagedKvState *paged = nullptr;
      ~PreparedSuccessorRollback() {
        if (paged)
          paged->abandon_prepared_successor_step();
      }
    } successor_rollback;
#ifdef VULFORMER_ENABLE_VULKAN
    if (successor_chunk &&
        (enable_reusable_decode_storage || reusable_decode_storage))
      throw std::invalid_argument(
          "prefill successor cannot reuse decode storage");
    const bool reusable_gpu_decode =
        all_gpu_backing && rows == 1 &&
        (enable_reusable_decode_storage || reusable_decode_storage);
    // The request service hands the cache back only after settlement. Drop
    // its consumed grant wrappers before asking E03 to prove that no external
    // authorization handle remains and recycle its layer storage.
    if (reusable_decode_storage)
      for (std::size_t index = 1;
           index + 1 < reusable_decode_storage->unit_work.size(); ++index)
        reusable_decode_storage->unit_work[index]->attention_plan =
            std::monostate{};
#endif
    if (read_only_canvas) {
      transaction.emplace(
          this->paged->begin_read_only_canvas_step(static_cast<int>(rows)));
    } else if (this->paged) {
#ifdef VULFORMER_ENABLE_VULKAN
      if (reusable_gpu_decode)
        this->paged->prepare_reusable_decode_step(static_cast<int>(rows));
      else
#endif
          if (successor_chunk)
        this->paged->prepare_successor_step(static_cast<int>(rows));
      else
        this->paged->prepare_step(static_cast<int>(rows));
      if (successor_chunk)
        successor_rollback.paged = this->paged.get();
    }
    if (successor_chunk && test_only_after_kv_prepare_hook)
      test_only_after_kv_prepare_hook(test_only_after_kv_prepare_context);
    // Acquire the exact recurrent range before preparing its units. A failed
    // preparation releases an unconsumed tail; a predecessor may still execute
    // other layers while this successor builds its independent scratch bank.
    if (this->recurrent_state)
      recurrent_transaction = std::make_shared<TransformerRecurrentStep>(
          this->recurrent_state, static_cast<std::size_t>(logical_begin), rows,
          draft_verification);
    if (prepared_positions.empty()) {
      positions.resize(rows);
      std::iota(positions.begin(), positions.end(), logical_begin);
    } else {
      positions = std::move(prepared_positions);
    }
    const auto r = static_cast<std::int64_t>(rows);
    const auto &config = this->model->config();
    const auto cpu_layer_selected = [&](std::size_t layer) {
      return dense_layer_places.empty()
                 ? cpu_feed_forward
                 : dense_layer_places[layer] == FixedWeightPlace::Cpu;
    };
    const auto storage_mode = this->model->activation_storage();
    const auto activation_dtype = activation_tensor_dtype(storage_mode);
#ifdef VULFORMER_ENABLE_VULKAN
    if (reusable_decode_storage) {
      if (!all_gpu_backing || rows != 1 ||
          reusable_decode_storage->model_identity != this->model.get() ||
          reusable_decode_storage->storage_mode != storage_mode ||
          reusable_decode_storage->layers.size() != config.layer_count ||
          !reusable_decode_storage->hidden ||
          !reusable_decode_storage->final_norm ||
          !reusable_decode_storage->final_result)
        throw std::invalid_argument(
            "dense Transformer reusable GPU decode storage mismatch");
      this->reusable_decode_storage = std::move(reusable_decode_storage);
    } else if (enable_reusable_decode_storage && all_gpu_backing && rows == 1) {
      this->reusable_decode_storage =
          std::make_shared<ReusableGpuDecodeStorage>();
      this->reusable_decode_storage->model_identity = this->model.get();
      this->reusable_decode_storage->storage_mode = storage_mode;
      this->reusable_decode_storage->layers.reserve(config.layer_count);
    }
    if (this->reusable_decode_storage && this->reusable_decode_storage->hidden)
      hidden = this->reusable_decode_storage->hidden;
    else
#endif
      hidden = std::make_shared<ModelExecutionTensorBinding>(
          make_output({r, to_int64_checked(config.residual_width())},
                      activation_dtype));
#ifdef VULFORMER_ENABLE_VULKAN
    if (this->reusable_decode_storage && !this->reusable_decode_storage->hidden)
      this->reusable_decode_storage->hidden = hidden;
    const bool reuse_prepared_units =
        this->reusable_decode_storage &&
        !this->reusable_decode_storage->unit_work.empty();
    if (reuse_prepared_units &&
        (this->reusable_decode_storage->unit_work.size() !=
             config.layer_count + 2 ||
         this->reusable_decode_storage->units.size() != config.layer_count + 2))
      throw std::invalid_argument(
          "dense Transformer reusable GPU decode unit count mismatch");
#endif

#ifdef VULFORMER_ENABLE_VULKAN
    const auto gpu_image_visibility = image_block_ends.empty()
        ? nullptr : std::make_shared<const std::vector<int>>(image_block_ends);
#endif
    std::shared_ptr<CpuPleWorkspace> cpu_ple;
    if (cpu_ple_plan)
      cpu_ple = std::make_shared<CpuPleWorkspace>(cpu_ple_plan->allocate());

    auto embedding_work =
#ifdef VULFORMER_ENABLE_VULKAN
        reuse_prepared_units
            ? this->reusable_decode_storage->unit_work.front()
            :
#endif
            std::make_shared<PreparedDenseTransformerUnit::Impl>();
#ifdef VULFORMER_ENABLE_VULKAN
    embedding_work->weight_readers = weight_readers;
    embedding_work->image_prefill = !image_block_ends.empty();
    if (!cpu_embedding)
      embedding_work->device_image_embeddings = std::move(image_embeddings);
    if (read_only_canvas && !cpu_feed_forward)
      embedding_work->device_canvas_embeddings = std::move(read_only_canvas_embeddings);
    if (mtp_ingress && !cpu_embedding)
      embedding_work->qwen4_draft_device_residual = std::move(mtp_ingress->residual);
#endif
    embedding_work->kind = PreparedDenseTransformerUnitKind::Embedding;
    embedding_work->request_id = request_id;
    embedding_work->index = 0;
    embedding_work->rows = rows;
    embedding_work->tokens = std::move(tokens);
    embedding_work->model = this->model;
    embedding_work->result = hidden.get();
    if (qwen4 && cpu_embedding)
      embedding_work->qwen4_embedding.emplace(
          make_output({r, to_int64_checked(config.hidden_width)}));
    // Only the selected CPU embedding owns a CPU gather. The common primitive
    // dispatches F32/BF16/packed sources and retains its token view itself.
    if (cpu_embedding)
      embedding_work->cpu_embedding =
          std::make_shared<const PreparedCpuFloat32EmbeddingLookup>(
              embedding_work->tokens, this->model->global().token_embedding,
              embedding_work->qwen4_embedding
                  ? *embedding_work->qwen4_embedding
                  : ModelExecutionTensorBinding::output(hidden->tensor()),
              config.embedding_scale, std::move(projected_rows));
    if (mtp_ingress && cpu_embedding) {
      const auto make_ingress = [&](std::size_t width) {
        return make_output({r, to_int64_checked(width)}, TensorDType::Float32, true);
      };
      const auto &parameters = *qwen4->draft_input;
      const auto width = config.residual_width();
      Qwen4MtpInputWorkspace workspace{
          make_ingress(config.hidden_width), make_ingress(width)};
      if (std::holds_alternative<Qwen4SplitMtpProjection>(parameters.projection)) {
        workspace.projected_token.emplace(make_ingress(config.hidden_width));
        workspace.projected_residual.emplace(make_ingress(width));
      } else {
        workspace.joined_input.emplace(make_ingress(checked_mul(width, 2)));
      }
      embedding_work->qwen4_draft_input =
          std::make_shared<const PreparedQwen4CpuMtpInput>(
              qwen4->streams, config.rms_norm_epsilon,
              ModelExecutionTensorBinding::input(embedding_work->qwen4_embedding->tensor()),
              ModelExecutionTensorBinding::input(std::move(mtp_ingress->residual)),
              parameters, std::move(workspace), *hidden);
    }
    if (cpu_ple) {
      const auto &global = this->model->global();
      const auto &bank = *cpu_ple;
      using P = CpuPleRegion;
      const bool final_store = config.ple_conditioning_final_store_only;
      const bool unrounded_scratch =
          this->model->activation_storage() != ActivationStorageMode::Float32;
      const auto unrounded =
          final_store
              ? std::optional<CpuPleUnroundedModelInput>(
                    {global.token_embedding,
                     unrounded_scratch ? bank.binding(P::UnroundedEmbeddingRow)
                                       : ModelExecutionTensorBinding{},
                     unrounded_scratch ? bank.binding(P::UnroundedProjectionRow)
                                       : ModelExecutionTensorBinding{},
                     config.embedding_scale})
              : std::nullopt;
      const auto intermediate =
          final_store ? CpuFloat32Gemma4PleConditioningWorkspace{}
                      : CpuFloat32Gemma4PleConditioningWorkspace{
                            bank.binding(P::TokenEmbedding),
                            bank.binding(P::ProjectionRaw),
                            bank.binding(P::ProjectionScaled),
                            bank.binding(P::ProjectionNormalized)};
      embedding_work->cpu_ple_conditioning =
          std::make_shared<const PreparedCpuFloat32Gemma4PleConditioning>(
              embedding_work->tokens,
              ModelExecutionTensorBinding::input(hidden->tensor()),
              global.ple_token_embedding.value(), global.ple_model_projection,
              global.ple_projection_norm, intermediate,
              bank.binding(P::Conditioning), config.layer_count,
              config.hidden_width, config.ple_width, config.ple_vocabulary_size,
              config.rms_norm_epsilon, unrounded);
    }
#ifdef VULFORMER_ENABLE_VULKAN
    if (reuse_prepared_units)
      units.push_back(this->reusable_decode_storage->units.front());
    else {
#else
    {
#endif
      auto prepared = make_prepared_unit(embedding_work);
      units.push_back(prepared);
#ifdef VULFORMER_ENABLE_VULKAN
      if (this->reusable_decode_storage) {
        this->reusable_decode_storage->unit_work.push_back(embedding_work);
        this->reusable_decode_storage->units.push_back(std::move(prepared));
      }
#endif
    }

    // Physical projections acknowledge before the layer publishes its residual,
    // and E02 starts only the next current unit. Expert intermediates are then
    // dead, so all routed layers of this step may borrow one canonical arena.
    // Prepared units pin it until their last consumer releases; peer steps do
    // not share this mutable owner. Vulkan math has no CPU expert allocation.
    std::optional<CpuRoutedWorkspacePlan> cpu_routed_plan;
    std::shared_ptr<CpuRoutedWorkspace> cpu_routed;
    if (cpu_feed_forward && config.has_routed_experts()) {
      cpu_routed_plan.emplace(plan_dense_transformer_cpu_routed_workspace(
          config, rows, storage_mode));
      cpu_routed =
          std::make_shared<CpuRoutedWorkspace>(cpu_routed_plan->allocate());
    }
    // E02 and settled physical claims serialize layers of one step. Peers
    // retain independent banks, and GPU math never acquires this CPU storage.
    std::optional<TransformerMlaCpuWorkspacePlan> cpu_mla_plan;
    std::shared_ptr<TransformerMlaCpuWorkspace> cpu_mla;
    if (cpu_feed_forward && config.mla_attention) {
      bool gpu_attention_for_cpu_mla = false;
      for (std::size_t layer = 0; layer < config.layer_count; ++layer)
        gpu_attention_for_cpu_mla |=
            cpu_layer_selected(layer) &&
            this->paged->config().residency_for_layer(
                static_cast<int>(layer)) == KvPageResidencyTier::Gpu;
      cpu_mla_plan.emplace(rows, *config.mla_attention,
                           gpu_attention_for_cpu_mla);
      cpu_mla = std::make_shared<TransformerMlaCpuWorkspace>(
          cpu_mla_plan->allocate());
    }
    std::optional<TransformerGatedDeltaWorkspacePlan> cpu_gated_delta_plan;
    std::shared_ptr<TransformerGatedDeltaWorkspace> cpu_gated_delta;
    if (cpu_feed_forward && config.gated_delta) {
      cpu_gated_delta_plan.emplace(TransformerGatedDeltaWorkspacePlan::for_model(rows, *this->model));
      cpu_gated_delta = std::make_shared<TransformerGatedDeltaWorkspace>(
          cpu_gated_delta_plan->allocate());
    }
    const auto cpu_layer_output = [&](std::size_t width) {
      return make_output({r, to_int64_checked(width)}, TensorDType::Float32, true);
    };
    std::shared_ptr<Qwen4ResidualMixWorkspace> qwen4_mix;
    if (qwen4 && cpu_feed_forward)
      qwen4_mix = std::make_shared<Qwen4ResidualMixWorkspace>(
          Qwen4ResidualMixWorkspace{
              cpu_layer_output(config.residual_width()),
              cpu_layer_output(qwen4->mix_rank), cpu_layer_output(config.residual_width()),
              cpu_layer_output(qwen4->streams)});
    const ModelExecutionTensorBinding *current = hidden.get();
    for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
      const bool recurrent_layer =
          config.attention_kind(layer) == TransformerAttentionKind::GatedDelta;
      const auto physical_paged_layer = config.paged_attention_index(layer);
      const bool layer_gpu_backing =
          !recurrent_layer && this->paged->config().residency_for_layer(
                                  static_cast<int>(*physical_paged_layer)) ==
                                  KvPageResidencyTier::Gpu;
      // CPU reduction uses its canonical tile policy, independent of storage
      // page length. GPU attention retains its page-native decomposition.
      auto attention_config =
          recurrent_layer
              ? CpuFloat32PagedCachedAttentionConfig{}
              : dense_attention_config(config, rows, layer, computation_mode,
                                       layer_gpu_backing,
                                       this->paged->config().tokens_per_page);
      const auto *qwen4_layer = qwen4 ? &qwen4->layers[layer] : nullptr;
      attention_config.selected_groups = this->model->attention_selected_groups(layer);
      attention_config.bidirectional_canvas = read_only_canvas;
      attention_config.full_attention_image_blocks =
          config.full_attention_image_blocks;
#ifdef VULFORMER_ENABLE_VULKAN
      if (layer_gpu_backing && config.full_attention_image_blocks &&
          !image_block_ends.empty())
        throw std::invalid_argument(
            "DiffusionGemma image-block attention requires CPU prefill");
#endif
      auto layer_work =
#ifdef VULFORMER_ENABLE_VULKAN
          reuse_prepared_units
              ? this->reusable_decode_storage->unit_work[layer + 1]
              :
#endif
              std::make_shared<PreparedDenseTransformerUnit::Impl>();
#ifdef VULFORMER_ENABLE_VULKAN
      layer_work->weight_readers = weight_readers;
      layer_work->image_prefill = !image_block_ends.empty();
      layer_work->reusable_gpu_workspace =
          static_cast<bool>(this->reusable_decode_storage);
#endif
      layer_work->kind = PreparedDenseTransformerUnitKind::Layer;
      layer_work->request_id = request_id;
      layer_work->index = layer + 1;
      layer_work->rows = rows;
      layer_work->model = this->model;
      layer_work->input = current;
      layer_work->positions = positions;
#ifdef VULFORMER_ENABLE_VULKAN
      if (this->reusable_decode_storage &&
          layer < this->reusable_decode_storage->layers.size())
        layer_work->workspace = this->reusable_decode_storage->layers[layer];
      else
#endif
      {
        if (!prepared_host_layer_bindings.empty())
          layer_work->workspace =
              std::move(prepared_host_layer_bindings[layer]);
        else
          layer_work->workspace =
              std::make_shared<DenseTransformerLayerWorkspace>(
                  make_layer_workspace(
                      rows,
                      recurrent_layer || (layer_gpu_backing && attention_config.selected_groups)
                          ? 0
                          : paged_cached_attention_task_count(
                                attention_config, positions,
                                layer_gpu_backing
                                    ? this->paged->config().tokens_per_page
                                    : 0, image_block_ends),
                      config, layer, storage_mode,
                      recurrent_layer ? cpu_layer_selected(layer) : !layer_gpu_backing,
                      cpu_layer_selected(layer), cpu_routed, cpu_mla,
                      cpu_gated_delta));
#ifdef VULFORMER_ENABLE_VULKAN
        if (this->reusable_decode_storage)
          this->reusable_decode_storage->layers.push_back(
              layer_work->workspace);
#endif
      }
      auto &workspace = *layer_work->workspace;
      layer_work->qwen4_mix = qwen4_mix;
      if (qwen4_layer && (qwen4_layer->ple || qwen4_layer->indexer)) {
        if (!recurrent_layer)
          layer_work->qwen4_auxiliary_step = recurrent_transaction;
        if (qwen4_layer->ple)
          layer_work->qwen4_ple_tokens = {embedding_work, &embedding_work->tokens};
        if (qwen4_layer->ple && cpu_layer_selected(layer)) {
          const auto width = config.residual_width();
          workspace.qwen4_ple.emplace(Qwen4CpuPleWorkspace{
              cpu_layer_output(qwen4_layer->ple->embedding.width()),
              {cpu_layer_output(width), cpu_layer_output(config.hidden_width),
               cpu_layer_output(width), cpu_layer_output(width),
               cpu_layer_output(width), cpu_layer_output(width)},
              cpu_layer_output(width),
              layer_work->qwen4_ple_tokens});
        }
      }
      if (cpu_ple) {
        const auto &parameters = this->model->layer(layer);
        const auto &bank = *cpu_ple;
        using P = CpuPleRegion;
        workspace.ple = cpu_ple;
        workspace.cpu_ple = std::make_shared<const PreparedCpuFloat32Gemma4Ple>(
            rows, config.hidden_width, config.ple_width,
            config.rms_norm_epsilon,
            ModelExecutionTensorBinding::input(
                bank.binding(P::BeforeTail).tensor()),
            ModelExecutionTensorBinding::input(
                bank.binding(P::Conditioning).tensor()),
            layer, config.layer_count,
            bank.binding(P::Conditioning).tensor().desc().byte_size / rows,
            bank.binding(P::Gate).tensor().desc().byte_size / rows,
            CpuFloat32Gemma4PleParameters{
                parameters.ple_gate_weight, parameters.ple_projection_weight,
                parameters.post_ple_norm_weight, parameters.layer_scalar},
            CpuFloat32Gemma4PleWorkspace{
                bank.binding(P::Gate), bank.binding(P::ActivatedGate),
                bank.binding(P::GatedInput), bank.binding(P::Projected),
                bank.binding(P::PostNorm), bank.binding(P::ResidualSum)},
            workspace.output);
      }
      const bool uses_rope = config.uses_rope.at(layer) != 0;
      if (recurrent_layer) {
        layer_work->recurrent_step = recurrent_transaction;
      } else {
        const auto paged_index = static_cast<int>(*physical_paged_layer);
        auto authorization = read_only_canvas
            ? transaction->authorize_layer(paged_index)
            : this->paged->authorize_prepared_layer(paged_index);
#ifdef VULFORMER_ENABLE_VULKAN
      if (layer_gpu_backing) {
        const auto physical = this->paged->physical_reservation(
            static_cast<int>(*physical_paged_layer));
        if (!physical ||
            physical->config().backing != KvPageBackingKind::GpuMemory)
          throw std::invalid_argument(
              "dense Transformer GPU attention physical owner mismatch");
        if (!authorization.binds_reservation(*physical) ||
            authorization.candidate_end() - authorization.candidate_begin() !=
                static_cast<int>(rows) ||
            authorization.layer_config().kv_head_count !=
                attention_config.kv_head_count ||
            authorization.layer_config().key_head_dim !=
                attention_config.key_head_dim ||
            authorization.layer_config().value_head_dim !=
                static_cast<int>(config.kv_storage_value_dimension(layer)))
          throw std::invalid_argument(
              "dense Transformer GPU attention geometry mismatch");
        auto attention_authorization = read_only_canvas
            ? transaction->authorize_layer(paged_index)
            : this->paged->authorize_prepared_layer(paged_index);
        layer_work->attention_plan.emplace<DenseTransformerGpuAttentionPlan>(
            DenseTransformerGpuAttentionPlan{
                std::make_shared<RequestPagedKvLayerGrants>(
                    std::move(authorization),
                    std::move(attention_authorization), *physical),
                physical, attention_config, workspace.gpu_attention_tasks,
                attention_config.visibility == PagedCachedAttentionVisibility::SlidingCausal
                    ? gpu_image_visibility : nullptr});
      } else
#endif
      {
        if (qwen4_layer && qwen4_layer->indexer && cpu_layer_selected(layer)) {
          const auto &parameters = *qwen4_layer->indexer;
          const auto query = checked_mul(parameters.query_heads, parameters.head_width);
          const bool split = parameters.key_projection.has_value();
          PreparedQwen4CpuIndexer indexer(
              parameters, config.rms_norm_epsilon,
              ModelExecutionTensorBinding::input(workspace.input_norm.tensor()),
              cpu_layer_output(split ? query : checked_add(query, parameters.head_width)),
              split ? std::optional(cpu_layer_output(parameters.head_width)) : std::nullopt);
          const auto candidates = indexer.scratch_count(
              static_cast<std::size_t>(positions.back()) + 1);
          const auto selection = checked_mul(indexer.selection_stride(), rows);
          workspace.qwen4_indexed_attention = std::make_unique<Qwen4CpuIndexedAttention>(
              Qwen4CpuIndexedAttention{std::move(authorization), attention_config,
                                      std::move(indexer), std::vector<float>(query),
                                      std::vector<Qwen4SparseSelection::Candidate>(candidates),
                                      std::vector<std::size_t>(selection)});
        } else {
          CpuPagedCachedAttentionSelection selection;
          if (attention_config.selected_groups) {
            const auto desc = TensorDesc::u32(
                {r, to_int64_checked(attention_config.selected_groups->capacity())});
            selection = TensorHandle(desc, TensorStorage::make_host(
                Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size));
          }
          layer_work->attention_plan =
              std::make_shared<const PreparedCpuFloat32PagedCachedAttention>(
                std::move(authorization), attention_config, positions,
                ModelExecutionTensorBinding::input(
                    uses_rope && !config.mla_attention
                        ? workspace.rotary_query.tensor()
                        : workspace.query.tensor()),
                ModelExecutionTensorBinding::input(
                    uses_rope && !config.mla_attention
                        ? workspace.rotary_key.tensor()
                        : workspace.key.tensor()),
                ModelExecutionTensorBinding::input(workspace.value.tensor()),
                *workspace.paged, workspace.context,
                config.attention_sinks
                    ? std::optional(this->model->layer(layer).attention_sinks)
                    : std::nullopt, image_block_ends, std::move(selection));
        }
      }
      }
      layer_work->result = &workspace.output;
#ifdef VULFORMER_ENABLE_VULKAN
      if (reuse_prepared_units)
        units.push_back(this->reusable_decode_storage->units[layer + 1]);
      else {
#else
      {
#endif
        auto prepared = make_prepared_unit(layer_work);
        units.push_back(prepared);
#ifdef VULFORMER_ENABLE_VULKAN
        if (this->reusable_decode_storage) {
          this->reusable_decode_storage->unit_work.push_back(layer_work);
          this->reusable_decode_storage->units.push_back(std::move(prepared));
        }
#endif
      }
      current = &workspace.output;
    }

    auto final_work =
#ifdef VULFORMER_ENABLE_VULKAN
        reuse_prepared_units
            ? this->reusable_decode_storage->unit_work.back()
            :
#endif
            std::make_shared<PreparedDenseTransformerUnit::Impl>();
#ifdef VULFORMER_ENABLE_VULKAN
    final_work->weight_readers = weight_readers;
#endif
    final_work->kind = PreparedDenseTransformerUnitKind::Finalization;
    final_work->request_id = request_id;
    final_work->index = config.layer_count + 1;
    final_work->rows = rows;
    final_work->model = this->model;
    final_work->input = current;
    final_work->output_demand = output_demand;
    final_work->qwen4_mix = qwen4_mix;
#ifdef VULFORMER_ENABLE_VULKAN
    if (this->reusable_decode_storage &&
        this->reusable_decode_storage->final_norm) {
      final_work->final_norm = this->reusable_decode_storage->final_norm;
      final_work->owned_result = this->reusable_decode_storage->final_result;
    } else
#endif
    {
      if (final_work->produces_output()) {
        final_work->final_norm = std::make_shared<ModelExecutionTensorBinding>(
            make_output({r, static_cast<std::int64_t>(config.hidden_width)},
                        activation_dtype));
        // A normalized hidden output is the existing final norm itself,
        // preserving the selected activation store and avoiding any LM head.
        // Finalization writes every row exposed to its consumer. In
        // sampling-only serving, this is just the last row. Avoid clearing
        // the full vocabulary extent while preparing the prefill chunk.
        final_work->owned_result = final_work->produces_logits()
            ? std::make_shared<ModelExecutionTensorBinding>(make_output(
                  {r, static_cast<std::int64_t>(config.vocabulary_size)},
                  TensorDType::Float32, true))
            : final_work->final_norm;
      } else {
        // E02 still needs a distinct terminal binding to settle the chunk's
        // KV transaction; it carries no vocabulary-wide result.
        final_work->final_norm.reset();
        final_work->owned_result = std::make_shared<ModelExecutionTensorBinding>(
            make_output({1}));
      }
#ifdef VULFORMER_ENABLE_VULKAN
      if (this->reusable_decode_storage) {
        this->reusable_decode_storage->final_norm = final_work->final_norm;
        this->reusable_decode_storage->final_result = final_work->owned_result;
      }
#endif
    }
    final_work->result = final_work->owned_result.get();
#ifdef VULFORMER_ENABLE_VULKAN
    if (reuse_prepared_units)
      units.push_back(this->reusable_decode_storage->units.back());
    else {
#else
    {
#endif
      auto prepared = make_prepared_unit(final_work);
      units.push_back(prepared);
#ifdef VULFORMER_ENABLE_VULKAN
      if (this->reusable_decode_storage) {
        this->reusable_decode_storage->unit_work.push_back(final_work);
        this->reusable_decode_storage->units.push_back(std::move(prepared));
      }
#endif
    }

    std::vector<PreparedArchitectureSemanticUnit> semantic_units;
    semantic_units.reserve(units.size());
    for (const auto &prepared : units) {
      const auto &work = prepared->physical_work();
      std::optional<ModelExecutionTensorBinding> input;
      if (work.input)
        input.emplace(ModelExecutionTensorBinding::input(work.input->tensor()));
      semantic_units.emplace_back(
          ModelExecutionUnitTensorBindings{
              {request_id, work.index}, std::move(input), prepared->output()},
          prepared, dense_transformer_unit_task);
    }
    semantic_program = std::make_unique<PreparedArchitectureSemanticProgram>(
        ModelExecutionUnitSequence(request_id, config.layer_count),
        std::move(semantic_units));
    observation.mode = storage_mode;
    const auto add_activation = [&](std::size_t elements) {
      const auto next =
          checked::try_add(observation.retained_activation_elements, elements);
      if (!next)
        throw std::overflow_error(
            "dense Transformer retained activation count overflow");
      observation.retained_activation_elements = next.value();
    };
    const auto checked_elements = [](std::size_t left, std::size_t right) {
      const auto result = checked::try_multiply(left, right);
      if (!result)
        throw std::overflow_error(
            "dense Transformer activation geometry overflow");
      return result.value();
    };
    add_activation(checked_elements(rows, config.residual_width()));
    if (embedding_work->qwen4_embedding)
      add_activation(checked_elements(rows, config.hidden_width));
    for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
      const auto query =
          checked_elements(rows, config.query_projection_width(layer));
      const auto kv = checked_elements(rows, config.kv_projection_width(layer));
      const auto hidden_elements = checked_elements(rows, config.hidden_width);
      if (cpu_mla_plan) {
        // The source retains only this layer's hidden output in the selected
        // dtype. Intra-layer projections and attention do not add conversion.
        add_activation(hidden_elements);
        continue;
      }
      const auto ffn =
          checked_elements(rows, config.dense_feed_forward_width(layer));
      add_activation(checked_elements(
          cpu_layer_selected(layer) && config.has_dense_feed_forward(layer) ? 6
                                                                            : 5,
          hidden_elements));
      if (config.attention_kind(layer) !=
          TransformerAttentionKind::GatedDelta) {
        add_activation(checked_elements(3, query));
        add_activation(checked_elements(3, kv));
      }
      const auto &layer_workspace =
          *units[layer + 1]->physical_work().workspace;
      if (qwen4)
        add_activation(checked_elements(
            checked_elements(rows, config.residual_width() - config.hidden_width), 2));
      for (const auto *view :
           {&layer_workspace.raw_gated_query, &layer_workspace.query_gate})
        if (*view)
          observation.additional_cpu_attention_float32_workspace_elements =
              checked_add(
                  observation
                      .additional_cpu_attention_float32_workspace_elements,
                  (*view)->tensor().desc().element_count);
      if (cpu_layer_selected(layer) && config.has_dense_feed_forward(layer))
        add_activation(checked_elements(3, ffn));
      if (storage_mode != ActivationStorageMode::Float32) {
        const auto kv_scratch = checked_elements(2, kv);
        const auto layer_scratch = checked::try_add(query, kv_scratch);
        const auto total_scratch =
            layer_scratch ? checked::try_add(
                                observation.conversion_scratch_float_elements,
                                layer_scratch.value())
                          : checked::Result<std::size_t>::failure();
        if (!total_scratch)
          throw std::overflow_error(
              "dense Transformer conversion scratch count overflow");
        observation.conversion_scratch_float_elements = total_scratch.value();
      }
    }
    if (cpu_gated_delta)
      observation.additional_cpu_attention_float32_workspace_elements =
          checked_add(
              observation.additional_cpu_attention_float32_workspace_elements,
              cpu_gated_delta_plan->bytes() / sizeof(float));
    if (cpu_mla_plan)
      observation.cpu_mla_float32_workspace_elements =
          cpu_mla_plan->float_elements();
    if (cpu_ple_plan) {
      add_activation(cpu_ple_plan->activation_elements());
      const auto scratch = checked::try_add(
          observation.conversion_scratch_float_elements,
          cpu_ple_plan->float32_elements());
      if (!scratch)
        throw std::overflow_error("dense Transformer PLE scratch count overflow");
      observation.conversion_scratch_float_elements = scratch.value();
    }
    if (cpu_routed_plan) {
      // Source-retained Float32 intermediates do not become reduced merely
      // because the model's hidden outputs use a narrower selected store.
      if (!config.cpu_float32_intermediates)
        add_activation(cpu_routed_plan->activation_elements());
      observation.cpu_routed_float32_workspace_elements =
          cpu_routed_plan->float32_elements();
      if (config.cpu_float32_intermediates)
        observation.cpu_routed_float32_workspace_elements =
            cpu_routed_plan->float_elements();
    }
    if (output_demand != DenseTransformerOutputDemand::None)
      add_activation(checked_elements(rows, config.hidden_width));
    const auto retained_bytes =
        checked::try_multiply(observation.retained_activation_elements,
                              activation_storage_size(storage_mode));
    if (!retained_bytes)
      throw std::overflow_error(
          "dense Transformer activation observation overflow");
    observation.retained_activation_bytes = retained_bytes.value();
    if (output_demand == DenseTransformerOutputDemand::FullLogits) {
      const auto logit_elements =
          checked::try_multiply(rows, config.vocabulary_size);
      if (!logit_elements)
        throw std::overflow_error(
            "dense Transformer logit observation overflow");
      observation.final_logit_float_elements = logit_elements.value();
    }
    if (this->paged && !read_only_canvas)
      transaction.emplace(
          successor_chunk
              ? this->paged->begin_successor_step(static_cast<int>(rows))
              : this->paged->begin_step(static_cast<int>(rows)));
    successor_rollback.paged = nullptr;
  }

  std::shared_ptr<const DenseTransformerExecutionModel> model;
  std::shared_ptr<RequestPagedKvState> paged;
  std::shared_ptr<TransformerRecurrentState> recurrent_state;
  std::shared_ptr<TransformerRecurrentStep> recurrent_transaction;
  ModelExecutionRequestId request_id;
  std::size_t rows;
  int logical_begin;
  bool successor_chunk;
  bool read_only_canvas;
  bool draft_verification;
  std::optional<RequestPagedKvStepTransaction> transaction;
  std::vector<int> positions;
  std::shared_ptr<ModelExecutionTensorBinding> hidden;
  std::vector<std::shared_ptr<const PreparedDenseTransformerUnit>> units;
  std::unique_ptr<PreparedArchitectureSemanticProgram> semantic_program;
  DenseTransformerActivationStorageObservation observation;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<ReusableGpuDecodeStorage> reusable_decode_storage;
#endif
};

DenseTransformerStepPlan::DenseTransformerStepPlan(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    std::shared_ptr<RequestPagedKvState> paged, ModelExecutionRequestId id,
    std::vector<std::int64_t> tokens,
    DenseTransformerOutputDemand output_demand,
    std::vector<int> prepared_positions,
    std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>
        prepared_host_layer_bindings,
    DenseTransformerStepProgression progression,
    void *test_only_after_kv_prepare_context,
    void (*test_only_after_kv_prepare_hook)(void *) noexcept,
    ComputationMode computation_mode,
    std::shared_ptr<TransformerRecurrentState> recurrent_state,
    std::vector<DenseTransformerImageEmbedding> image_embeddings,
    std::optional<TensorHandle> read_only_canvas_embeddings,
    std::optional<Qwen4MtpIngress> mtp_ingress)
    : impl_(std::make_unique<Impl>(
          std::move(model), std::move(paged), id, std::move(tokens), true, true,
          output_demand, std::move(prepared_positions),
          std::move(prepared_host_layer_bindings), progression,
          test_only_after_kv_prepare_context, test_only_after_kv_prepare_hook,
          computation_mode, std::move(recurrent_state)
#ifdef VULFORMER_ENABLE_VULKAN
                                ,
          nullptr, false, nullptr, nullptr, std::vector<FixedWeightPlace>{}
#endif
          , std::move(image_embeddings), std::move(read_only_canvas_embeddings),
          std::move(mtp_ingress))) {
}

#ifdef VULFORMER_ENABLE_VULKAN
DenseTransformerStepPlan::DenseTransformerStepPlan(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    std::shared_ptr<RequestPagedKvState> paged, ModelExecutionRequestId id,
    std::vector<std::int64_t> tokens,
    std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
    bool enable_reusable_decode_storage,
    std::shared_ptr<ReusableGpuDecodeStorage> reusable_decode_storage,
    std::shared_ptr<VulkanKvWeightReadLease> weight_readers,
    std::vector<FixedWeightPlace> dense_layer_places,
    DenseTransformerOutputDemand output_demand,
    std::vector<int> prepared_positions,
    std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>
        prepared_host_layer_bindings,
    DenseTransformerStepProgression progression,
    void *test_only_after_kv_prepare_context,
    void (*test_only_after_kv_prepare_hook)(void *) noexcept,
    ComputationMode computation_mode,
    std::shared_ptr<TransformerRecurrentState> recurrent_state,
    std::vector<DenseTransformerImageEmbedding> image_embeddings,
    std::optional<TensorHandle> read_only_canvas_embeddings,
    std::optional<Qwen4MtpIngress> mtp_ingress)
    : impl_(std::make_unique<Impl>(
          std::move(model), std::move(paged), id, std::move(tokens),
          std::find(dense_layer_places.begin(), dense_layer_places.end(),
                    FixedWeightPlace::Cpu) != dense_layer_places.end(),
          false, output_demand, std::move(prepared_positions),
          std::move(prepared_host_layer_bindings), progression,
          test_only_after_kv_prepare_context, test_only_after_kv_prepare_hook,
          computation_mode, std::move(recurrent_state), std::move(gpu_reservation),
          enable_reusable_decode_storage, std::move(reusable_decode_storage),
          std::move(weight_readers), std::move(dense_layer_places),
          std::move(image_embeddings), std::move(read_only_canvas_embeddings),
          std::move(mtp_ingress))) {}

DenseTransformerStepPlan::DenseTransformerStepPlan(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    std::shared_ptr<RequestPagedKvState> paged, ModelExecutionRequestId id,
    std::vector<std::int64_t> tokens,
    std::shared_ptr<VulkanKvRequestReservation> gpu_reservation,
    std::vector<FixedWeightPlace> dense_layer_places,
    DenseTransformerOutputDemand output_demand,
    std::vector<int> prepared_positions,
    std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>
        prepared_host_layer_bindings,
    DenseTransformerStepProgression progression,
    ComputationMode computation_mode,
    std::shared_ptr<TransformerRecurrentState> recurrent_state)
    : impl_(std::make_unique<Impl>(
          std::move(model), std::move(paged), id, std::move(tokens),
          std::find(dense_layer_places.begin(), dense_layer_places.end(),
                    FixedWeightPlace::Cpu) != dense_layer_places.end(),
          !dense_layer_places.empty() &&
              dense_layer_places.front() == FixedWeightPlace::Cpu,
          output_demand, std::move(prepared_positions),
          std::move(prepared_host_layer_bindings), progression, nullptr,
          nullptr, computation_mode, std::move(recurrent_state), std::move(gpu_reservation), false,
          nullptr, nullptr, std::move(dense_layer_places))) {}
#endif

DenseTransformerStepPlan::~DenseTransformerStepPlan() = default;

std::unique_ptr<ModelExecutionRequestRuntimeController>
DenseTransformerStepPlan::take_request_progression() {
  return impl_->semantic_program->take_progression();
}

const PreparedArchitectureSemanticProgram &
DenseTransformerStepPlan::semantic_program() const noexcept {
  return *impl_->semantic_program;
}

std::span<const std::shared_ptr<const PreparedDenseTransformerUnit>>
DenseTransformerStepPlan::prepared_units() const noexcept {
  return impl_->units;
}

std::span<const TensorHandle>
DenseTransformerStepPlan::prepared_output_bindings() const noexcept {
  return impl_->semantic_program->output_bindings();
}

bool DenseTransformerStepPlan::read_only_canvas() const noexcept {
  return impl_->read_only_canvas;
}

TensorHandle DenseTransformerStepPlan::final_normalized_activations() const {
  const auto &norm = impl_->units.back()->physical_work().final_norm;
  if (!norm)
    process_fatal_invariant("Transformer finalization did not prepare normalization");
  return norm->tensor();
}

TensorHandle DenseTransformerStepPlan::qwen4_pre_head_residual() const {
  if (!impl_->model->qwen4())
    throw std::logic_error("pre-head residual requires Qwen 4 execution");
  return impl_->units.back()->physical_work().input->tensor();
}

void DenseTransformerStepPlan::validate_commit_preflight() const {
  if (impl_->transaction)
    impl_->transaction->validate_commit_preflight();
  if (impl_->recurrent_transaction)
    impl_->recurrent_transaction->validate_commit_preflight();
}

void DenseTransformerStepPlan::withdraw_unsubmitted() noexcept {
  if (impl_->transaction)
    impl_->transaction->withdraw_unsubmitted();
}

void DenseTransformerStepPlan::commit_prevalidated() noexcept {
  if (impl_->draft_verification)
    process_fatal_invariant("draft verification requires exact prefix settlement");
  if (impl_->transaction)
    impl_->transaction->commit_prevalidated();
  if (impl_->recurrent_transaction)
    impl_->recurrent_transaction->commit_prevalidated();
}

void DenseTransformerStepPlan::commit_verified_prefix(
    int accepted_inputs) noexcept {
  if (!impl_->draft_verification || !impl_->transaction)
    process_fatal_invariant("paged Transformer draft verification authority");
  if (impl_->recurrent_transaction) {
    if (accepted_inputs <= 0)
      process_fatal_invariant("recurrent draft verification requires an accepted input");
    impl_->recurrent_transaction->commit_verified_prefix(
        static_cast<std::size_t>(accepted_inputs));
  }
  impl_->transaction->commit_verified_prefix(accepted_inputs);
}

std::span<const int>
DenseTransformerStepPlan::logical_positions() const noexcept {
  return impl_->positions;
}

const DenseTransformerActivationStorageObservation &
DenseTransformerStepPlan::activation_storage_observation() const noexcept {
  return impl_->observation;
}

#ifdef VULFORMER_ENABLE_VULKAN
std::shared_ptr<DenseTransformerStepPlan::ReusableGpuDecodeStorage>
DenseTransformerStepPlan::reusable_gpu_decode_storage() const noexcept {
  return impl_->reusable_decode_storage;
}
#endif

} // namespace vulformer
