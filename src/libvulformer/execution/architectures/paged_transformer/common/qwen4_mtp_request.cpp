#include "qwen4_mtp_request.hpp"

#include "core/process_fatal.hpp"
#include "dense_transformer_capacity.hpp"
#include "dense_transformer_forward.hpp"
#include "dense_transformer_semantic_plan.hpp"
#include "execution/architectures/common/generation_selection.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "transformer_recurrent_state.hpp"

#ifdef VULFORMER_ENABLE_VULKAN
#include "dense_transformer_vulkan_adapter.hpp"
#include "paged_transformer_service_limits.hpp"
#include "transformer_vulkan_backend.hpp"
#include "transformer_vulkan_service_allocation.hpp"
#include "execution/architectures/common/request_sampler.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/service_runtime/cached_token_capacity.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#endif

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>

namespace vulformer {
namespace {

TensorHandle slice_residual(const TensorHandle &tensor, std::size_t first,
                            std::size_t rows, std::size_t width) {
  const auto desc = TensorDesc::f32({to_int64_checked(rows), to_int64_checked(width)});
  const auto row_bytes = checked_mul(width, sizeof(float));
  return TensorHandle(desc, tensor.storage(), tensor.offset_bytes() + first * row_bytes,
                      desc.byte_size);
}

} // namespace

Qwen4MtpRequest::Qwen4MtpRequest(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    std::shared_ptr<CpuLayeredKvPageManager> pages,
    ModelExecutionRequestId request)
    : model_(std::move(model)), request_(request) {
  if (!model_ || !model_->qwen4() || !model_->qwen4()->draft_input || !pages)
    throw std::invalid_argument("Qwen 4 CPU MTP requires a native draft model and page pool");
  auto geometry = plan_dense_transformer_paged_kv_geometry(model_->config());
  geometry.request = {request.raw_id()};
  geometry.tokens_per_page = pages->tokens_per_page();
  paged_ = std::make_shared<RequestPagedKvState>(std::move(pages), std::move(geometry));
  recurrent_ = std::make_shared<TransformerRecurrentState>(model_, request_);
}

#ifdef VULFORMER_ENABLE_VULKAN
Qwen4MtpRequest::Qwen4MtpRequest(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    std::shared_ptr<RequestPagedKvState> paged,
    std::shared_ptr<VulkanKvRequestReservation> reservation,
    std::shared_ptr<TransformerRecurrentState> history,
    std::shared_ptr<TransformerVulkanBackend> backend,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
    ModelExecutionRequestId request)
    : model_(std::move(model)), paged_(std::move(paged)), recurrent_(std::move(history)), request_(request),
      vulkan_(std::move(backend)), runtime_(std::move(runtime)),
      reservation_(std::move(reservation)) {
  if (!model_ || !model_->qwen4() || !model_->qwen4()->draft_input ||
      !vulkan_ || !paged_ || !recurrent_ || !runtime_ ||
      vulkan_->profile()->model_instance() != model_->model_instance() ||
      recurrent_->model_instance() != model_->model_instance() ||
      recurrent_->request() != request_ || !recurrent_->all_layers_on_device() ||
      paged_->execution_request().value != request_.raw_id() ||
      (reservation_ && (reservation_->config().request.value != request_.raw_id() ||
                        reservation_->runtime() != vulkan_->selected_runtime())))
    throw std::invalid_argument("Qwen 4 Vulkan predictor requires exact device histories");
}

struct Qwen4MtpVulkanPlan::Workspace {
  TransformerVulkanBackendLimits limits;
  TransformerVulkanDeviceMemoryRequirement memory;
};

struct Qwen4MtpVulkanPlanner::Impl {
  using KvMode = TransformerVulkanServiceAllocation::KvMode;
  using Budget = std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>;
  Qwen4MtpVulkanPlan base;
  std::size_t maximum_rows = 0;
  std::map<std::size_t, std::shared_ptr<const Qwen4MtpVulkanPlan::Workspace>> workspaces;
  std::map<std::pair<KvMode, Budget>, std::shared_ptr<const Qwen4MtpVulkanPlan>> selections;
  std::optional<Budget> kv_charge;

  std::shared_ptr<const Qwen4MtpVulkanPlan::Workspace> workspace(std::size_t rows) {
    const auto found = workspaces.find(rows);
    if (found != workspaces.end())
      return found->second;
    const auto &runtime = base.allocation->selection.runtime;
    const auto &caps = runtime->capability_snapshot();
    const auto requests = base.allocation->dimensions.active_requests;
    auto limits = plan_transformer_vulkan_backend(
        *base.profile, requests, rows, requests, checked_mul(requests, rows),
        1, 1, 0, true, nullptr, nullptr, base.allocation->selection.geometry.tokens_per_page,
        1, false, true, caps.model_resident_buffer_limit(), caps.single_storage_buffer_limit());
    auto memory = transformer_vulkan_device_memory_requirement(limits, *runtime);
    auto selected = std::make_shared<const Qwen4MtpVulkanPlan::Workspace>(
        Qwen4MtpVulkanPlan::Workspace{std::move(limits), std::move(memory)});
    workspaces.emplace(rows, selected);
    return selected;
  }

  std::shared_ptr<const Qwen4MtpVulkanPlan> price(KvMode target_mode,
                                                const Budget &available) {
    const auto &runtime = base.allocation->selection.runtime;
    const auto heap = runtime->selected_device_local_heap_index();
    const auto &geometry = base.allocation->selection.geometry;
    const auto fixed = base.allocation->fixed_charge_by_heap();
    Budget recurrent{};
    for (std::uint32_t i = 0; i < recurrent.size(); ++i)
      recurrent[i] = base.allocation->recurrent.allocation_bytes_on_heap(i);
    for (auto rows = maximum_rows; rows; rows = rows == 1 ? 0 : rows / 2) {
      auto shape = workspace(rows);
      if (shape->memory.required_bytes > available[heap])
        continue;
      const auto fit = [&](Budget charge, bool cpu_kv) -> std::shared_ptr<const Qwen4MtpVulkanPlan> {
        charge[heap] = checked_add(charge[heap], shape->memory.execution_peak_bytes);
        if (!std::ranges::equal(charge, available, std::less_equal<>{}))
          return {};
        auto result = std::make_shared<Qwen4MtpVulkanPlan>(base);
        result->workspace = shape;
        result->charge_by_heap = charge;
        result->device_budget = available[heap];
        result->cpu_kv = cpu_kv;
        return result;
      };
      if (target_mode != KvMode::Cpu) {
        Budget for_kv{};
        auto initial = fixed;
        initial[heap] = checked_add(initial[heap], shape->memory.execution_peak_bytes);
        if (std::ranges::equal(initial, available, std::less_equal<>{})) {
          for (std::size_t i = 0; i < for_kv.size(); ++i)
            for_kv[i] = available[i] - initial[i];
          if (VulkanKvFixedBufferRegistry::page_capacity_for_budget(
                  runtime, geometry, for_kv, base.physical_pages) == base.physical_pages) {
            if (!kv_charge)
              kv_charge = VulkanKvFixedBufferRegistry::project_separate_kv_bytes_by_heap(
                  runtime, geometry, base.physical_pages);
            auto charge = fixed;
            for (std::size_t i = 0; i < charge.size(); ++i)
              charge[i] = checked_add(charge[i], (*kv_charge)[i]);
            if (auto plan = fit(charge, false))
              return plan;
          }
        }
      }
      if (target_mode != KvMode::FixedGpu)
        if (auto plan = fit(recurrent, true))
          return plan;
    }
    return {};
  }
};

Qwen4MtpVulkanPlanner::Qwen4MtpVulkanPlanner(
    std::shared_ptr<const DenseTransformerExecutionModel> draft,
    const TransformerVulkanServiceAllocation &target,
    const PagedTransformerMultiRequestLimits &service, std::size_t prefill_rows,
    int tokens_per_page)
    : impl_(std::make_unique<Impl>()) {
  auto &plan = impl_->base;
  plan.model = std::move(draft);
  plan.profile = adapt_dense_transformer_execution_for_common_vulkan(
      plan.model, plan.model, TransformerVulkanEvaluationComposition::PerLayer);
  plan.requested_rows = prefill_rows;
  const auto &config = plan.model->config();
  const auto &runtime = target.selection.runtime;
  auto geometry = plan_dense_transformer_paged_kv_geometry(config);
  geometry.tokens_per_page = tokens_per_page;
  geometry.block_format = target.selection.geometry.block_format;
  auto selection = TransformerVulkanServiceAllocation::primary_selection(
      runtime, plan.model->model_instance(), config, geometry, {},
      TransformerVulkanServiceAllocation::KvMode::FixedGpu, false, plan.model->qwen4());
  auto limits = service;
  // Private NextN keeps only the pre-speculation tail.
  limits.mtp_draft_tokens = 1;
  limits.qwen4_mtp_auto = false;
  limits.idle_gpu_kv_eviction = false;
  plan.allocation = std::make_shared<const TransformerVulkanServiceAllocation>(
      TransformerVulkanServiceAllocation::resolve(
          std::move(selection), config, limits, prefill_rows, plan.model->qwen4()));
  const auto &dimensions = plan.allocation->dimensions;
  const auto request_pages = checked::try_narrow<int>(dimensions.maximum_pages);
  const auto retained = limits.retained_continuations;
  const auto retained_pages = retained.entries
      ? checked_add(checked_cached_token_page_count(retained.token_slots, geometry.tokens_per_page),
                    retained.entries)
      : 0;
  const auto physical_pages = checked::try_narrow<int>(checked_add(
      checked_mul(dimensions.active_requests, dimensions.maximum_pages), retained_pages));
  if (!request_pages || !physical_pages)
    throw std::length_error("Qwen 4 predictor KV page count is not representable");
  plan.request_pages = request_pages.value();
  plan.physical_pages = physical_pages.value();
  const auto &caps = runtime->capability_snapshot();
  const auto logit_bytes = checked_mul(
      checked_mul(std::max(config.hidden_width, config.vocabulary_size), sizeof(float)),
      dimensions.active_requests);
  const auto logit_rows = std::min(caps.model_resident_buffer_limit(),
                                   caps.single_storage_buffer_limit()) / logit_bytes;
  impl_->maximum_rows = std::min({prefill_rows, config.maximum_sequence_length,
                                  static_cast<std::size_t>(logit_rows)});
}

Qwen4MtpVulkanPlanner::~Qwen4MtpVulkanPlanner() = default;

std::shared_ptr<const Qwen4MtpVulkanPlan> Qwen4MtpVulkanPlanner::select(
    TransformerVulkanServiceAllocation::KvMode target_mode,
    const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &available) {
  const auto key = std::pair{target_mode, available};
  const auto found = impl_->selections.find(key);
  if (found != impl_->selections.end())
    return found->second;
  auto selected = impl_->price(target_mode, available);
  impl_->selections.emplace(key, selected);
  return selected;
}

std::uint64_t Qwen4MtpVulkanPlan::additional_history_bytes(
    std::size_t slots, std::uint32_t heap) const {
  return TransformerVulkanRecurrentStorage::resize(allocation->recurrent, slots)
      .allocation_bytes_on_heap(heap);
}

Qwen4MtpVulkanResources::Qwen4MtpVulkanResources(
    std::shared_ptr<const DenseTransformerExecutionModel> draft,
    TransformerVulkanBackend &target,
    const TransformerVulkanServiceAllocation &target_allocation,
    const PagedTransformerMultiRequestLimits &service, std::size_t prefill_rows,
    std::shared_ptr<const Qwen4MtpVulkanPlan> selected) {
  const bool placed_with_target = static_cast<bool>(selected);
  const auto runtime = target.selected_runtime();
  const auto heap = runtime->selected_device_local_heap_index();
  const auto target_service_charge = target_allocation.fixed_charge_by_heap();
  runtime->apply_deferred_default_selected_heap_submission_headroom();
  auto available = runtime->available_device_heap_bytes();
  // The target's histories are live. Reserve its remaining mandatory backing.
  for (std::uint32_t i = 0; i < available.size(); ++i) {
    const auto pending = target_service_charge[i] -
                         target_allocation.recurrent.allocation_bytes_on_heap(i);
    available[i] -= std::min(available[i], pending);
  }
  available[heap] = std::min(available[heap],
      target.selected_model_kv_remaining_bytes(target_service_charge[heap]));
  const auto tokens_per_page = static_cast<int>(target.limits().kv_tokens_per_page);
  if (selected) {
    if (selected->allocation->selection.runtime != runtime ||
        selected->allocation->selection.geometry.tokens_per_page !=
            tokens_per_page ||
        selected->allocation->selection.geometry.block_format !=
            target_allocation.selection.geometry.block_format)
      process_fatal_invariant("Qwen 4 predictor plan belongs to another target placement");
    if (selected->workspace->memory.required_bytes > available[heap] ||
        !std::ranges::equal(selected->charge_by_heap, available, std::less_equal<>{}))
      throw ServiceCapacityRejection(ServiceCapacityCause::Permanent,
          "Qwen 4 predictor placement no longer fits the final GPU after target construction"
          " planned_bytes=" + std::to_string(selected->charge_by_heap[heap]) +
          " available_bytes=" + std::to_string(available[heap]));
  } else {
    Qwen4MtpVulkanPlanner planner(
        std::move(draft), target_allocation, service, prefill_rows, tokens_per_page);
    selected = planner.select(target_allocation.selection.kv_mode, available);
    if (!selected)
      throw ServiceCapacityRejection(ServiceCapacityCause::Permanent,
                                     "Qwen 4 predictor does not fit the final GPU");
  }
  model_ = selected->model;
  request_pages_ = selected->request_pages;
  const auto &allocation = *selected->allocation;
  auto device_limits = selected->workspace->limits;
  device_limits.selected_device_memory_limit_bytes = std::min(selected->device_budget, available[heap]);
  backend_ = std::make_shared<TransformerVulkanBackend>(
      selected->profile, device_limits, static_cast<std::size_t>(runtime->place().device_id),
      runtime, target.computation_mode());
  backend_->prepare_service_packed_tuning();
  recurrent_ = std::make_unique<TransformerVulkanRecurrentInventory>(
      TransformerVulkanRecurrentStorage::create(allocation.recurrent));
  auto geometry = allocation.selection.geometry;
  if (selected->cpu_kv) {
    geometry.residency = KvPageResidencyTier::Cpu;
    geometry.backing = KvPageBackingKind::CpuRam;
    const auto &shape = geometry.layer(0);
    const std::array layers{KvLayerByteGeometry{
        -1, shape.kv_head_count, shape.key_head_dim, shape.value_head_dim}};
    cpu_pages_ = std::make_shared<CpuLayeredKvPageManager>(
        1, selected->physical_pages, geometry.tokens_per_page, layers, std::span<const int>{},
        geometry.block_format);
  } else {
    encoded_status_ = allocation.create_kv_resources().encoded_status;
    const auto charge = allocation.external_registry_charge_by_heap()[heap];
    registry_ = backend_->create_initialized_kv_registry(
        geometry, allocation.dimensions.active_requests,
        allocation.dimensions.maximum_cached_tokens, charge, selected->physical_pages,
        0, &allocation.compaction.value(), service.anv_copy_workaround);
    const auto actual = checked_add(checked_add(selected->workspace->memory.execution_peak_bytes, charge),
        registry_->additional_charge_by_heap(backend_->request_heap_capacity_baseline())[heap]);
    if (actual != selected->charge_by_heap[heap])
      process_fatal_invariant("Qwen 4 predictor KV charge differs from placement plan");
  }
  geometry_ = std::make_shared<const RequestPagedKvConfig>(std::move(geometry));
  target.set_startup_auxiliary_device_bytes(selected->charge_by_heap[heap]);
  emit_diagnostic_printf("QWEN4_MTP_PLACEMENT device=%d kv=%s bytes=%llu pages=%d "
      "workspace_rows=%zu requested_rows=%zu planned_with_target=%d\n", runtime->place().device_id,
      selected->cpu_kv ? "cpu" : "gpu", static_cast<unsigned long long>(selected->charge_by_heap[heap]),
      selected->physical_pages, device_limits.maximum_rows, selected->requested_rows,
      placed_with_target);
}

std::shared_ptr<Qwen4MtpRequest> Qwen4MtpVulkanResources::acquire(
    ModelExecutionRequestId request, std::shared_ptr<CpuAsyncExecutionRuntime> runtime) const {
  auto arena = recurrent_->try_acquire();
  if (!arena)
    throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                   "Qwen 4 predictor history capacity is busy");
  auto geometry = *geometry_;
  geometry.request = {request.raw_id()};
  std::shared_ptr<VulkanKvRequestReservation> reservation;
  std::shared_ptr<RequestPagedKvState> paged;
  if (cpu_pages_) {
    paged = std::make_shared<RequestPagedKvState>(cpu_pages_, std::move(geometry));
  } else {
    reservation = std::make_shared<VulkanKvRequestReservation>(
        backend_->selected_runtime(), std::move(geometry), request_pages_,
        backend_->request_heap_capacity_baseline(), registry_, nullptr, nullptr,
        KvPhysicalRepresentation::PagedKeyValue, nullptr, std::span<const std::uint8_t>{},
        nullptr, VulkanAttentionSplitCandidateParameters{}, encoded_status_, 0,
        VulkanKvRequestReservation::AttentionWorkspaceSource::SharedKvPages);
    paged = std::make_shared<RequestPagedKvState>(reservation, reservation->config());
  }
  auto history = std::make_shared<TransformerRecurrentState>(model_, request, std::span(&*arena, 1));
  return std::make_shared<Qwen4MtpRequest>(
      model_, std::move(paged), std::move(reservation), std::move(history), backend_,
      std::move(runtime), request);
}

std::size_t Qwen4MtpVulkanResources::planning_capacity() const noexcept {
  return backend_->limits().request_slots;
}

void Qwen4MtpVulkanResources::release_runnable_sources() noexcept {
  backend_->release_runnable_sources();
}

bool Qwen4MtpVulkanResources::uses_secondary_phase_commands() const noexcept {
  return backend_->uses_secondary_phase_commands();
}
#endif

void Qwen4MtpRequest::rebind_execution(ModelExecutionRequestId request) {
  auto boundary = paged_->try_borrow_placement();
  if (!request.is_valid() || !boundary || !recurrent_->can_rebind_execution() ||
      static_cast<std::size_t>(boundary.committed_tokens()) != recurrent_->committed_tokens())
    process_fatal_invariant("Qwen 4 draft retained history is unsettled");
  boundary.publish_execution_request({request.raw_id()});
  recurrent_->rebind_execution(request);
  request_ = request;
}

std::vector<std::int64_t> Qwen4MtpRequest::advance(
    std::size_t first, const TensorHandle &target_residual,
    std::span<const std::int64_t> next_tokens, std::size_t proposals,
    std::size_t decodable_vocabulary, CpuAsyncExecutionRuntime &runtime,
    std::atomic<std::uint64_t> &next_group, CpuTransformerGemmPolicy policy) {
  const auto rows = next_tokens.size();
  const auto width = model_->config().residual_width();
  const auto context_limit = model_->config().maximum_sequence_length;
  if (!rows || first > context_limit || rows > context_limit - first ||
      proposals > context_limit - first - rows ||
      !target_residual.is_valid() || target_residual.desc().dtype != TensorDType::Float32 ||
      target_residual.desc().element_count != checked_mul(rows, width) ||
      static_cast<std::size_t>(paged_->committed_tokens()) != first ||
      recurrent_->committed_tokens() != first)
    process_fatal_invariant("Qwen 4 draft target feedback frontier or shape");
  if (!target_residual.storage()->is_host_storage()) {
#ifdef VULFORMER_ENABLE_VULKAN
    if (!vulkan_ || !target_residual.storage()->is_vulkan_storage() ||
        target_residual.storage()->vulkan_buffer().runtime() != vulkan_->selected_runtime())
      process_fatal_invariant("Qwen 4 predictor has no access to the target residual");
#else
    process_fatal_invariant("Qwen 4 CPU predictor requires a host residual");
#endif
  }
  const auto capacity = paged_->reserve_token_capacity(
      checked::try_narrow<int>(first + rows + proposals).value());
  if (!capacity.ok)
    throw std::length_error("Qwen 4 draft KV capacity: " + capacity.message);

  auto workspace_rows = rows;
#ifdef VULFORMER_ENABLE_VULKAN
  if (vulkan_)
    workspace_rows = std::min(rows, vulkan_->limits().maximum_rows);
#endif
  PhysicalGemmReadyBuckets ready;
  std::optional<CpuPhysicalBatcher> batcher;
  CpuExecutionProducer producer;
  DenseTransformerPhysicalExecutionContext physical{
      ready, nullptr, static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(model_.get())),
      1, workspace_rows, 1};
  physical.cpu_gemm_policy = policy;

#ifdef VULFORMER_ENABLE_VULKAN
  // The standalone forward has one exact request generation. Keep its
  // initialized slot until all autoregressive steps have consumed the seed.
  constexpr std::uint64_t draft_epoch = 1;
  auto release_slot = [&](TransformerVulkanBackend *backend) {
    backend->release_request(request_, draft_epoch);
  };
  std::unique_ptr<TransformerVulkanBackend, decltype(release_slot)> slot(nullptr, release_slot);
  if (vulkan_) {
    if (&runtime != runtime_.get())
      process_fatal_invariant("Qwen 4 predictor changed its execution runtime");
    vulkan_->admit_request(request_, draft_epoch, workspace_rows);
    slot.reset(vulkan_.get());
    vulkan_->configure_request_sampling(
        request_, draft_epoch, RequestSamplerState{BasicSamplingPolicy{.temperature = 0.0F}},
        {}, decodable_vocabulary);
    physical.vulkan_backend = vulkan_.get();
    physical.cpu_runtime = runtime_;
    physical.inline_vulkan_attention = true;
  } else
#endif
  {
    const auto required = plan_dense_transformer_step(*model_, *paged_, rows, 1);
    producer = runtime.create_producer();
    batcher.emplace(plan_dense_transformer_cpu_physical_batcher(
                        *model_, 1, rows, required.maximum_gemm_roots, policy),
                    producer, BorrowCpuPhysicalBatcherProducer{});
    physical.batcher = &*batcher;
    physical.max_n_jobs = required.maximum_gemm_roots;
  }

  struct Result {
    std::optional<std::int64_t> token;
    TensorHandle residual;
  };
  const auto run = [&](std::span<const std::int64_t> input, const TensorHandle &residual,
                       DenseTransformerOutputDemand demand, bool keep_residual = false) {
#ifdef VULFORMER_ENABLE_VULKAN
    if (vulkan_) {
      DenseTransformerStepPlan plan(
          model_, paged_, request_, {input.begin(), input.end()}, reservation_,
          false, nullptr, nullptr, {}, demand, {}, {},
          DenseTransformerStepProgression::Committed, nullptr, nullptr,
          policy.mode, recurrent_, {}, std::nullopt, Qwen4MtpIngress{residual});
      const DenseTransformerForwardMember entry{plan, request_, {}};
      DenseTransformerForwardBatch forward(
          *model_, std::span(&entry, 1), ServingExecutionDomain::Device, 1, workspace_rows);
      std::vector<DenseTransformerUnitResult> results;
      results.reserve(1);
      Result value;
      for (auto round = forward.pending_round(); !round.empty();
           round = forward.pending_round()) {
        auto member = round.front();
        const auto &operation = member.serving_operation;
        const bool final = operation.unit_identity.unit_index == model_->config().layer_count + 1;
        member.gpu_greedy_selection = final && demand == DenseTransformerOutputDemand::FullLogits;
        member.sampling_row_only = member.gpu_greedy_selection;
        if (member.gpu_greedy_selection)
          vulkan_->prepare_request_sampling_draw(
              request_, draft_epoch, operation.logical_token_begin, std::nullopt);
        if (final && keep_residual) {
          value.residual = vulkan_->mtp_seed_output(operation, 1);
          member.qwen4_pre_head_output = value.residual;
        }
        DenseTransformerPhysicalObservation observation;
        execute_dense_transformer_unit_round(
            nullptr, next_group, std::span(&member, 1), physical, observation, results);
        if (observation.vulkan_attention_deferred || results.size() != 1)
          process_fatal_invariant("private Qwen 4 Vulkan draft did not settle its physical unit");
        if (final)
          value.token = results.front().selected_token;
        forward.complete_round(results);
      }
      return value;
    }
#endif
    DenseTransformerStepPlan plan(
        model_, paged_, request_, {input.begin(), input.end()}, demand,
        {}, {}, DenseTransformerStepProgression::Committed,
        nullptr, nullptr, ComputationMode::Correctness, recurrent_, {}, std::nullopt,
        Qwen4MtpIngress{residual});
    const auto logits = execute_dense_transformer_forward(
        *model_, plan, request_, &producer, next_group, physical, {});
    Result value;
    if (demand == DenseTransformerOutputDemand::FullLogits)
      value.token = select_greedy_token(logits, model_->config().vocabulary_size,
                                        {}, decodable_vocabulary);
    if (keep_residual)
      value.residual = plan.qwen4_pre_head_residual();
    return value;
  };

  // Only the final seed row and the autoregressive proposal rows need the
  // vocabulary projection. Consume the committed prefix in predictor-sized
  // slices before running the seed so that both histories advance in order.
  const auto feedback_rows = proposals ? rows - 1 : rows;
  for (std::size_t first = 0; first < feedback_rows;) {
    const auto count = std::min(workspace_rows, feedback_rows - first);
    (void)run(next_tokens.subspan(first, count), slice_residual(target_residual, first, count, width),
              DenseTransformerOutputDemand::None);
    first += count;
  }
  if (!proposals)
    return {};
  auto current = run(next_tokens.last(1), slice_residual(target_residual, rows - 1, 1, width),
                     DenseTransformerOutputDemand::FullLogits, proposals > 1);
  std::optional<Qwen4MtpDraftSuffix> suffix;
  if (proposals > 1)
    suffix.emplace(*paged_, *recurrent_);
  std::vector<std::int64_t> tokens;
  tokens.reserve(proposals);
  for (std::size_t index = 0; index < proposals; ++index) {
    if (!current.token)
      process_fatal_invariant("Qwen 4 predictor produced no selected token");
    tokens.push_back(*current.token);
    if (index + 1 < proposals)
      current = run(std::span(tokens).last(1), current.residual,
                    DenseTransformerOutputDemand::FullLogits, index + 2 < proposals);
  }
  return tokens;
}

} // namespace vulformer
