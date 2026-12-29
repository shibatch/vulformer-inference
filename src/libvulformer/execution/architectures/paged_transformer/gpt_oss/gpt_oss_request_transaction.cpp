#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_request_transaction_internal.hpp"
#include "core/process_fatal.hpp"

#include <algorithm>
#include <stdexcept>

namespace vulformer {

class GptOssRequestTransaction::Impl {
public:
  Impl(std::shared_ptr<const GptOssModelPackage> selected_model,
       std::shared_ptr<RequestPagedKvState> selected_paged,
       GptOssCompleteRequestTensors selected_tensors, std::size_t selected_rows,
       bool selected_continuing_prefill)
      : model(std::move(selected_model)), paged(std::move(selected_paged)),
        rows(selected_rows), continuing_prefill(selected_continuing_prefill),
        tensors(std::move(selected_tensors)) {}

  std::shared_ptr<const GptOssModelPackage> model;
  std::shared_ptr<RequestPagedKvState> paged;
  std::size_t rows;
  bool continuing_prefill;
  GptOssCompleteRequestTensors tensors;
  RequestPagedKvStepTransaction candidate;
  std::vector<int> positions;
  std::shared_ptr<const gpt_oss_detail::EmbeddingPlan> embedding;
  std::vector<std::shared_ptr<const gpt_oss_detail::LayerPlan>> layers;
  std::shared_ptr<const gpt_oss_detail::FinalizationPlan> finalization;
  std::vector<std::vector<gpt_oss_detail::PreparedPhysicalProjection>>
      layer_projections;
  std::vector<std::vector<VulkanExpertSelectedRow>> layer_packed_row_maps;
  std::vector<gpt_oss_detail::PreparedPhysicalProjection> final_projections;
  std::vector<std::int64_t> token_ids;
  std::vector<std::optional<GptOssM17UnitResult>> prepared_results;
  std::unique_ptr<GptOssSemanticProgram> semantic_program;
  std::unique_ptr<ModelExecutionRequestRuntimeController> progression;
  ServingPreparedCpuRequestPlan scheduler_plan;
  GptOssCompleteModelExecutionResult execution_result;
  std::size_t next_unit = 0;
  bool execution_active = false;
  bool terminal_output_validated = false;
  bool settled = false;
};

GptOssRequestTransaction::GptOssRequestTransaction(
    std::shared_ptr<const GptOssModelPackage> model,
    std::shared_ptr<RequestPagedKvState> paged,
    std::vector<std::int64_t> tokens, GptOssCompleteRequestTensors tensors,
    GptOssTransactionPreparationContext context, GptOssM17CompleteLimits limits,
    std::vector<int> mapping, GptOssM17PlanTestWorkGate test_work_gate)
    : impl_(std::make_unique<Impl>(std::move(model), std::move(paged),
                                   std::move(tensors), tokens.size(),
                                   context.continuing_prefill)) {
  if (!impl_->model || !impl_->paged)
    throw std::runtime_error("invalid GPT-OSS complete request association");
  validate_gpt_oss_request_transaction_input(*impl_->model, *impl_->paged,
                                             tokens, impl_->tensors, mapping,
                                             impl_->continuing_prefill);
  validate_gpt_oss_request_physical_capacity(*impl_->model, *impl_->paged,
                                             impl_->tensors, impl_->rows,
                                             limits, context);
  impl_->paged->prepare_step(static_cast<int>(impl_->rows));
  const GptOssFatalUnwindBoundary fatal_boundary;
  if (test_work_gate.after_prepare_step)
    test_work_gate.after_prepare_step();
  auto semantic = gpt_oss_detail::prepare_semantic_request(
      impl_->model, *impl_->paged, std::move(tokens), impl_->tensors, mapping
#ifdef VULFORMER_ENABLE_VULKAN
      , context.gpu_reservation
#endif
      );
  impl_->positions = std::move(semantic.positions);
  impl_->embedding = std::move(semantic.embedding);
  impl_->layers = std::move(semantic.layers);
  impl_->finalization = std::move(semantic.finalization);
  impl_->token_ids = std::move(semantic.token_ids);
  impl_->prepared_results = std::move(semantic.prepared_results);
  impl_->semantic_program = std::move(semantic.program);
  impl_->progression = std::move(semantic.progression);
  prepare_gpt_oss_request_physical_state(physical_capability(), context);
}
GptOssRequestTransaction::~GptOssRequestTransaction() = default;
std::size_t GptOssRequestTransaction::rows() const noexcept {
  return impl_->rows;
}

void GptOssRequestTransaction::bind_physical_cohort_limits(
    PhysicalGemmReadyBuckets &ready, PhysicalGemmCandidateLimits limits) {
  const auto bind =
      [&](gpt_oss_detail::PreparedPhysicalProjection &projection) {
        if (projection.direct_claim)
          ready.bind_direct_claim_limits(projection.direct_claim, limits);
      };
  for (auto &layer : impl_->layer_projections)
    for (auto &projection : layer)
      bind(projection);
  for (auto &projection : impl_->final_projections)
    bind(projection);
}
bool GptOssRequestTransaction::matches_current_operation(
    const ServingOperation &operation) const noexcept {
  try {
    if (!impl_->execution_active || impl_->settled ||
        !operation.operation.value)
      return false;
    const auto pending = impl_->progression->get_pending_operation();
    const auto *payload = std::get_if<GptOssM17UnitRequest>(&pending.payload);
    const PreparedGptOssM17Unit *expected = nullptr;
    if (pending.unit_identity.unit_index == 0)
      expected = impl_->embedding.get();
    else if (pending.unit_identity.unit_index <= impl_->layers.size())
      expected = impl_->layers[pending.unit_identity.unit_index - 1].get();
    else if (pending.unit_identity.unit_index == impl_->layers.size() + 1)
      expected = impl_->finalization.get();
    return operation.unit_identity == pending.unit_identity &&
           operation.model_operation == pending.sequence &&
           operation.yielded_kind ==
               to_serving_yielded_operation_kind(pending.kind) &&
           operation.yielded_kind ==
               ServingYieldedOperationKind::GptOssM17Unit &&
           pending.kind == OperationKind::GptOssM17Unit && payload &&
           payload->prepared && payload->prepared.get() == expected;
  } catch (...) {
    return false;
  }
}
const TensorHandle &GptOssRequestTransaction::terminal_logits() const noexcept {
  return impl_->finalization->projection->output().tensor();
}
std::span<const std::int32_t>
GptOssRequestTransaction::layer_selected_experts(std::size_t layer) const {
  if (layer >= impl_->layers.size())
    throw std::runtime_error("GPT-OSS checkpoint layer is out of range");
  return impl_->layers[layer]
      ->routed->workspace()
      .selected_logical_experts.values();
}
const TensorHandle &
GptOssRequestTransaction::layer_selected_weights(std::size_t layer) const {
  if (layer >= impl_->layers.size())
    throw std::runtime_error("GPT-OSS checkpoint layer is out of range");
  return impl_->layers[layer]->routed->workspace().selected_weights.tensor();
}

const TensorHandle &
GptOssRequestTransaction::layer_gate_up(std::size_t layer) const {
  return impl_->layers.at(layer)->routed->workspace().gate_up.tensor();
}

const TensorHandle &
GptOssRequestTransaction::layer_activated_gate(std::size_t layer) const {
  return impl_->layers.at(layer)->routed->workspace().activated_gate.tensor();
}

const TensorHandle &
GptOssRequestTransaction::layer_gated_product(std::size_t layer) const {
  return impl_->layers.at(layer)->routed->workspace().gated_product.tensor();
}

const TensorHandle &
GptOssRequestTransaction::layer_expert_output(std::size_t layer) const {
  return impl_->layers.at(layer)->routed->workspace().expert_output.tensor();
}

const TensorHandle &
GptOssRequestTransaction::layer_weighted_output(std::size_t layer) const {
  return impl_->layers.at(layer)->routed->workspace().weighted_output.tensor();
}

const TensorHandle &
GptOssRequestTransaction::layer_routed_output(std::size_t layer) const {
  return impl_->tensors.layers.at(layer).routed_output.tensor();
}

const TensorHandle &
GptOssRequestTransaction::layer_output(std::size_t layer) const {
  return impl_->tensors.layers.at(layer).output.tensor();
}
const TensorHandle &
GptOssRequestTransaction::final_normalized_activation() const noexcept {
  return impl_->finalization->norm->output().tensor();
}
std::span<const int>
GptOssRequestTransaction::cache_positions() const noexcept {
  return impl_->positions;
}
GptOssSemanticRepresentation
GptOssRequestTransaction::semantic_representation() const noexcept {
  return impl_->semantic_program->representation();
}
const GptOssSemanticModelPolicy &
GptOssRequestTransaction::semantic_model_policy() const noexcept {
  return impl_->semantic_program->model_policy();
}
std::span<const GptOssSemanticLayerPolicy>
GptOssRequestTransaction::semantic_layers() const noexcept {
  return impl_->semantic_program->layers();
}
std::span<const int>
GptOssRequestTransaction::semantic_expert_mapping() const noexcept {
  return impl_->semantic_program->logical_to_physical();
}
GptOssRequestPhysicalCapability
GptOssRequestTransaction::physical_capability() noexcept {
  return {impl_->model,
          *impl_->paged,
          impl_->rows,
          impl_->continuing_prefill,
          impl_->tensors,
          impl_->positions,
          impl_->embedding,
          impl_->layers,
          impl_->finalization,
          impl_->layer_projections,
          impl_->layer_packed_row_maps,
          impl_->final_projections,
          impl_->token_ids,
          impl_->scheduler_plan,
          impl_->execution_result};
}

bool GptOssRequestTransaction::physical_execution_active() const noexcept {
  return impl_->execution_active;
}

bool GptOssRequestTransaction::transaction_settled() const noexcept {
  return impl_->settled;
}

std::vector<PendingModelOperation>
GptOssRequestTransaction::prepare_physical_operations() {
  if (impl_->execution_active || impl_->settled)
    ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
  return impl_->semantic_program->prepare_first_operations(*impl_->progression);
}

void GptOssRequestTransaction::begin_physical_candidate() {
  if (impl_->execution_active || impl_->settled)
    ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
  impl_->candidate = impl_->paged->begin_step(static_cast<int>(impl_->rows));
  impl_->next_unit = 0;
  impl_->terminal_output_validated = false;
  impl_->execution_active = true;
}

std::size_t GptOssRequestTransaction::next_physical_unit() const noexcept {
  return impl_->next_unit;
}

PendingModelOperation
GptOssRequestTransaction::begin_physical_unit(std::size_t unit_index) {
  if (!impl_->execution_active || impl_->settled ||
      impl_->next_unit != unit_index)
    ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
  if (impl_->progression->state() ==
      ModelExecutionRequestRuntimeState::ReadyForUnit) {
    if (impl_->progression->current_unit_identity().unit_index != unit_index)
      ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
    impl_->semantic_program->start_current_unit(*impl_->progression);
  }
  return impl_->progression->get_pending_operation();
}

std::optional<GptOssTransactionCompletionProof>
GptOssRequestTransaction::complete_physical_unit(
    std::size_t unit_index, const TensorHandle &unit_output) {
  if (!impl_->execution_active || impl_->settled ||
      impl_->next_unit != unit_index)
    ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
  auto &prepared_result = impl_->prepared_results.at(unit_index);
  if (!prepared_result ||
      !same_model_execution_tensor_view(prepared_result->output, unit_output))
    ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
  const auto pending = impl_->progression->get_pending_operation();
  impl_->progression->complete_operation(pending.sequence,
                                         std::move(*prepared_result));
  prepared_result.reset();
  const auto final_unit = impl_->model->config().layer_count + 1;
  const TensorHandle *committed_output = nullptr;
  std::optional<ModelExecutionUnitResult> terminal_result;
  if (unit_index == final_unit) {
    if (!impl_->progression->has_terminal_result())
      ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
    terminal_result.emplace(impl_->progression->take_terminal_result());
    committed_output = &terminal_result->output();
  } else {
    if (!impl_->progression->has_committed_activation())
      ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
    committed_output = &impl_->progression->committed_activation();
  }
  if (!same_model_execution_tensor_view(*committed_output, unit_output))
    ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
  impl_->next_unit = unit_index + 1;
  if (unit_index == final_unit) {
    impl_->terminal_output_validated = true;
    return GptOssTransactionCompletionProof{this};
  }
  return std::nullopt;
}

void GptOssRequestTransaction::settle_completed(
    GptOssTransactionCompletionProof proof) {
  const auto unit_count = impl_->model->config().layer_count + 2;
  if (std::exchange(proof.owner_, nullptr) != this ||
      !impl_->execution_active || impl_->settled ||
      impl_->next_unit != unit_count || !impl_->terminal_output_validated ||
      impl_->progression->state() !=
          ModelExecutionRequestRuntimeState::Terminal ||
      impl_->progression->has_terminal_result() ||
      impl_->progression->committed_unit_count() != unit_count ||
      !std::all_of(impl_->prepared_results.begin(),
                   impl_->prepared_results.end(),
                   [](const auto &result) { return !result.has_value(); }))
    ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
  impl_->candidate.validate_commit_preflight();
  impl_->candidate.commit_prevalidated();
  impl_->execution_active = false;
  impl_->next_unit = 0;
  impl_->settled = true;
}

void GptOssRequestTransaction::cancel_physical_execution() noexcept {
  if (!impl_->execution_active || impl_->settled)
    ::vulformer::process_fatal_invariant("gpt oss request transaction invariant");
  impl_->progression->cancel();
  impl_->paged->discard();
  impl_->execution_result.publications.clear();
  impl_->execution_result.logits = TensorHandle{};
  impl_->execution_result.publication_suppressed = true;
  impl_->execution_active = false;
  impl_->next_unit = 0;
  impl_->terminal_output_validated = false;
  impl_->settled = true;
}
} // namespace vulformer
