#include "execution/architectures/deepseek/deepseek_v3_multi_request_service.hpp"

#include "core/checked/checked.hpp"

namespace vulformer {

void DeepSeekV3MultiRequestLimits::validate() const {
  if (!max_active_requests || !max_pending_submissions || !max_ready_work ||
      !max_batch_members || !max_packed_rows || !max_routed_rows ||
      !max_completed_results || !max_prompt_tokens || !max_generation_tokens ||
      !max_compact_state_float_elements || !max_tensor_arena_float_elements ||
      !max_workspace_float_elements || !max_expert_selection_elements ||
      !max_logit_float_elements || !max_m17_internal_ready ||
      !max_m17_completions || !max_m17_admitted_groups || !max_m17_producers ||
      !worker_count)
    throw std::invalid_argument("DeepSeek V3 service capacity is zero");
}

std::shared_ptr<DeepSeekV3ServicePolicy::MlaState>
DeepSeekV3ServicePolicy::make_state(
    const ModelPackage &model, std::size_t token_capacity,
    std::size_t planned_state_floats,
    std::shared_ptr<DeepSeekMlaStorageBudget> budget,
    std::optional<KvBlockFormat> format) {
  return std::make_shared<MlaState>(
      DeepSeekV3MlaStateGeometry{model.config().layer_count, token_capacity,
                                 model.config().kv_low_rank_width,
                                 model.config().query_key_rotary_width,
                                 format},
      planned_state_floats, std::move(budget));
}

DeepSeekV3ServicePolicy::M17Requirements
DeepSeekV3ServicePolicy::plan_step(const ModelPackage &model, std::size_t rows,
                                   std::size_t position,
                                   std::size_t token_capacity) {
  return plan_r10_2b_deepseek_v3_step(model, rows, position, token_capacity);
}

std::size_t DeepSeekV3ServicePolicy::plan_state(const ModelPackage &model,
                                                std::size_t token_capacity,
                                                std::optional<KvBlockFormat> format) {
  const auto &config = model.config();
  return plan_deepseek_mla_state_storage(
             {config.layer_count, token_capacity, config.kv_low_rank_width,
              config.query_key_rotary_width, format})
      .charged_float_units();
}

bool DeepSeekV3ServicePolicy::prefill_rows_fit(const ModelPackage &model,
                                               const Limits &limits,
                                               std::size_t rows) {
  const auto routed =
      checked::try_multiply(rows, model.config().selected_expert_count);
  if (!routed)
    throw std::invalid_argument("DeepSeek V3 routed prefill rows overflows");
  return rows <= limits.max_packed_rows &&
         routed.value() <= limits.max_routed_rows;
}

void DeepSeekV3ServicePolicy::reserve_final_logits(std::vector<float> &logits,
                                                   std::size_t capacity) {
  logits.reserve(capacity);
}

std::shared_ptr<DeepSeekV3ServicePolicy::StepPlan>
DeepSeekV3ServicePolicy::make_step_plan(
    std::shared_ptr<const ModelPackage> model, std::shared_ptr<MlaState> state,
    ModelExecutionRequestId request, std::vector<std::int64_t> tokens,
    ExecutionLimits limits) {
  return std::make_shared<StepPlan>(std::move(model), std::move(state), request,
                                    std::move(tokens), limits);
}

DeepSeekV3ServicePolicy::PhysicalMember
DeepSeekV3ServicePolicy::make_physical_member(
    const ServingOperation &operation, const PendingModelOperation &pending) {
  return make_deepseek_v3_physical_member(operation, pending);
}

DeepSeekV3ServicePolicy::PhysicalExecutionContext
DeepSeekV3ServicePolicy::make_physical_context(PhysicalGemmReadyBuckets &ready,
                                               CpuPhysicalBatcher *batcher,
                                               const ModelPackage *model,
                                               const Limits &limits) {
  return {ready,
          batcher,
          reinterpret_cast<std::uintptr_t>(model),
          limits.max_batch_members,
          limits.max_packed_rows,
          limits.max_routed_rows,
          limits.max_m17_internal_ready};
}

std::vector<DeepSeekV3ServicePolicy::UnitResult>
DeepSeekV3ServicePolicy::execute_unit_round(
    CpuExecutionProducer *producer, std::uint64_t &next_group_identity,
    std::span<const PhysicalMember> members, PhysicalExecutionContext &context,
    UnitRoundMetrics &metrics) {
  return execute_deepseek_v3_unit_round(producer, next_group_identity, members,
                                        context, metrics);
}

} // namespace vulformer

#include "execution/architectures/deepseek/deepseek_service_composition_impl.hpp"

template class vulformer::DeepSeekServiceComposition<
    vulformer::DeepSeekV3ServicePolicy>;
