#include "paged_transformer_service_limits.hpp"
#include "core/checked/checked.hpp"

#include <algorithm>
#include <stdexcept>

namespace vulformer {

std::size_t PagedTransformerMultiRequestLimits::recurrent_state_capacity() const {
  // Active requests and idle retained histories can coexist. Pending rights
  // share request/control cells; two chunks also share one persistent state.
  // Forward-only requests never retain conversation history.
  const auto capacity = checked::try_add(
      std::min(max_active_requests, max_completed_results),
      output_demand == DenseTransformerOutputDemand::FullLogits
          ? retained_continuations.entries : 0);
  if (!capacity)
    throw std::invalid_argument("recurrent request/history capacity overflows");
  return capacity.value();
}

void PagedTransformerMultiRequestLimits::validate() const {
  if (output_demand != DenseTransformerOutputDemand::FullLogits &&
      output_demand != DenseTransformerOutputDemand::NormalizedHiddenStates)
    throw std::invalid_argument("service requires a numerical terminal head");
  if (!dynamic_execution_slots && max_prefill_requests > max_active_requests)
    throw std::invalid_argument(
        "prefill concurrency must not exceed request concurrency");
  if (!max_active_requests || !max_pending_submissions || !max_ready_work ||
      !max_batch_members || !max_packed_rows || !max_completed_results ||
      !max_prompt_tokens ||
      (output_demand == DenseTransformerOutputDemand::FullLogits &&
       !max_generation_tokens) ||
      !max_provisional_float_elements || !max_gemm_roots ||
      !max_m17_internal_ready || !max_m17_completions ||
      !max_m17_admitted_groups || !max_m17_producers || !worker_count)
    throw std::invalid_argument("dense Transformer service capacity is zero");
  if (mtp_assistant && !mtp_attention_rows)
    throw std::invalid_argument("MTP attention reserve has zero rows per slot");
#ifdef VULFORMER_ENABLE_VULKAN
  if (spread_decode_only_cohorts && !separate_cpu_kv_cohorts)
    throw std::invalid_argument(
        "decode device cohorts require separate CPU and GPU KV cohorts");
#endif
  if (idle_cpu_kv_budget_bytes && !idle_gpu_kv_eviction)
    throw std::invalid_argument(
        "idle CPU KV budget requires enabled GPU KV eviction");
  if (idle_gpu_kv_eviction && !retained_continuations.entries)
    throw std::invalid_argument(
        "idle GPU KV eviction requires retained continuation capacity");
#ifdef VULFORMER_ENABLE_VULKAN
  split_parameters.validate();
#endif
}

// Validate supplied routed policy before CPU admission. Selected GPU math
// validates the projected common record and does not consume CPU-only limits.
void PagedRoutedServiceLimits::validate(bool cpu_math) const {
  for_common_service().validate();
  if (!max_routed_rows ||
      (cpu_math && (!max_expert_workspace_float_elements ||
                    !max_physical_workspace_float_elements)))
    throw std::invalid_argument("routed paged service capacity is zero");
}

// Copy external policy without resolving any physical provider. In particular,
// neither selected-row clipping nor a synthetic base-plus-expert envelope may
// alter the caller's record. Actual consumers check their resolved inventory
// against the independent ceilings below.
PagedTransformerMultiRequestLimits
PagedRoutedServiceLimits::for_common_service() const {
  PagedTransformerMultiRequestLimits result{
      .max_active_requests = max_active_requests,
      .max_pending_submissions = max_pending_submissions,
      .max_ready_work = max_ready_work,
      .max_batch_members = max_batch_members,
      .max_packed_rows = max_packed_rows,
      .max_completed_results = max_completed_results,
      .max_prompt_tokens = max_prompt_tokens,
      .max_generation_tokens = max_generation_tokens,
      .max_provisional_float_elements = max_provisional_float_elements,
      .max_physical_workspace_float_elements =
          max_physical_workspace_float_elements,
      .max_gemm_roots = max_gemm_roots,
      .max_attention_roots = max_attention_roots,
      .max_m17_internal_ready = max_m17_internal_ready,
      .max_m17_completions = max_m17_completions,
      .max_m17_admitted_groups = max_m17_admitted_groups,
      .max_m17_producers = max_m17_producers,
      .worker_count = worker_count,
      .cpu_routed_budget =
          DenseTransformerCpuRoutedCapacity{
              max_provisional_float_elements, max_routed_rows,
              max_expert_workspace_float_elements},
      .max_prefill_requests = max_prefill_requests,
      .max_prefill_rows = max_prefill_rows,
      .dynamic_execution_slots = dynamic_execution_slots,
      .output_demand = output_demand,
      .retained_continuations = retained_continuations,
      .mtp_assistant = mtp_assistant,
      .mtp_draft_tokens = mtp_draft_tokens,
      .qwen4_mtp_auto = qwen4_mtp_auto,
      .mtp_attention_rows = mtp_attention_rows,
      .mtp_projections = mtp_projections,
      .idle_gpu_kv_eviction = idle_gpu_kv_eviction,
      .idle_cpu_kv_budget_bytes = idle_cpu_kv_budget_bytes};
#ifdef VULFORMER_ENABLE_VULKAN
  result.qwen4_mtp_plan = qwen4_mtp_plan;
  result.weight_offloading = weight_offloading;
  result.copy_shared_vulkan_prefix = copy_shared_vulkan_prefix;
  result.anv_copy_workaround = anv_copy_workaround;
  result.full_drain_repair = full_drain_repair;
  result.disable_kv_relocation = disable_kv_relocation;
  result.host_arena_bytes = host_arena_bytes;
  result.kv_defrag_scratch_bytes = kv_defrag_scratch_bytes;
  result.relocation_plan = relocation_plan;
  result.relocation_amplification = relocation_amplification;
  result.split_parameters = split_parameters;
  result.kv_command_capacity_granularity_pages =
      kv_command_capacity_granularity_pages;
  result.kv_fixed_cpu_layer_begin = kv_fixed_cpu_layer_begin;
  result.kv_fixed_cpu_layer_end = kv_fixed_cpu_layer_end;
  result.ahead_prefill_input_preparation = ahead_prefill_input_preparation;
  result.local_prefill_wavefront = local_prefill_wavefront;
  result.prefill_wavefront_depth = prefill_wavefront_depth;
  result.extra_prefill_cohort_budget = extra_prefill_cohort_budget;
  result.defer_new_starts_with_cpu_kv = defer_new_starts_with_cpu_kv;
  result.separate_cpu_kv_cohorts = separate_cpu_kv_cohorts;
  result.spread_decode_only_cohorts = spread_decode_only_cohorts;
  result.wait_for_gpu_kv_admission = wait_for_gpu_kv_admission;
  result.gpu_admission_extra_tokens = gpu_admission_extra_tokens;
  result.wavefront_ahead_inputs = wavefront_ahead_inputs;
#endif
  return result;
}

} // namespace vulformer
