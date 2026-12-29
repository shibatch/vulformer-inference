#pragma once

#include "dense_transformer_capacity.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/service_runtime/retained_continuation.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#endif

#include <cstddef>
#include <memory>
#include <optional>

namespace vulformer {

class Gemma4MtpAssistant;
class Gemma4MtpProjectionExecutor;
struct Qwen4MtpVulkanPlan;

enum class CpuPhysicalRowsPolicy { DeclaredMaximum, FitProvisionalOutput };
enum class CpuKvPrefixReuse { Disabled, Copy, Shared };

// Startup backing covers two Qwen 4 candidates plus the pending token.
// Larger automatic verification rounds borrow temporary checkpoints.
inline constexpr std::size_t kQwen4StartupVerificationRows = 3;

// Shared configuration/capacity policy, independent of the executing service.
// Native startup and lower cold allocation owners consume the same records.
struct PagedTransformerMultiRequestLimits {
  std::size_t max_active_requests = 8;
  std::size_t max_pending_submissions = 8;
  std::size_t max_ready_work = 8;
  std::size_t max_batch_members = 8;
  std::size_t max_packed_rows = 128;
  std::size_t max_completed_results = 8;
  std::size_t max_prompt_tokens = 128;
  std::size_t max_generation_tokens = 128;
  std::size_t max_provisional_float_elements = 128 * 2002;
  std::size_t max_physical_workspace_float_elements = 128 * (521 + 2002);
  std::size_t max_gemm_roots = 4;
  // Zero is meaningful when the selected profile has no paged-attention work.
  // Actual attention requests still have to fit their computed root demand.
  std::size_t max_attention_roots = 1152;
  std::size_t max_m17_internal_ready = 1;
  std::size_t max_m17_completions = 1;
  std::size_t max_m17_admitted_groups = 1;
  std::size_t max_m17_producers = 1;
  std::size_t worker_count = 4;
  // Optional independent CPU component ceilings are aggregate active-request
  // budgets. Unselected CPU experts charge nothing. With this policy present,
  // the provisional ceiling covers base/logit/conversion storage separately
  // from the expert arena; it is never increased during provider selection.
  std::optional<DenseTransformerCpuRoutedCapacity> cpu_routed_budget;
  // The CPU physical-bank owner can derive its effective row count from the
  // declared provisional output. A sub-row budget retains a one-row geometry
  // but rejects every request before that bank is acquired.
  CpuPhysicalRowsPolicy cpu_physical_rows_policy =
      CpuPhysicalRowsPolicy::DeclaredMaximum;
  // Zero adds no prefill count restriction. An explicit smaller limit controls
  // initial prefill starts independently of real physical capacity admission.
  std::size_t max_prefill_requests = 0;
  // Optional aggregate cohort width during prefill. Decode keeps the
  // independent physical batch ceiling.
  std::size_t max_prefill_rows = 0;
  bool dynamic_execution_slots = false;
  // One default policy shared by native normalization and direct C++ callers.
  static constexpr std::size_t resolve_prefill_limit(
      std::size_t requests, std::size_t configured) noexcept {
    return configured ? configured : requests;
  }

  // One immutable head per service: forward services run no sampler or decode.
  DenseTransformerOutputDemand output_demand = DenseTransformerOutputDemand::FullLogits;
  RetainedContinuationLimits retained_continuations;
  CpuKvPrefixReuse cpu_kv_prefix_reuse = CpuKvPrefixReuse::Disabled;
  std::shared_ptr<const Gemma4MtpAssistant> mtp_assistant;
  std::size_t mtp_draft_tokens = 0;
  bool qwen4_mtp_auto = false;
  std::size_t mtp_attention_rows = 4;
  std::shared_ptr<Gemma4MtpProjectionExecutor> mtp_projections;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<const Qwen4MtpVulkanPlan> qwen4_mtp_plan;
#endif
  // Internal KVR4 composition switch; native exposure follows qualification.
  bool idle_gpu_kv_eviction = false;
  std::size_t idle_cpu_kv_budget_bytes = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  // Charge resources for a coordinator-selected whole-layer move.
  bool weight_offloading = false;
  bool defer_new_starts_with_cpu_kv = false;
  bool separate_cpu_kv_cohorts = false;
  bool spread_decode_only_cohorts = false;
  bool wait_for_gpu_kv_admission = false;
  std::optional<std::size_t> gpu_admission_extra_tokens;
  bool copy_shared_vulkan_prefix = false;
  bool anv_copy_workaround = true;
  bool full_drain_repair = false;
  bool disable_kv_relocation = false;
  std::size_t host_arena_bytes = 0;
  std::size_t kv_defrag_scratch_bytes = kDefaultKvDefragScratchBytes;
  std::uint32_t relocation_plan = 0, relocation_amplification = 2000;
  VulkanAttentionSplitCandidateParameters split_parameters;
  std::size_t kv_command_capacity_granularity_pages = 0;
  std::size_t kv_fixed_cpu_layer_begin = 0;
  std::size_t kv_fixed_cpu_layer_end = 0;
  // Experimental GPIP successor preparation. Fixed GPU-only KV may retain a
  // physical horizon without publishing the successor's logical pages.
  bool ahead_prefill_input_preparation = false;
  // Experimental same-request prefill across local GPU stages, using the
  // separately funded prefill resources of the selected execution route.
  bool local_prefill_wavefront = false;
  std::size_t prefill_wavefront_depth = 2;
  bool extra_prefill_cohort_budget = false;
  bool wavefront_ahead_inputs = true;
#endif
  void validate() const;
  // Pending admission rights do not create another request history, and two
  // prepared chunks share one state. Retained idle histories are separate.
  std::size_t recurrent_state_capacity() const;
};

// Caller-declared routed paged-service budgets retain independent CPU
// base, selected-row and expert ceilings. They carry no family identity or
// allocation geometry. Conversion retains policy without selecting a provider;
// only the admitted physical consumer determines actual resource demand.
struct PagedRoutedServiceLimits {
  std::size_t max_active_requests = 8;
  std::size_t max_pending_submissions = 8;
  std::size_t max_ready_work = 8;
  std::size_t max_batch_members = 8;
  std::size_t max_packed_rows = 128;
  std::size_t max_completed_results = 8;
  std::size_t max_prompt_tokens = 128;
  std::size_t max_generation_tokens = 128;
  std::size_t max_provisional_float_elements = 128 * 1024;
  std::size_t max_gemm_roots = 4;
  std::size_t max_attention_roots = 1152;
  std::size_t max_routed_rows = 384;
  std::size_t max_expert_workspace_float_elements = 128 * 1024;
  std::size_t max_physical_workspace_float_elements = 4 * 1024 * 1024;
  std::size_t max_m17_internal_ready = 1;
  std::size_t max_m17_completions = 1;
  std::size_t max_m17_admitted_groups = 1;
  std::size_t max_m17_producers = 1;
  std::size_t worker_count = 4;
  std::size_t max_prefill_requests = 0;
  std::size_t max_prefill_rows = 0;
  bool dynamic_execution_slots = false;
  DenseTransformerOutputDemand output_demand = DenseTransformerOutputDemand::FullLogits;
  RetainedContinuationLimits retained_continuations;
  std::shared_ptr<const Gemma4MtpAssistant> mtp_assistant;
  std::size_t mtp_draft_tokens = 0;
  bool qwen4_mtp_auto = false;
  std::size_t mtp_attention_rows = 4;
  std::shared_ptr<Gemma4MtpProjectionExecutor> mtp_projections;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<const Qwen4MtpVulkanPlan> qwen4_mtp_plan;
#endif
  bool idle_gpu_kv_eviction = false;
  std::size_t idle_cpu_kv_budget_bytes = 0;
#ifdef VULFORMER_ENABLE_VULKAN
  bool weight_offloading = false;
  bool copy_shared_vulkan_prefix = false;
  bool defer_new_starts_with_cpu_kv = false;
  bool separate_cpu_kv_cohorts = false;
  bool spread_decode_only_cohorts = false;
  bool wait_for_gpu_kv_admission = false;
  std::optional<std::size_t> gpu_admission_extra_tokens;
  bool anv_copy_workaround = true;
  bool full_drain_repair = false;
  bool disable_kv_relocation = false;
  std::size_t host_arena_bytes = 0;
  std::size_t kv_defrag_scratch_bytes = kDefaultKvDefragScratchBytes;
  std::uint32_t relocation_plan = 0, relocation_amplification = 2000;
  VulkanAttentionSplitCandidateParameters split_parameters;
  std::size_t kv_command_capacity_granularity_pages = 0;
  std::size_t kv_fixed_cpu_layer_begin = 0;
  std::size_t kv_fixed_cpu_layer_end = 0;
  bool ahead_prefill_input_preparation = false;
  // Routed native consumers use the same charged local-GPU chunk wavefront.
  bool local_prefill_wavefront = false;
  std::size_t prefill_wavefront_depth = 2;
  bool extra_prefill_cohort_budget = false;
  bool wavefront_ahead_inputs = true;
#endif
  void validate(bool cpu_math = true) const;
  PagedTransformerMultiRequestLimits for_common_service() const;
};

} // namespace vulformer
