#pragma once

#include "execution/architectures/common/generation_status.hpp"
#include "execution/architectures/common/typed_multi_request_service.hpp"
#include "execution/architectures/deepseek/deepseek_service_composition.hpp"
#include "execution/architectures/deepseek/deepseek_v3_m17_execution.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"

#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

namespace vulformer {

struct DeepSeekV3MultiRequestLimits {
  std::size_t max_active_requests = 8;
  std::size_t max_pending_submissions = 8;
  std::size_t max_ready_work = 8;
  std::size_t max_batch_members = 8;
  std::size_t max_packed_rows = 128;
  std::size_t max_routed_rows = 256;
  std::size_t max_completed_results = 8;
  std::size_t max_prompt_tokens = 128;
  std::size_t max_generation_tokens = 128;
  std::size_t max_compact_state_float_elements = 4 * 1024 * 1024;
  std::optional<KvBlockFormat> compact_latent_format;
  std::size_t max_tensor_arena_float_elements = 4 * 1024 * 1024;
  std::size_t max_workspace_float_elements = 8 * 1024 * 1024;
  std::size_t max_expert_selection_elements = 1024;
  std::size_t max_logit_float_elements = 1024 * 1024;
  std::size_t max_m17_internal_ready = 8;
  std::size_t max_m17_completions = 8;
  std::size_t max_m17_admitted_groups = 8;
  std::size_t max_m17_producers = 2;
  std::size_t worker_count = 4;
  RetainedContinuationLimits retained_continuations;
  void validate() const;
};

struct DeepSeekV3MultiRequestGeneration {
  std::size_t max_new_tokens = 0;
  std::set<std::int64_t> eos_token_ids;
  GenerationLogitObserver logit_observer;
  GenerationTeacherForcing teacher_forcing;
  BasicSamplingPolicy basic_sampling;
  GenerationTokenConstraint *output_constraint = nullptr;
};

struct DeepSeekV3MultiRequestSubmission {
  ModelExecutionRequestId request_id;
  std::vector<std::int64_t> prompt;
  DeepSeekV3MultiRequestGeneration generation;
  std::optional<ContinuationIdentity> retain_history;
  RetainedContinuationStore::Handle parent_continuation;
};

struct DeepSeekV3MultiRequestHandle {
  ModelExecutionRequestId request_id;
  std::uint64_t request_epoch = 0;
};

enum class DeepSeekV3MultiRequestLifecycle {
  Created,
  Running,
  Stopping,
  Stopped
};

enum class DeepSeekV3MultiRequestPhase {
  Pending,
  Prefill,
  Decode,
  Executing,
  ResultWaiting,
  Cancelled
};

struct DeepSeekV3MultiRequestResult {
  DeepSeekV3MultiRequestHandle handle;
  std::size_t prompt_token_count = 0;
  std::vector<std::int64_t> generated_token_ids;
  GreedyGenerationStopReason stop_reason =
      GreedyGenerationStopReason::MaximumNewTokens;
  bool cancelled = false;
  RetainedContinuationStore::Handle continuation;
  std::size_t reused_prompt_tokens = 0;
};

struct DeepSeekV3MultiRequestCounters {
  bool operator==(const DeepSeekV3MultiRequestCounters &) const = default;
  std::uint64_t submission_attempts = 0;
  std::uint64_t admissions = 0;
  std::uint64_t capacity_rejections = 0;
  std::uint64_t completed = 0;
  std::uint64_t cancelled = 0;
  std::uint64_t prefill_steps = 0;
  // Committed new input tokens; reused prefixes and decode inputs are excluded.
  std::uint64_t prefill_tokens = 0;
  std::uint64_t decode_steps = 0;
  std::uint64_t generated_tokens = 0;
  std::uint64_t mla_reservation_events = 0;
  std::uint64_t mla_commit_events = 0;
  std::uint64_t mla_release_events = 0;
  std::uint64_t mla_peak_reserved_floats = 0;
  std::uint64_t scheduler_operations = 0;
  std::uint64_t common_physical_publications = 0;
  std::uint64_t common_physical_claims = 0;
  std::uint64_t common_physical_multi_member_claims = 0;
  std::uint64_t common_physical_deliveries = 0;
  std::uint64_t common_physical_rows = 0;
  std::uint64_t model_coroutine_units = 0;
  std::uint64_t synchronous_legacy_fallbacks = 0;
  std::uint64_t collected_results = 0;
};

struct DeepSeekV3MultiRequestSnapshot {
  DeepSeekV3MultiRequestLifecycle lifecycle =
      DeepSeekV3MultiRequestLifecycle::Created;
  DeepSeekV3MultiRequestLimits limits;
  std::size_t pending = 0;
  std::size_t executing = 0;
  std::size_t retained_results = 0;
  std::size_t reserved_compact_state_floats = 0;
  std::size_t live_mla_states = 0;
  bool owns_cpu_runtime = true;
  DeepSeekV3MultiRequestCounters counters;
  CpuAsyncExecutionRuntimeSnapshot m17_runtime;
};

struct DeepSeekV3ServicePolicy {
  static constexpr const char *fatal_owner = "DeepSeek V3 service";
  static constexpr const char *service_already_started =
      "DeepSeek V3 service already started";
  static constexpr const char *service_capacity_changed =
      "DeepSeek V3 service capacity changed during preparation";
  static constexpr const char *invalid_service_submission =
      "invalid DeepSeek V3 service submission";
  using ModelPackage = DeepSeekV3ModelPackage;
  using Limits = DeepSeekV3MultiRequestLimits;
  using Submission = DeepSeekV3MultiRequestSubmission;
  using Handle = DeepSeekV3MultiRequestHandle;
  using Generation = DeepSeekV3MultiRequestGeneration;
  using Result = DeepSeekV3MultiRequestResult;
  using Snapshot = DeepSeekV3MultiRequestSnapshot;
  using Counters = DeepSeekV3MultiRequestCounters;
  using Lifecycle = DeepSeekV3MultiRequestLifecycle;
  using Phase = DeepSeekV3MultiRequestPhase;
  using MlaState = DeepSeekV3MlaState;
  using StepPlan = DeepSeekV3StepPlan;
  using ExecutionLimits = DeepSeekV3M17ExecutionLimits;
  using M17Requirements = DeepSeekV3M17Requirements;
  using PhysicalMember = DeepSeekV3PhysicalMember;
  using PhysicalExecutionContext = DeepSeekV3PhysicalExecutionContext;
  using UnitResult = DeepSeekV3UnitResult;
  using UnitRoundMetrics = DeepSeekV3UnitRoundMetrics;

  static constexpr DeepSeekServiceDiagnostic
  diagnostic(std::string_view suffix) noexcept {
    return {"DeepSeek V3", suffix};
  }
  static std::shared_ptr<MlaState>
  make_state(const ModelPackage &model, std::size_t token_capacity,
             std::size_t planned_state_floats,
             std::shared_ptr<DeepSeekMlaStorageBudget> budget = {},
             std::optional<KvBlockFormat> format = {});
  static M17Requirements plan_step(const ModelPackage &model, std::size_t rows,
                                   std::size_t position,
                                   std::size_t token_capacity);
  static std::size_t plan_state(const ModelPackage &model,
                                std::size_t token_capacity,
                                std::optional<KvBlockFormat> format = {});
  static bool prefill_rows_fit(const ModelPackage &model, const Limits &limits,
                               std::size_t rows);
  static void reserve_final_logits(std::vector<float> &logits,
                                   std::size_t capacity);
  static std::shared_ptr<StepPlan>
  make_step_plan(std::shared_ptr<const ModelPackage> model,
                 std::shared_ptr<MlaState> state,
                 ModelExecutionRequestId request,
                 std::vector<std::int64_t> tokens, ExecutionLimits limits);
  static PhysicalMember
  make_physical_member(const ServingOperation &operation,
                       const PendingModelOperation &pending);
  static PhysicalExecutionContext
  make_physical_context(PhysicalGemmReadyBuckets &ready,
                        CpuPhysicalBatcher *batcher, const ModelPackage *model,
                        const Limits &limits);
  static std::vector<UnitResult> execute_unit_round(
      CpuExecutionProducer *producer, std::uint64_t &next_group_identity,
      std::span<const PhysicalMember> members,
      PhysicalExecutionContext &context, UnitRoundMetrics &metrics);
};

using DeepSeekV3MultiRequestService =
    DeepSeekServiceComposition<DeepSeekV3ServicePolicy>;

} // namespace vulformer
