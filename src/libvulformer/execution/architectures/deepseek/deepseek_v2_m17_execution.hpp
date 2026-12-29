#pragma once

#include "execution/architectures/deepseek/deepseek_v2_model_execution.hpp"
#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/restricted_coroutine/model_execution_task.hpp"
#include "scheduler/serving_scheduler_core.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

namespace vulformer {

struct DeepSeekV2M17Observations {
  std::uint64_t admitted_groups = 0;
  std::uint64_t completed_groups = 0;
  std::uint64_t acknowledged_groups = 0;
  std::uint64_t prepared_gemm_n_jobs = 0;
  std::uint64_t mla_attention_rows = 0;
  std::uint64_t model_coroutine_units = 0;
  std::uint64_t synchronous_legacy_fallbacks = 0;
};

struct DeepSeekV2M17ExecutionLimits {
  std::size_t tensor_arena_float_capacity = 0;
  std::size_t workspace_float_capacity = 0;
  std::size_t expert_selection_capacity = 0;
  std::size_t logit_float_capacity = 0;
  std::size_t continuation_capacity = 0;
  std::size_t completion_capacity = 0;
  std::size_t group_capacity = 0;
  std::size_t producer_capacity = 0;
  std::size_t maximum_physical_members = 1;
  std::size_t maximum_physical_rows = 1;
  std::size_t maximum_gemm_n_jobs = 1;
};

struct DeepSeekV2M17Requirements {
  std::size_t tensor_arena_float_capacity = 0;
  std::size_t workspace_float_capacity = 0;
  std::size_t expert_selection_capacity = 0;
  std::size_t logit_float_capacity = 0;
  std::size_t continuation_capacity = 1;
  std::size_t completion_capacity = 1;
  std::size_t group_capacity = 1;
  std::size_t producer_capacity = 1;
};

DeepSeekV2M17Requirements
plan_r10_1b_deepseek_v2_step(const DeepSeekV2ModelPackage &model,
                             const DeepSeekV2MlaState &state,
                             std::size_t token_count);
DeepSeekV2M17Requirements plan_r10_1b_deepseek_v2_step(
    const DeepSeekV2ModelPackage &model, std::size_t token_count,
    std::size_t committed_tokens, std::size_t state_token_capacity);
DeepSeekV2M17Requirements plan_r10_1b_deepseek_v2_geometry(
    const DeepSeekV2ResolvedConfig &config, std::size_t token_count,
    std::size_t committed_tokens, std::size_t state_token_capacity);

std::size_t deepseek_v2_physical_workspace_floats_per_row(
    const DeepSeekV2ResolvedConfig &config);

struct DeepSeekV2TestAdmittedWorkGate {
  std::function<void()> entered;
  std::function<void()> wait_until_released;
  std::function<void()> after_prepare_step;
  std::function<void()> after_begin_step;
};

class DeepSeekV2CancelledBeforeAdmission final : public std::runtime_error {
public:
  DeepSeekV2CancelledBeforeAdmission()
      : std::runtime_error("DeepSeek V2 request cancelled before admission") {}
};

class ModelExecutionRequestRuntimeController;
class PreparedArchitectureSemanticProgram;

class PreparedDeepSeekV2Unit {
public:
  virtual ~PreparedDeepSeekV2Unit() = default;
  virtual const ModelExecutionTensorBinding &output() const noexcept = 0;
  virtual std::size_t unit_index() const noexcept = 0;
  virtual void execute_cpu() const noexcept = 0;
  virtual void
  validate_serving_operation(const ServingOperation &operation) const = 0;
};

struct DeepSeekV2PhysicalMember {
  ServingOperation serving_operation;
  std::shared_ptr<const PreparedDeepSeekV2Unit> prepared;
};

DeepSeekV2PhysicalMember
make_deepseek_v2_physical_member(const ServingOperation &operation,
                                 const PendingModelOperation &pending);

struct DeepSeekV2PhysicalExecutionContext {
  PhysicalGemmReadyBuckets &ready;
  CpuPhysicalBatcher *batcher = nullptr;
  std::uint64_t model_package_identity = 0;
  std::size_t max_members = 0;
  std::size_t max_packed_rows = 0;
  std::size_t max_routed_rows = 0;
  std::size_t max_n_jobs = 0;
};

struct DeepSeekV2UnitRoundMetrics {
  std::uint64_t admitted_groups = 0;
  std::uint64_t completed_groups = 0;
  std::uint64_t acknowledged_groups = 0;
  std::uint64_t model_coroutine_units = 0;
  std::uint64_t physical_publications = 0;
  std::uint64_t physical_claims = 0;
  std::uint64_t physical_multi_member_claims = 0;
  std::uint64_t physical_deliveries = 0;
  std::uint64_t physical_rows = 0;
};

// Separates retained selected-width activations from Float32 terminal logits.
struct DeepSeekV2ActivationStorageObservation {
  ActivationStorageMode mode = ActivationStorageMode::Float32;
  std::size_t retained_activation_elements = 0;
  std::size_t retained_activation_bytes = 0;
  std::size_t final_logit_float_elements = 0;
};

class DeepSeekV2StepPlan {
public:
  DeepSeekV2StepPlan(std::shared_ptr<const DeepSeekV2ModelPackage> model,
                     std::shared_ptr<DeepSeekV2MlaState> state,
                     ModelExecutionRequestId request_id,
                     std::vector<std::int64_t> tokens,
                     DeepSeekV2M17ExecutionLimits limits,
                     const DeepSeekV2TestAdmittedWorkGate &test_work_gate = {});
  ~DeepSeekV2StepPlan();
  DeepSeekV2StepPlan(const DeepSeekV2StepPlan &) = delete;
  DeepSeekV2StepPlan &operator=(const DeepSeekV2StepPlan &) = delete;

  void begin_step();
  std::unique_ptr<ModelExecutionRequestRuntimeController>
  take_request_progression();
  const PreparedArchitectureSemanticProgram &semantic_program() const noexcept;
  void validate_commit_preflight() const;
  void commit_prevalidated() noexcept;
  void discard() noexcept;
  std::span<const int> logical_positions() const noexcept;
  // Reports selected retained bytes without treating scratch as that storage.
  const DeepSeekV2ActivationStorageObservation &
  activation_storage_observation() const noexcept;
  void copy_terminal_logits(std::span<float> destination) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

std::vector<DeepSeekV2UnitResult> execute_deepseek_v2_unit_round(
    CpuExecutionProducer *producer, std::uint64_t &group_identity,
    std::span<const DeepSeekV2PhysicalMember> members,
    DeepSeekV2PhysicalExecutionContext &physical_context,
    DeepSeekV2UnitRoundMetrics &metrics);

struct DeepSeekV2StepResult {
  std::vector<float> logits;
  std::vector<int> logical_positions;
  DeepSeekV2M17Observations observations;
  DeepSeekV2ActivationStorageObservation activation_storage;
  bool publication_suppressed = false;
};

using DeepSeekV2CancellationCheck = std::function<bool()>;

} // namespace vulformer
