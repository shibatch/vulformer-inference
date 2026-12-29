#pragma once

#include "execution/architectures/deepseek/deepseek_v3_model_execution.hpp"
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

struct DeepSeekV3M17Observations {
  std::uint64_t admitted_groups = 0;
  std::uint64_t completed_groups = 0;
  std::uint64_t acknowledged_groups = 0;
  std::uint64_t prepared_gemm_n_jobs = 0;
  std::uint64_t mla_attention_rows = 0;
  std::uint64_t model_coroutine_units = 0;
  std::uint64_t synchronous_legacy_fallbacks = 0;
};

struct DeepSeekV3M17ExecutionLimits {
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

struct DeepSeekV3M17Requirements {
  std::size_t tensor_arena_float_capacity = 0;
  std::size_t workspace_float_capacity = 0;
  std::size_t expert_selection_capacity = 0;
  std::size_t logit_float_capacity = 0;
  std::size_t continuation_capacity = 1;
  std::size_t completion_capacity = 1;
  std::size_t group_capacity = 1;
  std::size_t producer_capacity = 1;
};

DeepSeekV3M17Requirements
plan_r10_2b_deepseek_v3_step(const DeepSeekV3ModelPackage &model,
                             const DeepSeekV3MlaState &state,
                             std::size_t token_count);
DeepSeekV3M17Requirements plan_r10_2b_deepseek_v3_step(
    const DeepSeekV3ModelPackage &model, std::size_t token_count,
    std::size_t committed_tokens, std::size_t state_token_capacity);
DeepSeekV3M17Requirements plan_r10_2b_deepseek_v3_geometry(
    const DeepSeekV3ResolvedConfig &config, std::size_t token_count,
    std::size_t committed_tokens, std::size_t state_token_capacity);

std::size_t deepseek_v3_physical_workspace_floats_per_row(
    const DeepSeekV3ResolvedConfig &config);

struct DeepSeekV3TestAdmittedWorkGate {
  std::function<void()> entered;
  std::function<void()> wait_until_released;
  std::function<void()> after_prepare_step;
  std::function<void()> after_begin_step;
  std::function<void(std::span<const std::size_t>, std::span<const float>)>
      observe_route_selection;
};

class DeepSeekV3CancelledBeforeAdmission final : public std::runtime_error {
public:
  DeepSeekV3CancelledBeforeAdmission()
      : std::runtime_error("DeepSeek V3 request cancelled before admission") {}
};

class ModelExecutionRequestRuntimeController;
class PreparedArchitectureSemanticProgram;

class PreparedDeepSeekV3Unit {
public:
  virtual ~PreparedDeepSeekV3Unit() = default;
  virtual const ModelExecutionTensorBinding &output() const noexcept = 0;
  virtual std::size_t unit_index() const noexcept = 0;
  virtual void execute_cpu() const noexcept = 0;
  virtual void
  validate_serving_operation(const ServingOperation &operation) const = 0;
};

struct DeepSeekV3PhysicalMember {
  ServingOperation serving_operation;
  std::shared_ptr<const PreparedDeepSeekV3Unit> prepared;
};

DeepSeekV3PhysicalMember
make_deepseek_v3_physical_member(const ServingOperation &operation,
                                 const PendingModelOperation &pending);

struct DeepSeekV3PhysicalExecutionContext {
  PhysicalGemmReadyBuckets &ready;
  CpuPhysicalBatcher *batcher = nullptr;
  std::uint64_t model_package_identity = 0;
  std::size_t max_members = 0;
  std::size_t max_packed_rows = 0;
  std::size_t max_routed_rows = 0;
  std::size_t max_n_jobs = 0;
};

struct DeepSeekV3UnitRoundMetrics {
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
struct DeepSeekV3ActivationStorageObservation {
  ActivationStorageMode mode = ActivationStorageMode::Float32;
  std::size_t retained_activation_elements = 0;
  std::size_t retained_activation_bytes = 0;
  std::size_t final_logit_float_elements = 0;
};

class DeepSeekV3StepPlan {
public:
  DeepSeekV3StepPlan(std::shared_ptr<const DeepSeekV3ModelPackage> model,
                     std::shared_ptr<DeepSeekV3MlaState> state,
                     ModelExecutionRequestId request_id,
                     std::vector<std::int64_t> tokens,
                     DeepSeekV3M17ExecutionLimits limits,
                     const DeepSeekV3TestAdmittedWorkGate &test_work_gate = {});
  ~DeepSeekV3StepPlan();
  DeepSeekV3StepPlan(const DeepSeekV3StepPlan &) = delete;
  DeepSeekV3StepPlan &operator=(const DeepSeekV3StepPlan &) = delete;

  void begin_step();
  std::unique_ptr<ModelExecutionRequestRuntimeController>
  take_request_progression();
  const PreparedArchitectureSemanticProgram &semantic_program() const noexcept;
  void validate_commit_preflight() const;
  void commit_prevalidated() noexcept;
  void discard() noexcept;
  std::span<const int> logical_positions() const noexcept;
  // Reports selected retained bytes without treating scratch as that storage.
  const DeepSeekV3ActivationStorageObservation &
  activation_storage_observation() const noexcept;
  void copy_terminal_logits(std::span<float> destination) const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

std::vector<DeepSeekV3UnitResult> execute_deepseek_v3_unit_round(
    CpuExecutionProducer *producer, std::uint64_t &group_identity,
    std::span<const DeepSeekV3PhysicalMember> members,
    DeepSeekV3PhysicalExecutionContext &physical_context,
    DeepSeekV3UnitRoundMetrics &metrics);

struct DeepSeekV3StepResult {
  std::vector<float> logits;
  std::vector<int> logical_positions;
  DeepSeekV3M17Observations observations;
  DeepSeekV3ActivationStorageObservation activation_storage;
  bool publication_suppressed = false;
};

using DeepSeekV3CancellationCheck = std::function<bool()>;

} // namespace vulformer
