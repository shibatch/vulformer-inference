#pragma once
#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"
#include "scheduler/serving_scheduler_core.hpp"

namespace vulformer {

// Publishes the already-reserved first operation of the current E08 unit.
// The caller owns coordinator confinement and request phase/counter policy.
inline ServingPreparedCpuUnitClaim publish_prepared_semantic_evaluation_unit(
    const PreparedArchitectureSemanticProgram &program,
    ModelExecutionRequestRuntimeController &runtime,
    ServingSchedulerCore &scheduler, ServingPreparedCpuRequestPlan &plan,
    const std::optional<ServingUnitStart> &current) {
  program.start_current_unit(runtime);
  const auto pending = runtime.get_pending_operation();
  auto claimed = scheduler.publish_prepared_cpu_unit(plan);
  if (!claimed.unit || !claimed.operation ||
      claimed.unit->unit_identity != pending.unit_identity ||
      claimed.operation->model_operation != pending.sequence ||
      (current && current->job != claimed.unit->job))
    throw std::logic_error("prepared semantic publication identity mismatch");
  return claimed;
}

// Covering GPU completion has settled the first layer. Retire only the E08
// frames covered by this physical span and advance the same scheduler job to
// its inclusive endpoint. KV commit and cancellation stay with the caller.
inline void complete_prepared_semantic_evaluation_through_unit(
    const PreparedArchitectureSemanticProgram &program,
    ModelExecutionRequestRuntimeController &runtime,
    ServingSchedulerCore &scheduler, ServingPreparedCpuRequestPlan &plan,
    std::optional<ServingUnitStart> &current,
    std::size_t last_unit_index) {
  if (!current)
    throw std::logic_error("compiled semantic completion has no current unit");
  program.complete_prevalidated_program_through_unit(runtime, last_unit_index);
  current = scheduler.advance_compiled_evaluation_to_unit(
      plan, *current, last_unit_index);
  if (runtime.committed_unit_count() != last_unit_index + 1)
    throw std::logic_error("compiled semantic span has an invalid endpoint");
}

inline void complete_prepared_semantic_evaluation_tail(
    const PreparedArchitectureSemanticProgram &program,
    ModelExecutionRequestRuntimeController &runtime,
    ServingSchedulerCore &scheduler, ServingPreparedCpuRequestPlan &plan,
    std::optional<ServingUnitStart> &current) {
  const auto units = plan.planned_units();
  if (units.empty())
    throw std::logic_error("compiled semantic completion has no units");
  complete_prepared_semantic_evaluation_through_unit(
      program, runtime, scheduler, plan, current, units.size() - 1);
  if (!runtime.has_terminal_result())
    throw std::logic_error(
        "compiled semantic completion has no terminal result");
}
} // namespace vulformer
