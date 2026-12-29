#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include <stdexcept>

namespace vulformer {
namespace {

template <typename Producer>
CpuProviderCompletion admit_and_wait(Producer &producer,
                                     CpuExecutionGroup &group) noexcept {
  CpuProviderCompletion result;
  {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::CpuProviderAdmission);
    result.admission = producer.admit(group);
  }
  if (result.admission != CpuAdmissionStatus::Admitted)
    return result;
  {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::CpuProviderCompletion);
    result.completion = producer.wait_take_completion(result.record);
  }
  return result;
}

template <typename Producer>
CpuProviderCompletion
execute_stage(Producer &producer,
              CpuProviderSingleRunnableSubmission &submission) noexcept {
  auto result = admit_and_wait(producer, submission.group());
  if (result.taken())
    CpuProviderSettlement::claim(producer, result.record,
                                 submission.group_instance())
        .acknowledge();
  return result;
}

} // namespace

CpuProviderCompletion
admit_and_wait_cpu_provider(CpuExecutionProducer &producer,
                            CpuExecutionGroup &group) noexcept {
  return admit_and_wait(producer, group);
}

CpuAdmissionStatus admit_cpu_provider(CpuExecutionProducer &producer,
                                      CpuExecutionGroup &group) noexcept {
  return producer.admit(group);
}

CpuAdmissionStatus admit_cpu_provider(CpuAsyncExecutionRuntime &runtime,
                                      CpuExecutionGroup &group) noexcept {
  return runtime.admit(group);
}

CpuProviderCompletion
admit_and_wait_cpu_provider(CpuAsyncExecutionRuntime &runtime,
                            CpuExecutionGroup &group) noexcept {
  return admit_and_wait(runtime, group);
}

CpuCompletionTakeStatus
wait_take_cpu_provider_completion(CpuExecutionProducer &producer,
                                  CpuCompletionRecord &record) noexcept {
  return producer.wait_take_completion(record);
}

CpuCompletionTakeStatus
wait_take_cpu_provider_completion(CpuAsyncExecutionRuntime &runtime,
                                  CpuCompletionRecord &record) noexcept {
  return runtime.wait_take_completion(record);
}

void release_cpu_provider(CpuExecutionProducer &producer) noexcept {
  producer.release();
}

CpuProviderSettlement::CpuProviderSettlement(
    CpuCompletionSettlementClaim claim) noexcept
    : claim_(std::move(claim)) {}

CpuProviderSettlement CpuProviderSettlement::claim(
    CpuExecutionProducer &producer, const CpuCompletionRecord &completion,
    const CpuExecutionGroupInstance &group_instance) noexcept {
  auto result = producer.claim_completion(completion, group_instance);
  if (result.status != CpuCompletionClaimStatus::Claimed)
    ::vulformer::process_fatal_invariant("cpu provider composition invariant");
  return CpuProviderSettlement(std::move(result.claim));
}

CpuProviderSettlement CpuProviderSettlement::claim(
    CpuAsyncExecutionRuntime &runtime, const CpuCompletionRecord &completion,
    const CpuExecutionGroupInstance &group_instance) noexcept {
  auto result = runtime.claim_completion(completion, group_instance);
  if (result.status != CpuCompletionClaimStatus::Claimed)
    ::vulformer::process_fatal_invariant("cpu provider composition invariant");
  return CpuProviderSettlement(std::move(result.claim));
}

CpuProviderSettlement::operator bool() const noexcept {
  return static_cast<bool>(claim_);
}

void CpuProviderSettlement::acknowledge() && noexcept {
  if (!claim_ || claim_.commit() != CpuCompletionAckStatus::Acknowledged)
    ::vulformer::process_fatal_invariant("cpu provider composition invariant");
}

CpuProviderSingleRunnableSubmission
CpuProviderSingleRunnableSubmission::prepare(CpuExecutionGroupIdentity identity,
                                             CpuRunnableBody body) {
  if (!body)
    throw std::invalid_argument("CPU provider stage body is absent");
  CpuExecutionGroupPreparation preparation;
  preparation.identity = identity;
  preparation.ready_capacity = 1;
  preparation.joins = {{1, std::nullopt}};
  preparation.runnables = {{0, 0, true, std::move(body)}};
  auto group = CpuExecutionGroup::prepare(std::move(preparation));
  auto instance = group.instance();
  return CpuProviderSingleRunnableSubmission(std::move(group),
                                             std::move(instance));
}

CpuProviderSingleRunnableSubmission::CpuProviderSingleRunnableSubmission(
    CpuExecutionGroup group, CpuExecutionGroupInstance group_instance) noexcept
    : group_(std::move(group)), group_instance_(std::move(group_instance)) {}

CpuExecutionGroup &CpuProviderSingleRunnableSubmission::group() noexcept {
  return group_;
}

const CpuExecutionGroupInstance &
CpuProviderSingleRunnableSubmission::group_instance() const noexcept {
  return group_instance_;
}

CpuProviderCompletion execute_cpu_provider_stage(
    CpuExecutionProducer &producer,
    CpuProviderSingleRunnableSubmission &submission) noexcept {
  return execute_stage(producer, submission);
}

CpuProviderCompletion execute_cpu_provider_stage(
    CpuAsyncExecutionRuntime &runtime,
    CpuProviderSingleRunnableSubmission &submission) noexcept {
  return execute_stage(runtime, submission);
}

} // namespace vulformer
