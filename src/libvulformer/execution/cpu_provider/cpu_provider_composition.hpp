#pragma once

#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "core/process_fatal.hpp"

#include <utility>

namespace vulformer {

struct CpuProviderCompletion {
  CpuAdmissionStatus admission = CpuAdmissionStatus::InvalidGroup;
  CpuCompletionTakeStatus completion = CpuCompletionTakeStatus::Empty;
  CpuCompletionRecord record;

  bool admitted() const noexcept {
    return admission == CpuAdmissionStatus::Admitted;
  }
  bool taken() const noexcept {
    return admitted() && completion == CpuCompletionTakeStatus::Taken;
  }
};

CpuAdmissionStatus admit_cpu_provider(CpuExecutionProducer &producer,
                                      CpuExecutionGroup &group) noexcept;
CpuAdmissionStatus admit_cpu_provider(CpuAsyncExecutionRuntime &runtime,
                                      CpuExecutionGroup &group) noexcept;

CpuProviderCompletion
admit_and_wait_cpu_provider(CpuExecutionProducer &producer,
                            CpuExecutionGroup &group) noexcept;
CpuProviderCompletion
admit_and_wait_cpu_provider(CpuAsyncExecutionRuntime &runtime,
                            CpuExecutionGroup &group) noexcept;

CpuCompletionTakeStatus
wait_take_cpu_provider_completion(CpuExecutionProducer &producer,
                                  CpuCompletionRecord &record) noexcept;
CpuCompletionTakeStatus
wait_take_cpu_provider_completion(CpuAsyncExecutionRuntime &runtime,
                                  CpuCompletionRecord &record) noexcept;
void release_cpu_provider(CpuExecutionProducer &producer) noexcept;

class CpuProviderSettlement {
public:
  CpuProviderSettlement() = default;
  CpuProviderSettlement(const CpuProviderSettlement &) = delete;
  CpuProviderSettlement &operator=(const CpuProviderSettlement &) = delete;
  CpuProviderSettlement(CpuProviderSettlement &&) noexcept = default;
  CpuProviderSettlement &operator=(CpuProviderSettlement &&) noexcept = default;

  static CpuProviderSettlement
  claim(CpuExecutionProducer &producer, const CpuCompletionRecord &completion,
        const CpuExecutionGroupInstance &group_instance) noexcept;
  static CpuProviderSettlement
  claim(CpuAsyncExecutionRuntime &runtime,
        const CpuCompletionRecord &completion,
        const CpuExecutionGroupInstance &group_instance) noexcept;

  explicit operator bool() const noexcept;

  template <typename Publication>
  void publish_and_acknowledge(Publication &&publication) && noexcept {
    if (!claim_)
      ::vulformer::process_fatal_invariant("cpu provider composition invariant");
    std::forward<Publication>(publication)();
    std::move(*this).acknowledge();
  }

  template <typename Publication, typename Retirement>
  void publish_acknowledge_and_retire(Publication &&publication,
                                      Retirement &&retirement) && noexcept {
    if (!claim_)
      ::vulformer::process_fatal_invariant("cpu provider composition invariant");
    std::forward<Publication>(publication)();
    if (claim_.commit() != CpuCompletionAckStatus::Acknowledged)
      ::vulformer::process_fatal_invariant("cpu provider composition invariant");
    std::forward<Retirement>(retirement)();
  }

  void acknowledge() && noexcept;

private:
  explicit CpuProviderSettlement(CpuCompletionSettlementClaim claim) noexcept;
  CpuCompletionSettlementClaim claim_;
};

class CpuProviderSingleRunnableSubmission {
public:
  static CpuProviderSingleRunnableSubmission
  prepare(CpuExecutionGroupIdentity identity, CpuRunnableBody body);

  CpuProviderSingleRunnableSubmission(
      const CpuProviderSingleRunnableSubmission &) = delete;
  CpuProviderSingleRunnableSubmission &
  operator=(const CpuProviderSingleRunnableSubmission &) = delete;
  CpuProviderSingleRunnableSubmission(
      CpuProviderSingleRunnableSubmission &&) noexcept = default;
  CpuProviderSingleRunnableSubmission &
  operator=(CpuProviderSingleRunnableSubmission &&) noexcept = default;

  CpuExecutionGroup &group() noexcept;
  const CpuExecutionGroupInstance &group_instance() const noexcept;

private:
  CpuProviderSingleRunnableSubmission(
      CpuExecutionGroup group,
      CpuExecutionGroupInstance group_instance) noexcept;
  CpuExecutionGroup group_;
  CpuExecutionGroupInstance group_instance_;
};

CpuProviderCompletion execute_cpu_provider_stage(
    CpuExecutionProducer &producer,
    CpuProviderSingleRunnableSubmission &submission) noexcept;
CpuProviderCompletion execute_cpu_provider_stage(
    CpuAsyncExecutionRuntime &runtime,
    CpuProviderSingleRunnableSubmission &submission) noexcept;

} // namespace vulformer
