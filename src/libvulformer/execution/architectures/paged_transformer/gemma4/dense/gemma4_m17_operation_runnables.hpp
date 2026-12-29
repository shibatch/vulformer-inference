#pragma once

#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/restricted_coroutine/model_execution_task.hpp"

#include <memory>

namespace vulformer {

class Gemma4MultiRequestService;

struct Gemma4M17OperationAttribution {
  OperationKind kind = OperationKind::Gemma4Embedding;
  std::size_t runnable_count = 0;
};

struct Gemma4M17PublishedOperation {
  ModelOperationIdentity sequence;
  ModelOperationResultPayload result;
  Gemma4M17OperationAttribution attribution;
};

namespace detail {
class Gemma4M17OperationExecution;
}

class Gemma4M17OperationPublication {
public:
  Gemma4M17OperationPublication() = default;
  Gemma4M17OperationPublication(const Gemma4M17OperationPublication &) = delete;
  Gemma4M17OperationPublication &
  operator=(const Gemma4M17OperationPublication &) = delete;
  Gemma4M17OperationPublication(Gemma4M17OperationPublication &&) noexcept = default;
  Gemma4M17OperationPublication &
  operator=(Gemma4M17OperationPublication &&) noexcept = default;

  void publish_and_acknowledge(
      CpuAsyncExecutionRuntime &, const CpuCompletionRecord &,
      Gemma4M17PublishedOperation &) noexcept;
  void publish_and_acknowledge(
      CpuExecutionProducer &, const CpuCompletionRecord &,
      Gemma4M17PublishedOperation &) noexcept;

private:
  friend class Gemma4M17OperationSubmission;
  Gemma4M17OperationPublication(
      CpuExecutionGroupInstance,
      std::shared_ptr<detail::Gemma4M17OperationExecution>) noexcept;
  CpuExecutionGroupInstance instance_;
  std::shared_ptr<detail::Gemma4M17OperationExecution> execution_;
  bool consumed_ = false;
};

class Gemma4M17OperationSubmission {
public:
  static Gemma4M17OperationSubmission prepare(CpuExecutionGroupIdentity,
                                               PendingModelOperation);
  Gemma4M17OperationSubmission(const Gemma4M17OperationSubmission &) = delete;
  Gemma4M17OperationSubmission &
  operator=(const Gemma4M17OperationSubmission &) = delete;
  Gemma4M17OperationSubmission(Gemma4M17OperationSubmission &&) noexcept = default;
  Gemma4M17OperationSubmission &
  operator=(Gemma4M17OperationSubmission &&) noexcept = default;

  CpuExecutionGroup &group() noexcept;
  Gemma4M17OperationPublication take_publication() noexcept;
  const Gemma4M17OperationAttribution &attribution() const noexcept;

private:
  friend class Gemma4MultiRequestService;
  static Gemma4M17OperationSubmission prepare_validated_result(
      CpuExecutionGroupIdentity, PendingModelOperation,
      ModelOperationResultPayload);
  Gemma4M17OperationSubmission(CpuExecutionGroup,
                               Gemma4M17OperationPublication,
                               Gemma4M17OperationAttribution) noexcept;
  CpuExecutionGroup group_;
  Gemma4M17OperationPublication publication_;
  Gemma4M17OperationAttribution attribution_;
};

} // namespace vulformer
