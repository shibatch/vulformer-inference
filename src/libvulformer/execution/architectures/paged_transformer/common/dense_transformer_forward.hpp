#pragma once

#include "execution/architectures/paged_transformer/common/dense_transformer_physical_lowering.hpp"

#include <memory>
#include <stop_token>

namespace vulformer {

class DenseTransformerExecutionModel;
class DenseTransformerStepPlan;

struct DenseTransformerForwardMember {
  DenseTransformerStepPlan &plan;
  ModelExecutionRequestId request;
  std::stop_token cancellation;
};

// The owner submits one complete physical round and resumes the forward only
// with its exact results. Plans and their grants stay live through the final
// round. Cancellation after the entrance suppresses the member's KV/result
// commit without changing the physical membership or row ranges.
class DenseTransformerForwardBatch {
public:
  DenseTransformerForwardBatch(
      const DenseTransformerExecutionModel &model,
      std::span<const DenseTransformerForwardMember> members,
      ServingExecutionDomain domain, std::size_t maximum_members,
      std::size_t maximum_rows);
  ~DenseTransformerForwardBatch();
  DenseTransformerForwardBatch(const DenseTransformerForwardBatch &) = delete;
  DenseTransformerForwardBatch &
  operator=(const DenseTransformerForwardBatch &) = delete;

  // Empty means that all admitted rounds have settled.
  std::span<const DenseTransformerPhysicalMember>
  pending_round() const noexcept;
  void complete_round(std::span<DenseTransformerUnitResult> results);
  std::vector<TensorHandle> take_outputs();

private:
  struct Forward;
  static Forward run(const DenseTransformerExecutionModel &model,
                     std::vector<DenseTransformerForwardMember> members,
                     ServingExecutionDomain domain, std::size_t maximum_members,
                     std::size_t maximum_rows);
  std::unique_ptr<Forward> forward_;
};

// Direct-call adapters drive the same suspended forward on the caller's
// thread. A service may instead own a forward until its submitted round is
// settled and resume it without holding any scheduler or provider lock.
std::vector<TensorHandle> execute_dense_transformer_forward_batch(
    const DenseTransformerExecutionModel &model,
    std::span<const DenseTransformerForwardMember> members,
    CpuExecutionProducer *producer, std::atomic<std::uint64_t> &next_group,
    DenseTransformerPhysicalExecutionContext &physical);

TensorHandle execute_dense_transformer_forward(
    const DenseTransformerExecutionModel &model, DenseTransformerStepPlan &plan,
    ModelExecutionRequestId request, CpuExecutionProducer *producer,
    std::atomic<std::uint64_t> &next_group,
    DenseTransformerPhysicalExecutionContext &physical,
    std::stop_token cancellation);

} // namespace vulformer
