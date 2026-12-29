#pragma once

#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_complete_model_execution.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_physical_rendezvous_internal.hpp"
#include "execution/architectures/paged_transformer/gpt_oss/gpt_oss_semantic_program_internal.hpp"

#include <exception>

namespace vulformer {

class GptOssFatalUnwindBoundary {
public:
  GptOssFatalUnwindBoundary() noexcept
      : initial_uncaught_(std::uncaught_exceptions()) {}

  ~GptOssFatalUnwindBoundary() {
    if (std::uncaught_exceptions() > initial_uncaught_)
      ::vulformer::process_fatal_invariant("gpt oss request transaction internal invariant");
  }

private:
  int initial_uncaught_ = 0;
};

// Transaction-issued, call-scoped access to only the state needed by the
// physical executor. The physical owner never sees the transaction Impl or
// the paged-KV begin/commit/discard authority.
struct GptOssRequestPhysicalCapability {
  const std::shared_ptr<const GptOssModelPackage> &model;
  const RequestPagedKvState &paged;
  const std::size_t &rows;
  const bool &continuing_prefill;
  GptOssCompleteRequestTensors &tensors;
  std::vector<int> &positions;
  std::shared_ptr<const gpt_oss_detail::EmbeddingPlan> &embedding;
  std::vector<std::shared_ptr<const gpt_oss_detail::LayerPlan>> &layers;
  std::shared_ptr<const gpt_oss_detail::FinalizationPlan> &finalization;
  std::vector<std::vector<gpt_oss_detail::PreparedPhysicalProjection>>
      &layer_projections;
  std::vector<std::vector<VulkanExpertSelectedRow>> &layer_packed_row_maps;
  std::vector<gpt_oss_detail::PreparedPhysicalProjection> &final_projections;
  std::vector<std::int64_t> &token_ids;
  ServingPreparedCpuRequestPlan &scheduler_plan;
  GptOssCompleteModelExecutionResult &execution_result;
};

void prepare_gpt_oss_request_physical_state(
    GptOssRequestPhysicalCapability state,
    GptOssTransactionPreparationContext &preparation_context);

void validate_gpt_oss_request_physical_capacity(
    const GptOssModelPackage &model, const RequestPagedKvState &paged,
    const GptOssCompleteRequestTensors &tensors, std::size_t rows,
    const std::optional<GptOssM17CompleteLimits> &limits,
    GptOssTransactionPreparationContext &preparation_context);

void validate_gpt_oss_request_transaction_input(
    const GptOssModelPackage &model, const RequestPagedKvState &paged,
    std::span<const std::int64_t> tokens,
    const GptOssCompleteRequestTensors &tensors, std::span<const int> mapping,
    bool continuing_prefill);

} // namespace vulformer
