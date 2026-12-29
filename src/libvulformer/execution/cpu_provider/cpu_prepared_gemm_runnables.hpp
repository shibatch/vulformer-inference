#pragma once

#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "gemm_backend.hpp"

#include <memory>
#include <span>
#include <vector>

namespace vulformer {

class CpuBlock32Int16Workspace;

class CpuPhysicalBatcher;
class PhysicalGemmClaim;

enum class CpuGemmNSplitConstraintKind {
  AttentionHead,
  HiddenChannel,
  GateUpPair,
  PleLayerSlice,
  Vocabulary,
  QuantizationBlock,
  BackendPanel,
};

struct CpuGemmNSplitConstraint {
  CpuGemmNSplitConstraintKind kind = CpuGemmNSplitConstraintKind::BackendPanel;
  std::size_t alignment = 1;
};

struct CpuGemmNJob {
  std::size_t index = 0;
  std::size_t n_begin = 0;
  std::size_t n_end = 0;
  std::size_t row_count = 0;
  std::size_t reduction_size = 0;
  std::size_t output_row_stride = 0;
};

struct CpuPreparedGemmRunnableSpec {
  CpuExecutionGroupIdentity identity;
  PreparedGemm prepared_gemm;
  const float *input = nullptr;
  std::size_t input_elements = 0;
  float *output = nullptr;
  std::size_t output_elements = 0;
  std::size_t row_count = 0;
  std::size_t target_job_width = 0;
  std::size_t max_job_count = 0;
  std::span<const CpuGemmNSplitConstraint> constraints;
  std::shared_ptr<const float> input_lifetime;
  std::shared_ptr<float> output_lifetime;
  std::shared_ptr<const float> weight_lifetime;
  std::shared_ptr<const float> bias_lifetime;
  // Selected physical owner lends one bank shared by every N job.
  std::shared_ptr<CpuBlock32Int16Workspace> converted_input_workspace;
};

class CpuPreparedGemmCommitAction {
public:
  virtual ~CpuPreparedGemmCommitAction() = default;
  virtual void commit() noexcept = 0;
};

namespace detail {
class PreparedCpuGemmNExecution;
}

class CpuPreparedGemmPublication {
public:
  CpuPreparedGemmPublication() = default;
  CpuPreparedGemmPublication(const CpuPreparedGemmPublication &) = delete;
  CpuPreparedGemmPublication &
  operator=(const CpuPreparedGemmPublication &) = delete;
  CpuPreparedGemmPublication(CpuPreparedGemmPublication &&) noexcept = default;
  CpuPreparedGemmPublication &
  operator=(CpuPreparedGemmPublication &&) noexcept = default;

  void publish_and_acknowledge(CpuAsyncExecutionRuntime &runtime,
                               const CpuCompletionRecord &completion) noexcept;
  void publish_and_acknowledge(CpuExecutionProducer &producer,
                               const CpuCompletionRecord &completion) noexcept;
  void
  publish_scatter_and_acknowledge(CpuExecutionProducer &producer,
                                  const CpuCompletionRecord &completion,
                                  CpuPreparedGemmCommitAction &action) noexcept;
  void publish_scatter_acknowledge_and_complete(
      CpuExecutionProducer &producer, const CpuCompletionRecord &completion,
      CpuPreparedGemmCommitAction &action,
      PhysicalGemmClaim &physical_claim) noexcept;

private:
  friend class CpuPreparedGemmRunnableSubmission;
  CpuPreparedGemmPublication(
      CpuExecutionGroupInstance instance,
      std::shared_ptr<const detail::PreparedCpuGemmNExecution>
          execution) noexcept;
  CpuExecutionGroupInstance group_instance_;
  std::shared_ptr<const detail::PreparedCpuGemmNExecution> execution_;
  bool consumed_ = false;
};

class CpuPreparedGemmRunnableSubmission {
public:
  static CpuPreparedGemmRunnableSubmission
  prepare(const CpuPreparedGemmRunnableSpec &spec);
  CpuPreparedGemmRunnableSubmission(const CpuPreparedGemmRunnableSubmission &) =
      delete;
  CpuPreparedGemmRunnableSubmission &
  operator=(const CpuPreparedGemmRunnableSubmission &) = delete;
  CpuPreparedGemmRunnableSubmission(
      CpuPreparedGemmRunnableSubmission &&) noexcept = default;
  CpuPreparedGemmRunnableSubmission &
  operator=(CpuPreparedGemmRunnableSubmission &&) noexcept = default;

  CpuExecutionGroup &group() noexcept;
  CpuPreparedGemmPublication take_publication() noexcept;
  std::span<const CpuGemmNJob> jobs() const noexcept;

private:
  friend class CpuPhysicalBatcher;
  // Bind a planned group to one consuming batcher's retained staging storage.
  void bind_prepared_storage(
      std::size_t rows, std::shared_ptr<float> input,
      std::shared_ptr<float> output,
      std::shared_ptr<CpuBlock32Int16Workspace> converted) noexcept;
  static std::vector<CpuGemmNJob>
  plan_jobs(const CpuPreparedGemmRunnableSpec &spec);
  static CpuPreparedGemmRunnableSubmission
  prepare_planned(const CpuPreparedGemmRunnableSpec &spec,
                  std::vector<CpuGemmNJob> jobs,
                  bool retain_execution_for_row_binding = false);
  CpuPreparedGemmRunnableSubmission(
      CpuExecutionGroup group, CpuPreparedGemmPublication publication,
      std::vector<CpuGemmNJob> jobs,
      std::shared_ptr<detail::PreparedCpuGemmNExecution> execution) noexcept;
  CpuExecutionGroup group_;
  CpuPreparedGemmPublication publication_;
  std::vector<CpuGemmNJob> jobs_;
  std::shared_ptr<detail::PreparedCpuGemmNExecution> execution_;
};

} // namespace vulformer
