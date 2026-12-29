#pragma once

#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include <atomic>
#include <memory>

namespace vulformer {

void require_paged_attention_completion(
    CpuCompletionTakeStatus status) noexcept;

class CpuPagedCachedAttentionPublication {
public:
  CpuPagedCachedAttentionPublication() = default;
  CpuPagedCachedAttentionPublication(
      const CpuPagedCachedAttentionPublication &) = delete;
  CpuPagedCachedAttentionPublication &
  operator=(const CpuPagedCachedAttentionPublication &) = delete;
  CpuPagedCachedAttentionPublication(
      CpuPagedCachedAttentionPublication &&) noexcept = default;
  CpuPagedCachedAttentionPublication &
  operator=(CpuPagedCachedAttentionPublication &&) noexcept = default;

  RequestId request() const noexcept;
  std::uint64_t transaction() const noexcept;
  int layer() const noexcept;
  void publish_and_acknowledge(CpuAsyncExecutionRuntime &runtime,
                               const CpuCompletionRecord &completion) noexcept;
  void publish_and_acknowledge(CpuExecutionProducer &producer,
                               const CpuCompletionRecord &completion) noexcept;
  void acknowledge_without_publication(
      CpuExecutionProducer &producer,
      const CpuCompletionRecord &completion) noexcept;

private:
  friend class CpuPagedCachedAttentionRunnableSubmission;
  CpuPagedCachedAttentionPublication(
      CpuExecutionGroupInstance group_instance,
      std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
          prepared) noexcept;
  CpuExecutionGroupInstance group_instance_;
  std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> prepared_;
  bool consumed_ = false;
};

// Optional trace data lives with the admitted CPU group. Worker timestamps
// are diagnostic observations and do not establish execution readiness.
struct CpuPagedAttentionTrace {
  std::atomic<std::uint64_t> started_ns{0};
  std::atomic<std::uint64_t> reduced_ns{0};
};

class CpuPagedCachedAttentionRunnableSubmission {
public:
  static CpuPagedCachedAttentionRunnableSubmission prepare(
      CpuExecutionGroupIdentity identity,
      std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> prepared,
      std::shared_ptr<CpuPagedAttentionTrace> trace = {});

  CpuPagedCachedAttentionRunnableSubmission(
      const CpuPagedCachedAttentionRunnableSubmission &) = delete;
  CpuPagedCachedAttentionRunnableSubmission &
  operator=(const CpuPagedCachedAttentionRunnableSubmission &) = delete;
  CpuPagedCachedAttentionRunnableSubmission(
      CpuPagedCachedAttentionRunnableSubmission &&) noexcept = default;
  CpuPagedCachedAttentionRunnableSubmission &
  operator=(CpuPagedCachedAttentionRunnableSubmission &&) noexcept = default;

  CpuExecutionGroup &group() noexcept;
  CpuPagedCachedAttentionPublication take_publication() noexcept;
  std::size_t tile_count() const noexcept;
  // Returns the number of independently schedulable (query-row, head, KV-range) roots.
  std::size_t root_count() const noexcept;

private:
  CpuPagedCachedAttentionRunnableSubmission(
      CpuExecutionGroup group, CpuPagedCachedAttentionPublication publication,
      std::size_t tile_count, std::size_t root_count) noexcept;
  CpuExecutionGroup group_;
  CpuPagedCachedAttentionPublication publication_;
  std::size_t tile_count_ = 0;
  std::size_t root_count_ = 0;
};

} // namespace vulformer
