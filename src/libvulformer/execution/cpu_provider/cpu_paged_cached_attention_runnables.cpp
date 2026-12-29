#include "execution/cpu_provider/cpu_paged_cached_attention_runnables.hpp"
#include "core/process_fatal.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace vulformer {
void require_paged_attention_completion(
    CpuCompletionTakeStatus status) noexcept {
  if (status != CpuCompletionTakeStatus::Taken)
    ::vulformer::process_fatal_invariant("cpu paged cached attention runnables invariant");
}

CpuPagedCachedAttentionPublication::CpuPagedCachedAttentionPublication(
    CpuExecutionGroupInstance group_instance,
    std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
        prepared) noexcept
    : group_instance_(std::move(group_instance)),
      prepared_(std::move(prepared)) {}

RequestId CpuPagedCachedAttentionPublication::request() const noexcept {
  return prepared_ ? prepared_->request() : RequestId{};
}

std::uint64_t CpuPagedCachedAttentionPublication::transaction() const noexcept {
  return prepared_ ? prepared_->transaction() : 0;
}

int CpuPagedCachedAttentionPublication::layer() const noexcept {
  return prepared_ ? prepared_->layer() : -1;
}

void CpuPagedCachedAttentionPublication::publish_and_acknowledge(
    CpuAsyncExecutionRuntime &runtime,
    const CpuCompletionRecord &completion) noexcept {
  if (consumed_ || !prepared_)
    ::vulformer::process_fatal_invariant("cpu paged cached attention runnables invariant");
  CpuProviderSettlement::claim(runtime, completion, group_instance_)
      .publish_and_acknowledge([&] {
        CpuFloat32PagedCachedAttentionExecutor{}.publish(*prepared_);
      });
  consumed_ = true;
  prepared_.reset();
}

void CpuPagedCachedAttentionPublication::acknowledge_without_publication(
    CpuExecutionProducer &producer,
    const CpuCompletionRecord &completion) noexcept {
  if (consumed_ || !prepared_)
    ::vulformer::process_fatal_invariant("cpu paged cached attention runnables invariant");
  CpuProviderSettlement::claim(producer, completion, group_instance_)
      .acknowledge();
  consumed_ = true;
  prepared_.reset();
}

void CpuPagedCachedAttentionPublication::publish_and_acknowledge(
    CpuExecutionProducer &producer,
    const CpuCompletionRecord &completion) noexcept {
  if (consumed_ || !prepared_)
    ::vulformer::process_fatal_invariant("cpu paged cached attention runnables invariant");
  CpuProviderSettlement::claim(producer, completion, group_instance_)
      .publish_and_acknowledge([&] {
        CpuFloat32PagedCachedAttentionExecutor{}.publish(*prepared_);
      });
  consumed_ = true;
  prepared_.reset();
}

CpuPagedCachedAttentionRunnableSubmission
CpuPagedCachedAttentionRunnableSubmission::prepare(
    CpuExecutionGroupIdentity identity,
    std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> prepared,
    std::shared_ptr<CpuPagedAttentionTrace> trace) {
  if (identity.value == 0)
    throw std::runtime_error(
        "paged attention execution group identity is zero");
  if (!prepared)
    throw std::runtime_error("paged attention prepared operation is absent");
  const auto tile_count = prepared->tasks().size();
  if (tile_count == 0)
    throw std::runtime_error("paged attention has no prepared tiles");
  const auto tasks = prepared->tasks();
  // Match split-KV execution's partial-work/join/reduce structure. Bound each
  // root to consecutive existing tiles covering about256 tokens of one head,
  // the GPU split path's default work target. This is execution granularity,
  // not a context/admission limit; a caller's larger indivisible tile is kept.
  // Every tile retains its original summary slot and reduction order, so this
  // adds KV-axis parallelism without changing arithmetic or scratch capacity.
  const auto for_each_range = [tasks](auto visit) {
    constexpr std::size_t tokens_per_root = 256;
    for (std::size_t head_begin = 0; head_begin < tasks.size();) {
      const auto &first = tasks[head_begin];
      auto head_end = head_begin + 1;
      while (head_end < tasks.size() &&
             tasks[head_end].query_row == first.query_row &&
             tasks[head_end].query_head == first.query_head)
        ++head_end;
      const auto tiles = head_end - head_begin;
      const auto tokens = static_cast<std::size_t>(
          tasks[head_end - 1].logical_end - first.logical_begin);
      const auto partitions = std::min(tiles, 1 + (tokens - 1) / tokens_per_root);
      // Balance whole tiles across KV partitions, avoiding a tiny trailing
      // root after a nearly full partition. Neither tasks nor FP32 sums move.
      auto begin = head_begin;
      for (std::size_t part = 0; part < partitions; ++part) {
        const auto end = begin + tiles / partitions + (part < tiles % partitions);
        visit(begin, end);
        begin = end;
      }
      head_begin = head_end;
    }
  };
  std::size_t root_count = 0;
  for_each_range([&](std::size_t, std::size_t) { ++root_count; });

  // Keep the existing opt-in live timing event for every numerical root,
  // including split ranges. Disabled diagnostics read no clock or format text.
  const auto reduce_rows = [](const auto &prepared, const auto &trace) {
    CpuFloat32PagedCachedAttentionExecutor{}.reduce(*prepared);
    if (trace)
      trace->reduced_ns.store(execution_diagnostic_now_nanoseconds(),
                              std::memory_order_release);
  };
  const auto run_range = [prepared, trace, reduce_rows](
                             std::size_t first, std::size_t last, bool reduce) {
    if (trace && !trace->started_ns.load(std::memory_order_relaxed)) {
      std::uint64_t empty = 0;
      trace->started_ns.compare_exchange_strong(
          empty, execution_diagnostic_now_nanoseconds(),
          std::memory_order_release, std::memory_order_relaxed);
    }
    const bool diagnostic = execution_diagnostic_timing_enabled();
    const auto begin = diagnostic ? execution_diagnostic_now_nanoseconds() : 0;
    CpuFloat32PagedCachedAttentionExecutor{}.compute_task_range(
        *prepared, first, last);
    if (reduce)
      reduce_rows(prepared, trace);
    if (diagnostic)
      execution_diagnostic_trace(stderr,
                   "diagnostic_cpu_attention_task request=%llu layer=%d "
                   "tiles=%zu tile_begin=%zu tile_end=%zu reduction=%d "
                   "begin_ns=%llu end_ns=%llu\n",
                   static_cast<unsigned long long>(prepared->request().value),
                   prepared->layer(), last - first, first, last, int(reduce),
                   static_cast<unsigned long long>(begin),
                   static_cast<unsigned long long>(
                       execution_diagnostic_now_nanoseconds()));
  };

  CpuExecutionGroupPreparation group;
  if (root_count == 1) {
    // A sole KV partition has no parallel reduction dependency. Keeping its
    // summary and reduction in one Runnable avoids a second shared-runtime
    // scheduling transition without changing the arithmetic order.
    group.identity = identity;
    group.ready_capacity = 1;
    group.joins = {{1, std::nullopt}};
    group.runnables.push_back(
        {0, 0, true, [run_range, tile_count] { run_range(0, tile_count, true); }});
    auto execution_group = CpuExecutionGroup::prepare(std::move(group));
    auto publication = CpuPagedCachedAttentionPublication(
        execution_group.instance(), prepared);
    return CpuPagedCachedAttentionRunnableSubmission(std::move(execution_group),
                                                     std::move(publication),
                                                     tile_count, root_count);
  }
  group.identity = identity;
  group.ready_capacity = root_count + 1;
  group.joins = {{root_count, root_count}, {1, std::nullopt}};
  group.runnables.reserve(root_count + 1);
  std::size_t child = 0;
  for_each_range([&](std::size_t begin, std::size_t end) {
    group.runnables.push_back(
        {0, child++, true,
         [run_range, begin, end] { run_range(begin, end, false); }});
  });
  group.runnables.push_back({1, 0, false, [prepared, trace, reduce_rows] {
                               reduce_rows(prepared, trace);
                             }});
  auto execution_group = CpuExecutionGroup::prepare(std::move(group));
  auto publication =
      CpuPagedCachedAttentionPublication(execution_group.instance(), prepared);
  return CpuPagedCachedAttentionRunnableSubmission(std::move(execution_group),
                                                   std::move(publication),
                                                   tile_count, root_count);
}

CpuPagedCachedAttentionRunnableSubmission::
    CpuPagedCachedAttentionRunnableSubmission(
        CpuExecutionGroup group, CpuPagedCachedAttentionPublication publication,
        std::size_t tile_count, std::size_t root_count) noexcept
    : group_(std::move(group)), publication_(std::move(publication)),
      tile_count_(tile_count), root_count_(root_count) {}

CpuExecutionGroup &CpuPagedCachedAttentionRunnableSubmission::group() noexcept {
  return group_;
}

CpuPagedCachedAttentionPublication
CpuPagedCachedAttentionRunnableSubmission::take_publication() noexcept {
  return std::move(publication_);
}

std::size_t
CpuPagedCachedAttentionRunnableSubmission::tile_count() const noexcept {
  return tile_count_;
}

std::size_t
CpuPagedCachedAttentionRunnableSubmission::root_count() const noexcept {
  return root_count_;
}

} // namespace vulformer
