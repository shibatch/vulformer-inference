#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include "core/process_fatal.hpp"
#include "core/diagnostic_record.hpp"
#include "execution/diagnostic_timing/device_clock_sample.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <ctime>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace vulformer {

namespace {
std::uint64_t diagnostic_thread_id() noexcept {
#if defined(__linux__)
  return static_cast<std::uint64_t>(::syscall(SYS_gettid));
#else
  return 0;
#endif
}

std::optional<std::uint64_t> diagnostic_thread_cpu_nanoseconds() noexcept {
#if defined(CLOCK_THREAD_CPUTIME_ID)
  timespec value{};
  if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0)
    return static_cast<std::uint64_t>(value.tv_sec) * 1'000'000'000ULL +
           static_cast<std::uint64_t>(value.tv_nsec);
#endif
  return std::nullopt;
}

bool captures_host_phase(ExecutionDiagnosticStage stage) noexcept {
  switch (stage) {
  case ExecutionDiagnosticStage::VulkanDecodeColdProgramPreparation:
  case ExecutionDiagnosticStage::VulkanProgramRetirement:
  case ExecutionDiagnosticStage::VulkanProgramConstruction:
  case ExecutionDiagnosticStage::VulkanNextDecodeAttentionTaskPlanning:
  case ExecutionDiagnosticStage::VulkanColdMutexAcquisition:
  case ExecutionDiagnosticStage::VulkanColdEmbeddingSettlement:
  case ExecutionDiagnosticStage::VulkanColdPreparationLaneWait:
  case ExecutionDiagnosticStage::VulkanColdWaveAcquisition:
  case ExecutionDiagnosticStage::VulkanColdGraphAcquisition:
  case ExecutionDiagnosticStage::VulkanTraversalEntranceDeferred:
  case ExecutionDiagnosticStage::VulkanWholeTokenEntranceDeferred:
  case ExecutionDiagnosticStage::VulkanSerialGraphEntranceDeferred:
    return true;
  default:
    return false;
  }
}

bool captures_thread_cpu(ExecutionDiagnosticStage stage) noexcept {
  if (captures_host_phase(stage))
    return true;
  switch (stage) {
  case ExecutionDiagnosticStage::CpuProviderExecution:
  case ExecutionDiagnosticStage::CpuProviderCompletion:
  case ExecutionDiagnosticStage::CpuNumericalRunnableExecution:
  case ExecutionDiagnosticStage::CpuRegisteredCallbackExecution:
  case ExecutionDiagnosticStage::CpuPagedAttentionCompute:
  case ExecutionDiagnosticStage::CpuPagedAttentionReduction:
  case ExecutionDiagnosticStage::KvPlacementReview:
  case ExecutionDiagnosticStage::KvPlacementInventory:
  case ExecutionDiagnosticStage::KvPlacementLayoutForecast:
  case ExecutionDiagnosticStage::KvLayoutSourceValidation:
  case ExecutionDiagnosticStage::KvLayoutPacking:
  case ExecutionDiagnosticStage::KvMaintenancePreview:
  case ExecutionDiagnosticStage::VulkanColdCompositionSubmission:
  case ExecutionDiagnosticStage::VulkanDecodeMemberAssembly:
  case ExecutionDiagnosticStage::VulkanDecodeGemmAssembly:
  case ExecutionDiagnosticStage::VulkanDecodeAttentionAssembly:
  case ExecutionDiagnosticStage::VulkanEvaluationAssemblySubmission:
  case ExecutionDiagnosticStage::DiagnosticSnapshotProjection:
  case ExecutionDiagnosticStage::DiagnosticSnapshotLockedAggregation:
    return true;
  default:
    return false;
  }
}

// Shared by the service facade and providers; no second logging authority.
std::atomic<std::uint32_t> execution_log_level{0};
std::atomic<std::uint64_t> startup_diagnostic_scopes{0};
std::atomic<bool> execution_detail_logging{true};
std::atomic<bool> kv_trace_enabled{false};
std::atomic<bool> command_trace_enabled{false};
std::atomic<bool> chunk_trace_enabled{false};
}

void set_execution_diagnostic_log_level(std::uint32_t level) noexcept {
  execution_log_level.store(level, std::memory_order_release);
}

bool execution_diagnostic_warnings_enabled() noexcept {
  return execution_log_level.load(std::memory_order_acquire) >= 1;
}

ExecutionStartupDiagnosticScope::ExecutionStartupDiagnosticScope() noexcept
    : active_(execution_log_level.load(std::memory_order_acquire) >= 3) {
  if (active_)
    startup_diagnostic_scopes.fetch_add(1, std::memory_order_acq_rel);
}

ExecutionStartupDiagnosticScope::~ExecutionStartupDiagnosticScope() { finish(); }

void ExecutionStartupDiagnosticScope::finish() noexcept {
  if (active_) {
    active_ = false;
    startup_diagnostic_scopes.fetch_sub(1, std::memory_order_acq_rel);
  }
}

bool execution_diagnostic_startup_logging_enabled() noexcept {
  return execution_log_level.load(std::memory_order_acquire) >= 3 &&
         startup_diagnostic_scopes.load(std::memory_order_acquire) != 0;
}

void execution_startup_diagnostic(
    const char *component, const char *phase, const char *state, int device,
    std::uint64_t runtime, std::uint64_t bytes, std::optional<int> result,
    std::uint64_t elapsed_ns) noexcept {
  if (!execution_diagnostic_startup_logging_enabled())
    return;
  if (result)
    emit_diagnostic_printf(
        "STARTUP component=%s phase=%s state=%s device=%d runtime=%llu "
        "bytes=%llu result=%d elapsed_ns=%llu\n", component, phase, state,
        device, static_cast<unsigned long long>(runtime),
        static_cast<unsigned long long>(bytes), *result,
        static_cast<unsigned long long>(elapsed_ns));
  else
    emit_diagnostic_printf(
        "STARTUP component=%s phase=%s state=%s device=%d runtime=%llu "
        "bytes=%llu elapsed_ns=%llu\n", component, phase, state, device,
        static_cast<unsigned long long>(runtime),
        static_cast<unsigned long long>(bytes),
        static_cast<unsigned long long>(elapsed_ns));
}

void set_execution_diagnostic_kv_trace_enabled(bool enabled) noexcept {
  kv_trace_enabled.store(enabled, std::memory_order_release);
}

bool execution_diagnostic_kv_trace_enabled() noexcept {
  return kv_trace_enabled.load(std::memory_order_acquire);
}

void set_execution_diagnostic_chunk_trace_enabled(bool enabled) noexcept {
  chunk_trace_enabled.store(enabled, std::memory_order_release);
}

bool execution_diagnostic_chunk_trace_enabled() noexcept {
  return chunk_trace_enabled.load(std::memory_order_acquire);
}

void set_execution_diagnostic_command_trace_enabled(bool enabled) noexcept {
  command_trace_enabled.store(enabled, std::memory_order_release);
}

bool execution_diagnostic_command_trace_enabled() noexcept {
  return command_trace_enabled.load(std::memory_order_acquire);
}

void set_execution_diagnostic_logging_enabled(bool enabled) noexcept {
  set_execution_diagnostic_log_level(enabled ? 2 : 0);
}

bool execution_diagnostic_logging_enabled() noexcept {
  return execution_log_level.load(std::memory_order_acquire) >= 2;
}

void set_execution_diagnostic_detail_logging_enabled(bool enabled) noexcept {
  execution_detail_logging.store(enabled, std::memory_order_relaxed);
}

bool execution_diagnostic_detail_logging_enabled() noexcept {
  return execution_detail_logging.load(std::memory_order_relaxed);
}

void execution_diagnostic_trace(std::FILE *stream, const char *format, ...) noexcept {
  if (!execution_diagnostic_detail_logging_enabled())
    return;
  va_list arguments;
  va_start(arguments, format);
  std::vfprintf(stream, format, arguments);
  va_end(arguments);
}

void RuntimeDiagnosticLog::append(std::string_view emitted) noexcept {
  try {
    auto record = std::make_shared<Record>();
    record->timestamp = std::chrono::system_clock::now();
    record->truncated = emitted.size() > record_bytes;
    record->text.assign(emitted.substr(0, record_bytes));
    std::shared_ptr<const Record> retired;
    {
      // O(1) pointer swap. A contended diagnostic ring never stalls a
      // producer; allocation and retired record destruction are outside.
      std::unique_lock lock(mutex_, std::try_to_lock);
      if (lock.owns_lock() &&
          last_sequence_ != std::numeric_limits<std::uint64_t>::max()) {
        record->sequence = ++last_sequence_;
        retired = std::move(record);
        retired.swap(records_[(last_sequence_ - 1) % record_capacity]);
        return;
      }
    }
  } catch (...) {
    // Mirroring a log record is optional even under allocation pressure.
  }
  auto dropped = dropped_.load(std::memory_order_relaxed);
  while (dropped != std::numeric_limits<std::uint64_t>::max() &&
         !dropped_.compare_exchange_weak(dropped, dropped + 1,
                                         std::memory_order_relaxed)) {}
}

std::optional<RuntimeDiagnosticLog::Snapshot>
RuntimeDiagnosticLog::try_snapshot() const {
  Snapshot result;
  result.records.reserve(record_capacity);
  // O(record capacity) immutable pointer copies. No text copy or I/O.
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock())
    return std::nullopt;
  const auto retained = std::min<std::uint64_t>(last_sequence_, record_capacity);
  result.overwritten = last_sequence_ - retained;
  result.dropped = dropped_.load(std::memory_order_relaxed);
  for (std::uint64_t i = 0; i < retained; ++i)
    result.records.push_back(records_[(result.overwritten + i) % record_capacity]);
  return result;
}

class ExecutionDiagnosticCaptureGuard {
public:
  explicit ExecutionDiagnosticCaptureGuard(
      ExecutionDiagnosticTimingOwner &owner,
      std::uint64_t expected_capture_epoch = 0) noexcept
      : owner_(owner.try_begin_record(expected_capture_epoch) ? &owner
                                                              : nullptr) {}
  ~ExecutionDiagnosticCaptureGuard() {
    if (owner_)
      owner_->finish_record();
  }
  explicit operator bool() const noexcept { return owner_ != nullptr; }

private:
  ExecutionDiagnosticTimingOwner *owner_ = nullptr;
};

namespace {

std::atomic<ExecutionDiagnosticTimingOwner *> active_owner = nullptr;
std::atomic<ExecutionDiagnosticTimingOwner *> active_queue_owner = nullptr;
thread_local ExecutionDiagnosticPipelineState active_pipeline_state;
thread_local const std::atomic<std::uint64_t> *active_backend_lock_waiters =
    nullptr;
thread_local const std::atomic<std::uint64_t> *active_submitted_gpu_cohorts =
    nullptr;

constexpr std::size_t index_of(ExecutionDiagnosticStage stage) noexcept {
  return static_cast<std::size_t>(stage);
}

[[noreturn]] void timing_overflow(
    const SourceLocation location = SourceLocation::current()) noexcept {
  process_fatal_invariant("execution diagnostic timing accumulation overflow",
                          location);
}

void checked_atomic_add(std::atomic<std::uint64_t> &destination,
                        std::uint64_t value) noexcept {
  auto current = destination.load(std::memory_order_relaxed);
  for (;;) {
    if (value > std::numeric_limits<std::uint64_t>::max() - current)
      timing_overflow();
    if (destination.compare_exchange_weak(current, current + value,
                                          std::memory_order_relaxed,
                                          std::memory_order_relaxed))
      return;
  }
}

void checked_add(std::uint64_t &destination, std::uint64_t value) noexcept {
  if (value > std::numeric_limits<std::uint64_t>::max() - destination)
    timing_overflow();
  destination += value;
}

struct DiagnosticCohortKey {
  std::uint64_t bridge_bank = 0;
  std::uint64_t bridge_generation = 0;

  friend bool operator==(const DiagnosticCohortKey &,
                         const DiagnosticCohortKey &) = default;
};

struct DiagnosticCohortInterval {
  DiagnosticCohortKey key;
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
};

struct DiagnosticStateEvent {
  std::uint64_t host_nanoseconds = 0;
  std::int64_t outstanding_delta = 0;
  std::int64_t cohort_delta = 0;
  std::int64_t recorded_delta = 0;
};

struct DiagnosticStateInterval {
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
  std::uint64_t outstanding = 0;
  std::uint64_t cohorts = 0;
  std::uint64_t recorded = 0;
};

struct QueueGapTemporalAssessment {
  std::uint64_t outstanding_submission_nanoseconds = 0;
  std::uint64_t at_least_two_outstanding_submissions_nanoseconds = 0;
  std::uint64_t no_outstanding_recorded_independent_cohort_nanoseconds = 0;
  std::uint64_t no_outstanding_unrecorded_independent_cohort_nanoseconds = 0;
  std::uint64_t no_outstanding_no_independent_cohort_nanoseconds = 0;
  std::uint64_t unclassified_nanoseconds = 0;
};

struct QueueGapSubmissionAssessment {
  ExecutionDiagnosticSubmissionGapRelation relation =
      ExecutionDiagnosticSubmissionGapRelation::Unmatched;
  std::uint64_t gap_begin_host_nanoseconds = 0;
  std::uint64_t gap_end_host_nanoseconds = 0;
  std::uint64_t before_submit_call_nanoseconds = 0;
  std::uint64_t submit_call_overlap_nanoseconds = 0;
  std::uint64_t after_submit_return_nanoseconds = 0;
  std::uint64_t submit_to_next_start_lower_nanoseconds = 0;
  std::uint64_t submit_to_next_start_upper_nanoseconds = 0;
  std::uint64_t uncertainty_nanoseconds = 0;
  std::uint64_t calibration_residual_nanoseconds = 0;
};

std::uint64_t ticks_to_nanoseconds(std::uint64_t ticks, double period) noexcept;
std::uint64_t tick_delta(std::uint64_t begin, std::uint64_t end,
                         std::uint64_t mask) noexcept;
std::uint64_t
calibrated_host_time(const ExecutionDiagnosticDeviceInterval &interval,
                     std::uint64_t device_tick) noexcept;

DiagnosticCohortKey
cohort_key(const ExecutionDiagnosticPipelineState &state) noexcept {
  return {state.representative_bridge_bank,
          state.representative_bridge_generation};
}

bool valid_cohort_key(DiagnosticCohortKey key) noexcept {
  return key.bridge_generation != 0;
}

std::uint64_t earliest_nonzero(std::initializer_list<std::uint64_t> values) {
  std::uint64_t result = 0;
  for (const auto value : values)
    if (value && (!result || value < result))
      result = value;
  return result;
}

void append_state_events(std::vector<DiagnosticStateEvent> &events,
                         std::uint64_t begin, std::uint64_t end,
                         std::int64_t DiagnosticStateEvent::*field) {
  if (!begin || !end)
    return;
  if (end < begin)
    timing_overflow();
  if (begin == end)
    return;
  DiagnosticStateEvent opening;
  opening.host_nanoseconds = begin;
  opening.*field = 1;
  events.push_back(opening);
  DiagnosticStateEvent closing;
  closing.host_nanoseconds = end;
  closing.*field = -1;
  events.push_back(closing);
}

std::uint64_t apply_state_delta(std::uint64_t value, std::int64_t delta) {
  if (delta < 0) {
    const auto magnitude = static_cast<std::uint64_t>(-delta);
    if (magnitude > value)
      timing_overflow();
    return value - magnitude;
  }
  const auto magnitude = static_cast<std::uint64_t>(delta);
  if (magnitude > std::numeric_limits<std::uint64_t>::max() - value)
    timing_overflow();
  return value + magnitude;
}

struct DiagnosticSubmissionObservation {
  std::uint64_t sequence = 0;
  DiagnosticCohortKey cohort;
  std::uint64_t ready = 0;
  std::uint64_t submit_begin = 0;
  std::uint64_t submit_end = 0;
  std::uint64_t device_completion = 0;
};

struct DiagnosticTemporalState {
  std::vector<DiagnosticStateInterval> intervals;
  std::vector<DiagnosticCohortInterval> cohorts;
  std::vector<DiagnosticCohortInterval> recorded;
};

// Reconstructs host-clock state intervals from completed operation records.
// This is post-capture analysis only and cannot affect live scheduling.
template <class Iterator>
DiagnosticTemporalState build_diagnostic_temporal_state(Iterator begin,
                                                        Iterator end) {
  DiagnosticTemporalState result;
  std::vector<DiagnosticSubmissionObservation> submissions;
  std::vector<DiagnosticCohortInterval> cohort_observations;
  const auto count = static_cast<std::size_t>(end - begin);
  submissions.reserve(count);
  cohort_observations.reserve(count);
  for (auto current = begin; current != end; ++current) {
    const auto key = cohort_key(current->submission_pipeline);
    if (current->queue_submission_sequence) {
      std::uint64_t device_completion = 0;
      if (current->calibration_host_nanoseconds &&
          current->calibration_submission_sequence) {
        const auto completion_tick =
            (current->start_tick + current->elapsed_ticks) & current->tick_mask;
        device_completion = calibrated_host_time(*current, completion_tick);
      }
      submissions.push_back(
          {current->queue_submission_sequence, key,
           current->submission_pipeline.cohort_recorded_host_nanoseconds,
           current->queue_submit_begin_host_nanoseconds,
           current->queue_submit_end_host_nanoseconds, device_completion});
    }
    if (valid_cohort_key(key)) {
      const auto cohort_begin = earliest_nonzero(
          {current->submission_pipeline
               .complete_cohort_eligible_host_nanoseconds,
           current->submission_pipeline.cohort_slot_ready_host_nanoseconds,
           current->submission_pipeline.cohort_backend_entry_host_nanoseconds});
      if (cohort_begin && current->completion_observed_host_nanoseconds)
        cohort_observations.push_back(
            {key, cohort_begin, current->completion_observed_host_nanoseconds});
    }
  }

  std::sort(submissions.begin(), submissions.end(),
            [](const auto &left, const auto &right) {
              return std::tie(left.sequence, left.cohort.bridge_bank,
                              left.cohort.bridge_generation) <
                     std::tie(right.sequence, right.cohort.bridge_bank,
                              right.cohort.bridge_generation);
            });
  std::vector<DiagnosticStateEvent> events;
  events.reserve(submissions.size() * 4 + cohort_observations.size() * 2);
  for (auto current = submissions.begin(); current != submissions.end();) {
    const auto sequence = current->sequence;
    const auto sequence_end = std::find_if(
        std::next(current), submissions.end(),
        [&](const auto &value) { return value.sequence != sequence; });
    std::uint64_t submit_end = 0;
    std::uint64_t device_completion = 0;
    for (auto value = current; value != sequence_end; ++value) {
      if (value->submit_end)
        submit_end = submit_end ? std::min(submit_end, value->submit_end)
                                : value->submit_end;
      device_completion = std::max(device_completion, value->device_completion);
    }
    // Cross-clock calibration uncertainty can place the mapped device end at
    // or before the observed queue-submit return. Such a submission has no
    // positively established outstanding interval; keep it out of this bin.
    if (device_completion > submit_end)
      append_state_events(events, submit_end, device_completion,
                          &DiagnosticStateEvent::outstanding_delta);

    for (auto cohort = current; cohort != sequence_end;) {
      const auto key = cohort->cohort;
      const auto cohort_end =
          std::find_if(std::next(cohort), sequence_end,
                       [&](const auto &value) { return value.cohort != key; });
      if (valid_cohort_key(key)) {
        std::uint64_t ready = 0;
        std::uint64_t submit_begin = 0;
        for (auto value = cohort; value != cohort_end; ++value) {
          ready = std::max(ready, value->ready);
          if (value->submit_begin)
            submit_begin = submit_begin
                               ? std::min(submit_begin, value->submit_begin)
                               : value->submit_begin;
        }
        if (ready && submit_begin && ready <= submit_begin) {
          result.recorded.push_back({key, ready, submit_begin});
          append_state_events(events, ready, submit_begin,
                              &DiagnosticStateEvent::recorded_delta);
        }
      }
      cohort = cohort_end;
    }
    current = sequence_end;
  }

  std::sort(cohort_observations.begin(), cohort_observations.end(),
            [](const auto &left, const auto &right) {
              return std::tie(left.key.bridge_bank, left.key.bridge_generation,
                              left.begin,
                              left.end) < std::tie(right.key.bridge_bank,
                                                   right.key.bridge_generation,
                                                   right.begin, right.end);
            });
  for (auto current = cohort_observations.begin();
       current != cohort_observations.end();) {
    const auto key = current->key;
    const auto group_end =
        std::find_if(std::next(current), cohort_observations.end(),
                     [&](const auto &value) { return value.key != key; });
    DiagnosticCohortInterval cohort{key, current->begin, current->end};
    for (auto value = std::next(current); value != group_end; ++value) {
      cohort.begin = std::min(cohort.begin, value->begin);
      cohort.end = std::max(cohort.end, value->end);
    }
    result.cohorts.push_back(cohort);
    append_state_events(events, cohort.begin, cohort.end,
                        &DiagnosticStateEvent::cohort_delta);
    current = group_end;
  }

  std::sort(result.recorded.begin(), result.recorded.end(),
            [](const auto &left, const auto &right) {
              return std::tie(left.key.bridge_bank, left.key.bridge_generation,
                              left.begin,
                              left.end) < std::tie(right.key.bridge_bank,
                                                   right.key.bridge_generation,
                                                   right.begin, right.end);
            });

  std::sort(events.begin(), events.end(),
            [](const auto &left, const auto &right) {
              return left.host_nanoseconds < right.host_nanoseconds;
            });
  std::uint64_t outstanding = 0;
  std::uint64_t cohorts = 0;
  std::uint64_t recorded = 0;
  for (auto current = events.begin(); current != events.end();) {
    const auto at = current->host_nanoseconds;
    auto after = current;
    std::int64_t outstanding_delta = 0;
    std::int64_t cohort_delta = 0;
    std::int64_t recorded_delta = 0;
    for (; after != events.end() && after->host_nanoseconds == at; ++after) {
      outstanding_delta += after->outstanding_delta;
      cohort_delta += after->cohort_delta;
      recorded_delta += after->recorded_delta;
    }
    // Apply simultaneous openings and closings atomically. Their sort order is
    // deliberately unspecified and must not create a transient underflow.
    outstanding = apply_state_delta(outstanding, outstanding_delta);
    cohorts = apply_state_delta(cohorts, cohort_delta);
    recorded = apply_state_delta(recorded, recorded_delta);
    if (after != events.end() && after->host_nanoseconds > at)
      result.intervals.push_back(
          {at, after->host_nanoseconds, outstanding, cohorts, recorded});
    current = after;
  }
  if (outstanding || cohorts || recorded)
    timing_overflow();
  return result;
}

bool cohort_active_at(const std::vector<DiagnosticCohortInterval> &intervals,
                      DiagnosticCohortKey key, std::uint64_t at) noexcept {
  if (!valid_cohort_key(key))
    return false;
  const auto first = std::lower_bound(
      intervals.begin(), intervals.end(), key,
      [](const auto &value, const auto &wanted) {
        return std::tie(value.key.bridge_bank, value.key.bridge_generation) <
               std::tie(wanted.bridge_bank, wanted.bridge_generation);
      });
  for (auto current = first; current != intervals.end() && current->key == key;
       ++current)
    if (current->begin <= at && at < current->end)
      return true;
  return false;
}

std::uint64_t
distinct_excluded_active(const std::vector<DiagnosticCohortInterval> &intervals,
                         DiagnosticCohortKey first, DiagnosticCohortKey second,
                         std::uint64_t at) noexcept {
  std::uint64_t result = cohort_active_at(intervals, first, at) ? 1 : 0;
  if (second != first && cohort_active_at(intervals, second, at))
    ++result;
  return result;
}

// Intersects one calibrated device gap with reconstructed host state instead
// of assigning the state sampled at the gap endpoint to the whole duration.
QueueGapTemporalAssessment assess_queue_gap_temporal_state(
    const DiagnosticTemporalState &state,
    const ExecutionDiagnosticDeviceInterval &previous,
    const ExecutionDiagnosticDeviceInterval &next,
    const QueueGapSubmissionAssessment &submission,
    std::uint64_t gap_nanoseconds) noexcept {
  QueueGapTemporalAssessment result;
  if (!submission.gap_begin_host_nanoseconds ||
      submission.gap_end_host_nanoseconds <=
          submission.gap_begin_host_nanoseconds) {
    result.unclassified_nanoseconds = gap_nanoseconds;
    return result;
  }
  const auto excluded_first = cohort_key(previous.completion_pipeline);
  const auto excluded_second = cohort_key(next.submission_pipeline);
  auto cursor = submission.gap_begin_host_nanoseconds;
  const auto finish = submission.gap_end_host_nanoseconds;
  const auto first_interval = std::partition_point(
      state.intervals.begin(), state.intervals.end(),
      [&](const auto &interval) { return interval.end <= cursor; });
  for (auto current = first_interval; current != state.intervals.end();
       ++current) {
    const auto &interval = *current;
    if (interval.end <= cursor)
      continue;
    if (interval.begin >= finish)
      break;
    if (cursor < interval.begin) {
      checked_add(result.no_outstanding_no_independent_cohort_nanoseconds,
                  std::min(finish, interval.begin) - cursor);
      cursor = std::min(finish, interval.begin);
    }
    if (cursor == finish)
      break;
    const auto begin = std::max(cursor, interval.begin);
    const auto end = std::min(finish, interval.end);
    if (end <= begin)
      continue;
    const auto duration = end - begin;
    if (interval.outstanding) {
      checked_add(result.outstanding_submission_nanoseconds, duration);
      if (interval.outstanding >= 2)
        checked_add(result.at_least_two_outstanding_submissions_nanoseconds,
                    duration);
    } else {
      const auto excluded_cohorts = distinct_excluded_active(
          state.cohorts, excluded_first, excluded_second, begin);
      if (interval.cohorts > excluded_cohorts) {
        const auto excluded_recorded = distinct_excluded_active(
            state.recorded, excluded_first, excluded_second, begin);
        if (interval.recorded > excluded_recorded)
          checked_add(
              result.no_outstanding_recorded_independent_cohort_nanoseconds,
              duration);
        else
          checked_add(
              result.no_outstanding_unrecorded_independent_cohort_nanoseconds,
              duration);
      } else {
        checked_add(result.no_outstanding_no_independent_cohort_nanoseconds,
                    duration);
      }
    }
    cursor = end;
  }
  if (cursor < finish)
    checked_add(result.no_outstanding_no_independent_cohort_nanoseconds,
                finish - cursor);
  std::uint64_t classified = 0;
  checked_add(classified, result.outstanding_submission_nanoseconds);
  checked_add(classified,
              result.no_outstanding_recorded_independent_cohort_nanoseconds);
  checked_add(classified,
              result.no_outstanding_unrecorded_independent_cohort_nanoseconds);
  checked_add(classified,
              result.no_outstanding_no_independent_cohort_nanoseconds);
  if (classified != gap_nanoseconds) {
    result = {};
    result.unclassified_nanoseconds = gap_nanoseconds;
  }
  return result;
}

std::uint64_t ticks_to_nanoseconds(std::uint64_t ticks,
                                   double period) noexcept {
  if (!std::isfinite(period) || period <= 0.0)
    timing_overflow();
  const auto value = static_cast<long double>(ticks) * period;
  if (value < 0.0L || value > static_cast<long double>(
                                  std::numeric_limits<std::uint64_t>::max()))
    timing_overflow();
  return static_cast<std::uint64_t>(value);
}

// Convert one complete circular device-clock cycle to a conservative integral
// host-duration boundary without making a multi-wrap reconstruction claim.
std::uint64_t timestamp_modulus_nanoseconds(std::uint64_t mask,
                                            double period) noexcept {
  if (mask == 0 || !std::isfinite(period) || period <= 0.0)
    timing_overflow();
  const auto ticks = static_cast<long double>(mask) + 1.0L;
  const auto value = ticks * static_cast<long double>(period);
  if (value >=
      static_cast<long double>(std::numeric_limits<std::uint64_t>::max()))
    return std::numeric_limits<std::uint64_t>::max();
  const auto rounded = std::ceil(value);
  if (rounded <= 0.0L)
    timing_overflow();
  return static_cast<std::uint64_t>(rounded);
}

std::uint64_t tick_delta(std::uint64_t begin, std::uint64_t end,
                         std::uint64_t mask) noexcept {
  if (mask == 0)
    timing_overflow();
  return (end - begin) & mask;
}

std::vector<ExecutionDiagnosticInterval>
merge_intervals(std::vector<ExecutionDiagnosticInterval> values) {
  std::sort(values.begin(), values.end(),
            [](const auto &left, const auto &right) {
              return std::tie(left.begin, left.end) <
                     std::tie(right.begin, right.end);
            });
  std::vector<ExecutionDiagnosticInterval> merged;
  merged.reserve(values.size());
  for (const auto &value : values) {
    if (value.end < value.begin)
      timing_overflow();
    if (merged.empty() || value.begin > merged.back().end)
      merged.push_back(value);
    else
      merged.back().end = std::max(merged.back().end, value.end);
  }
  return merged;
}

std::uint64_t interval_intersection_nanoseconds(
    const std::vector<ExecutionDiagnosticInterval> &left,
    const std::vector<ExecutionDiagnosticInterval> &right) noexcept {
  std::uint64_t result = 0;
  std::size_t left_index = 0;
  std::size_t right_index = 0;
  while (left_index != left.size() && right_index != right.size()) {
    const auto begin =
        std::max(left[left_index].begin, right[right_index].begin);
    const auto end = std::min(left[left_index].end, right[right_index].end);
    if (end > begin)
      checked_add(result, end - begin);
    if (left[left_index].end < right[right_index].end)
      ++left_index;
    else
      ++right_index;
  }
  return result;
}

// A later covering completion may be observed before an earlier waiter wakes.
// Index that earliest prefix proof once. Both queue totals and program-gap
// correlation use this same rule; no calibrated device clock is required.
class QueueCompletionObservations {
public:
  explicit QueueCompletionObservations(
      std::span<const ExecutionDiagnosticQueueCompletionEvent> completed)
      : completed_(completed), earliest_(completed.size() + 1) {
    for (auto index = completed.size(); index != 0; --index) {
      const auto observed = completed[index - 1].observed_host_nanoseconds;
      const auto later = earliest_[index];
      earliest_[index - 1] = later ? std::min(observed, later) : observed;
    }
  }
  std::uint64_t covering(std::uint64_t sequence) const {
    const auto found =
        std::lower_bound(completed_.begin(), completed_.end(), sequence,
                         [](const auto &event, auto value) {
                           return event.covering_sequence < value;
                         });
    return earliest_[static_cast<std::size_t>(found - completed_.begin())];
  }
  std::optional<ExecutionDiagnosticInterval>
  empty_between(const ExecutionDiagnosticQueueSubmissionEvent &previous,
                const ExecutionDiagnosticQueueSubmissionEvent &next) const {
    if (next.sequence != previous.sequence + 1)
      return std::nullopt;
    const auto observed = covering(previous.sequence);
    if (!observed)
      return std::nullopt;
    const auto begin = std::max(observed, previous.submit_end_host_nanoseconds);
    if (next.submit_begin_host_nanoseconds <= begin)
      return std::nullopt;
    return ExecutionDiagnosticInterval{begin,
                                       next.submit_begin_host_nanoseconds};
  }

private:
  std::span<const ExecutionDiagnosticQueueCompletionEvent> completed_;
  std::vector<std::uint64_t> earliest_;
};

// A merged interval prefix answers each rebuild intersection in O(log Q),
// rather than rescanning Q queue gaps for every program. Snapshot-only scratch.
class IntervalDurationIndex {
public:
  explicit IntervalDurationIndex(
      std::vector<ExecutionDiagnosticInterval> intervals)
      : intervals_(merge_intervals(std::move(intervals))),
        prefix_(intervals_.size() + 1) {
    for (std::size_t i = 0; i < intervals_.size(); ++i) {
      prefix_[i + 1] = prefix_[i];
      checked_add(prefix_[i + 1], intervals_[i].end - intervals_[i].begin);
    }
  }
  std::uint64_t overlap(std::uint64_t begin, std::uint64_t end) const {
    return through(end) - through(begin);
  }

private:
  std::uint64_t through(std::uint64_t time) const {
    const auto found =
        std::upper_bound(intervals_.begin(), intervals_.end(), time,
                         [](auto value, const auto &interval) {
                           return value < interval.begin;
                         });
    if (found == intervals_.begin())
      return 0;
    const auto i = static_cast<std::size_t>(found - intervals_.begin() - 1);
    return prefix_[i] + std::min(time, intervals_[i].end) - intervals_[i].begin;
  }
  std::vector<ExecutionDiagnosticInterval> intervals_;
  std::vector<std::uint64_t> prefix_;
};

// Join bounded lifecycle facts by stable physical program identity. A missing
// build/retirement remains missing; an unfinished rebuild is not a zero-time
// success. Counter serials let the existing reporter emit only changed rows.
std::vector<ExecutionDiagnosticProgramSnapshot> collect_program_observations(
    std::span<const ExecutionDiagnosticHostPhaseInterval> phases) {
  std::map<std::pair<std::uint64_t, std::uint64_t>,
           ExecutionDiagnosticProgramSnapshot>
      joined;
  for (std::size_t i = 0; i < phases.size(); ++i) {
    const auto &phase = phases[i];
    if (!phase.program.program)
      continue;
    const auto &metadata = phase.program;
    auto &program = joined[{metadata.runtime, metadata.program}];
    program.last_record = i + 1;
    if (!program.identity.program)
      program.identity = metadata;
    if (phase.stage == ExecutionDiagnosticStage::VulkanProgramRetirement) {
      program.retirement = metadata;
      program.retired_host_nanoseconds = phase.begin;
    } else {
      program.identity = metadata;
      program.build_begin = phase.begin;
      if (!metadata.build_in_progress) {
        program.build_end = phase.end;
        program.build_cpu_available = phase.cpu_time_available;
        program.build_cpu_nanoseconds = phase.cpu_nanoseconds;
      }
    }
  }
  std::vector<ExecutionDiagnosticProgramSnapshot> result;
  result.reserve(joined.size());
  for (auto &[key, value] : joined)
    result.push_back(std::move(value));
  return result;
}

// Correlate every runtime once, including a queue with no individual kernel
// intervals. Only closed, consecutively recorded submission gaps qualify;
// missing completions and capture loss cannot masquerade as measured zero.
void correlate_program_queue_gaps(
    std::span<ExecutionDiagnosticProgramSnapshot> programs,
    std::span<const ExecutionDiagnosticQueueSubmissionEvent> submissions,
    std::span<const ExecutionDiagnosticQueueCompletionEvent> completions) {
  for (auto first = programs.begin(); first != programs.end();) {
    const auto runtime = first->identity.runtime;
    const auto last =
        std::find_if(first, programs.end(), [&](const auto &program) {
          return program.identity.runtime != runtime;
        });
    std::vector<ExecutionDiagnosticQueueSubmissionEvent> submitted;
    std::vector<ExecutionDiagnosticQueueCompletionEvent> completed;
    for (const auto &event : submissions)
      if (event.runtime_identity == runtime)
        submitted.push_back(event);
    for (const auto &event : completions)
      if (event.runtime_identity == runtime)
        completed.push_back(event);
    std::sort(
        submitted.begin(), submitted.end(),
        [](const auto &a, const auto &b) { return a.sequence < b.sequence; });
    std::sort(completed.begin(), completed.end(),
              [](const auto &a, const auto &b) {
                return a.covering_sequence < b.covering_sequence;
              });
    const QueueCompletionObservations observations(completed);
    std::vector<ExecutionDiagnosticInterval> gaps;
    std::uint64_t pairs = 0, missing = 0;
    for (std::size_t i = 1; i < submitted.size(); ++i) {
      if (submitted[i].sequence != submitted[i - 1].sequence + 1)
        continue;
      ++pairs;
      if (!observations.covering(submitted[i - 1].sequence))
        ++missing;
      if (const auto gap =
              observations.empty_between(submitted[i - 1], submitted[i]))
        gaps.push_back(*gap);
    }
    const IntervalDurationIndex confirmed(std::move(gaps));
    for (auto current = first; current != last; ++current) {
      current->consecutive_queue_pairs = pairs;
      current->queue_pairs_without_completion = missing;
      if (current->build_end)
        current->confirmed_empty_during_build_nanoseconds =
            confirmed.overlap(current->build_begin, current->build_end);
    }
    first = last;
  }
}

std::uint64_t nearest_rank(std::span<const std::uint64_t> sorted,
                           std::size_t percentile) noexcept {
  if (sorted.empty() || percentile == 0 || percentile > 100)
    timing_overflow();
  const auto rank = (percentile * sorted.size() + 99) / 100;
  return sorted[rank - 1];
}

std::optional<ExecutionDiagnosticTransferDirection>
transfer_direction(VulkanDeviceOperationKind kind) noexcept {
  switch (kind) {
  case VulkanDeviceOperationKind::HostToDeviceCopy:
    return ExecutionDiagnosticTransferDirection::HostToDevice;
  case VulkanDeviceOperationKind::DeviceToHostCopy:
    return ExecutionDiagnosticTransferDirection::DeviceToHost;
  case VulkanDeviceOperationKind::DeviceToDeviceCopy:
    return ExecutionDiagnosticTransferDirection::DeviceToDevice;
  case VulkanDeviceOperationKind::ComputeDispatch:
    return std::nullopt;
  }
  return std::nullopt;
}

// Map a device tick through the calibration retained by its queue submission.
// Captures longer than one timestamp cycle remain rejected by the timeline.
std::uint64_t
calibrated_host_time(const ExecutionDiagnosticDeviceInterval &interval,
                     std::uint64_t device_tick) noexcept {
  const auto delta =
      tick_delta(interval.calibration_device_tick,
                 device_tick & interval.tick_mask, interval.tick_mask);
  const auto nanoseconds =
      ticks_to_nanoseconds(delta, interval.timestamp_period);
  if (nanoseconds > std::numeric_limits<std::uint64_t>::max() -
                        interval.calibration_host_nanoseconds)
    timing_overflow();
  return interval.calibration_host_nanoseconds + nanoseconds;
}

QueueGapSubmissionAssessment
assess_queue_gap_submission(const ExecutionDiagnosticDeviceInterval &previous,
                            const ExecutionDiagnosticDeviceInterval &next,
                            std::uint64_t gap_nanoseconds) noexcept {
  QueueGapSubmissionAssessment result;
  if (!previous.queue_submission_sequence || !next.queue_submission_sequence ||
      !next.queue_submit_begin_host_nanoseconds ||
      !next.queue_submit_end_host_nanoseconds ||
      next.queue_submit_end_host_nanoseconds <
          next.queue_submit_begin_host_nanoseconds)
    return result;
  const bool same_submission =
      previous.queue_submission_sequence == next.queue_submission_sequence;
  const bool calibrated = previous.calibration_host_nanoseconds != 0 &&
                          next.calibration_host_nanoseconds != 0 &&
                          previous.calibration_submission_sequence != 0 &&
                          next.calibration_submission_sequence != 0;
  if (!calibrated)
    return result;
  const auto previous_finish =
      (previous.start_tick + previous.elapsed_ticks) & previous.tick_mask;
  result.gap_begin_host_nanoseconds =
      calibrated_host_time(previous, previous_finish);
  if (gap_nanoseconds > std::numeric_limits<std::uint64_t>::max() -
                            result.gap_begin_host_nanoseconds)
    timing_overflow();
  result.gap_end_host_nanoseconds =
      result.gap_begin_host_nanoseconds + gap_nanoseconds;
  const auto next_start_host = calibrated_host_time(next, next.start_tick);
  if (next_start_host >= result.gap_begin_host_nanoseconds) {
    const auto mapped_gap = next_start_host - result.gap_begin_host_nanoseconds;
    result.calibration_residual_nanoseconds =
        mapped_gap >= gap_nanoseconds ? mapped_gap - gap_nanoseconds
                                      : gap_nanoseconds - mapped_gap;
  } else {
    // Preserve the sign of a cross-calibration disagreement: a reversed host
    // mapping disagrees by both the positive device gap and the reversal.
    const auto reversed_host_separation =
        result.gap_begin_host_nanoseconds - next_start_host;
    if (reversed_host_separation >
        std::numeric_limits<std::uint64_t>::max() - gap_nanoseconds)
      timing_overflow();
    result.calibration_residual_nanoseconds =
        gap_nanoseconds + reversed_host_separation;
  }
  auto uncertainty = previous.calibration_max_deviation_nanoseconds;
  if (next.calibration_max_deviation_nanoseconds >
      std::numeric_limits<std::uint64_t>::max() - uncertainty)
    timing_overflow();
  uncertainty += next.calibration_max_deviation_nanoseconds;
  if (result.calibration_residual_nanoseconds >
      std::numeric_limits<std::uint64_t>::max() - uncertainty)
    timing_overflow();
  uncertainty += result.calibration_residual_nanoseconds;
  result.uncertainty_nanoseconds = std::min(gap_nanoseconds, uncertainty);
  const auto submit_begin = next.queue_submit_begin_host_nanoseconds;
  const auto submit_end = next.queue_submit_end_host_nanoseconds;
  result.submit_to_next_start_lower_nanoseconds =
      next_start_host > submit_end ? next_start_host - submit_end : 0;
  result.submit_to_next_start_upper_nanoseconds =
      next_start_host > submit_begin ? next_start_host - submit_begin : 0;
  const auto clipped_begin =
      std::clamp(submit_begin, result.gap_begin_host_nanoseconds,
                 result.gap_end_host_nanoseconds);
  const auto clipped_end =
      std::clamp(submit_end, result.gap_begin_host_nanoseconds,
                 result.gap_end_host_nanoseconds);
  result.before_submit_call_nanoseconds =
      clipped_begin - result.gap_begin_host_nanoseconds;
  result.submit_call_overlap_nanoseconds = clipped_end - clipped_begin;
  result.after_submit_return_nanoseconds =
      result.gap_end_host_nanoseconds - clipped_end;
  if (same_submission)
    result.relation = ExecutionDiagnosticSubmissionGapRelation::SameSubmission;
  else if (submit_end <= result.gap_begin_host_nanoseconds)
    result.relation =
        ExecutionDiagnosticSubmissionGapRelation::SubmitCompletedBeforeGap;
  else if (submit_begin >= result.gap_end_host_nanoseconds)
    result.relation =
        ExecutionDiagnosticSubmissionGapRelation::SubmitStartedAfterGap;
  else
    result.relation =
        ExecutionDiagnosticSubmissionGapRelation::SubmitCallOverlapsGap;
  return result;
}

bool valid_device_operation(
    const VulkanDeviceOperationIdentity &operation) noexcept {
  if (!operation.stable_id || !operation.revision)
    return false;
  switch (operation.kind) {
  case VulkanDeviceOperationKind::ComputeDispatch:
    // The dispatch owner constructs this identity from an already validated
    // VulkanKernelIdentity. Keep the diagnostic owner independent of the
    // Vulkan kernel inventory implementation.
    return true;
  case VulkanDeviceOperationKind::HostToDeviceCopy:
  case VulkanDeviceOperationKind::DeviceToHostCopy:
  case VulkanDeviceOperationKind::DeviceToDeviceCopy:
    return operation.revision == 1;
  }
  return false;
}

void record_batch_member_count(
    ExecutionDiagnosticObservationSnapshot &observations,
    ExecutionDiagnosticBatchSnapshot &batch, std::uint64_t members) noexcept {
  if (members == 0 || members > batch.member_count_histogram.size()) {
    checked_add(observations.dropped_batch_histogram_groups, 1);
    return;
  }
  checked_add(batch.member_count_histogram[members - 1], 1);
}

bool same_queue_gap_class(
    const ExecutionDiagnosticQueueGapSnapshot &entry,
    std::uint64_t runtime_identity,
    const ExecutionDiagnosticDeviceInterval &previous,
    const ExecutionDiagnosticDeviceInterval &next,
    const QueueGapSubmissionAssessment &assessment) noexcept {
  const auto same_presence = [](std::uint64_t left, std::uint64_t right) {
    return (left != 0) == (right != 0);
  };
  return entry.occupied && entry.runtime_identity == runtime_identity &&
         entry.previous_operation.kind == previous.operation.kind &&
         entry.next_operation.kind == next.operation.kind &&
         entry.example_submission_relation == assessment.relation &&
         entry.previous_pipeline.phase == previous.completion_pipeline.phase &&
         entry.next_pipeline.phase == next.submission_pipeline.phase &&
         same_presence(entry.next_pipeline.prepared_gpu_requests,
                       next.submission_pipeline.prepared_gpu_requests) &&
         same_presence(entry.next_pipeline.cpu_attention_requests,
                       next.submission_pipeline.cpu_attention_requests) &&
         same_presence(
             entry.next_pipeline.provider_ready_post_attention_requests,
             next.submission_pipeline.provider_ready_post_attention_requests) &&
         same_presence(entry.next_pipeline.backend_lock_waiters,
                       next.submission_pipeline.backend_lock_waiters) &&
         same_presence(entry.next_pipeline.cohort_members,
                       next.submission_pipeline.cohort_members);
}

void record_queue_gap(ExecutionDiagnosticObservationSnapshot &observations,
                      std::uint64_t runtime_identity,
                      const ExecutionDiagnosticDeviceInterval &previous,
                      const ExecutionDiagnosticDeviceInterval &next,
                      std::uint64_t nanoseconds,
                      const QueueGapSubmissionAssessment &assessment,
                      const QueueGapTemporalAssessment &temporal) noexcept {
  const auto record_attribution =
      [&](ExecutionDiagnosticQueueGapSnapshot &entry) {
        checked_add(entry.before_submit_call_nanoseconds,
                    assessment.before_submit_call_nanoseconds);
        checked_add(entry.submit_call_overlap_nanoseconds,
                    assessment.submit_call_overlap_nanoseconds);
        checked_add(entry.after_submit_return_nanoseconds,
                    assessment.after_submit_return_nanoseconds);
        checked_add(entry.accumulated_clock_uncertainty_nanoseconds,
                    assessment.uncertainty_nanoseconds);
        checked_add(entry.accumulated_clock_residual_nanoseconds,
                    assessment.calibration_residual_nanoseconds);
        checked_add(entry.submit_to_next_start_lower_nanoseconds,
                    assessment.submit_to_next_start_lower_nanoseconds);
        checked_add(entry.submit_to_next_start_upper_nanoseconds,
                    assessment.submit_to_next_start_upper_nanoseconds);
        if (assessment.relation ==
            ExecutionDiagnosticSubmissionGapRelation::Unmatched)
          checked_add(entry.unmatched_submission_nanoseconds, nanoseconds);
        checked_add(entry.outstanding_submission_nanoseconds,
                    temporal.outstanding_submission_nanoseconds);
        checked_add(
            entry.no_outstanding_recorded_independent_cohort_nanoseconds,
            temporal.no_outstanding_recorded_independent_cohort_nanoseconds);
        checked_add(
            entry.no_outstanding_unrecorded_independent_cohort_nanoseconds,
            temporal.no_outstanding_unrecorded_independent_cohort_nanoseconds);
        checked_add(entry.no_outstanding_no_independent_cohort_nanoseconds,
                    temporal.no_outstanding_no_independent_cohort_nanoseconds);
        checked_add(entry.temporal_state_unclassified_nanoseconds,
                    temporal.unclassified_nanoseconds);
      };
  const auto record_example = [&](ExecutionDiagnosticQueueGapSnapshot &entry) {
    entry.previous_queue_submission_sequence =
        previous.queue_submission_sequence;
    entry.next_queue_submission_sequence = next.queue_submission_sequence;
    entry.next_queue_submit_begin_host_nanoseconds =
        next.queue_submit_begin_host_nanoseconds;
    entry.next_queue_submit_end_host_nanoseconds =
        next.queue_submit_end_host_nanoseconds;
    entry.example_gap_begin_host_nanoseconds =
        assessment.gap_begin_host_nanoseconds;
    entry.example_gap_end_host_nanoseconds =
        assessment.gap_end_host_nanoseconds;
    entry.example_clock_uncertainty_nanoseconds =
        assessment.uncertainty_nanoseconds;
    entry.example_submit_to_next_start_lower_nanoseconds =
        assessment.submit_to_next_start_lower_nanoseconds;
    entry.example_submit_to_next_start_upper_nanoseconds =
        assessment.submit_to_next_start_upper_nanoseconds;
    entry.example_submission_relation = assessment.relation;
  };
  ExecutionDiagnosticQueueGapSnapshot *empty = nullptr;
  for (auto &entry : observations.queue_gaps) {
    if (same_queue_gap_class(entry, runtime_identity, previous, next,
                             assessment)) {
      checked_add(entry.gaps, 1);
      checked_add(entry.total_nanoseconds, nanoseconds);
      record_attribution(entry);
      if (nanoseconds > entry.maximum_nanoseconds) {
        entry.previous_operation = previous.operation;
        entry.next_operation = next.operation;
        entry.previous_pipeline = previous.completion_pipeline;
        entry.next_pipeline = next.submission_pipeline;
        entry.previous_operation_sequence = previous.operation_sequence;
        entry.next_operation_sequence = next.operation_sequence;
        entry.previous_detail = previous.detail;
        entry.next_detail = next.detail;
        entry.previous_prepared_host_nanoseconds =
            previous.prepared_host_nanoseconds;
        entry.previous_submitted_host_nanoseconds =
            previous.submitted_host_nanoseconds;
        entry.previous_completion_observed_host_nanoseconds =
            previous.completion_observed_host_nanoseconds;
        entry.next_prepared_host_nanoseconds = next.prepared_host_nanoseconds;
        entry.next_submitted_host_nanoseconds = next.submitted_host_nanoseconds;
        entry.next_completion_observed_host_nanoseconds =
            next.completion_observed_host_nanoseconds;
        record_example(entry);
        entry.maximum_nanoseconds = nanoseconds;
      }
      return;
    }
  }
  if (observations.queue_gaps.size() == kExecutionDiagnosticQueueGapCapacity) {
    checked_add(observations.dropped_queue_gap_groups, 1);
    checked_add(observations.dropped_queue_gap_nanoseconds, nanoseconds);
    return;
  }
  observations.queue_gaps.emplace_back();
  empty = &observations.queue_gaps.back();
  empty->occupied = true;
  empty->runtime_identity = runtime_identity;
  empty->previous_operation = previous.operation;
  empty->next_operation = next.operation;
  empty->previous_pipeline = previous.completion_pipeline;
  empty->next_pipeline = next.submission_pipeline;
  empty->previous_operation_sequence = previous.operation_sequence;
  empty->next_operation_sequence = next.operation_sequence;
  empty->previous_detail = previous.detail;
  empty->next_detail = next.detail;
  empty->previous_prepared_host_nanoseconds =
      previous.prepared_host_nanoseconds;
  empty->previous_submitted_host_nanoseconds =
      previous.submitted_host_nanoseconds;
  empty->previous_completion_observed_host_nanoseconds =
      previous.completion_observed_host_nanoseconds;
  empty->next_prepared_host_nanoseconds = next.prepared_host_nanoseconds;
  empty->next_submitted_host_nanoseconds = next.submitted_host_nanoseconds;
  empty->next_completion_observed_host_nanoseconds =
      next.completion_observed_host_nanoseconds;
  record_example(*empty);
  record_attribution(*empty);
  empty->gaps = 1;
  empty->total_nanoseconds = nanoseconds;
  empty->maximum_nanoseconds = nanoseconds;
}

// Orders complete post-capture attribution without making it a live device-key
// capacity or affecting timestamp order used by queue-gap reconstruction.
bool device_detail_less(const ExecutionDiagnosticDeviceInterval &left,
                        const ExecutionDiagnosticDeviceInterval &right) {
  const auto key = [](const auto &value) {
    const auto &work = value.detail.workload;
    return std::tuple{value.runtime_identity,
                      static_cast<std::uint8_t>(value.operation.kind),
                      value.operation.stable_id,
                      value.operation.revision,
                      value.detail.resource_identity,
                      value.detail.execution_unit,
                      value.detail.semantic_role,
                      value.detail.cohort_members,
                      work.rows,
                      work.k,
                      work.n,
                      work.input_bytes,
                      work.weight_bytes,
                      work.output_bytes,
                      work.useful_arithmetic_operations,
                      value.detail.logical_multiplications,
                      value.detail.logical_accumulation_additions,
                      value.detail.copy_regions,
                      value.detail.transfer_bytes,
                      value.detail.transfer_range_fingerprint,
                      value.detail.first_source_storage_identity,
                      value.detail.first_source_offset_bytes,
                      value.detail.first_destination_storage_identity,
                      value.detail.first_destination_offset_bytes,
                      value.detail.producer_to_gather_barriers,
                      value.detail.producer_to_compute_barriers,
                      value.detail.compute_to_transfer_barriers};
  };
  return key(left) < key(right);
}

bool same_device_detail(const ExecutionDiagnosticDeviceInterval &left,
                        const ExecutionDiagnosticDeviceInterval &right) {
  return left.runtime_identity == right.runtime_identity &&
         left.operation == right.operation && left.detail == right.detail;
}

} // namespace

ExecutionDiagnosticIntervalUnion union_execution_diagnostic_intervals(
    const ExecutionDiagnosticInterval *intervals, std::size_t count) {
  if (count != 0 && !intervals)
    throw std::invalid_argument("diagnostic interval input is missing");
  ExecutionDiagnosticIntervalUnion result;
  if (count == 0)
    return result;
  if (intervals[0].end < intervals[0].begin)
    throw std::invalid_argument("diagnostic interval is reversed");
  auto union_end = intervals[0].end;
  result.busy = intervals[0].end - intervals[0].begin;
  for (std::size_t index = 1; index < count; ++index) {
    const auto &interval = intervals[index];
    if (interval.end < interval.begin ||
        interval.begin < intervals[index - 1].begin)
      throw std::invalid_argument(
          "diagnostic intervals are not ordered by begin time");
    if (interval.begin > union_end) {
      checked_add(result.idle, interval.begin - union_end);
      checked_add(result.busy, interval.end - interval.begin);
      union_end = interval.end;
    } else if (interval.end > union_end) {
      checked_add(result.busy, interval.end - union_end);
      union_end = interval.end;
    }
  }
  return result;
}

ExecutionDiagnosticWindowUtilization
complete_execution_diagnostic_window(std::uint64_t window_nanoseconds,
                                     std::uint64_t busy_nanoseconds) {
  if (busy_nanoseconds > window_nanoseconds)
    throw std::invalid_argument(
        "diagnostic device busy time exceeds the serving window");
  return {busy_nanoseconds, window_nanoseconds - busy_nanoseconds};
}

bool execution_diagnostic_window_within_timestamp_modulus(
    std::uint64_t window_nanoseconds,
    std::uint64_t timestamp_modulus_nanoseconds) noexcept {
  return timestamp_modulus_nanoseconds != 0 &&
         window_nanoseconds < timestamp_modulus_nanoseconds;
}

std::uint64_t execution_diagnostic_request_latency(
    const ExecutionDiagnosticRequestTiming &timing) {
  if (!timing.request_identity ||
      timing.terminal_nanoseconds < timing.submitted_nanoseconds)
    throw std::invalid_argument("diagnostic request timing is invalid");
  return timing.terminal_nanoseconds - timing.submitted_nanoseconds;
}

std::uint64_t execution_diagnostic_request_latency(
    const ExecutionDiagnosticObservationSnapshot &observations,
    std::uint64_t request_identity, std::uint64_t submitted_nanoseconds) {
  const auto found = std::find_if(
      observations.requests.begin(), observations.requests.end(),
      [request_identity](const auto &entry) {
        return entry.occupied && entry.request_identity == request_identity;
      });
  if (found == observations.requests.end())
    throw std::invalid_argument("diagnostic terminal timing is missing");
  return execution_diagnostic_request_latency(
      {request_identity, submitted_nanoseconds, found->terminal_nanoseconds});
}

std::uint64_t execution_diagnostic_now_nanoseconds() noexcept {
  timespec value{};
  if (clock_gettime(CLOCK_MONOTONIC, &value) != 0 || value.tv_sec < 0 ||
      value.tv_nsec < 0 || value.tv_nsec >= 1'000'000'000)
    timing_overflow();
  const auto seconds = static_cast<std::uint64_t>(value.tv_sec);
  if (seconds > std::numeric_limits<std::uint64_t>::max() / 1'000'000'000)
    timing_overflow();
  return seconds * 1'000'000'000 + static_cast<std::uint64_t>(value.tv_nsec);
}

const char *execution_diagnostic_fence_role_name(
    ExecutionDiagnosticFenceRole role) noexcept {
  switch (role) {
  case ExecutionDiagnosticFenceRole::QuantizedGemm:
    return "quantized_gemm";
  case ExecutionDiagnosticFenceRole::Float32Dispatch:
    return "float32_dispatch";
  case ExecutionDiagnosticFenceRole::TransferHostToDevice:
    return "host_to_device";
  case ExecutionDiagnosticFenceRole::TransferDeviceToHost:
    return "device_to_host";
  case ExecutionDiagnosticFenceRole::PagedAttention:
    return "paged_attention";
  case ExecutionDiagnosticFenceRole::TransformerUnit:
    return "transformer_unit";
  case ExecutionDiagnosticFenceRole::CompiledWholeToken:
    return "compiled_whole_token";
  case ExecutionDiagnosticFenceRole::BufferCopy:
    return "buffer_copy";
  }
  return "invalid";
}

const char *execution_diagnostic_transfer_direction_name(
    ExecutionDiagnosticTransferDirection direction) noexcept {
  switch (direction) {
  case ExecutionDiagnosticTransferDirection::HostToDevice:
    return "host_to_device";
  case ExecutionDiagnosticTransferDirection::DeviceToHost:
    return "device_to_host";
  case ExecutionDiagnosticTransferDirection::DeviceToDevice:
    return "device_to_device";
  }
  return "invalid";
}

const char *
execution_diagnostic_stage_name(ExecutionDiagnosticStage stage) noexcept {
  switch (stage) {
  case ExecutionDiagnosticStage::ArchitectureSemanticPreparation:
    return "architecture_semantic_preparation";
  case ExecutionDiagnosticStage::EmbeddingAndFinalization:
    return "embedding_and_finalization";
  case ExecutionDiagnosticStage::Projection:
    return "projection";
  case ExecutionDiagnosticStage::HostToDeviceTransfer:
    return "host_to_device_transfer";
  case ExecutionDiagnosticStage::DeviceToHostTransfer:
    return "device_to_host_transfer";
  case ExecutionDiagnosticStage::VulkanPreAttention:
    return "vulkan_pre_attention";
  case ExecutionDiagnosticStage::VulkanPostAttention:
    return "vulkan_post_attention";
  case ExecutionDiagnosticStage::CpuAttentionContinuation:
    return "cpu_attention_continuation";
  case ExecutionDiagnosticStage::DenseFfn:
    return "dense_ffn";
  case ExecutionDiagnosticStage::RouterSelection:
    return "router_selection";
  case ExecutionDiagnosticStage::RoutedExpertExecution:
    return "routed_expert_execution";
  case ExecutionDiagnosticStage::RoutedExpertMerge:
    return "routed_expert_merge";
  case ExecutionDiagnosticStage::CpuProviderAdmission:
    return "cpu_provider_admission";
  case ExecutionDiagnosticStage::CpuProviderExecution:
    return "cpu_provider_execution";
  case ExecutionDiagnosticStage::CpuProviderCompletion:
    return "cpu_provider_completion";
  case ExecutionDiagnosticStage::VulkanReadinessPublication:
    return "vulkan_readiness_publication";
  case ExecutionDiagnosticStage::VulkanReadyQueueWait:
    return "vulkan_ready_queue_wait";
  case ExecutionDiagnosticStage::VulkanHostPreparation:
    return "vulkan_host_preparation";
  case ExecutionDiagnosticStage::VulkanPreparationResourceAcquisition:
    return "vulkan_preparation_resource_acquisition";
  case ExecutionDiagnosticStage::VulkanPreparationDescriptorUpdate:
    return "vulkan_preparation_descriptor_update";
  case ExecutionDiagnosticStage::VulkanPreparationCommandRecording:
    return "vulkan_preparation_command_recording";
  case ExecutionDiagnosticStage::VulkanResidentTaskPlanning:
    return "vulkan_resident_task_planning";
  case ExecutionDiagnosticStage::VulkanResidentPageBinding:
    return "vulkan_resident_page_binding";
  case ExecutionDiagnosticStage::VulkanCompiledTaskVerification:
    return "vulkan_compiled_task_verification";
  case ExecutionDiagnosticStage::VulkanQueueSubmission:
    return "vulkan_queue_submission";
  case ExecutionDiagnosticStage::VulkanFenceWait:
    return "vulkan_fence_wait";
  case ExecutionDiagnosticStage::SchedulerWait:
    return "scheduler_wait";
  case ExecutionDiagnosticStage::SchedulerClaim:
    return "scheduler_claim";
  case ExecutionDiagnosticStage::SchedulerSettlement:
    return "scheduler_settlement";
  case ExecutionDiagnosticStage::CoroutineResume:
    return "coroutine_resume";
  case ExecutionDiagnosticStage::ResultSettlement:
    return "result_settlement";
  case ExecutionDiagnosticStage::VulkanDeviceDispatch:
    return "vulkan_device_dispatch";
  case ExecutionDiagnosticStage::VulkanDeviceTransfer:
    return "vulkan_device_transfer";
  case ExecutionDiagnosticStage::VulkanSharedCoreBankWait:
    return "vulkan_shared_core_bank_wait";
  case ExecutionDiagnosticStage::VulkanLayerSlotWait:
    return "vulkan_layer_slot_wait";
  case ExecutionDiagnosticStage::VulkanLayerPreparationLocked:
    return "vulkan_layer_preparation_locked";
  case ExecutionDiagnosticStage::VulkanPreparationObjectConstruction:
    return "vulkan_preparation_object_construction";
  case ExecutionDiagnosticStage::VulkanLayerValidationLocked:
    return "vulkan_layer_validation_locked";
  case ExecutionDiagnosticStage::VulkanLayerContinuationLocked:
    return "vulkan_layer_continuation_locked";
  case ExecutionDiagnosticStage::VulkanLayerPreAttentionPreparationLane:
    return "vulkan_layer_pre_attention_preparation_lane";
  case ExecutionDiagnosticStage::VulkanLayerPostAttentionPreparationLane:
    return "vulkan_layer_post_attention_preparation_lane";
  case ExecutionDiagnosticStage::VulkanLayerTransferPreparationLane:
    return "vulkan_layer_transfer_preparation_lane";
  case ExecutionDiagnosticStage::VulkanLayerPackedProjectionLane:
    return "vulkan_layer_packed_projection_lane";
  case ExecutionDiagnosticStage::VulkanLayerBridgeBindingLane:
    return "vulkan_layer_bridge_binding_lane";
  case ExecutionDiagnosticStage::VulkanLayerRootBindingLane:
    return "vulkan_layer_root_binding_lane";
  case ExecutionDiagnosticStage::VulkanLayerUnitAssemblyLane:
    return "vulkan_layer_unit_assembly_lane";
  case ExecutionDiagnosticStage::VulkanLayerAdmissionLane:
    return "vulkan_layer_admission_lane";
  case ExecutionDiagnosticStage::VulkanLayerFallbackUnlocked:
    return "vulkan_layer_fallback_unlocked";
  case ExecutionDiagnosticStage::VulkanLayerFallbackReacquireWait:
    return "vulkan_layer_fallback_reacquire_wait";
  case ExecutionDiagnosticStage::VulkanFinalizationDrainWait:
    return "vulkan_finalization_drain_wait";
  case ExecutionDiagnosticStage::VulkanFinalizationLocked:
    return "vulkan_finalization_locked";
  case ExecutionDiagnosticStage::VulkanFinalizationHostLocked:
    return "vulkan_finalization_host_locked";
  case ExecutionDiagnosticStage::VulkanFinalizationSynchronousDeviceLocked:
    return "vulkan_finalization_synchronous_device_locked";
  case ExecutionDiagnosticStage::VulkanAttentionObserverLockWait:
    return "vulkan_attention_observer_lock_wait";
  case ExecutionDiagnosticStage::VulkanAttentionRouteBackendLockWait:
    return "vulkan_attention_route_backend_lock_wait";
  case ExecutionDiagnosticStage::VulkanAttentionRouteCollection:
    return "vulkan_attention_route_collection";
  case ExecutionDiagnosticStage::VulkanPlanningGateWithReadyWork:
    return "vulkan_planning_gate_with_ready_work";
  case ExecutionDiagnosticStage::VulkanFinalizationLaneWait:
    return "vulkan_finalization_lane_wait";
  case ExecutionDiagnosticStage::VulkanFinalizationReservation:
    return "vulkan_finalization_reservation";
  case ExecutionDiagnosticStage::VulkanFinalizationHost:
    return "vulkan_finalization_host";
  case ExecutionDiagnosticStage::VulkanFinalizationSynchronousDevice:
    return "vulkan_finalization_synchronous_device";
  case ExecutionDiagnosticStage::VulkanColdMutexAcquisition:
    return "vulkan_cold_mutex_acquisition";
  case ExecutionDiagnosticStage::VulkanColdEmbeddingSettlement:
    return "vulkan_cold_embedding_settlement";
  case ExecutionDiagnosticStage::VulkanColdPreparationLaneWait:
    return "vulkan_cold_preparation_lane_wait";
  case ExecutionDiagnosticStage::VulkanColdWaveAcquisition:
    return "vulkan_cold_wave_acquisition";
  case ExecutionDiagnosticStage::VulkanColdGraphAcquisition:
    return "vulkan_cold_graph_acquisition";
  case ExecutionDiagnosticStage::VulkanColdMemberPreparation:
    return "vulkan_cold_member_preparation";
  case ExecutionDiagnosticStage::VulkanColdPhysicalPreparation:
    return "vulkan_cold_physical_preparation";
  case ExecutionDiagnosticStage::VulkanColdUnitPreparation:
    return "vulkan_cold_unit_preparation";
  case ExecutionDiagnosticStage::VulkanColdCompositionSubmission:
    return "vulkan_cold_composition_submission";
  case ExecutionDiagnosticStage::VulkanDecodeMemberAssembly:
    return "vulkan_decode_member_assembly";
  case ExecutionDiagnosticStage::VulkanDecodeGemmAssembly:
    return "vulkan_decode_gemm_assembly";
  case ExecutionDiagnosticStage::VulkanDecodeAttentionAssembly:
    return "vulkan_decode_attention_assembly";
  case ExecutionDiagnosticStage::VulkanEvaluationAssemblySubmission:
    return "vulkan_evaluation_assembly_submission";
  case ExecutionDiagnosticStage::DiagnosticSnapshotProjection:
    return "diagnostic_snapshot_projection";
  case ExecutionDiagnosticStage::DiagnosticSnapshotLockedAggregation:
    return "diagnostic_snapshot_locked_aggregation";
  case ExecutionDiagnosticStage::KvMaintenancePause:
    return "kv_maintenance_pause";
  case ExecutionDiagnosticStage::KvMaintenanceExclusive:
    return "kv_maintenance_exclusive";
  case ExecutionDiagnosticStage::CpuNumericalRunnableExecution:
    return "cpu_numerical_runnable_execution";
  case ExecutionDiagnosticStage::CpuRegisteredCallbackExecution:
    return "cpu_registered_callback_execution";
  case ExecutionDiagnosticStage::CpuPagedAttentionCompute:
    return "cpu_paged_attention_compute";
  case ExecutionDiagnosticStage::CpuPagedAttentionReduction:
    return "cpu_paged_attention_reduction";
  case ExecutionDiagnosticStage::KvPlacementReview:
    return "kv_placement_review";
  case ExecutionDiagnosticStage::KvPlacementInventory:
    return "kv_placement_inventory";
  case ExecutionDiagnosticStage::KvPlacementLayoutForecast:
    return "kv_placement_layout_forecast";
  case ExecutionDiagnosticStage::KvLayoutSourceValidation:
    return "kv_layout_source_validation";
  case ExecutionDiagnosticStage::KvLayoutPacking:
    return "kv_layout_packing";
  case ExecutionDiagnosticStage::KvMaintenancePreview:
    return "kv_maintenance_preview";
  case ExecutionDiagnosticStage::VulkanTraversalEntranceDeferred:
    return "vulkan_traversal_entrance_deferred";
  case ExecutionDiagnosticStage::VulkanWholeTokenEntranceDeferred:
    return "vulkan_whole_token_entrance_deferred";
  case ExecutionDiagnosticStage::VulkanSerialGraphEntranceDeferred:
    return "vulkan_serial_graph_entrance_deferred";
  case ExecutionDiagnosticStage::VulkanDecodeColdProgramPreparation:
    return "vulkan_decode_cold_program_preparation";
  case ExecutionDiagnosticStage::VulkanPhysicalDecodeUnitPreparation:
    return "vulkan_physical_decode_unit_preparation";
  case ExecutionDiagnosticStage::VulkanPhysicalDecodeCommandSubmission:
    return "vulkan_physical_decode_command_submission";
  case ExecutionDiagnosticStage::KvDemotionSettlement:
    return "kv_demotion_settlement";
  case ExecutionDiagnosticStage::KvPromotionSettlement:
    return "kv_promotion_settlement";
  case ExecutionDiagnosticStage::KvEvacuation:
    return "kv_evacuation";
  case ExecutionDiagnosticStage::WeightReload:
    return "weight_reload";
  case ExecutionDiagnosticStage::Sampling:
    return "sampling";
  case ExecutionDiagnosticStage::ConstraintCandidateRanking:
    return "constraint_candidate_ranking";
  case ExecutionDiagnosticStage::ConstraintNominatedQuery:
    return "constraint_nominated_query";
  case ExecutionDiagnosticStage::ConstraintCompleteQuery:
    return "constraint_complete_query";
  case ExecutionDiagnosticStage::ConstraintCommit:
    return "constraint_commit";
  case ExecutionDiagnosticStage::MtpProjection:
    return "mtp_projection";
  case ExecutionDiagnosticStage::MtpVocabulary:
    return "mtp_vocabulary";
  case ExecutionDiagnosticStage::MtpAttention:
    return "mtp_attention";
  case ExecutionDiagnosticStage::Qwen4PlePrefillGather:
    return "qwen4_ple_prefill_gather";
  case ExecutionDiagnosticStage::Qwen4PleDecodeGather:
    return "qwen4_ple_decode_gather";
  case ExecutionDiagnosticStage::VulkanDeviceTokenFeedbackInput:
    return "vulkan_device_token_feedback_input";
  case ExecutionDiagnosticStage::VulkanHostTokenInputSeed:
    return "vulkan_host_token_input_seed";
  case ExecutionDiagnosticStage::VulkanImmutableRootRequirementBuild:
    return "vulkan_immutable_root_requirement_build";
  case ExecutionDiagnosticStage::VulkanImmutableRootRequirementReuse:
    return "vulkan_immutable_root_requirement_reuse";
  case ExecutionDiagnosticStage::VulkanRootCorrespondenceBuild:
    return "vulkan_root_correspondence_build";
  case ExecutionDiagnosticStage::VulkanRootCorrespondenceReuse:
    return "vulkan_root_correspondence_reuse";
  case ExecutionDiagnosticStage::VulkanSequenceStructureBuild:
    return "vulkan_sequence_structure_build";
  case ExecutionDiagnosticStage::VulkanSequenceStructureReuse:
    return "vulkan_sequence_structure_reuse";
  case ExecutionDiagnosticStage::VulkanNextDecodeAttentionTaskPlanning:
    return "vulkan_next_decode_attention_task_planning";
  case ExecutionDiagnosticStage::VulkanAheadAttentionTaskPlanReuse:
    return "vulkan_ahead_attention_task_plan_reuse";
  case ExecutionDiagnosticStage::VulkanProgramRetirement:
    return "vulkan_program_retirement";
  case ExecutionDiagnosticStage::VulkanProgramConstruction:
    return "vulkan_program_construction";
  case ExecutionDiagnosticStage::Count:
    break;
  }
  ::vulformer::process_fatal_invariant("invalid execution diagnostic timing stage");
}

const char *
execution_diagnostic_clock_name(ExecutionDiagnosticClock clock) noexcept {
  switch (clock) {
  case ExecutionDiagnosticClock::HostWall:
    return "host_wall";
  case ExecutionDiagnosticClock::VulkanDeviceTimestamp:
    return "vulkan_device_timestamp";
  }
  ::vulformer::process_fatal_invariant("invalid execution diagnostic clock");
}

ExecutionDiagnosticClock
execution_diagnostic_stage_clock(ExecutionDiagnosticStage stage) noexcept {
  if (stage == ExecutionDiagnosticStage::Count)
    ::vulformer::process_fatal_invariant("execution diagnostic clock requested for stage sentinel");
  return stage == ExecutionDiagnosticStage::VulkanDeviceDispatch ||
                 stage == ExecutionDiagnosticStage::VulkanDeviceTransfer
             ? ExecutionDiagnosticClock::VulkanDeviceTimestamp
             : ExecutionDiagnosticClock::HostWall;
}

ExecutionDiagnosticTimingOwner::ExecutionDiagnosticTimingOwner(
    std::size_t device_interval_capacity, std::size_t diagnostic_cohort_size,
    bool stage_rendezvous)
    : device_intervals_(device_interval_capacity),
      device_interval_scratch_(device_interval_capacity),
      queue_submissions_(device_interval_capacity),
      queue_completions_(device_interval_capacity),
      queue_tails_(device_interval_capacity),
      host_transfer_intervals_(device_interval_capacity),
      fence_wait_intervals_(device_interval_capacity),
      host_recording_intervals_(device_interval_capacity),
      host_phase_intervals_(device_interval_capacity),
      diagnostic_cohort_size_(diagnostic_cohort_size),
      stage_rendezvous_(stage_rendezvous) {
  if (diagnostic_cohort_size_ == 1)
    throw std::invalid_argument(
        "diagnostic cohort must contain at least two requests");
  if (stage_rendezvous_ && diagnostic_cohort_size_ == 0)
    throw std::invalid_argument(
        "diagnostic stage rendezvous requires a request cohort");
}

void ExecutionDiagnosticTimingOwner::record(
    ExecutionDiagnosticStage stage, std::uint64_t elapsed_nanoseconds,
    std::uint64_t expected_capture_epoch,
    std::optional<std::uint64_t> thread_cpu_nanoseconds) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this, expected_capture_epoch);
  if (!capture)
    return;
  const auto index = index_of(stage);
  if (index >= entries_.size())
    ::vulformer::process_fatal_invariant("execution diagnostic timing stage is out of range");
  checked_atomic_add(entries_[index].count, 1);
  checked_atomic_add(entries_[index].total_nanoseconds, elapsed_nanoseconds);
  // O(1) atomic accumulation survives raw interval exhaustion. No observation
  // mutex, allocation or formatting is needed for these cumulative totals.
  if (thread_cpu_nanoseconds) {
    checked_atomic_add(entries_[index].thread_cpu_samples, 1);
    checked_atomic_add(entries_[index].thread_cpu_nanoseconds,
                       *thread_cpu_nanoseconds);
  }
  auto maximum =
      entries_[index].maximum_nanoseconds.load(std::memory_order_relaxed);
  while (maximum < elapsed_nanoseconds &&
         !entries_[index].maximum_nanoseconds.compare_exchange_weak(
             maximum, elapsed_nanoseconds, std::memory_order_relaxed,
             std::memory_order_relaxed)) {
  }
}

// Account one submitted dispatch in the fixed kernel-key inventory without
// retaining a per-dispatch host event.
void ExecutionDiagnosticTimingOwner::record_device_submission(
    std::uint64_t runtime_identity, VulkanDeviceOperationIdentity operation,
    VulkanDeviceWorkload workload) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this);
  if (!capture)
    return;
  if (!runtime_identity || !valid_device_operation(operation))
    timing_overflow();
  std::lock_guard lock(observation_mutex_);
  ExecutionDiagnosticDeviceSnapshot *empty = nullptr;
  for (auto &entry : observations_.devices) {
    if (entry.occupied && entry.runtime_identity == runtime_identity &&
        entry.operation == operation && entry.workload == workload) {
      checked_add(entry.submitted_operations, 1);
      return;
    }
    if (!entry.occupied && !empty)
      empty = &entry;
  }
  if (!empty) {
    checked_add(observations_.dropped_device_keys, 1);
    return;
  }
  empty->occupied = true;
  empty->runtime_identity = runtime_identity;
  empty->operation = operation;
  empty->workload = workload;
  empty->submitted_operations = 1;
}

// Retain one completed timestamp in bounded storage and update its stable
// kernel aggregate.  Snapshot construction orders intervals independently of
// host completion order.
void ExecutionDiagnosticTimingOwner::record_device_interval(
    const ExecutionDiagnosticDeviceInterval &interval) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this);
  if (!capture)
    return;
  if (!interval.runtime_identity ||
      !valid_device_operation(interval.operation) ||
      !interval.operation_sequence || !interval.tick_mask ||
      !std::isfinite(interval.timestamp_period) ||
      interval.timestamp_period <= 0.0 ||
      interval.elapsed_ticks > interval.tick_mask ||
      ((interval.queue_submission_sequence != 0) !=
       (interval.queue_submit_begin_host_nanoseconds != 0)) ||
      ((interval.queue_submission_sequence != 0) !=
       (interval.queue_submit_end_host_nanoseconds != 0)) ||
      (interval.queue_submit_end_host_nanoseconds != 0 &&
       interval.queue_submit_end_host_nanoseconds <
           interval.queue_submit_begin_host_nanoseconds))
    timing_overflow();
  if (!usable_device_clock_sample(interval.start_tick, interval.elapsed_ticks,
                                  interval.tick_mask, interval.timestamp_period,
                                  interval.calibration_device_tick,
                                  interval.calibration_host_nanoseconds)) {
    std::lock_guard lock(observation_mutex_);
    checked_add(observations_.dropped_device_intervals, 1);
    return;
  }
  const auto interval_nanoseconds =
      ticks_to_nanoseconds(interval.elapsed_ticks, interval.timestamp_period);
  std::lock_guard lock(observation_mutex_);

  ExecutionDiagnosticDeviceSnapshot *kernel = nullptr;
  for (auto &entry : observations_.devices)
    if (entry.occupied && entry.runtime_identity == interval.runtime_identity &&
        entry.operation == interval.operation &&
        entry.workload == interval.workload) {
      kernel = &entry;
      break;
    }
  // Exhausting the fixed aggregate-key inventory does not exhaust the raw
  // interval store. record_device_submission already reports dropped keys;
  // preserve this timestamp for complete queue and pipeline attribution.
  if (kernel) {
    checked_add(kernel->timed_operations, 1);
    checked_add(kernel->total_device_nanoseconds, interval_nanoseconds);
  }
  if (device_interval_count_ == device_intervals_.size()) {
    checked_add(observations_.dropped_device_intervals, 1);
    return;
  }
  device_intervals_[device_interval_count_] = interval;
  device_intervals_[device_interval_count_].start_tick &= interval.tick_mask;
  ++device_interval_count_;
}

void ExecutionDiagnosticTimingOwner::record_queue_submission(
    const ExecutionDiagnosticQueueSubmissionEvent &event) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this);
  if (!capture)
    return;
  if (!event.runtime_identity || !event.sequence ||
      !event.submit_begin_host_nanoseconds ||
      event.submit_end_host_nanoseconds <
          event.submit_begin_host_nanoseconds)
    timing_overflow();
  std::lock_guard lock(observation_mutex_);
  if (queue_submission_count_ == queue_submissions_.size()) {
    checked_add(observations_.dropped_queue_submission_events, 1);
    return;
  }
  auto &stored = queue_submissions_[queue_submission_count_++];
  stored = event;
  stored.thread_id = diagnostic_thread_id();
}

void ExecutionDiagnosticTimingOwner::record_queue_completion(
    const ExecutionDiagnosticQueueCompletionEvent &event) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this);
  if (!capture)
    return;
  if (!event.runtime_identity || !event.covering_sequence ||
      !event.observed_host_nanoseconds)
    timing_overflow();
  std::lock_guard lock(observation_mutex_);
  if (queue_completion_count_ == queue_completions_.size()) {
    checked_add(observations_.dropped_queue_completion_events, 1);
    return;
  }
  queue_completions_[queue_completion_count_++] = event;
}

void ExecutionDiagnosticTimingOwner::record_queue_tail(
    const ExecutionDiagnosticQueueTailEvent &event) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this);
  if (!capture)
    return;
  if (!event.runtime_identity || !event.sequence || !event.tick_mask ||
      !std::isfinite(event.timestamp_period) || event.timestamp_period <= 0.0)
    timing_overflow();
  std::lock_guard lock(observation_mutex_);
  if (queue_tail_count_ == queue_tails_.size() ||
      !usable_device_clock_sample(
          event.start_device_tick,
          tick_delta(event.start_device_tick, event.device_tick,
                     event.tick_mask),
          event.tick_mask, event.timestamp_period,
          event.calibration_device_tick, event.calibration_host_nanoseconds)) {
    checked_add(observations_.dropped_queue_submission_events, 1);
    return;
  }
  queue_tails_[queue_tail_count_++] = event;
}

// Aggregate completed bridge traffic by typed direction and physical bridge
// kind while retaining the observed semantic-identity range.
void ExecutionDiagnosticTimingOwner::record_transfer(
    const ExecutionDiagnosticTransferObservation &observation) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this);
  if (!capture)
    return;
  const bool has_direct_interval =
      observation.direct_write_begin_host_nanoseconds != 0 ||
      observation.direct_write_end_host_nanoseconds != 0 ||
      observation.runtime_identity != 0;
  if (!observation.semantic_identity || !observation.bytes ||
      (has_direct_interval &&
       (!observation.runtime_identity || observation.staged ||
        observation.direction !=
            ExecutionDiagnosticTransferDirection::HostToDevice ||
        !observation.direct_write_begin_host_nanoseconds ||
        observation.direct_write_end_host_nanoseconds <
            observation.direct_write_begin_host_nanoseconds ||
        !observation.mapped_memory_property_flags ||
        !observation.mapped_arena_bytes ||
        !observation.non_coherent_atom_size)))
    timing_overflow();
  std::lock_guard lock(observation_mutex_);
  if (has_direct_interval) {
    if (host_transfer_interval_count_ == host_transfer_intervals_.size()) {
      checked_add(observations_.dropped_host_transfer_intervals, 1);
    } else {
      host_transfer_intervals_[host_transfer_interval_count_++] = {
          observation.runtime_identity, observation.direction,
          observation.bridge_kind,
          observation.direct_write_begin_host_nanoseconds,
          observation.direct_write_end_host_nanoseconds};
    }
  }
  ExecutionDiagnosticTransferSnapshot *empty = nullptr;
  for (auto &entry : observations_.transfers) {
    if (entry.occupied && entry.direction == observation.direction &&
        entry.bridge_kind == observation.bridge_kind) {
      checked_add(entry.count, 1);
      checked_add(entry.bytes, observation.bytes);
      entry.first_semantic_identity = std::min(entry.first_semantic_identity,
                                               observation.semantic_identity);
      entry.last_semantic_identity =
          std::max(entry.last_semantic_identity, observation.semantic_identity);
      if (observation.staged)
        checked_add(entry.staged_count, 1);
      if (observation.committed_kv_page)
        checked_add(entry.committed_kv_page_bytes, observation.bytes);
      if (has_direct_interval) {
        if ((entry.mapped_memory_property_flags != 0 &&
             entry.mapped_memory_property_flags !=
                 observation.mapped_memory_property_flags) ||
            (entry.mapped_arena_bytes != 0 &&
             entry.mapped_arena_bytes != observation.mapped_arena_bytes) ||
            (entry.non_coherent_atom_size != 0 &&
             entry.non_coherent_atom_size !=
                 observation.non_coherent_atom_size))
          timing_overflow();
        entry.mapped_memory_property_flags =
            observation.mapped_memory_property_flags;
        entry.mapped_arena_bytes = observation.mapped_arena_bytes;
        entry.non_coherent_atom_size = observation.non_coherent_atom_size;
      }
      return;
    }
    if (!entry.occupied && !empty)
      empty = &entry;
  }
  if (!empty) {
    checked_add(observations_.dropped_transfer_keys, 1);
    return;
  }
  empty->occupied = true;
  empty->direction = observation.direction;
  empty->bridge_kind = observation.bridge_kind;
  empty->first_semantic_identity = observation.semantic_identity;
  empty->last_semantic_identity = observation.semantic_identity;
  empty->count = 1;
  empty->bytes = observation.bytes;
  empty->staged_count = observation.staged ? 1 : 0;
  empty->committed_kv_page_bytes =
      observation.committed_kv_page ? observation.bytes : 0;
  empty->mapped_memory_property_flags =
      observation.mapped_memory_property_flags;
  empty->mapped_arena_bytes = observation.mapped_arena_bytes;
  empty->non_coherent_atom_size = observation.non_coherent_atom_size;
}

// Aggregate one completed physical batch against the exact capacities that
// governed its producing owner.
void ExecutionDiagnosticTimingOwner::record_batch(
    const ExecutionDiagnosticBatchObservation &observation) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this);
  if (!capture)
    return;
  if (!observation.compatibility_identity || !observation.members ||
      !observation.packed_rows || !observation.member_capacity ||
      !observation.row_capacity ||
      observation.members > observation.member_capacity ||
      observation.packed_rows > observation.row_capacity)
    timing_overflow();
  std::lock_guard lock(observation_mutex_);
  ExecutionDiagnosticBatchSnapshot *empty = nullptr;
  for (auto &entry : observations_.batches) {
    if (entry.occupied && entry.kind == observation.kind &&
        entry.member_capacity == observation.member_capacity &&
        entry.row_capacity == observation.row_capacity) {
      entry.first_compatibility_identity =
          std::min(entry.first_compatibility_identity,
                   observation.compatibility_identity);
      entry.last_compatibility_identity =
          std::max(entry.last_compatibility_identity,
                   observation.compatibility_identity);
      checked_add(entry.groups, 1);
      checked_add(entry.members, observation.members);
      checked_add(entry.packed_rows, observation.packed_rows);
      entry.maximum_members =
          std::max(entry.maximum_members, observation.members);
      entry.maximum_packed_rows =
          std::max(entry.maximum_packed_rows, observation.packed_rows);
      record_batch_member_count(observations_, entry, observation.members);
      return;
    }
    if (!entry.occupied && !empty)
      empty = &entry;
  }
  if (!empty) {
    checked_add(observations_.dropped_batch_keys, 1);
    return;
  }
  empty->occupied = true;
  empty->kind = observation.kind;
  empty->first_compatibility_identity = observation.compatibility_identity;
  empty->last_compatibility_identity = observation.compatibility_identity;
  empty->groups = 1;
  empty->members = observation.members;
  empty->packed_rows = observation.packed_rows;
  empty->member_capacity = observation.member_capacity;
  empty->row_capacity = observation.row_capacity;
  empty->maximum_members = observation.members;
  empty->maximum_packed_rows = observation.packed_rows;
  record_batch_member_count(observations_, *empty, observation.members);
}

void ExecutionDiagnosticTimingOwner::record_request_terminal(
    std::uint64_t request_identity,
    std::uint64_t terminal_nanoseconds) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this);
  if (!capture)
    return;
  if (!request_identity || !terminal_nanoseconds)
    timing_overflow();
  std::lock_guard lock(observation_mutex_);
  ExecutionDiagnosticRequestSnapshot *empty = nullptr;
  for (auto &entry : observations_.requests) {
    if (entry.occupied && entry.request_identity == request_identity)
      timing_overflow();
    if (!entry.occupied && !empty)
      empty = &entry;
  }
  if (!empty) {
    checked_add(observations_.dropped_request_keys, 1);
    return;
  }
  empty->occupied = true;
  empty->request_identity = request_identity;
  empty->terminal_nanoseconds = terminal_nanoseconds;
}

// Records the blocking consequence of a completed fence wait without making
// the observation part of queue, scheduler, or provider authority.
void ExecutionDiagnosticTimingOwner::record_fence_wait(
    const ExecutionDiagnosticFenceWaitObservation &observation) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this);
  if (!capture)
    return;
  const bool has_request_cohort =
      observation.role != ExecutionDiagnosticFenceRole::BufferCopy;
  if (!observation.runtime_identity || !observation.covered_operations ||
      has_request_cohort != (observation.cohort_members != 0) ||
      !observation.begin_host_nanoseconds ||
      observation.end_host_nanoseconds < observation.begin_host_nanoseconds ||
      observation.elapsed_nanoseconds !=
          observation.end_host_nanoseconds - observation.begin_host_nanoseconds) {
    const ProcessFatalContextValue context[] = {
        {"runtime", observation.runtime_identity},
        {"role", static_cast<std::uint64_t>(observation.role)},
        {"operations", observation.covered_operations},
        {"cohort_members", observation.cohort_members},
        {"begin_ns", observation.begin_host_nanoseconds},
        {"end_ns", observation.end_host_nanoseconds},
        {"elapsed_ns", observation.elapsed_nanoseconds},
    };
    process_fatal_invariant_with_context("invalid fence wait observation", context);
  }
  std::lock_guard lock(observation_mutex_);
  if (fence_wait_interval_count_ == fence_wait_intervals_.size())
    checked_add(observations_.dropped_fence_wait_intervals, 1);
  else {
    auto &stored = fence_wait_intervals_[fence_wait_interval_count_++];
    stored = observation;
    stored.thread_id = diagnostic_thread_id();
  }
  ExecutionDiagnosticFenceWaitSnapshot *empty = nullptr;
  for (auto &entry : observations_.fence_waits) {
    if (entry.occupied &&
        entry.runtime_identity == observation.runtime_identity &&
        entry.role == observation.role) {
      checked_add(entry.waits, 1);
      if (observation.pre_signaled)
        checked_add(entry.pre_signaled_waits, 1);
      else {
        checked_add(entry.blocking_waits, 1);
        checked_add(entry.blocking_nanoseconds,
                    observation.elapsed_nanoseconds);
        entry.maximum_blocking_nanoseconds =
            std::max(entry.maximum_blocking_nanoseconds,
                     observation.elapsed_nanoseconds);
      }
      if (!observation.pre_signaled &&
          observation.pipeline.provider_ready_post_attention_requests)
        checked_add(entry.blocking_waits_with_provider_ready_work, 1);
      entry.maximum_provider_ready_post_attention_requests =
          std::max(entry.maximum_provider_ready_post_attention_requests,
                   observation.pipeline.provider_ready_post_attention_requests);
      checked_add(entry.covered_operations, observation.covered_operations);
      checked_add(entry.covered_cohort_members, observation.cohort_members);
      return;
    }
    if (!entry.occupied && !empty)
      empty = &entry;
  }
  if (!empty) {
    checked_add(observations_.dropped_fence_wait_keys, 1);
    return;
  }
  empty->occupied = true;
  empty->runtime_identity = observation.runtime_identity;
  empty->role = observation.role;
  empty->waits = 1;
  empty->pre_signaled_waits = observation.pre_signaled ? 1 : 0;
  empty->blocking_waits = observation.pre_signaled ? 0 : 1;
  empty->blocking_nanoseconds =
      observation.pre_signaled ? 0 : observation.elapsed_nanoseconds;
  empty->maximum_blocking_nanoseconds = empty->blocking_nanoseconds;
  empty->blocking_waits_with_provider_ready_work =
      !observation.pre_signaled &&
              observation.pipeline.provider_ready_post_attention_requests
          ? 1
          : 0;
  empty->maximum_provider_ready_post_attention_requests =
      observation.pipeline.provider_ready_post_attention_requests;
  empty->covered_operations = observation.covered_operations;
  empty->covered_cohort_members = observation.cohort_members;
}

void ExecutionDiagnosticTimingOwner::record_host_recording_interval(
    const ExecutionDiagnosticHostRecordingInterval &interval,
    std::uint64_t expected_capture_epoch) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this, expected_capture_epoch);
  if (!capture)
    return;
  if (interval.kind >= ExecutionDiagnosticRecordingKind::Count ||
      !interval.begin || interval.end < interval.begin)
    timing_overflow();
  std::lock_guard lock(observation_mutex_);
  if (host_recording_interval_count_ == host_recording_intervals_.size())
    checked_add(observations_.dropped_host_recording_intervals, 1);
  else
    host_recording_intervals_[host_recording_interval_count_++] = interval;
}

void ExecutionDiagnosticTimingOwner::record_host_phase_interval(
    const ExecutionDiagnosticHostPhaseInterval &interval,
    std::uint64_t expected_capture_epoch) noexcept {
  ExecutionDiagnosticCaptureGuard capture(*this, expected_capture_epoch);
  if (!capture)
    return;
  if (!captures_host_phase(interval.stage) || !interval.begin ||
      interval.end < interval.begin)
    timing_overflow();
  // O(1) bounded append, no allocation, formatting or GPU wait under the lock.
  std::lock_guard lock(observation_mutex_);
  if (host_phase_interval_count_ == host_phase_intervals_.size())
    checked_add(observations_.dropped_host_phase_intervals, 1);
  else
    host_phase_intervals_[host_phase_interval_count_++] = interval;
}

void ExecutionDiagnosticTimingOwner::begin_capture() noexcept {
  std::lock_guard lock(observation_mutex_);
  if (capture_epoch_.load(std::memory_order_relaxed) ||
      active_records_.load(std::memory_order_relaxed))
    timing_overflow();
  for (auto &entry : entries_) {
    entry.count.store(0, std::memory_order_relaxed);
    entry.total_nanoseconds.store(0, std::memory_order_relaxed);
    entry.maximum_nanoseconds.store(0, std::memory_order_relaxed);
    entry.thread_cpu_samples.store(0, std::memory_order_relaxed);
    entry.thread_cpu_nanoseconds.store(0, std::memory_order_relaxed);
  }
  // Reset in place: constructing this bounded snapshot as a temporary would
  // consume the caller's already-large diagnostic test stack.
  std::destroy_at(&observations_);
  std::construct_at(&observations_);
  device_interval_count_ = 0;
  queue_submission_count_ = 0;
  queue_completion_count_ = 0;
  queue_tail_count_ = 0;
  fence_wait_interval_count_ = 0;
  host_recording_interval_count_ = 0;
  host_phase_interval_count_ = 0;
  if (next_capture_epoch_ == std::numeric_limits<std::uint64_t>::max())
    timing_overflow();
  capture_epoch_.store(++next_capture_epoch_, std::memory_order_release);
}

void ExecutionDiagnosticTimingOwner::end_capture() noexcept {
  capture_epoch_.store(0, std::memory_order_release);
  for (;;) {
    const auto active = active_records_.load(std::memory_order_acquire);
    if (!active)
      break;
    active_records_.wait(active, std::memory_order_relaxed);
  }
}

bool ExecutionDiagnosticTimingOwner::try_begin_record(
    std::uint64_t expected_capture_epoch) noexcept {
  const auto epoch = capture_epoch_.load(std::memory_order_acquire);
  if (!epoch || (expected_capture_epoch && expected_capture_epoch != epoch))
    return false;
  active_records_.fetch_add(1, std::memory_order_acq_rel);
  const auto confirmed = capture_epoch_.load(std::memory_order_acquire);
  if (confirmed == epoch &&
      (!expected_capture_epoch || expected_capture_epoch == confirmed))
    return true;
  finish_record();
  return false;
}

void ExecutionDiagnosticTimingOwner::finish_record() noexcept {
  const auto previous = active_records_.fetch_sub(1, std::memory_order_acq_rel);
  if (!previous)
    timing_overflow();
  if (previous == 1)
    active_records_.notify_all();
}

ExecutionDiagnosticTimingSnapshot
ExecutionDiagnosticTimingOwner::snapshot() const noexcept {
  ExecutionDiagnosticTimingSnapshot result{};
  for (std::size_t index = 0; index < result.size(); ++index) {
    const auto stage = static_cast<ExecutionDiagnosticStage>(index);
    result[index] = {
        stage, execution_diagnostic_stage_clock(stage),
        entries_[index].count.load(std::memory_order_relaxed),
        entries_[index].total_nanoseconds.load(std::memory_order_relaxed),
        entries_[index].maximum_nanoseconds.load(std::memory_order_relaxed),
        entries_[index].thread_cpu_samples.load(std::memory_order_relaxed),
        entries_[index].thread_cpu_nanoseconds.load(std::memory_order_relaxed)};
  }
  return result;
}

std::optional<ExecutionStatusTimingSample>
ExecutionDiagnosticTimingOwner::try_status_sample() const {
  ExecutionStatusTimingSample result;
  const auto epoch = capture_epoch();
  if (!epoch)
    return std::nullopt;
  result.devices.reserve(kExecutionDiagnosticDeviceCapacity);
  result.transfers.reserve(kExecutionDiagnosticTransferCapacity);
  result.batches.reserve(kExecutionDiagnosticBatchCapacity);
  result.fence_waits.reserve(kExecutionDiagnosticFenceWaitCapacity);
  {
    // O(fixed group capacity), with no interval, queue or query traversal.
    // A live reader never blocks a recording owner waiting for this lock.
    std::unique_lock lock(observation_mutex_, std::try_to_lock);
    if (!lock.owns_lock() || capture_epoch() != epoch)
      return std::nullopt;
    const auto copy_occupied = [](const auto &groups, auto &destination) {
      for (const auto &row : groups)
        if (row.occupied)
          destination.push_back(row);
    };
    result.captured_at = std::chrono::steady_clock::now();
    result.epoch = epoch;
    copy_occupied(observations_.devices, result.devices);
    copy_occupied(observations_.transfers, result.transfers);
    copy_occupied(observations_.batches, result.batches);
    copy_occupied(observations_.fence_waits, result.fence_waits);
    result.dropped_device_keys = observations_.dropped_device_keys;
    result.dropped_transfer_keys = observations_.dropped_transfer_keys;
    result.dropped_batch_keys = observations_.dropped_batch_keys;
    result.dropped_batch_histogram_groups = observations_.dropped_batch_histogram_groups;
    result.dropped_fence_wait_keys = observations_.dropped_fence_wait_keys;
  }
  // Fixed stage counters independently accumulate while the process runs.
  // Verify the capture epoch again to exclude a concurrent begin/reset.
  result.stages = snapshot();
  if (capture_epoch() != epoch)
    return std::nullopt;
  return result;
}

std::vector<ExecutionDiagnosticDeviceInterval>
ExecutionDiagnosticTimingOwner::device_intervals_snapshot() const {
  std::lock_guard lock(observation_mutex_);
  return {device_intervals_.begin(),
          device_intervals_.begin() +
              static_cast<std::ptrdiff_t>(device_interval_count_)};
}

std::vector<ExecutionDiagnosticQueueTailEvent>
ExecutionDiagnosticTimingOwner::queue_tails_snapshot() const {
  std::lock_guard lock(observation_mutex_);
  return {queue_tails_.begin(),
          queue_tails_.begin() +
              static_cast<std::ptrdiff_t>(queue_tail_count_)};
}

std::vector<ExecutionDiagnosticQueueSubmissionEvent>
ExecutionDiagnosticTimingOwner::queue_submissions_snapshot() const {
  std::lock_guard lock(observation_mutex_);
  return {queue_submissions_.begin(),
          queue_submissions_.begin() +
              static_cast<std::ptrdiff_t>(queue_submission_count_)};
}

std::vector<ExecutionDiagnosticQueueCompletionEvent>
ExecutionDiagnosticTimingOwner::queue_completions_snapshot() const {
  // Copy only captured observations; this post-capture export never queries
  // the device or changes which submission a completion covers.
  // observation_mutex_ protects the bounded captured prefix. Copy/allocation
  // costs O(C) for C recorded completions, without nested locks or GPU waits;
  // callers export after capture, outside the measured producer path.
  std::lock_guard lock(observation_mutex_);
  return {queue_completions_.begin(),
          queue_completions_.begin() +
              static_cast<std::ptrdiff_t>(queue_completion_count_)};
}

std::vector<ExecutionDiagnosticHostRecordingInterval>
ExecutionDiagnosticTimingOwner::host_recording_intervals_snapshot() const {
  std::lock_guard lock(observation_mutex_);
  return {host_recording_intervals_.begin(),
          host_recording_intervals_.begin() +
              static_cast<std::ptrdiff_t>(host_recording_interval_count_)};
}

std::vector<ExecutionDiagnosticHostPhaseInterval>
ExecutionDiagnosticTimingOwner::host_phase_intervals_snapshot() const {
  // O(N) post-capture copy; no nested locks or GPU calls.
  std::lock_guard lock(observation_mutex_);
  return {host_phase_intervals_.begin(), host_phase_intervals_.begin() +
          static_cast<std::ptrdiff_t>(host_phase_interval_count_)};
}

std::vector<ExecutionDiagnosticFenceWaitObservation>
ExecutionDiagnosticTimingOwner::fence_wait_intervals_snapshot() const {
  std::lock_guard lock(observation_mutex_);
  return {fence_wait_intervals_.begin(),
          fence_wait_intervals_.begin() +
              static_cast<std::ptrdiff_t>(fence_wait_interval_count_)};
}

ExecutionDiagnosticObservationSnapshot
ExecutionDiagnosticTimingOwner::observation_snapshot() const noexcept {
  ExecutionDiagnosticTimingScope projection(
      ExecutionDiagnosticStage::DiagnosticSnapshotProjection);
  // For the bounded runtime/role tables and N captured events: sorting is
  // O(N log N), while repeated overlap queries can rescan intervals, giving
  // an O(N^2) conservative worst-case bound; temporary storage is O(N).
  // Allocation and aggregation remain under this lock until the copied
  // program join below. Live recorders can block here; no GPU/driver wait or
  // log I/O occurs inside this lock. The timers measure this existing work.
  std::unique_lock lock(observation_mutex_);
  // Observe the diagnostic reporter itself: live producers share this mutex
  // with the bounded-copy, sorting and timeline work below. These fixed-stage
  // totals never reacquire observation_mutex_ or append a raw phase interval.
  std::optional<ExecutionDiagnosticTimingScope> locked_aggregation(
      std::in_place, ExecutionDiagnosticStage::DiagnosticSnapshotLockedAggregation);
  auto result = observations_;
  try {
    result.queue_gaps.reserve(kExecutionDiagnosticQueueGapCapacity);
  } catch (...) {
    timing_overflow();
  }
  std::copy_n(device_intervals_.begin(), device_interval_count_,
              device_interval_scratch_.begin());
  auto begin = device_interval_scratch_.begin();
  const auto end = begin + static_cast<std::ptrdiff_t>(device_interval_count_);

  // Group the captured prefix under the observation lock. Producers may still
  // be active; the live aggregate and this captured-detail view stay distinct.
  std::sort(begin, end, device_detail_less);
  std::size_t detail_count = 0;
  for (auto current = begin; current != end;) {
    const auto group_end =
        std::find_if(std::next(current), end, [&](const auto &value) {
          return !same_device_detail(*current, value);
        });
    if (current->detail != VulkanDeviceOperationDetail{})
      ++detail_count;
    current = group_end;
  }
  try {
    result.device_details.reserve(detail_count);
  } catch (...) {
    timing_overflow();
  }
  for (auto current = begin; current != end;) {
    const auto group_end =
        std::find_if(std::next(current), end, [&](const auto &value) {
          return !same_device_detail(*current, value);
        });
    if (current->detail != VulkanDeviceOperationDetail{}) {
      ExecutionDiagnosticDeviceDetailSnapshot detail;
      detail.runtime_identity = current->runtime_identity;
      detail.operation = current->operation;
      detail.detail = current->detail;
      detail.timed_operations = static_cast<std::uint64_t>(group_end - current);
      for (auto interval = current; interval != group_end; ++interval)
        checked_add(detail.total_device_nanoseconds,
                    ticks_to_nanoseconds(interval->elapsed_ticks,
                                         interval->timestamp_period));
      result.device_details.push_back(detail);
    }
    current = group_end;
  }

  std::sort(begin, end, [](const auto &left, const auto &right) {
    if (left.runtime_identity != right.runtime_identity)
      return left.runtime_identity < right.runtime_identity;
    return (left.start_tick & left.tick_mask) <
           (right.start_tick & right.tick_mask);
  });

  std::size_t timeline_index = 0;
  std::size_t transfer_timeline_index = 0;
  for (auto runtime_begin = begin; runtime_begin != end;) {
    const auto runtime_identity = runtime_begin->runtime_identity;
    auto runtime_end = std::find_if(runtime_begin, end, [&](const auto &value) {
      return value.runtime_identity != runtime_identity;
    });
    const auto temporal_state =
        build_diagnostic_temporal_state(runtime_begin, runtime_end);
    if (timeline_index == result.device_timelines.size()) {
      checked_add(result.dropped_device_intervals,
                  static_cast<std::uint64_t>(runtime_end - runtime_begin));
      runtime_begin = runtime_end;
      continue;
    }
    const auto tick_mask = runtime_begin->tick_mask;
    const auto timestamp_period = runtime_begin->timestamp_period;
    auto &timeline = result.device_timelines[timeline_index++];
    timeline.occupied = true;
    timeline.runtime_identity = runtime_identity;
    std::vector<ExecutionDiagnosticQueueSubmissionEvent> submitted;
    std::vector<ExecutionDiagnosticQueueCompletionEvent> completed;
    std::vector<ExecutionDiagnosticQueueTailEvent> tails;
    for (std::size_t index = 0; index < queue_submission_count_; ++index)
      if (queue_submissions_[index].runtime_identity == runtime_identity)
        submitted.push_back(queue_submissions_[index]);
    for (std::size_t index = 0; index < queue_completion_count_; ++index)
      if (queue_completions_[index].runtime_identity == runtime_identity)
        completed.push_back(queue_completions_[index]);
    for (std::size_t index = 0; index < queue_tail_count_; ++index)
      if (queue_tails_[index].runtime_identity == runtime_identity)
        tails.push_back(queue_tails_[index]);
    std::sort(submitted.begin(), submitted.end(),
              [](const auto &left, const auto &right) {
                return left.sequence < right.sequence;
              });
    std::sort(completed.begin(), completed.end(),
              [](const auto &left, const auto &right) {
                return left.covering_sequence < right.covering_sequence;
              });
    std::sort(tails.begin(), tails.end(),
              [](const auto &left, const auto &right) {
                return left.sequence < right.sequence;
              });
    timeline.recorded_queue_submission_events = submitted.size();
    timeline.recorded_queue_tail_events = tails.size();
    // Completion observations prove an empty queue prefix on the host clock.
    // Keep extrapolated device tails as estimates: maxDeviation describes the
    // calibration call, not all later device/host drift. Mixing the two as
    // certified constraints can make the lower bound exceed the upper bound.
    const QueueCompletionObservations completion_observations(completed);
    for (std::size_t index = 1; index < submitted.size(); ++index) {
      const auto &previous = submitted[index - 1];
      const auto &next = submitted[index];
      if (next.sequence != previous.sequence + 1)
        continue;
      checked_add(timeline.consecutive_submission_pairs, 1);
      const auto tail =
          std::lower_bound(tails.begin(), tails.end(), previous.sequence,
                           [](const auto &event, std::uint64_t sequence) {
                             return event.sequence < sequence;
                           });
      std::uint64_t tail_estimate = 0;
      std::uint64_t tail_uncertainty = 0;
      if (tail != tails.end() && tail->sequence == previous.sequence &&
          tail->calibration_host_nanoseconds) {
        const auto delta =
            tick_delta(tail->calibration_device_tick,
                       tail->device_tick & tail->tick_mask, tail->tick_mask);
        tail_estimate = tail->calibration_host_nanoseconds +
                        ticks_to_nanoseconds(delta, tail->timestamp_period);
        tail_uncertainty = tail->calibration_max_deviation_nanoseconds;
        if (next.submit_begin_host_nanoseconds > tail_estimate)
          checked_add(timeline.queue_empty_estimated_nanoseconds,
                      next.submit_begin_host_nanoseconds - tail_estimate);
        checked_add(timeline.queue_empty_uncertainty_nanoseconds,
                    tail_uncertainty);
      } else {
        checked_add(timeline.submission_pairs_without_tail, 1);
      }
      const auto next_tail =
          std::lower_bound(tails.begin(), tails.end(), next.sequence,
                           [](const auto &event, std::uint64_t sequence) {
                             return event.sequence < sequence;
                           });
      if (tail != tails.end() && tail->sequence == previous.sequence &&
          next_tail != tails.end() && next_tail->sequence == next.sequence &&
          tail->tick_mask == next_tail->tick_mask &&
          tail->timestamp_period == next_tail->timestamp_period) {
        checked_add(timeline.queue_timestamp_pairs, 1);
        const auto device_gap = tick_delta(
            tail->device_tick & tail->tick_mask,
            next_tail->start_device_tick & tail->tick_mask, tail->tick_mask);
        if (usable_device_clock_sample(0, device_gap, tail->tick_mask,
                                       tail->timestamp_period))
          checked_add(timeline.queue_empty_device_nanoseconds,
                      ticks_to_nanoseconds(device_gap, tail->timestamp_period));
        else
          checked_add(timeline.queue_overlapping_timestamp_pairs, 1);
      }
      if (next.submit_begin_host_nanoseconds >
          previous.submit_end_host_nanoseconds)
        checked_add(timeline.empty_queue_upper_bound_nanoseconds,
                    next.submit_begin_host_nanoseconds -
                        previous.submit_end_host_nanoseconds);
      const auto observed = completion_observations.covering(previous.sequence);
      if (!observed) {
        checked_add(timeline.submission_pairs_without_completion_observation,
                    1);
        continue;
      }
      if (tail_estimate > observed &&
          tail_estimate - observed > tail_uncertainty) {
        checked_add(timeline.queue_tail_calibration_conflicts, 1);
        timeline.maximum_queue_tail_calibration_conflict_nanoseconds =
            std::max(
                timeline.maximum_queue_tail_calibration_conflict_nanoseconds,
                tail_estimate - observed - tail_uncertainty);
      }
      if (const auto empty =
              completion_observations.empty_between(previous, next))
        checked_add(timeline.definitely_empty_queue_nanoseconds,
                    empty->end - empty->begin);
    }
    timeline.timed_operations =
        static_cast<std::uint64_t>(runtime_end - runtime_begin);
    timeline.first_operation_sequence =
        std::numeric_limits<std::uint64_t>::max();
    timeline.timestamp_modulus_nanoseconds =
        timestamp_modulus_nanoseconds(tick_mask, timestamp_period);
    timeline.calibration_device_tick = runtime_begin->calibration_device_tick;
    timeline.calibration_host_nanoseconds =
        runtime_begin->calibration_host_nanoseconds;
    timeline.calibration_max_deviation_nanoseconds = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> queue_submissions;
    queue_submissions.reserve(
        static_cast<std::size_t>(runtime_end - runtime_begin));
    std::uint64_t previous_calibration_sequence = 0;
    for (auto interval = runtime_begin; interval != runtime_end; ++interval) {
      if (interval->tick_mask != tick_mask ||
          interval->timestamp_period != timestamp_period) {
        checked_add(timeline.out_of_order_intervals, 1);
        continue;
      }
      timeline.first_operation_sequence = std::min(
          timeline.first_operation_sequence, interval->operation_sequence);
      timeline.last_operation_sequence = std::max(
          timeline.last_operation_sequence, interval->operation_sequence);
      if (interval->calibration_submission_sequence != 0 &&
          interval->calibration_submission_sequence !=
              previous_calibration_sequence) {
        checked_add(timeline.calibration_samples, 1);
        previous_calibration_sequence =
            interval->calibration_submission_sequence;
      }
      if (interval->calibration_submission_sequence != 0 &&
          interval->queue_submission_sequence >=
              interval->calibration_submission_sequence)
        timeline.maximum_calibration_age_submissions =
            std::max(timeline.maximum_calibration_age_submissions,
                     interval->queue_submission_sequence -
                         interval->calibration_submission_sequence);
      timeline.calibration_max_deviation_nanoseconds =
          std::max(timeline.calibration_max_deviation_nanoseconds,
                   interval->calibration_max_deviation_nanoseconds);
      if (interval->queue_submission_sequence)
        queue_submissions.emplace_back(
            interval->queue_submission_sequence,
            interval->queue_submit_end_host_nanoseconds -
                interval->queue_submit_begin_host_nanoseconds);
    }
    std::sort(queue_submissions.begin(), queue_submissions.end());
    for (auto current = queue_submissions.begin();
         current != queue_submissions.end();) {
      const auto same_sequence_end = std::find_if(
          std::next(current), queue_submissions.end(), [&](const auto &value) {
            return value.first != current->first;
          });
      if (std::any_of(std::next(current), same_sequence_end,
                      [&](const auto &value) {
                        return value.second != current->second;
                      }))
        timing_overflow();
      checked_add(timeline.queue_submissions, 1);
      checked_add(timeline.queue_submit_nanoseconds, current->second);
      current = same_sequence_end;
    }

    auto origin = runtime_begin;
    std::uint64_t largest_gap = 0;
    for (auto interval = runtime_begin; interval != runtime_end; ++interval) {
      const auto next = std::next(interval) == runtime_end
                            ? runtime_begin
                            : std::next(interval);
      const auto gap = tick_delta(interval->start_tick & tick_mask,
                                  next->start_tick & tick_mask, tick_mask);
      if (gap > largest_gap) {
        largest_gap = gap;
        origin = next;
      }
    }
    const auto origin_tick = origin->start_tick & tick_mask;
    // Separate calibrations can straddle a device reset. A combined timeline
    // is meaningful only when all of its offsets fit one forward window.
    const auto fits_window = [&](const auto &interval) {
      const auto offset =
          tick_delta(origin_tick, interval.start_tick, tick_mask);
      return offset <= tick_mask / 2 &&
             usable_device_clock_sample(0, offset + interval.elapsed_ticks,
                                        tick_mask, timestamp_period);
    };
    if (!std::all_of(runtime_begin, runtime_end, fits_window)) {
      checked_add(result.dropped_device_intervals, runtime_end - runtime_begin);
      runtime_begin = runtime_end;
      continue;
    }
    std::vector<ExecutionDiagnosticInterval> compute_intervals;
    std::vector<ExecutionDiagnosticInterval> mapped_device_intervals;
    std::vector<ExecutionDiagnosticInterval> mapped_compute_intervals;
    std::vector<ExecutionDiagnosticInterval>
        mapped_compute_lower_bound_intervals;
    std::uint64_t mapped_device_endpoint_uncertainty = 0;
    std::array<std::vector<ExecutionDiagnosticInterval>,
               kExecutionDiagnosticTransferDirectionCount>
        transfer_intervals;
    std::array<std::vector<std::uint64_t>,
               kExecutionDiagnosticTransferDirectionCount>
        transfer_durations;
    std::array<std::uint64_t, kExecutionDiagnosticTransferDirectionCount>
        transfer_regions{};
    std::array<std::uint64_t, kExecutionDiagnosticTransferDirectionCount>
        transfer_bytes{};
    for (auto interval = runtime_begin; interval != runtime_end; ++interval) {
      const auto start = ticks_to_nanoseconds(
          tick_delta(origin_tick, interval->start_tick & tick_mask, tick_mask),
          timestamp_period);
      const auto duration =
          ticks_to_nanoseconds(interval->elapsed_ticks, timestamp_period);
      if (duration > std::numeric_limits<std::uint64_t>::max() - start)
        timing_overflow();
      const ExecutionDiagnosticInterval normalized{start, start + duration};
      std::optional<ExecutionDiagnosticInterval> mapped_interval;
      if (interval->calibration_host_nanoseconds != 0 &&
          interval->calibration_submission_sequence != 0) {
        const auto mapped_start =
            calibrated_host_time(*interval, interval->start_tick);
        if (duration > std::numeric_limits<std::uint64_t>::max() - mapped_start)
          timing_overflow();
        mapped_interval = {mapped_start, mapped_start + duration};
        mapped_device_intervals.push_back(*mapped_interval);
        checked_add(mapped_device_endpoint_uncertainty,
                    interval->calibration_max_deviation_nanoseconds);
        checked_add(mapped_device_endpoint_uncertainty,
                    interval->calibration_max_deviation_nanoseconds);
      }
      const auto direction = transfer_direction(interval->operation.kind);
      if (!direction) {
        compute_intervals.push_back(normalized);
        if (mapped_interval) {
          mapped_compute_intervals.push_back(*mapped_interval);
          const auto deviation =
              interval->calibration_max_deviation_nanoseconds;
          if (mapped_interval->begin <=
                  std::numeric_limits<std::uint64_t>::max() - deviation &&
              mapped_interval->begin + deviation < mapped_interval->end &&
              mapped_interval->end - (mapped_interval->begin + deviation) >
                  deviation)
            mapped_compute_lower_bound_intervals.push_back(
                {mapped_interval->begin + deviation,
                 mapped_interval->end - deviation});
        }
        continue;
      }
      const auto index = static_cast<std::size_t>(*direction);
      transfer_intervals[index].push_back(normalized);
      transfer_durations[index].push_back(duration);
      checked_add(transfer_regions[index], interval->detail.copy_regions);
      checked_add(transfer_bytes[index], interval->detail.transfer_bytes);
    }
    const auto merged_compute = merge_intervals(std::move(compute_intervals));
    const auto merged_mapped_compute =
        merge_intervals(std::move(mapped_compute_intervals));
    const auto merged_mapped_compute_lower_bound =
        merge_intervals(std::move(mapped_compute_lower_bound_intervals));
    for (auto &transfer : result.transfers) {
      if (!transfer.occupied)
        continue;
      std::vector<ExecutionDiagnosticInterval> direct_writes;
      for (std::size_t index = 0; index != host_transfer_interval_count_;
           ++index) {
        const auto &write = host_transfer_intervals_[index];
        if (write.runtime_identity != runtime_identity ||
            write.direction != transfer.direction ||
            write.bridge_kind != transfer.bridge_kind)
          continue;
        const ExecutionDiagnosticInterval interval{write.begin_host_nanoseconds,
                                                   write.end_host_nanoseconds};
        direct_writes.push_back(interval);
        checked_add(transfer.direct_write_intervals, 1);
        checked_add(transfer.direct_write_nanoseconds,
                    interval.end - interval.begin);
        const std::vector<ExecutionDiagnosticInterval> one{interval};
        const auto overlap =
            interval_intersection_nanoseconds(one, merged_mapped_compute);
        if (overlap)
          checked_add(transfer.direct_write_intervals_overlapping_compute, 1);
        checked_add(transfer.direct_write_overlap_compute_nanoseconds, overlap);
      }
      const auto merged_writes = merge_intervals(std::move(direct_writes));
      checked_add(transfer.direct_write_overlap_compute_lower_bound_nanoseconds,
                  interval_intersection_nanoseconds(
                      merged_writes, merged_mapped_compute_lower_bound));
    }
    std::array<std::vector<ExecutionDiagnosticInterval>,
               kExecutionDiagnosticTransferDirectionCount>
        merged_transfers;
    for (std::size_t direction = 0;
         direction != kExecutionDiagnosticTransferDirectionCount; ++direction)
      merged_transfers[direction] =
          merge_intervals(std::move(transfer_intervals[direction]));
    for (std::size_t direction = 0;
         direction != kExecutionDiagnosticTransferDirectionCount; ++direction) {
      if (transfer_durations[direction].empty())
        continue;
      if (transfer_timeline_index == result.device_transfer_timelines.size())
        timing_overflow();
      auto &entry = result.device_transfer_timelines[transfer_timeline_index++];
      entry.occupied = true;
      entry.runtime_identity = runtime_identity;
      entry.direction =
          static_cast<ExecutionDiagnosticTransferDirection>(direction);
      entry.timed_batches = transfer_durations[direction].size();
      entry.copy_regions = transfer_regions[direction];
      entry.bytes = transfer_bytes[direction];
      for (const auto duration : transfer_durations[direction])
        checked_add(entry.summed_nanoseconds, duration);
      for (const auto &interval : merged_transfers[direction])
        checked_add(entry.union_nanoseconds, interval.end - interval.begin);
      entry.overlap_compute_nanoseconds = interval_intersection_nanoseconds(
          merged_transfers[direction], merged_compute);
      std::vector<ExecutionDiagnosticInterval> other_transfers;
      for (std::size_t other = 0;
           other != kExecutionDiagnosticTransferDirectionCount; ++other)
        if (other != direction)
          other_transfers.insert(other_transfers.end(),
                                 merged_transfers[other].begin(),
                                 merged_transfers[other].end());
      const auto merged_other = merge_intervals(std::move(other_transfers));
      entry.overlap_other_transfer_nanoseconds =
          interval_intersection_nanoseconds(merged_transfers[direction],
                                            merged_other);
      std::sort(transfer_durations[direction].begin(),
                transfer_durations[direction].end());
      const auto &durations = transfer_durations[direction];
      entry.minimum_nanoseconds = durations.front();
      entry.median_nanoseconds = nearest_rank(durations, 50);
      entry.p90_nanoseconds = nearest_rank(durations, 90);
      entry.p99_nanoseconds = nearest_rank(durations, 99);
      entry.maximum_nanoseconds = durations.back();
    }
    const auto merged_mapped_device =
        merge_intervals(std::move(mapped_device_intervals));
    for (auto &fence : result.fence_waits) {
      if (!fence.occupied || fence.runtime_identity != runtime_identity)
        continue;
      std::vector<ExecutionDiagnosticInterval> waits;
      for (std::size_t index = 0; index != fence_wait_interval_count_;
           ++index) {
        const auto &wait = fence_wait_intervals_[index];
        if (!wait.pre_signaled && wait.runtime_identity == runtime_identity &&
            wait.role == fence.role)
          waits.push_back(
              {wait.begin_host_nanoseconds, wait.end_host_nanoseconds});
      }
      const auto merged_waits = merge_intervals(std::move(waits));
      for (const auto &wait : merged_waits)
        checked_add(fence.blocking_union_nanoseconds, wait.end - wait.begin);
      fence.overlap_device_work_nanoseconds =
          interval_intersection_nanoseconds(merged_waits, merged_mapped_device);
      fence.overlap_clock_uncertainty_nanoseconds = std::min(
          fence.blocking_union_nanoseconds, mapped_device_endpoint_uncertainty);
    }
    std::uint64_t union_end = 0;
    const ExecutionDiagnosticDeviceInterval *covering_interval = nullptr;
    bool first = true;
    std::uint64_t previous_sequence = 0;
    for (auto offset = std::size_t{0};
         offset < static_cast<std::size_t>(runtime_end - runtime_begin);
         ++offset) {
      const auto origin_offset =
          static_cast<std::size_t>(origin - runtime_begin);
      const auto runtime_count =
          static_cast<std::size_t>(runtime_end - runtime_begin);
      auto interval =
          runtime_begin +
          static_cast<std::ptrdiff_t>((origin_offset + offset) % runtime_count);
      if (interval->tick_mask != tick_mask ||
          interval->timestamp_period != timestamp_period)
        continue;
      const auto start =
          tick_delta(origin_tick, interval->start_tick & tick_mask, tick_mask);
      if (interval->elapsed_ticks >
          std::numeric_limits<std::uint64_t>::max() - start)
        timing_overflow();
      const auto finish = start + interval->elapsed_ticks;
      if (!first && interval->operation_sequence < previous_sequence)
        checked_add(timeline.out_of_order_intervals, 1);
      previous_sequence = interval->operation_sequence;
      if (first || start > union_end) {
        if (!first) {
          const auto gap_nanoseconds =
              ticks_to_nanoseconds(start - union_end, timestamp_period);
          checked_add(timeline.idle_nanoseconds, gap_nanoseconds);
          if (!covering_interval)
            timing_overflow();
          const auto assessment = assess_queue_gap_submission(
              *covering_interval, *interval, gap_nanoseconds);
          const auto temporal = assess_queue_gap_temporal_state(
              temporal_state, *covering_interval, *interval, assessment,
              gap_nanoseconds);
          checked_add(timeline.before_submit_call_gap_nanoseconds,
                      assessment.before_submit_call_nanoseconds);
          checked_add(timeline.submit_call_overlap_gap_nanoseconds,
                      assessment.submit_call_overlap_nanoseconds);
          checked_add(timeline.after_submit_return_gap_nanoseconds,
                      assessment.after_submit_return_nanoseconds);
          checked_add(timeline.clock_uncertainty_nanoseconds,
                      assessment.uncertainty_nanoseconds);
          checked_add(timeline.clock_residual_nanoseconds,
                      assessment.calibration_residual_nanoseconds);
          checked_add(timeline.outstanding_submission_gap_nanoseconds,
                      temporal.outstanding_submission_nanoseconds);
          checked_add(
              timeline.at_least_two_outstanding_submissions_gap_nanoseconds,
              temporal.at_least_two_outstanding_submissions_nanoseconds);
          checked_add(
              timeline
                  .no_outstanding_recorded_independent_cohort_gap_nanoseconds,
              temporal.no_outstanding_recorded_independent_cohort_nanoseconds);
          checked_add(
              timeline
                  .no_outstanding_unrecorded_independent_cohort_gap_nanoseconds,
              temporal
                  .no_outstanding_unrecorded_independent_cohort_nanoseconds);
          checked_add(
              timeline.no_outstanding_no_independent_cohort_gap_nanoseconds,
              temporal.no_outstanding_no_independent_cohort_nanoseconds);
          checked_add(timeline.temporal_state_unclassified_gap_nanoseconds,
                      temporal.unclassified_nanoseconds);
          timeline.maximum_submitted_gpu_cohort_limit = std::max(
              timeline.maximum_submitted_gpu_cohort_limit,
              interval->submission_pipeline.submitted_gpu_cohort_limit);
          const auto depth =
              interval->submission_pipeline.active_submitted_gpu_cohorts;
          if (assessment.before_submit_call_nanoseconds != 0) {
            if (depth < timeline.before_submit_gap_counts_by_active_cohort_depth
                            .size()) {
              checked_add(
                  timeline
                      .before_submit_gap_counts_by_active_cohort_depth[depth],
                  1);
              checked_add(
                  timeline.before_submit_gap_nanoseconds_by_active_cohort_depth
                      [depth],
                  assessment.before_submit_call_nanoseconds);
            } else {
              checked_add(timeline.before_submit_cohort_depth_overflow_gaps, 1);
              checked_add(
                  timeline.before_submit_cohort_depth_overflow_nanoseconds,
                  assessment.before_submit_call_nanoseconds);
            }
          }
          if (assessment.after_submit_return_nanoseconds != 0) {
            if (depth <
                timeline.post_submit_gap_counts_by_active_cohort_depth.size()) {
              checked_add(
                  timeline.post_submit_gap_counts_by_active_cohort_depth[depth],
                  1);
              checked_add(
                  timeline.post_submit_gap_nanoseconds_by_active_cohort_depth
                      [depth],
                  assessment.after_submit_return_nanoseconds);
            } else {
              checked_add(timeline.submitted_cohort_depth_overflow_gaps, 1);
              checked_add(timeline.submitted_cohort_depth_overflow_nanoseconds,
                          assessment.after_submit_return_nanoseconds);
            }
          }
          timeline.maximum_calibration_residual_nanoseconds =
              std::max(timeline.maximum_calibration_residual_nanoseconds,
                       assessment.calibration_residual_nanoseconds);
          switch (assessment.relation) {
          case ExecutionDiagnosticSubmissionGapRelation::SameSubmission:
            checked_add(timeline.same_submission_gaps, 1);
            checked_add(timeline.same_submission_gap_nanoseconds,
                        gap_nanoseconds);
            break;
          case ExecutionDiagnosticSubmissionGapRelation::
              SubmitCompletedBeforeGap:
            checked_add(timeline.submit_completed_before_gap_gaps, 1);
            break;
          case ExecutionDiagnosticSubmissionGapRelation::SubmitCallOverlapsGap:
            checked_add(timeline.submit_call_overlaps_gap_gaps, 1);
            break;
          case ExecutionDiagnosticSubmissionGapRelation::SubmitStartedAfterGap:
            checked_add(timeline.submit_started_after_gap_gaps, 1);
            break;
          case ExecutionDiagnosticSubmissionGapRelation::Unmatched:
            checked_add(timeline.unmatched_submission_gaps, 1);
            checked_add(timeline.unmatched_submission_gap_nanoseconds,
                        gap_nanoseconds);
            break;
          }
          record_queue_gap(result, runtime_identity, *covering_interval,
                           *interval, gap_nanoseconds, assessment, temporal);
        }
        checked_add(
            timeline.busy_nanoseconds,
            ticks_to_nanoseconds(interval->elapsed_ticks, timestamp_period));
        covering_interval = &*interval;
      } else if (finish > union_end) {
        checked_add(timeline.busy_nanoseconds,
                    ticks_to_nanoseconds(finish - union_end, timestamp_period));
        covering_interval = &*interval;
      }
      union_end = std::max(union_end, finish);
      first = false;
    }
    runtime_begin = runtime_end;
  }
  // Under the existing observation lock: O(R * (I+T) log(I+T)) work and
  // O(I+T) scratch for R runtimes, I intervals and T completed queue tails.
  // No GPU wait, driver call or log I/O; concurrent recorders wait for snapshot.
  // Whole retained submissions have boundary timestamps even when individual
  // kernels only feed the runtime aggregate table. Union those ranges with
  // operation intervals; adding their durations would double-count transfers
  // and kernels nested inside the same submission. No synthetic kernel ID is
  // introduced: these timestamps describe queue occupancy only.
  std::vector<std::uint64_t> tail_runtimes;
  for (std::size_t index = 0; index < queue_tail_count_; ++index)
    tail_runtimes.push_back(queue_tails_[index].runtime_identity);
  std::sort(tail_runtimes.begin(), tail_runtimes.end());
  tail_runtimes.erase(std::unique(tail_runtimes.begin(), tail_runtimes.end()),
                      tail_runtimes.end());
  for (const auto runtime : tail_runtimes) {
    const auto first_tail = std::find_if(queue_tails_.begin(),
        queue_tails_.begin() + queue_tail_count_,
        [&](const auto &tail) { return tail.runtime_identity == runtime; });
    const auto mask = first_tail->tick_mask;
    const auto period = first_tail->timestamp_period;
    auto origin = first_tail->start_device_tick & mask;
    const auto earlier = [&](std::uint64_t tick) {
      tick &= mask;
      if (tick_delta(origin, tick, mask) > mask / 2)
        origin = tick;
    };
    for (std::size_t i = 0; i < queue_tail_count_; ++i)
      if (queue_tails_[i].runtime_identity == runtime)
        earlier(queue_tails_[i].start_device_tick);
    for (std::size_t i = 0; i < device_interval_count_; ++i)
      if (device_intervals_[i].runtime_identity == runtime)
        earlier(device_intervals_[i].start_tick);
    std::vector<ExecutionDiagnosticInterval> occupancy;
    const auto append = [&](std::uint64_t start, std::uint64_t duration,
                            std::uint64_t tick_mask, double timestamp_period) {
      if (tick_mask != mask || timestamp_period != period)
        timing_overflow();
      const auto offset = tick_delta(origin, start & mask, mask);
      if (offset > mask / 2 ||
          !usable_device_clock_sample(0, offset + duration, mask, period))
        return;
      auto finish = offset;
      checked_add(finish, duration);
      occupancy.push_back({offset, finish});
    };
    std::size_t tail_count = 0;
    for (std::size_t i = 0; i < queue_tail_count_; ++i) {
      const auto &tail = queue_tails_[i];
      if (tail.runtime_identity == runtime) {
        append(tail.start_device_tick,
               tick_delta(tail.start_device_tick & mask, tail.device_tick & mask, mask),
               tail.tick_mask, tail.timestamp_period);
        ++tail_count;
      }
    }
    for (std::size_t i = 0; i < device_interval_count_; ++i) {
      const auto &interval = device_intervals_[i];
      if (interval.runtime_identity == runtime)
        append(interval.start_tick, interval.elapsed_ticks,
               interval.tick_mask, interval.timestamp_period);
    }
    std::sort(occupancy.begin(), occupancy.end(), [](const auto &a, const auto &b) {
      return a.begin < b.begin;
    });
    const auto united = union_execution_diagnostic_intervals(occupancy.data(), occupancy.size());
    auto timeline = std::find_if(result.device_timelines.begin(), result.device_timelines.end(),
        [&](const auto &value) { return value.occupied && value.runtime_identity == runtime; });
    if (timeline == result.device_timelines.end()) {
      timeline = std::find_if(result.device_timelines.begin(), result.device_timelines.end(),
                              [](const auto &value) { return !value.occupied; });
      if (timeline == result.device_timelines.end()) {
        checked_add(result.dropped_device_intervals, tail_count);
        continue;
      }
      timeline->occupied = true;
      timeline->runtime_identity = runtime;
      timeline->recorded_queue_tail_events = tail_count;
      timeline->queue_empty_device_nanoseconds = ticks_to_nanoseconds(united.idle, period);
    }
    timeline->busy_nanoseconds = ticks_to_nanoseconds(united.busy, period);
  }
  // Copy the bounded captured prefix while serialized (O(H+Q) copy/storage).
  // Join/sort/intersection work below owns these copies and cannot hold up a
  // submitting producer on this mutex. No nested lock or device wait is added.
  const std::vector phases(host_phase_intervals_.begin(),
                           host_phase_intervals_.begin() +
                               host_phase_interval_count_);
  const std::vector submitted(queue_submissions_.begin(),
                              queue_submissions_.begin() +
                                  queue_submission_count_);
  const std::vector completed(queue_completions_.begin(),
                              queue_completions_.begin() +
                                  queue_completion_count_);
  lock.unlock();
  locked_aggregation.reset();
  result.programs = collect_program_observations(phases);
  correlate_program_queue_gaps(result.programs, submitted, completed);
  return result;
}

ExecutionDiagnosticTimingSession::ExecutionDiagnosticTimingSession(
    bool enabled, std::size_t device_interval_capacity,
    bool capture_immediately, std::size_t diagnostic_cohort_size,
    bool stage_rendezvous, bool queue_only)
    : owner_(enabled ? device_interval_capacity : 0,
             enabled ? diagnostic_cohort_size : 0, enabled && stage_rendezvous),
      enabled_(enabled), queue_only_(queue_only) {
  if (!enabled && (diagnostic_cohort_size != 0 || stage_rendezvous))
    throw std::invalid_argument(
        "diagnostic progression control requires diagnostic timing");
  if (queue_only_ && (!enabled_ || diagnostic_cohort_size || stage_rendezvous))
    throw std::invalid_argument("queue-only timing requires its own session");
  if (!enabled_)
    return;
  if (queue_only_ && active_owner.load(std::memory_order_acquire))
    throw std::logic_error("full diagnostic timing is already active");
  if (!queue_only_ && active_queue_owner.load(std::memory_order_acquire))
    throw std::logic_error("queue-only diagnostic timing is already active");
  ExecutionDiagnosticTimingOwner *expected = nullptr;
  auto &selected_owner = queue_only_ ? active_queue_owner : active_owner;
  if (!selected_owner.compare_exchange_strong(expected, &owner_,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire))
    throw std::logic_error("execution diagnostic timing is already active");
  if (capture_immediately)
    owner_.begin_capture();
}

ExecutionDiagnosticTimingSession::~ExecutionDiagnosticTimingSession() {
  if (!enabled_)
    return;
  owner_.end_capture();
  auto *expected = &owner_;
  auto &selected_owner = queue_only_ ? active_queue_owner : active_owner;
  if (!selected_owner.compare_exchange_strong(expected, nullptr,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire))
    ::vulformer::process_fatal_invariant("execution diagnostic session lost its active owner");
}

void ExecutionDiagnosticTimingSession::begin_capture() noexcept {
  if (enabled_)
    owner_.begin_capture();
}

void ExecutionDiagnosticTimingSession::end_capture() noexcept {
  if (enabled_)
    owner_.end_capture();
}

ExecutionDiagnosticTimingSnapshot
ExecutionDiagnosticTimingSession::snapshot() const noexcept {
  return owner_.snapshot();
}

ExecutionDiagnosticObservationSnapshot
ExecutionDiagnosticTimingSession::observation_snapshot() const noexcept {
  return owner_.observation_snapshot();
}

std::optional<ExecutionStatusTimingSample>
ExecutionDiagnosticTimingSession::try_status_sample() const {
  return owner_.try_status_sample();
}

std::vector<ExecutionDiagnosticDeviceInterval>
ExecutionDiagnosticTimingSession::device_intervals_snapshot() const {
  return owner_.device_intervals_snapshot();
}

std::vector<ExecutionDiagnosticQueueTailEvent>
ExecutionDiagnosticTimingSession::queue_tails_snapshot() const {
  return owner_.queue_tails_snapshot();
}

std::vector<ExecutionDiagnosticQueueSubmissionEvent>
ExecutionDiagnosticTimingSession::queue_submissions_snapshot() const {
  return owner_.queue_submissions_snapshot();
}

std::vector<ExecutionDiagnosticQueueCompletionEvent>
ExecutionDiagnosticTimingSession::queue_completions_snapshot() const {
  return owner_.queue_completions_snapshot();
}

std::vector<ExecutionDiagnosticHostRecordingInterval>
ExecutionDiagnosticTimingSession::host_recording_intervals_snapshot() const {
  return owner_.host_recording_intervals_snapshot();
}

std::vector<ExecutionDiagnosticHostPhaseInterval>
ExecutionDiagnosticTimingSession::host_phase_intervals_snapshot() const {
  return owner_.host_phase_intervals_snapshot();
}

std::vector<ExecutionDiagnosticFenceWaitObservation>
ExecutionDiagnosticTimingSession::fence_wait_intervals_snapshot() const {
  return owner_.fence_wait_intervals_snapshot();
}

ExecutionDiagnosticTimingScope::ExecutionDiagnosticTimingScope(
    ExecutionDiagnosticStage stage) noexcept
    : owner_(active_owner.load(std::memory_order_acquire)), stage_(stage) {
  if (owner_) {
    capture_epoch_ = owner_->capture_epoch();
    if (!capture_epoch_) {
      owner_ = nullptr;
      return;
    }
    started_ = std::chrono::steady_clock::now();
    if (captures_host_phase(stage_)) {
      phase_started_host_nanoseconds_ = execution_diagnostic_now_nanoseconds();
      phase_thread_id_ = diagnostic_thread_id();
    }
    if (captures_thread_cpu(stage_)) {
      phase_started_cpu_nanoseconds_ = diagnostic_thread_cpu_nanoseconds();
    }
    if (stage_ == ExecutionDiagnosticStage::VulkanPreparationCommandRecording)
      recording_started_host_nanoseconds_ =
          execution_diagnostic_now_nanoseconds();
  }
}

ExecutionDiagnosticTimingScope::~ExecutionDiagnosticTimingScope() {
  if (!owner_)
    return;
  if (owner_->capture_epoch() != capture_epoch_)
    return;
  const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - started_)
                           .count();
  if (elapsed < 0)
    ::vulformer::process_fatal_invariant(
        "execution diagnostic host monotonic clock moved backwards");
  std::optional<std::uint64_t> cpu_elapsed;
  if (phase_started_cpu_nanoseconds_) {
    const auto cpu = diagnostic_thread_cpu_nanoseconds();
    if (cpu && *cpu >= *phase_started_cpu_nanoseconds_)
      cpu_elapsed = *cpu - *phase_started_cpu_nanoseconds_;
  }
  if (phase_started_host_nanoseconds_) {
    const auto ended = execution_diagnostic_now_nanoseconds();
    owner_->record_host_phase_interval(
        {stage_, phase_started_host_nanoseconds_, ended, phase_thread_id_,
         cpu_elapsed.has_value(), cpu_elapsed.value_or(0),
         program_},
        capture_epoch_);
  }
  owner_->record(stage_, static_cast<std::uint64_t>(elapsed), capture_epoch_,
                 cpu_elapsed);
  if (recording_started_host_nanoseconds_)
    owner_->record_host_recording_interval(
        {ExecutionDiagnosticRecordingKind::CommandScope,
         recording_started_host_nanoseconds_,
         execution_diagnostic_now_nanoseconds()},
        capture_epoch_);
}

// Pin diagnostic identity to the existing scope without changing execution.
// The zero-duration start record makes an unfinished rebuild visible too.
void ExecutionDiagnosticTimingScope::identify_program_rebuild(
    ExecutionDiagnosticProgramMetadata program) noexcept {
  if (!owner_)
    return;
  if (stage_ != ExecutionDiagnosticStage::VulkanDecodeColdProgramPreparation ||
      !program.runtime || !program.program || program_.program)
    process_fatal_invariant("program diagnostics: invalid rebuild identity");
  program_ = program;
  program.build_in_progress = true;
  owner_->record_host_phase_interval(
      {ExecutionDiagnosticStage::VulkanProgramConstruction,
       phase_started_host_nanoseconds_, phase_started_host_nanoseconds_,
       phase_thread_id_, false, 0, program},
      capture_epoch_);
}

void ExecutionDiagnosticTimingScope::mark_program_submitted() noexcept {
  if (!owner_ || !program_.program)
    return;
  const auto ended = execution_diagnostic_now_nanoseconds();
  const auto cpu = diagnostic_thread_cpu_nanoseconds();
  const bool available = cpu && phase_started_cpu_nanoseconds_ &&
                         *cpu >= *phase_started_cpu_nanoseconds_;
  program_.submitted_host_nanoseconds = ended;
  owner_->record_host_phase_interval(
      {ExecutionDiagnosticStage::VulkanProgramConstruction,
       phase_started_host_nanoseconds_, ended, phase_thread_id_, available,
       available ? *cpu - *phase_started_cpu_nanoseconds_ : 0, program_},
      capture_epoch_);
  // The legacy cold scope may continue through synchronous CPU-attention
  // settlement. Its ordinary duration stays intact, but that execution is
  // not construction time. Publish this build now and do not tag it twice.
  program_ = {};
}

void record_execution_diagnostic_program_retirement(
    ExecutionDiagnosticProgramMetadata program) noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire)) {
    if (!program.runtime || !program.program ||
        program.reason == ExecutionDiagnosticProgramRetirementReason::None)
      process_fatal_invariant(
          "program diagnostics: invalid retirement identity/reason");
    const auto now = execution_diagnostic_now_nanoseconds();
    owner->record_host_phase_interval(
        {ExecutionDiagnosticStage::VulkanProgramRetirement, now, now,
         diagnostic_thread_id(), false, 0, program});
  }
}

const char *execution_diagnostic_program_retirement_reason_name(
    ExecutionDiagnosticProgramRetirementReason reason) noexcept {
  using R = ExecutionDiagnosticProgramRetirementReason;
  switch (reason) {
  case R::None:
    return "none";
  case R::WorkspaceShortage:
    return "workspace_shortage";
  case R::InputRetirement:
    return "input_retirement";
  case R::KvChange:
    return "kv_change";
  case R::CohortChange:
    return "cohort_change";
  }
  process_fatal_invariant("program diagnostics: invalid retirement reason");
}

ExecutionDiagnosticPipelineScope::ExecutionDiagnosticPipelineScope(
    ExecutionDiagnosticPipelineState state,
    const std::atomic<std::uint64_t> *backend_lock_waiters,
    const std::atomic<std::uint64_t> *submitted_gpu_cohorts) noexcept
    : previous_(active_pipeline_state),
      previous_backend_lock_waiters_(active_backend_lock_waiters),
      previous_active_submitted_gpu_cohorts_(active_submitted_gpu_cohorts) {
  active_pipeline_state = state;
  active_backend_lock_waiters = backend_lock_waiters;
  active_submitted_gpu_cohorts = submitted_gpu_cohorts;
}

ExecutionDiagnosticPipelineScope::~ExecutionDiagnosticPipelineScope() {
  active_pipeline_state = previous_;
  active_backend_lock_waiters = previous_backend_lock_waiters_;
  active_submitted_gpu_cohorts = previous_active_submitted_gpu_cohorts_;
}

bool execution_diagnostic_timing_enabled() noexcept {
  return active_owner.load(std::memory_order_acquire) != nullptr;
}

std::uint64_t execution_diagnostic_capture_epoch() noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    return owner->capture_epoch();
  return 0;
}

bool execution_diagnostic_queue_timing_enabled() noexcept {
  return active_owner.load(std::memory_order_acquire) != nullptr ||
         active_queue_owner.load(std::memory_order_acquire) != nullptr;
}

std::size_t execution_diagnostic_cohort_size() noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    return owner->diagnostic_cohort_size();
  return 0;
}

bool execution_diagnostic_stage_rendezvous_enabled() noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    return owner->stage_rendezvous();
  return false;
}

ExecutionDiagnosticPipelineState
current_execution_diagnostic_pipeline_state() noexcept {
  auto result = active_pipeline_state;
  if (active_backend_lock_waiters)
    result.backend_lock_waiters =
        active_backend_lock_waiters->load(std::memory_order_relaxed);
  if (active_submitted_gpu_cohorts)
    result.active_submitted_gpu_cohorts =
        active_submitted_gpu_cohorts->load(std::memory_order_relaxed);
  return result;
}

void mark_current_execution_diagnostic_cohort_recorded() noexcept {
  if (!execution_diagnostic_queue_timing_enabled())
    return;
  active_pipeline_state.cohort_recorded_host_nanoseconds =
      execution_diagnostic_now_nanoseconds();
}

void record_execution_diagnostic_timing(
    ExecutionDiagnosticStage stage,
    std::uint64_t elapsed_nanoseconds) noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    owner->record(stage, elapsed_nanoseconds);
}

void record_execution_diagnostic_device_submission(
    std::uint64_t runtime_identity, VulkanDeviceOperationIdentity operation,
    VulkanDeviceWorkload workload) noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    owner->record_device_submission(runtime_identity, operation, workload);
}

void record_execution_diagnostic_device_interval(
    const ExecutionDiagnosticDeviceInterval &interval) noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    owner->record_device_interval(interval);
}

void record_execution_diagnostic_queue_submission(
    const ExecutionDiagnosticQueueSubmissionEvent &event) noexcept {
  auto *owner = active_owner.load(std::memory_order_acquire);
  if (!owner)
    owner = active_queue_owner.load(std::memory_order_acquire);
  if (owner)
    owner->record_queue_submission(event);
}

void record_execution_diagnostic_queue_completion(
    const ExecutionDiagnosticQueueCompletionEvent &event) noexcept {
  auto *owner = active_owner.load(std::memory_order_acquire);
  if (!owner)
    owner = active_queue_owner.load(std::memory_order_acquire);
  if (owner)
    owner->record_queue_completion(event);
}

void record_execution_diagnostic_queue_tail(
    const ExecutionDiagnosticQueueTailEvent &event) noexcept {
  auto *owner = active_owner.load(std::memory_order_acquire);
  if (!owner)
    owner = active_queue_owner.load(std::memory_order_acquire);
  if (owner)
    owner->record_queue_tail(event);
}

void record_execution_diagnostic_transfer(
    const ExecutionDiagnosticTransferObservation &observation) noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    owner->record_transfer(observation);
}

void record_execution_diagnostic_batch(
    const ExecutionDiagnosticBatchObservation &observation) noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    owner->record_batch(observation);
}

void record_execution_diagnostic_request_terminal(
    std::uint64_t request_identity) noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire);
      owner && owner->capture_epoch())
    owner->record_request_terminal(request_identity,
                                   execution_diagnostic_now_nanoseconds());
}

void record_execution_diagnostic_fence_wait(
    const ExecutionDiagnosticFenceWaitObservation &observation) noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    owner->record_fence_wait(observation);
}

void record_execution_diagnostic_host_recording_interval(
    const ExecutionDiagnosticHostRecordingInterval &interval,
    std::uint64_t expected_capture_epoch) noexcept {
  if (auto *owner = active_owner.load(std::memory_order_acquire))
    owner->record_host_recording_interval(interval, expected_capture_epoch);
}

} // namespace vulformer
