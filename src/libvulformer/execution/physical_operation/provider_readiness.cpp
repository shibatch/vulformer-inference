#include "execution/physical_operation/provider_readiness.hpp"
#include "core/process_fatal.hpp"
#include "core/source_location.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include <algorithm>
#include <limits>

namespace vulformer {
namespace {

[[noreturn]] void
readiness_invariant_fault(const vulformer::SourceLocation location =
                              vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("provider readiness", location);
}

std::atomic<std::uint64_t> next_provider_instance{1};

ProviderInstanceIdentity claim_provider_instance() noexcept {
  const auto value =
      next_provider_instance.fetch_add(1, std::memory_order_relaxed);
  if (value == 0 || value == std::numeric_limits<std::uint64_t>::max())
    readiness_invariant_fault();
  return ProviderInstanceIdentity(value);
}

} // namespace

ProviderReadinessSource::ProviderReadinessSource(std::size_t capacity)
    : provider_(claim_provider_instance()), queue_(capacity),
      ready_since_(capacity), published_host_nanoseconds_(capacity) {
  if (!capacity)
    throw std::invalid_argument("provider readiness capacity is zero");
}

ProviderReadinessSource::~ProviderReadinessSource() noexcept {
  {
    std::lock_guard lock(signal_mutex_);
    if (progress_notifier_)
      readiness_invariant_fault();
  }
  std::lock_guard lock(queue_mutex_);
  if (count_)
    readiness_invariant_fault();
}

void ProviderReadinessSource::reserve(std::size_t capacity) {
  // O(capacity) host storage allocation and route copy. Growth is a
  // coordinator operation, independent of the notification sequence.
  std::lock_guard lock(queue_mutex_);
  if (capacity <= queue_.size())
    return;
  std::vector<ProviderReadyRoute> routes(capacity);
  std::vector<std::chrono::steady_clock::time_point> ready_since(capacity);
  std::vector<std::uint64_t> published_host_nanoseconds(capacity);
  for (std::size_t index = 0; index < count_; ++index) {
    const auto old = (head_ + index) % queue_.size();
    routes[index] = queue_[old];
    ready_since[index] = ready_since_[old];
    published_host_nanoseconds[index] = published_host_nanoseconds_[old];
  }
  queue_.swap(routes);
  ready_since_.swap(ready_since);
  published_host_nanoseconds_.swap(published_host_nanoseconds);
  head_ = 0;
  tail_ = count_;
}

ProviderInstanceIdentity
ProviderReadinessSource::provider_identity() const noexcept {
  return provider_;
}

ProviderReadinessGeneration
ProviderReadinessSource::generation() const noexcept {
  return ProviderReadinessGeneration(
      progress_generation_.load(std::memory_order_acquire));
}

ProviderReadyRoute
ProviderReadinessSource::commit(ModelExecutionRequestId request,
                                std::uint64_t request_epoch,
                                ProviderCompletionDisposition disposition,
                                ProviderRouteSlot slot) noexcept {
  std::lock_guard lock(queue_mutex_);
  if (!request.is_valid() || request_epoch == 0 ||
      !is_valid_provider_completion_disposition(disposition) ||
      !slot.is_valid() || count_ == queue_.size() ||
      next_generation_ == std::numeric_limits<std::uint64_t>::max())
    readiness_invariant_fault();
  ProviderReadyRoute route{
      provider_,   ProviderReadinessGeneration(++next_generation_),
      request,     request_epoch,
      disposition, slot};
  queue_[tail_] = route;
  ready_since_[tail_] = {};
  tail_ = (tail_ + 1) % queue_.size();
  ++count_;
  return route;
}

void ProviderReadinessSource::notify(
    ProviderReadinessGeneration generation) noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::VulkanReadinessPublication);
  if (!generation.is_valid())
    readiness_invariant_fault();
  std::unique_lock signal_lock(signal_mutex_);
  struct Publication {
    ProviderReadinessSource *owner = nullptr;
    std::uint64_t generation = 0;
  } publication{this, generation.value()};
  const auto publish = [](void *context) noexcept {
    const auto &value = *static_cast<const Publication *>(context);
    bool notify = false;
    std::uint64_t progress_generation = 0;
    {
      std::lock_guard lock(value.owner->queue_mutex_);
      if (value.generation > value.owner->next_generation_)
        readiness_invariant_fault();
      if (execution_diagnostic_timing_enabled()) {
        const auto now = std::chrono::steady_clock::now();
        const auto host_nanoseconds = execution_diagnostic_now_nanoseconds();
        for (std::size_t offset = 0; offset < value.owner->count_; ++offset) {
          const auto index =
              (value.owner->head_ + offset) % value.owner->queue_.size();
          if (value.owner->queue_[index].generation.value() <=
                  value.generation &&
              value.owner->ready_since_[index] ==
                  std::chrono::steady_clock::time_point{}) {
            value.owner->ready_since_[index] = now;
            value.owner->published_host_nanoseconds_[index] = host_nanoseconds;
          }
        }
      }
      const auto effective_generation = std::max(
          value.generation,
          value.owner->published_generation_.load(std::memory_order_relaxed));
      const auto visible =
          value.owner->count_ != 0 &&
          value.owner->queue_[value.owner->head_].generation.value() <=
              effective_generation;
      notify = visible && !value.owner->available_;
      value.owner->available_ = visible;
      if (notify) {
        if (value.owner->notification_count_ ==
            std::numeric_limits<std::uint64_t>::max())
          readiness_invariant_fault();
        ++value.owner->notification_count_;
      }
      auto &progress = value.owner->progress_generation_;
      const auto observed = progress.load(std::memory_order_relaxed);
      if (notify && value.generation <= observed) {
        if (value.owner->next_generation_ ==
            std::numeric_limits<std::uint64_t>::max())
          readiness_invariant_fault();
        progress_generation = ++value.owner->next_generation_;
      } else
        progress_generation = std::max(observed, value.generation);
    }
    auto &published_generation = value.owner->published_generation_;
    auto current = published_generation.load(std::memory_order_relaxed);
    while (current < value.generation &&
           !published_generation.compare_exchange_weak(
               current, value.generation, std::memory_order_release,
               std::memory_order_relaxed)) {
    }
    value.owner->progress_generation_.store(progress_generation,
                                             std::memory_order_release);
    return notify;
  };
  if (progress_notifier_) {
    progress_notifier_.publish(publish, &publication);
    return;
  }
  (void)publish(&publication);
}

// Publish newly available pool capacity under existing predicate/wake
// synchronization. This is progress availability, not a synthetic result route.
void ProviderReadinessSource::notify_resource_available() noexcept {
  std::lock_guard signal_lock(signal_mutex_);
  const auto publish = [](void *opaque) noexcept {
    auto &owner = *static_cast<ProviderReadinessSource *>(opaque);
    std::lock_guard lock(owner.queue_mutex_);
    if (owner.next_generation_ == std::numeric_limits<std::uint64_t>::max() ||
        owner.notification_count_ == std::numeric_limits<std::uint64_t>::max())
      readiness_invariant_fault();
    owner.progress_generation_.store(++owner.next_generation_,
                                     std::memory_order_release);
    ++owner.notification_count_;
    return true;
  };
  if (progress_notifier_)
    progress_notifier_.publish(publish, this);
  else
    (void)publish(this);
}

std::optional<ProviderReadyRoute>
ProviderReadinessSource::claim(ProviderReadyDiagnostic *diagnostic,
                               void *retention_context,
                               ProviderReadyClaimRetention retain) noexcept {
  return claim_impl(std::nullopt, diagnostic, retention_context, retain);
}

std::optional<ProviderReadyRoute>
ProviderReadinessSource::claim_committed_exact(
    ProviderSubmissionIdentity submission, ProviderReadyDiagnostic *diagnostic,
    void *retention_context, ProviderReadyClaimRetention retain) noexcept {
  if (!submission.is_valid() || submission.provider != provider_)
    readiness_invariant_fault();
  return claim_impl(submission, diagnostic, retention_context, retain);
}

std::optional<ProviderReadyRoute> ProviderReadinessSource::claim_impl(
    std::optional<ProviderSubmissionIdentity> exact,
    ProviderReadyDiagnostic *diagnostic, void *retention_context,
    ProviderReadyClaimRetention retain) noexcept {
  if ((retention_context == nullptr) != (retain == nullptr))
    readiness_invariant_fault();
  ProviderReadyRoute route;
  std::chrono::steady_clock::time_point ready_since;
  ProviderReadyDiagnostic claimed_diagnostic;
  {
    std::lock_guard lock(queue_mutex_);
    if (!count_)
      return std::nullopt;
    std::size_t offset = 0;
    if (exact) {
      for (; offset < count_; ++offset) {
        const auto &candidate = queue_[(head_ + offset) % queue_.size()];
        if (candidate.provider == exact->provider &&
            candidate.request == exact->request &&
            candidate.request_epoch == exact->request_epoch &&
            candidate.slot == exact->slot)
          break;
      }
      if (offset == count_)
        return std::nullopt;
    } else if (queue_[head_].generation.value() >
               published_generation_.load(std::memory_order_acquire)) {
      return std::nullopt;
    }
    const auto selected = (head_ + offset) % queue_.size();
    route = queue_[selected];
    ready_since = ready_since_[selected];
    claimed_diagnostic.published_host_nanoseconds =
        published_host_nanoseconds_[selected];
    claimed_diagnostic.claimed_host_nanoseconds =
        execution_diagnostic_timing_enabled()
            ? execution_diagnostic_now_nanoseconds()
            : 0;
    // Retain the claimed generation before removing it from the queue. This
    // makes external claim ownership continuously visible without requiring
    // the retention target to acquire its own state mutex.
    if (retain)
      retain(retention_context, route, claimed_diagnostic);
    if (offset == 0) {
      queue_[head_] = {};
      ready_since_[head_] = {};
      published_host_nanoseconds_[head_] = 0;
      head_ = (head_ + 1) % queue_.size();
    } else {
      for (std::size_t position = offset; position + 1 < count_; ++position) {
        const auto destination = (head_ + position) % queue_.size();
        const auto source = (head_ + position + 1) % queue_.size();
        queue_[destination] = queue_[source];
        ready_since_[destination] = ready_since_[source];
        published_host_nanoseconds_[destination] =
            published_host_nanoseconds_[source];
      }
      tail_ = (tail_ + queue_.size() - 1) % queue_.size();
      queue_[tail_] = {};
      ready_since_[tail_] = {};
      published_host_nanoseconds_[tail_] = 0;
    }
    --count_;
    available_ = count_ != 0 &&
                 queue_[head_].generation.value() <=
                     published_generation_.load(std::memory_order_acquire);
  }
  if (ready_since != std::chrono::steady_clock::time_point{}) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - ready_since)
                             .count();
    if (elapsed < 0)
      readiness_invariant_fault();
    record_execution_diagnostic_timing(
        ExecutionDiagnosticStage::VulkanReadyQueueWait,
        static_cast<std::uint64_t>(elapsed));
  }
  if (diagnostic)
    *diagnostic = claimed_diagnostic;
  return route;
}

std::size_t ProviderReadinessSource::pending() const noexcept {
  std::lock_guard lock(queue_mutex_);
  return count_;
}

std::uint64_t ProviderReadinessSource::notification_count() const noexcept {
  std::lock_guard lock(queue_mutex_);
  return notification_count_;
}

void ProviderReadinessSource::bind(
    ProviderProgressNotifier progress_notifier) noexcept {
  std::lock_guard lock(signal_mutex_);
  if (progress_notifier && progress_notifier_)
    readiness_invariant_fault();
  progress_notifier_ = progress_notifier;
}

} // namespace vulformer
