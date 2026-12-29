#pragma once

#include "execution/cpu_provider/cpu_execution_runtime.hpp"
#include "execution/service_runtime/bounded_service_mailbox.hpp"
#include "execution/service_runtime/bounded_service_prepared_runnable_batch.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include "core/source_location.hpp"
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

enum class ServiceRunnableWorkerDomain { DedicatedWaitSpan, SharedPool };

// Owns one fixed coordinator-to-executor queue and registers it with the
// common CPU/service Runnable runtime. A callback may wait synchronously only
// after claim formation and without retaining a coordinator or backend lock;
// shared-pool callbacks declare only their lower owners' actual waits so the
// runtime can add a reusable spare only when execution capacity is blocked.
// Claim formation and logical settlement remain caller-coordinator policy.
template <class Runnable> class BoundedServiceRunnableExecutor {
public:
  using ClaimOwner = BoundedServiceClaimOwner<Runnable>;
  using Lease = typename ClaimOwner::Lease;
  using PublicationReservation = typename ClaimOwner::PublicationReservation;
  using Execute = void (*)(void *, Lease &) noexcept;

  using PreparedBatch =
      BoundedServicePreparedRunnableBatch<Runnable,
                                         BoundedServiceRunnableExecutor>;

  struct Snapshot {
    std::size_t capacity = 0;
    std::size_t live = 0;
    std::size_t active = 0;
    std::size_t active_high_water = 0;
    std::size_t common_worker_threads = 0;
  };

  BoundedServiceRunnableExecutor(
      std::size_t capacity, std::size_t blocking_workers,
      std::shared_ptr<CpuAsyncExecutionRuntime> runtime, void *context,
      Execute execute,
      ServiceRunnableWorkerDomain domain =
          ServiceRunnableWorkerDomain::DedicatedWaitSpan)
      : claims_(mutex_, condition_, capacity), runtime_(std::move(runtime)),
        context_(context), execute_(execute),
        blocking_workers_(blocking_workers), domain_(domain) {
    if (!runtime_ || !execute_ || !blocking_workers_ ||
        blocking_workers_ > capacity)
      throw std::invalid_argument(
          "bounded service Runnable executor configuration is invalid");
  }

  BoundedServiceRunnableExecutor(
      std::size_t capacity, std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
      void *context, Execute execute)
      : BoundedServiceRunnableExecutor(capacity, capacity, std::move(runtime),
                                       context, execute) {}

  ~BoundedServiceRunnableExecutor() noexcept {
    if (source_ || claims_.live())
      invariant_fault();
  }

  BoundedServiceRunnableExecutor(const BoundedServiceRunnableExecutor &) =
      delete;
  BoundedServiceRunnableExecutor &
  operator=(const BoundedServiceRunnableExecutor &) = delete;

  // Registers the preallocated claim queue with either the legacy bounded
  // wait span or shared workers; queued claims do not create OS threads.
  void start() {
    if (started_ || closed_)
      invariant_fault();
    ExecutionRunnableSourceCallbacks callbacks{
        this, [](void *opaque) noexcept {
          return static_cast<BoundedServiceRunnableExecutor *>(opaque)
              ->try_run_one();
        }};
    source_ =
        domain_ == ServiceRunnableWorkerDomain::SharedPool
            ? runtime_->register_shared_runnable_source(blocking_workers_,
                                                        callbacks)
            : runtime_->register_runnable_source(blocking_workers_, callbacks);
    started_ = true;
  }

  // Stops admission and wakes every blocked executor thread.
  void close() noexcept {
    if (closed_)
      return;
    closed_ = true;
    claims_.close();
    if (source_)
      source_.notify_ready();
  }

  // Drains this source and unregisters it before the shared runtime can stop.
  void join() noexcept {
    if (!closed_)
      invariant_fault();
    claims_.wait_drained();
    source_.release();
  }

  void reserve_publication_capacity(std::size_t capacity) {
    claims_.reserve(capacity);
  }

  void reserve_shared_capacity(std::size_t capacity) {
    reserve_publication_capacity(capacity);
    runtime_->reserve_shared_source_capacity(source_, capacity);
  }
  std::size_t capacity() const noexcept { return claims_.capacity(); }
  std::size_t live() const noexcept { return claims_.live(); }

  // Reserve exact callback storage before caller policy detaches lower work.
  std::optional<PublicationReservation> try_reserve_publication() noexcept {
    if (!source_ || closed_)
      invariant_fault();
    return claims_.try_reserve_publication();
  }

  // All payload/cell storage precedes the first credit. A partial grant returns
  // through PreparedBatch's existing linear release operations, with no job
  // publication. This performs O(N) queue metadata, no task execution or waits.
  std::shared_ptr<PreparedBatch> try_prepare_batch(std::vector<Runnable> tasks) {
    return PreparedBatch::try_prepare(*this, std::move(tasks));
  }

  void publish_reserved(PublicationReservation reservation,
                        Runnable runnable) noexcept {
    if (!source_ || closed_)
      invariant_fault();
    reservation.publish(std::move(runnable));
    source_.notify_ready();
  }

  void publish_authorized(Runnable runnable) noexcept {
    if (!source_ || closed_)
      invariant_fault();
    claims_.publish_authorized(std::move(runnable));
    source_.notify_ready();
  }

  Snapshot snapshot() const noexcept {
    return {claims_.capacity(), claims_.live(),
            active_.load(std::memory_order_acquire),
            active_high_water_.load(std::memory_order_acquire),
            runtime_->snapshot().executor_threads};
  }

private:
  // Executes at most one leased Runnable for a common-runtime worker. The
  // callback must retire its exact lease before returning.
  bool try_run_one() noexcept {
    try {
      auto lease = claims_.try_take();
      if (!lease)
        return false;
      const auto active = active_.fetch_add(1, std::memory_order_acq_rel) + 1;
      auto maximum = active_high_water_.load(std::memory_order_relaxed);
      while (maximum < active && !active_high_water_.compare_exchange_weak(
                                     maximum, active, std::memory_order_relaxed,
                                     std::memory_order_relaxed)) {
      }
      execute_(context_, *lease);
      if (*lease)
        invariant_fault();
      if (active_.fetch_sub(1, std::memory_order_acq_rel) == 0)
        invariant_fault();
      return true;
    } catch (...) {
      invariant_fault();
    }
  }

  [[noreturn]] static void
  invariant_fault(const vulformer::SourceLocation location =
                      vulformer::SourceLocation::current()) noexcept {
    process_fatal_invariant("bounded service Runnable executor", location);
  }

  mutable std::mutex mutex_;
  std::condition_variable condition_;
  ClaimOwner claims_;
  std::shared_ptr<CpuAsyncExecutionRuntime> runtime_;
  ExecutionRunnableSourceBinding source_;
  void *context_ = nullptr;
  Execute execute_ = nullptr;
  std::size_t blocking_workers_ = 0;
  ServiceRunnableWorkerDomain domain_ =
      ServiceRunnableWorkerDomain::DedicatedWaitSpan;
  std::atomic<std::size_t> active_{0};
  std::atomic<std::size_t> active_high_water_{0};
  bool started_ = false;
  bool closed_ = false;
};

} // namespace vulformer
