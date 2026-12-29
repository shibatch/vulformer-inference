#pragma once

#include "execution/protocol/model_execution_protocol.hpp"
#include "core/process_fatal.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

// Carries diagnostic host-clock publication and claim points without making
// them part of provider-route identity or readiness ordering.
struct ProviderReadyDiagnostic {
  std::uint64_t published_host_nanoseconds = 0;
  std::uint64_t claimed_host_nanoseconds = 0;
};

using ProviderReadyClaimRetention =
    void (*)(void *, const ProviderReadyRoute &,
             const ProviderReadyDiagnostic &) noexcept;

class ProviderReadinessSource {
public:
  explicit ProviderReadinessSource(std::size_t capacity);
  ~ProviderReadinessSource() noexcept;
  ProviderReadinessSource(const ProviderReadinessSource &) = delete;
  ProviderReadinessSource &operator=(const ProviderReadinessSource &) = delete;

  // Extend the physical route queue without changing committed generations.
  void reserve(std::size_t capacity);

  ProviderInstanceIdentity provider_identity() const noexcept;
  ProviderReadinessGeneration generation() const noexcept;

  ProviderReadyRoute commit(ModelExecutionRequestId request,
                            std::uint64_t request_epoch,
                            ProviderCompletionDisposition disposition,
                            ProviderRouteSlot slot) noexcept;
  void notify(ProviderReadinessGeneration generation) noexcept;
  // Released intervals and newly published banks can make pool-blocked Ready
  // work runnable without creating a result route. Use the same progress
  // source.
  void notify_resource_available() noexcept;

  std::optional<ProviderReadyRoute>
  claim(ProviderReadyDiagnostic *diagnostic = nullptr,
        void *retention_context = nullptr,
        ProviderReadyClaimRetention retain = nullptr) noexcept;
  // Terminal backend release may own an exact committed route after its
  // service target has been unbound. Claim only that route, even if an
  // unrelated earlier route has not yet been consumed by its live owner.
  std::optional<ProviderReadyRoute>
  claim_committed_exact(ProviderSubmissionIdentity submission,
                        ProviderReadyDiagnostic *diagnostic = nullptr,
                        void *retention_context = nullptr,
                        ProviderReadyClaimRetention retain = nullptr) noexcept;
  std::size_t pending() const noexcept;
  // Reports visible-route edges and physical resource availability changes.
  std::uint64_t notification_count() const noexcept;

  void bind(ProviderProgressNotifier progress_notifier) noexcept;

private:
  std::optional<ProviderReadyRoute>
  claim_impl(std::optional<ProviderSubmissionIdentity> exact,
             ProviderReadyDiagnostic *diagnostic, void *retention_context,
             ProviderReadyClaimRetention retain) noexcept;
  const ProviderInstanceIdentity provider_;
  mutable std::mutex queue_mutex_;
  std::vector<ProviderReadyRoute> queue_;
  std::vector<std::chrono::steady_clock::time_point> ready_since_;
  std::vector<std::uint64_t> published_host_nanoseconds_;
  std::size_t head_ = 0;
  std::size_t tail_ = 0;
  std::size_t count_ = 0;
  std::uint64_t next_generation_ = 0;
  std::uint64_t notification_count_ = 0;
  bool available_ = false;

  mutable std::mutex signal_mutex_;
  ProviderProgressNotifier progress_notifier_;
  std::atomic<std::uint64_t> published_generation_{0};
  // Resource availability wakes the owner without publishing unnotified routes.
  std::atomic<std::uint64_t> progress_generation_{0};
};

template <class Target> class ProviderRouteTargets {
public:
  explicit ProviderRouteTargets(std::size_t capacity) : entries_(capacity) {
    if (!capacity)
      throw std::invalid_argument("provider route capacity is zero");
  }
  ~ProviderRouteTargets() noexcept {
    if (!empty())
      ::vulformer::process_fatal_invariant("provider readiness invariant");
  }
  ProviderRouteTargets(const ProviderRouteTargets &) = delete;
  ProviderRouteTargets &operator=(const ProviderRouteTargets &) = delete;
  ProviderRouteTargets(ProviderRouteTargets &&) = delete;
  ProviderRouteTargets &operator=(ProviderRouteTargets &&) = delete;

  // The coordinator extends its own route targets. Existing provider
  // identities, generations and request pointers remain authoritative.
  void reserve(std::size_t capacity) {
    if (capacity > entries_.size())
      entries_.resize(capacity);
  }

  void bind(ProviderSubmissionIdentity submission, Target *target) noexcept {
    if (!submission.is_valid() || !target)
      ::vulformer::process_fatal_invariant("provider readiness invariant");
    Entry *free = nullptr;
    for (auto &entry : entries_) {
      if (entry.submission.is_valid() &&
          entry.submission.provider == submission.provider &&
          entry.submission.slot == submission.slot)
        ::vulformer::process_fatal_invariant("provider readiness invariant");
      if (!free && !entry.target && !entry.submission.is_valid())
        free = &entry;
    }
    if (!free)
      ::vulformer::process_fatal_invariant("provider readiness invariant");
    *free = {submission, target};
  }

  Target &resolve(const ProviderReadyRoute &route) noexcept {
    if (!route.is_valid())
      ::vulformer::process_fatal_invariant("provider readiness invariant");
    for (auto &entry : entries_)
      if (entry.submission.is_valid() &&
          entry.submission.provider == route.provider &&
          entry.submission.slot == route.slot) {
        if (!entry.target || entry.submission.request != route.request ||
            entry.submission.request_epoch != route.request_epoch)
          ::vulformer::process_fatal_invariant("provider readiness invariant");
        return *entry.target;
      }
    ::vulformer::process_fatal_invariant("provider readiness invariant");
  }

  void unbind(ProviderSubmissionIdentity submission, Target *target) noexcept {
    if (!submission.is_valid() || !target)
      ::vulformer::process_fatal_invariant("provider readiness invariant");
    for (auto &entry : entries_)
      if (entry.submission.is_valid() &&
          entry.submission.provider == submission.provider &&
          entry.submission.slot == submission.slot) {
        if (entry.target != target || entry.submission != submission)
          ::vulformer::process_fatal_invariant("provider readiness invariant");
        entry = {};
        return;
      }
    ::vulformer::process_fatal_invariant("provider readiness invariant");
  }

  bool empty() const noexcept {
    for (const auto &entry : entries_)
      if (entry.target || entry.submission.is_valid())
        return false;
    return true;
  }

private:
  struct Entry {
    ProviderSubmissionIdentity submission;
    Target *target = nullptr;
  };
  std::vector<Entry> entries_;
};

template <class Provider, class Accept>
std::size_t claim_new_provider_routes(Provider &provider,
                                      ProviderReadinessGeneration &observed,
                                      Accept &&accept) noexcept {
  const auto published = provider.attention_readiness_generation();
  if (published == observed)
    return 0;
  observed = published;
  std::size_t count = 0;
  while (auto route = provider.claim_attention_ready_route()) {
    if (!route->is_valid() || route->provider != provider.provider_identity())
      ::vulformer::process_fatal_invariant("provider readiness invariant");
    std::forward<Accept>(accept)(*route);
    ++count;
  }
  return count;
}

template <class Provider>
bool has_new_provider_routes(const Provider &provider,
                             ProviderReadinessGeneration observed) noexcept {
  return provider.attention_readiness_generation() != observed;
}

} // namespace vulformer
