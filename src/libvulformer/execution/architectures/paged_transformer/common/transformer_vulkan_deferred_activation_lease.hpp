#pragma once

#ifdef VULFORMER_ENABLE_VULKAN
#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include <memory>
#include <span>
#include <utility>

namespace vulformer {

// Keep post activation alive through the caller's semantic continuation.
// This is the shared service's existing lease, also used by family tails.
// Ready routes remain immutable and outlive the lease; cancellation records intent
// while any lease exists and releases the activation only after its readers.
class TransformerVulkanDeferredActivationLease {
public:
  TransformerVulkanDeferredActivationLease(
      std::shared_ptr<TransformerVulkanBackend> backend,
      std::span<const ProviderReadyRoute> routes)
      : backend_(std::move(backend)), routes_(routes) {
    if (!backend_)
      process_fatal_invariant("deferred activation backend");
  }
  TransformerVulkanDeferredActivationLease(
      const TransformerVulkanDeferredActivationLease &) = delete;
  TransformerVulkanDeferredActivationLease &operator=(
      const TransformerVulkanDeferredActivationLease &) = delete;
  TransformerVulkanDeferredActivationLease(
      TransformerVulkanDeferredActivationLease &&other) noexcept
      : backend_(std::move(other.backend_)), routes_(other.routes_),
        acquired_(std::exchange(other.acquired_, 0)) {}
  TransformerVulkanDeferredActivationLease &operator=(
      TransformerVulkanDeferredActivationLease &&) = delete;
  ~TransformerVulkanDeferredActivationLease() {
    while (acquired_) {
      const auto &route = routes_[--acquired_];
      backend_->end_cyclic_deferred_resume(
          route.request, route.request_epoch);
    }
  }
  void acquire_all() {
    while (acquired_ < routes_.size()) {
      const auto &route = routes_[acquired_];
      backend_->begin_cyclic_deferred_resume(
          route.request, route.request_epoch);
      ++acquired_;
    }
  }

private:
  std::shared_ptr<TransformerVulkanBackend> backend_;
  std::span<const ProviderReadyRoute> routes_;
  std::size_t acquired_ = 0;
};

} // namespace vulformer
#endif
