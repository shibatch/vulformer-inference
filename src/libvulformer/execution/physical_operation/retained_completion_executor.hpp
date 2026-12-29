#pragma once

#include "core/checked/checked.hpp"
#include "execution/service_runtime/bounded_service_runnable_executor.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace vulformer {

using RetainedCompletionExecutor =
    BoundedServiceRunnableExecutor<CpuRunnableBody>;

inline std::size_t retained_completion_publication_capacity(
    std::size_t requests) {
  constexpr std::size_t kCurrentAndPrivateGenerations = 2;
  constexpr std::size_t kPublicationRolesPerGeneration = 2;
  constexpr auto kPublicationCellsPerRequest =
      kCurrentAndPrivateGenerations * kPublicationRolesPerGeneration;
  const auto capacity = checked::try_multiply(requests,
                                              kPublicationCellsPerRequest);
  if (!capacity)
    throw std::overflow_error(
        "cyclic current/successor completion capacity overflows");
  return capacity.value();
}

inline void run_retained_completion(
    void *, RetainedCompletionExecutor::Lease &lease) noexcept {
  auto task = std::move(lease.claim());
  // The body owns its captures and may wake a new layer before returning.
  // Return the now-empty outbound cell first. The common source's active
  // callback still owns the payload execution and source join.
  lease.retire();
  task();
}

} // namespace vulformer
