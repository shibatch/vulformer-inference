#pragma once

#include "core/process_fatal.hpp"

#include <atomic>
#include <cstddef>

namespace vulformer {

// Logical requests only. Physical invocations, cleanup and retained results
// keep their existing owners after a terminal decision stops generation.
class ServiceExecutionActivity final {
public:
  void begin() noexcept { active_.fetch_add(1, std::memory_order_release); }
  void finish() noexcept {
    if (!active_.fetch_sub(1, std::memory_order_acq_rel))
      process_fatal_invariant("logical execution activity underflow");
  }
  std::size_t active() const noexcept {
    return active_.load(std::memory_order_acquire);
  }

private:
  std::atomic<std::size_t> active_{0};
};

} // namespace vulformer
