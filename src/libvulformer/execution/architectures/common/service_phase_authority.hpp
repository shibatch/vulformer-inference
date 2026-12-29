#pragma once

#include <exception>
#include "core/process_fatal.hpp"
#include <utility>

namespace vulformer {

// Policy-free one-shot authority for a service-orchestration phase. Moving a
// phase record transfers the active bit; its receiving transition must consume
// that bit before using the record to mutate service state.
class ServicePhaseAuthority final {
public:
  ServicePhaseAuthority() noexcept = default;
  ServicePhaseAuthority(const ServicePhaseAuthority &) = delete;
  ServicePhaseAuthority &operator=(const ServicePhaseAuthority &) = delete;
  ServicePhaseAuthority(ServicePhaseAuthority &&other) noexcept
      : active_(std::exchange(other.active_, false)) {}
  ServicePhaseAuthority &operator=(ServicePhaseAuthority &&) = delete;

  bool active() const noexcept { return active_; }
  void consume() noexcept {
    if (!std::exchange(active_, false))
      ::vulformer::process_fatal_invariant("service phase authority invariant");
  }

private:
  bool active_ = true;
};

} // namespace vulformer
