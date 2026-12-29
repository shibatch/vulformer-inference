#ifndef VULFORMER_EXECUTION_SERVICE_CAPACITY_REJECTION_HPP
#define VULFORMER_EXECUTION_SERVICE_CAPACITY_REJECTION_HPP

#include <cstddef>
#include "core/process_fatal.hpp"
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace vulformer {

// Stable detail for the native WOULD_BLOCK result. The HTTP FIFO can wait
// for released capacity without treating a maintenance wait as a shortage.
inline constexpr char queued_gpu_layout_capacity_reason[] =
    "adaptive admission is waiting for a GPU KV layout";

enum class ServiceCapacityCause {
  Permanent,
  Transient,
  AdmissionExhausted,
  IdlePrefillWorkspaceUnavailable,
  IdleFixedAddressAdmissionUnavailable
};

inline std::size_t
service_available_capacity_or_terminate(std::size_t reserved,
                                        std::size_t capacity) noexcept {
  if (reserved > capacity)
    ::vulformer::process_fatal_invariant("service capacity rejection invariant");
  return capacity - reserved;
}

inline std::string service_capacity_diagnostic(
    std::string_view owner, std::size_t required, std::size_t capacity,
    std::string_view authority) {
  return std::string(owner) + " requires " + std::to_string(required) +
         " units but the " + std::string(authority) + " capacity is " +
         std::to_string(capacity);
}

class ServiceCapacityRejection final : public std::runtime_error {
public:
  ServiceCapacityRejection(ServiceCapacityCause cause, const char *message)
      : std::runtime_error(message), cause_(cause) {}
  ServiceCapacityRejection(ServiceCapacityCause cause, std::string message)
      : std::runtime_error(std::move(message)), cause_(cause) {}

  ServiceCapacityCause cause() const noexcept { return cause_; }

private:
  ServiceCapacityCause cause_;
};

} // namespace vulformer

#endif
