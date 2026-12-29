#pragma once

#include "core/checked/checked.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace vulformer {

// Compose already-resolved physical charges, never buffer geometry. The model
// ceiling applies to its selected device-local heap; every service allocation
// retains its own heap separately. Construction uploads retire before service
// construction, while execution backings and service resources coexist. KV and
// relocatable attention subsequently share the remaining physical backing.
class VulkanModelCapacity final {
public:
  // Process diagnostic selection, installed before service workers start.
  // Allocation checks run only at cold construction boundaries, also in
  // Release.
  static void set_checks_enabled(bool enabled) noexcept {
    checks_enabled_.store(enabled, std::memory_order_relaxed);
  }
  static bool checks_enabled() noexcept {
    return checks_enabled_.load(std::memory_order_relaxed);
  }

  struct BackendPeaks {
    std::uint64_t construction = 0;
    std::uint64_t execution = 0;
  };

  VulkanModelCapacity(BackendPeaks backend, std::uint64_t service,
                      std::optional<std::uint64_t> selected_heap_limit)
      : backend_(backend), service_(service), limit_(selected_heap_limit) {
    const auto combined = checked::try_add(backend.execution, service);
    if (!combined)
      throw std::length_error(
          "Vulkan execution plus service heap charge overflows");
    execution_with_service_ = combined.value();
    required_ = std::max(backend.construction, execution_with_service_);
  }

  // Legacy backend parameter zero means no separate model ceiling. An actual
  // physical budget of zero remains a finite, empty budget in the constructor.
  static VulkanModelCapacity for_model_limit(BackendPeaks backend,
                                             std::uint64_t service,
                                             std::uint64_t legacy_model_limit) {
    return {backend, service,
            legacy_model_limit
                ? std::optional<std::uint64_t>(legacy_model_limit)
                : std::nullopt};
  }

  std::uint64_t required_bytes() const noexcept { return required_; }
  std::uint64_t deficit_bytes() const noexcept {
    return limit_ && required_ > *limit_ ? required_ - *limit_ : 0;
  }
  bool fits() const noexcept { return !deficit_bytes(); }

  // An absent model ceiling leaves the runtime's physical budget authoritative.
  // This never treats a finite empty physical budget as unlimited.
  std::uint64_t remaining_bytes() const {
    if (!fits())
      throw std::length_error("Vulkan model capacity exceeded: " +
                              diagnostic());
    return limit_ ? *limit_ - execution_with_service_
                  : std::numeric_limits<std::uint64_t>::max();
  }
  std::string diagnostic() const {
    return "construction=" + std::to_string(backend_.construction) +
           " execution=" + std::to_string(backend_.execution) +
           " service=" + std::to_string(service_) +
           " required=" + std::to_string(required_) + " limit=" +
           (limit_ ? std::to_string(*limit_) : std::string("unbounded")) +
           " deficit=" + std::to_string(deficit_bytes()) + " kv_remainder=" +
           (fits() ? limit_ ? std::to_string(*limit_ - execution_with_service_)
                            : std::string("physical_budget")
                   : std::string("0")) +
           " bytes";
  }

private:
  inline static std::atomic<bool> checks_enabled_{false};
  BackendPeaks backend_;
  std::uint64_t service_ = 0;
  std::optional<std::uint64_t> limit_;
  std::uint64_t execution_with_service_ = 0;
  std::uint64_t required_ = 0;
};

} // namespace vulformer
