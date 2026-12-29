#pragma once

#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"
#include <memory>
#include <mutex>
#include <stdexcept>

namespace vulformer {

// Physical compact-history charges follow their arrays through active, idle
// and growing states. The shared budget outlives the service when a reader
// still owns storage; it owns no request or continuation lifecycle.
class DeepSeekMlaStorageBudget final
    : public std::enable_shared_from_this<DeepSeekMlaStorageBudget> {
public:
  struct Charge {
    std::shared_ptr<DeepSeekMlaStorageBudget> owner;
    std::size_t bytes = 0;
    explicit Charge(std::shared_ptr<DeepSeekMlaStorageBudget> budget)
        : owner(std::move(budget)) {}
    Charge(const Charge &) = delete;
    Charge &operator=(const Charge &) = delete;
    ~Charge() {
      std::lock_guard lock(owner->mutex_);
      if (bytes > owner->live_bytes_)
        process_fatal_invariant("compact MLA storage charge");
      owner->live_bytes_ -= bytes;
    }
  };

  explicit DeepSeekMlaStorageBudget(std::size_t float_capacity) {
    grow(float_capacity);
  }

  void grow(std::size_t float_capacity) {
    const auto capacity = checked::try_multiply(float_capacity, sizeof(float));
    if (!capacity)
      throw std::invalid_argument("compact MLA storage budget overflows");
    std::lock_guard lock(mutex_);
    if (capacity_bytes_ < capacity.value())
      capacity_bytes_ = capacity.value();
  }

  // Establish the complete physical charge before allocating either array.
  std::shared_ptr<Charge> reserve(std::size_t floats) {
    const auto bytes = checked::try_multiply(floats, sizeof(float));
    if (!bytes)
      throw ServiceCapacityRejection(ServiceCapacityCause::Permanent,
                                     "compact MLA allocation exceeds budget");
    return reserve_bytes(bytes.value());
  }

  std::shared_ptr<Charge> reserve_bytes(std::size_t bytes) {
    auto charge = std::make_shared<Charge>(shared_from_this());
    std::lock_guard lock(mutex_);
    if (bytes > capacity_bytes_)
      throw ServiceCapacityRejection(ServiceCapacityCause::Permanent,
                                     "compact MLA allocation exceeds budget");
    if (bytes > capacity_bytes_ - live_bytes_)
      throw ServiceCapacityRejection(ServiceCapacityCause::Transient,
                                     "compact MLA storage budget exhausted");
    live_bytes_ += bytes;
    charge->bytes = bytes;
    return charge;
  }

  std::size_t live_floats() const {
    std::lock_guard lock(mutex_);
    return live_bytes_ / sizeof(float) +
           (live_bytes_ % sizeof(float) != 0);
  }

  std::size_t live_bytes() const {
    std::lock_guard lock(mutex_);
    return live_bytes_;
  }

private:
  mutable std::mutex mutex_;
  std::size_t capacity_bytes_ = 0;
  std::size_t live_bytes_ = 0;
};
} // namespace vulformer
