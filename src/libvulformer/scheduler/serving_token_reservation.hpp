#pragma once

#include "request_runtime.hpp"

#include <atomic>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace vulformer {

enum class ServingTokenReservationStatus {
  Reserved,
  TransientCapacityExceeded,
  PermanentCapacityExceeded
};

// Scheduler-owned logical token reservation. Implementations may reserve
// conventional KV pages or a different request-state representation; the
// scheduler does not infer a physical layout from this boundary.
class ServingTokenReservationAuthority {
public:
  virtual ~ServingTokenReservationAuthority() = default;
  virtual int total_token_capacity() const = 0;
  virtual int maximum_request_token_capacity() const = 0;
  ServingTokenReservationStatus
  empty_request_capacity_status(int required_tokens) const {
    if (required_tokens <= 0)
      throw std::invalid_argument(
          "token reservation capacity must be positive");
    return required_tokens <= maximum_request_token_capacity()
               ? ServingTokenReservationStatus::Reserved
               : ServingTokenReservationStatus::PermanentCapacityExceeded;
  }
  virtual ServingTokenReservationStatus
  reserve_initial_tokens(RequestId request, int token_capacity) = 0;
  virtual ServingTokenReservationStatus
  ensure_token_capacity(RequestId request, int required_tokens) = 0;

  // A predecessor may still write into this request while the scheduler
  // prepares its successor. Physical authorities must keep the same backing.
  virtual ServingTokenReservationStatus
  try_ensure_ahead_token_capacity(RequestId request, int required_tokens) {
    return ensure_token_capacity(request, required_tokens);
  }
  virtual void release_tokens(RequestId request) = 0;
  virtual bool has_token_reservation(RequestId request) const = 0;
  virtual int reserved_token_capacity(RequestId request) const = 0;
  virtual int request_allocation_units(RequestId request) const = 0;
  virtual int used_allocation_units() const = 0;
};

// Reserves only scheduler-visible token capacity and request slots. Physical
// KV allocation belongs to the selected CPU or GPU request-state owner; this
// authority must never allocate a second KV payload for GPU-resident requests.
class ServingRequestSlotTokenReservations final
    : public ServingTokenReservationAuthority {
public:
  ServingRequestSlotTokenReservations(std::size_t request_slots,
                                      int maximum_tokens_per_request);

  // Grow the logical slot inventory before publishing new execution slots.
  // Existing request IDs and token horizons keep their reservations.
  void reserve_request_slots(std::size_t request_slots);

  int total_token_capacity() const override;
  int maximum_request_token_capacity() const override;
  ServingTokenReservationStatus
  reserve_initial_tokens(RequestId request, int token_capacity) override;
  ServingTokenReservationStatus
  ensure_token_capacity(RequestId request, int required_tokens) override;
  void release_tokens(RequestId request) override;
  // Release an optional request-paged-state mirror without making an
  // unstarted or rejected request look like a scheduler invariant failure.
  bool release_tokens_if_reserved(RequestId request) noexcept;
  bool has_token_reservation(RequestId request) const override;
  int reserved_token_capacity(RequestId request) const override;
  int request_allocation_units(RequestId request) const override;
  int used_allocation_units() const override;

private:
  struct Slot {
    RequestId request;
    int tokens = 0;
    bool occupied = false;
  };
  Slot *find_locked(RequestId request) noexcept;
  const Slot *find_locked(RequestId request) const noexcept;

  int maximum_tokens_per_request_ = 0;
  std::atomic<int> total_tokens_{0};
  mutable std::mutex mutex_;
  std::vector<Slot> slots_;
  int used_slots_ = 0;
};

} // namespace vulformer
