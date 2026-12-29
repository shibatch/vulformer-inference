#include "scheduler/serving_token_reservation.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"

#include <algorithm>
#include <limits>

namespace vulformer {

ServingRequestSlotTokenReservations::ServingRequestSlotTokenReservations(
    std::size_t request_slots, int maximum_tokens_per_request)
    : maximum_tokens_per_request_(maximum_tokens_per_request) {
  if (maximum_tokens_per_request <= 0)
    throw std::invalid_argument("invalid maximum request token reservation");
  reserve_request_slots(request_slots);
}

void ServingRequestSlotTokenReservations::reserve_request_slots(
    std::size_t request_slots) {
  if (!request_slots)
    throw std::invalid_argument("request-slot token capacity is zero");
  const auto total = checked::try_multiply(
      request_slots, static_cast<std::size_t>(maximum_tokens_per_request_));
  if (!total ||
      total.value() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::overflow_error("request-slot token capacity overflows");
  // O(new capacity) host-only resize on growth. Slot contents and their
  // token horizons stay intact. The total becomes visible after allocation.
  std::lock_guard lock(mutex_);
  if (request_slots > slots_.size()) {
    slots_.resize(request_slots);
    total_tokens_.store(static_cast<int>(total.value()), std::memory_order_release);
  }
}

int ServingRequestSlotTokenReservations::total_token_capacity() const {
  return total_tokens_.load(std::memory_order_acquire);
}

int ServingRequestSlotTokenReservations::maximum_request_token_capacity()
    const {
  return maximum_tokens_per_request_;
}

ServingRequestSlotTokenReservations::Slot *
ServingRequestSlotTokenReservations::find_locked(RequestId request) noexcept {
  const auto found =
      std::find_if(slots_.begin(), slots_.end(), [&](const Slot &slot) {
        return slot.occupied && slot.request == request;
      });
  return found == slots_.end() ? nullptr : &*found;
}

const ServingRequestSlotTokenReservations::Slot *
ServingRequestSlotTokenReservations::find_locked(
    RequestId request) const noexcept {
  const auto found =
      std::find_if(slots_.begin(), slots_.end(), [&](const Slot &slot) {
        return slot.occupied && slot.request == request;
      });
  return found == slots_.end() ? nullptr : &*found;
}

ServingTokenReservationStatus
ServingRequestSlotTokenReservations::reserve_initial_tokens(
    RequestId request, int token_capacity) {
  if (token_capacity <= 0)
    throw std::invalid_argument("invalid initial token reservation");
  if (empty_request_capacity_status(token_capacity) !=
      ServingTokenReservationStatus::Reserved)
    return ServingTokenReservationStatus::PermanentCapacityExceeded;
  std::lock_guard lock(mutex_);
  if (find_locked(request))
    process_fatal_invariant("duplicate request-slot token reservation");
  const auto free =
      std::find_if(slots_.begin(), slots_.end(),
                   [](const Slot &slot) { return !slot.occupied; });
  if (free == slots_.end())
    return ServingTokenReservationStatus::TransientCapacityExceeded;
  free->request = request;
  free->tokens = token_capacity;
  free->occupied = true;
  ++used_slots_;
  return ServingTokenReservationStatus::Reserved;
}

ServingTokenReservationStatus
ServingRequestSlotTokenReservations::ensure_token_capacity(
    RequestId request, int required_tokens) {
  if (required_tokens <= 0)
    throw std::invalid_argument("invalid token reservation growth");
  if (empty_request_capacity_status(required_tokens) !=
      ServingTokenReservationStatus::Reserved)
    return ServingTokenReservationStatus::PermanentCapacityExceeded;
  std::lock_guard lock(mutex_);
  auto *slot = find_locked(request);
  if (!slot)
    process_fatal_invariant("missing request-slot token reservation");
  slot->tokens = std::max(slot->tokens, required_tokens);
  return ServingTokenReservationStatus::Reserved;
}

void ServingRequestSlotTokenReservations::release_tokens(RequestId request) {
  std::lock_guard lock(mutex_);
  auto *slot = find_locked(request);
  if (!slot || used_slots_ <= 0)
    process_fatal_invariant("request-slot token release mismatch");
  *slot = {};
  --used_slots_;
}

bool ServingRequestSlotTokenReservations::release_tokens_if_reserved(
    RequestId request) noexcept {
  std::lock_guard lock(mutex_);
  auto *slot = find_locked(request);
  if (!slot)
    return false;
  if (used_slots_ <= 0)
    process_fatal_invariant("request-slot token release mismatch");
  *slot = {};
  --used_slots_;
  return true;
}

bool ServingRequestSlotTokenReservations::has_token_reservation(
    RequestId request) const {
  std::lock_guard lock(mutex_);
  return find_locked(request) != nullptr;
}

int ServingRequestSlotTokenReservations::reserved_token_capacity(
    RequestId request) const {
  std::lock_guard lock(mutex_);
  const auto *slot = find_locked(request);
  return slot ? slot->tokens : 0;
}

int ServingRequestSlotTokenReservations::request_allocation_units(
    RequestId request) const {
  std::lock_guard lock(mutex_);
  return find_locked(request) ? 1 : 0;
}

int ServingRequestSlotTokenReservations::used_allocation_units() const {
  std::lock_guard lock(mutex_);
  return used_slots_;
}

} // namespace vulformer
