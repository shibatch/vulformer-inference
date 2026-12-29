#include "kv/cpu_kv_page_manager.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "model_utils.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vulformer {
namespace {

ServingTokenReservationStatus
to_serving_reservation_status(const KvPageReservationStatus &status) noexcept {
  if (status.ok)
    return ServingTokenReservationStatus::Reserved;
  if (status.failure_reason ==
      KvPageReservationFailureReason::TransientCapacityExceeded)
    return ServingTokenReservationStatus::TransientCapacityExceeded;
  if (status.failure_reason ==
      KvPageReservationFailureReason::PermanentCapacityExceeded)
    return ServingTokenReservationStatus::PermanentCapacityExceeded;
  process_fatal_invariant("CPU KV page manager invariant");
}

} // namespace

size_t CpuKvPageManager::allocation_bytes_per_slot() const {
  std::lock_guard lock(mutex_);
  return storage_pool_.allocation_bytes_per_slot();
}

size_t CpuKvPageManager::allocated_bytes() const {
  // Read the shared pool accounting in O(1) under the manager monitor.
  std::lock_guard lock(mutex_);
  return storage_pool_.allocated_bytes();
}

void CpuKvPageManagerConfig::validate() const {
  reservation.validate();
  if (storage.tokens_per_unit != reservation.tokens_per_page)
    throw std::invalid_argument("CPU KV storage and capacity geometry differ");
}

CpuKvPageManager::CpuKvPageManager(CpuKvPageManagerConfig config)
    : config_(std::move(config)), storage_pool_(config_.storage) {
  config_.validate();
}

KvPageReservationStatus CpuKvPageManager::reserve_initial(
    RequestId request, int token_capacity,
    std::shared_ptr<const std::atomic<int>> committed_observation) {
  std::unique_lock lock(mutex_);
  try {
    request.validate();
  } catch (...) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::InvalidRequest,
            "Invalid request ID"};
  }

  if (token_capacity < 0) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::InvalidArgument,
            "Negative token capacity"};
  }

  if (has_token_reservation(request)) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::DuplicateRequest,
            "Request already exists"};
  }

  // preflight checks using overflow-safe helper
  int pages_needed = 0;
  try {
    pages_needed = ceil_div_tokens_to_pages(
        token_capacity, config_.reservation.tokens_per_page);
  } catch (...) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::PermanentCapacityExceeded,
            "Token capacity calculation overflow"};
  }

  if (pages_needed > maximum_request_page_count()) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::PermanentCapacityExceeded,
            "Request exceeds empty CPU KV page/slot capacity"};
  }
  if (pages_needed > free_pages()) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::TransientCapacityExceeded,
            "Not enough free pages"};
  }
  if (pages_needed > free_slots_locked()) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::TransientCapacityExceeded,
            "Not enough free CPU KV storage slots"};
  }

  CommittedObservations observer;
  if (committed_observation)
    observer.emplace(request, std::move(committed_observation));
  return reserve_layered(request, pages_needed, {}, true, lock, std::move(observer));
}

KvPageReservationStatus
CpuKvPageManager::ensure_capacity(RequestId request,
                                  int required_logical_tokens,
                                  std::optional<int> committed_tokens) {
  std::unique_lock lock(mutex_);
  try {
    request.validate();
  } catch (...) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::InvalidRequest,
            "Invalid request ID"};
  }

  if (required_logical_tokens < 0) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::InvalidArgument,
            "Negative required tokens"};
  }

  if (!has_token_reservation(request)) {
    return {false,
            0,
            0,
            free_pages(),
            KvPageReservationFailureReason::UnknownRequest,
            "Unknown request ID"};
  }

  if (required_logical_tokens > maximum_request_token_capacity()) {
    return {false,
            0,
            request_page_count(request),
            free_pages(),
            KvPageReservationFailureReason::PermanentCapacityExceeded,
            "Request exceeds empty CPU KV page/slot capacity"};
  }

  return reserve_layered(request,
      ceil_div_tokens_to_pages(required_logical_tokens, config_.reservation.tokens_per_page),
      committed_tokens, false, lock);
}

KvPageReservationStatus CpuKvPageManager::reserve_layered(
    RequestId request, int required, std::optional<int> committed,
    bool initial, std::unique_lock<std::recursive_mutex> &lock,
    CommittedObservations initial_observation) {
  std::shared_ptr<HostRequest> owner;
  if (!initial)
    owner = host_requests_.at(request);
  for (;;) {
    if (!initial) {
      const auto found = host_requests_.find(request);
      if (found == host_requests_.end() || found->second != owner)
        return {false, 0, 0, free_pages(),
                KvPageReservationFailureReason::UnknownRequest,
                "CPU KV request retired during range preparation"};
    }
    const int token_width = config_.reservation.tokens_per_page;
    const int previous_tokens = owner ? owner->reserved_tokens : 0;
    const int current = previous_tokens / token_width;
    const int target = std::max(current, required);
    const auto capacity_failure = [&](KvPageReservationFailureReason reason, const char *message) {
      return KvPageReservationStatus{false, 0, current,
          free_pages(), reason, message};
    };
    if (target - current > std::min(free_pages(), free_slots_locked()))
      return capacity_failure(KvPageReservationFailureReason::TransientCapacityExceeded,
                              "Not enough free CPU KV capacity");

    int prefix = committed.value_or(previous_tokens);
    if (!committed) {
      const auto observation = committed_observations_.find(request);
      if (observation != committed_observations_.end())
        prefix = observation->second->load(std::memory_order_relaxed);
    }
    if (prefix < 0 || prefix > previous_tokens)
      throw std::logic_error("CPU KV committed prefix exceeds its reservation");
    if (!initial && target == current)
      return {true, 0, current, free_pages(),
              KvPageReservationFailureReason::None, {}};

    auto previous = owner ? owner->backing : CpuKvRangeStoragePool::Backing{};
    auto prepared = previous;
    const auto revision = owner ? owner->revision : 0;
    if (static_cast<std::size_t>(target) > previous.capacity_units) {
      // Keep some physical runway without changing the logical reservation.
      // Both allocations contribute to the byte charge until old readers retire.
      constexpr std::size_t headroom_divisor = 2;
      const auto maximum = static_cast<std::size_t>(maximum_request_page_count());
      const auto exact = static_cast<std::size_t>(target);
      const auto capacity = std::max(exact, std::min(maximum,
          previous.capacity_units + previous.capacity_units / headroom_divisor));

      // Request progress has settled the writer. Each attempt under the
      // manager monitor does O(log N) owner/accounting lookups for N live
      // requests, plus allocation of the map nodes on initial publication.
      // Release the monitor for backing allocation and the committed byte copy.
      lock.unlock();
      try {
        prepared = storage_pool_.allocate(capacity);
      } catch (const std::bad_alloc &) {
        if (capacity == exact)
          throw;
        prepared = storage_pool_.allocate(exact);
      }
      if (prefix)
        storage_pool_.copy_prefix(prepared, previous, prefix);

      lock.lock();
      const auto found = host_requests_.find(request);
      if (initial && found != host_requests_.end()) {
        auto refusal = capacity_failure(KvPageReservationFailureReason::DuplicateRequest,
                                        "Request already exists");
        lock.unlock();
        return refusal;
      }
      if (!initial && (found == host_requests_.end() || found->second != owner)) {
        auto refusal = capacity_failure(KvPageReservationFailureReason::UnknownRequest,
                                        "CPU KV request retired during range preparation");
        lock.unlock();
        return refusal;
      }
      if (!initial && revision != owner->revision) {
        lock.unlock();
        prepared = {};
        previous = {};
        lock.lock();
        continue;
      }
      if (target - current > std::min(free_pages(), free_slots_locked())) {
        auto refusal = capacity_failure(KvPageReservationFailureReason::TransientCapacityExceeded,
                                        "Not enough free CPU KV capacity after range preparation");
        lock.unlock();
        return refusal;
      }
    }

    // Stage the index nodes before publishing the new generation.
    std::map<RequestId, std::shared_ptr<HostRequest>> new_request;
    if (initial) {
      owner = std::make_shared<HostRequest>();
      new_request.emplace(request, owner);
    }
    if (owner->revision == std::numeric_limits<std::uint64_t>::max())
      process_fatal_invariant("CPU KV range version overflows");
    ++owner->revision;
    owner->backing = std::move(prepared);
    owner->reserved_tokens = target * token_width;
    reserved_host_tokens_ += (target - current) * token_width;
    host_requests_.merge(new_request);
    committed_observations_.merge(initial_observation);
    const auto free = free_pages();
    lock.unlock(); // Old backing may be freed here, or after its last reader.
    return {true, target - current, target, free,
            KvPageReservationFailureReason::None, {}};
  }
}

int CpuKvPageManager::used_slots_locked() const noexcept {
  return reserved_host_tokens_ / config_.reservation.tokens_per_page;
}

int CpuKvPageManager::free_slots_locked() const noexcept {
  return storage_pool_.total_slots() - used_slots_locked();
}

std::size_t CpuKvPageManager::copy_committed_prefix(
    RequestId destination, RequestId source, int tokens) const {
  CpuKvRangeStoragePool::Backing input, output;
  {
    std::lock_guard lock(mutex_);
    const auto &from = *host_requests_.at(source);
    const auto &to = *host_requests_.at(destination);
    const auto committed = committed_observations_.find(source);
    if (source == destination || tokens <= 0 ||
        tokens > from.reserved_tokens || tokens > to.reserved_tokens ||
        committed == committed_observations_.end() ||
        tokens > committed->second->load(std::memory_order_relaxed))
      throw std::logic_error("CPU KV prefix copy requires committed and reserved ranges");
    input = from.backing;
    output = to.backing;
  }
  return storage_pool_.copy_prefix(output, input, tokens);
}

void CpuKvPageManager::release(RequestId request) {
  std::unique_lock lock(mutex_);
  auto removed = host_requests_.extract(request);
  if (!removed)
    return;
  committed_observations_.erase(request);
  reserved_host_tokens_ -= removed.mapped()->reserved_tokens;
  lock.unlock();
}

std::optional<CpuKvPageManager::PoolObservation>
CpuKvPageManager::try_observe_pool(std::span<const RequestId> active) const {
  // O(R + A log R) for R histories and A active owners. The try-lock stabilizes
  // their CPU ownership without borrowing request transactions or backing.
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock())
    return std::nullopt;
  PoolObservation result{
      std::chrono::steady_clock::now(), config_.reservation.total_pages,
      used_pages(), storage_pool_.total_slots(),
      used_slots_locked(), config_.reservation.tokens_per_page,
      storage_pool_.allocation_bytes_per_slot(), storage_pool_.allocated_bytes()};
  // Physical owners may outlive execution for continuation reuse.
  for (const auto id : active)
    if (const auto it = host_requests_.find(id); it != host_requests_.end())
      result.active_allocated_bytes += it->second->backing.allocated_bytes;
  for (const auto &entry : committed_observations_)
    result.committed_tokens += static_cast<std::uint64_t>(
        entry.second->load(std::memory_order_relaxed));
  return result;
}

int CpuKvPageManager::total_pages() const {
  std::lock_guard lock(mutex_);
  return config_.reservation.total_pages;
}
int CpuKvPageManager::free_pages() const {
  std::lock_guard lock(mutex_);
  return config_.reservation.total_pages - used_pages();
}
int CpuKvPageManager::used_pages() const {
  std::lock_guard lock(mutex_);
  return used_slots_locked();
}

int CpuKvPageManager::total_slots() const {
  std::lock_guard lock(mutex_);
  return storage_pool_.total_slots();
}
int CpuKvPageManager::free_slots() const {
  std::lock_guard lock(mutex_);
  return free_slots_locked();
}
int CpuKvPageManager::used_slots() const {
  std::lock_guard lock(mutex_);
  return used_slots_locked();
}

int CpuKvPageManager::tokens_per_page() const {
  std::lock_guard lock(mutex_);
  return config_.reservation.tokens_per_page;
}
int CpuKvPageManager::entry_capacity() const {
  std::lock_guard lock(mutex_);
  return storage_pool_.entry_capacity();
}

const KvTensorLayout &CpuKvPageManager::key_layout() const noexcept {
  return storage_pool_.key_layout();
}

const KvTensorLayout &CpuKvPageManager::value_layout() const noexcept {
  return storage_pool_.value_layout();
}

int CpuKvPageManager::maximum_request_page_count() const {
  std::lock_guard lock(mutex_);
  return std::min(config_.reservation.total_pages, storage_pool_.total_slots());
}

int CpuKvPageManager::request_page_count(RequestId request) const {
  std::lock_guard lock(mutex_);
  return request_token_capacity(request) / config_.reservation.tokens_per_page;
}

int CpuKvPageManager::request_token_capacity(RequestId request) const {
  std::lock_guard lock(mutex_);
  const auto found = host_requests_.find(request);
  return found == host_requests_.end() ? 0 : found->second->reserved_tokens;
}

std::optional<CpuKvTokenRange> CpuKvPageManager::layer_token_range(
    RequestId request, int layer, int begin, int count) const {
  if (begin < 0 || count <= 0)
    throw std::invalid_argument("CPU KV token range is empty or starts before zero");
  // O(log R) lookup and a lease on the current backing for R requests.
  std::lock_guard lock(mutex_);
  const auto found = host_requests_.find(request);
  if (found == host_requests_.end())
    return std::nullopt;
  const auto &owner = *found->second;
  const auto capacity = static_cast<std::size_t>(owner.reserved_tokens);
  const auto first = static_cast<std::size_t>(begin);
  if (first > capacity || static_cast<std::size_t>(count) > capacity - first)
    throw std::out_of_range("CPU KV token interval exceeds its reservation");
  return storage_pool_.layer_token_range(layer, first, owner.backing);
}

int CpuKvPageManager::total_token_capacity() const {
  const auto pages = total_pages();
  const auto tokens = tokens_per_page();
  const auto capacity = checked::try_multiply(pages, tokens);
  if (!capacity)
    throw std::overflow_error("KV token capacity overflow");
  return capacity.value();
}

int CpuKvPageManager::maximum_request_token_capacity() const {
  const auto pages = maximum_request_page_count();
  const auto tokens = tokens_per_page();
  const auto capacity = checked::try_multiply(pages, tokens);
  if (!capacity)
    throw std::overflow_error("per-request KV token capacity overflow");
  return capacity.value();
}

ServingTokenReservationStatus
CpuKvPageManager::reserve_initial_tokens(RequestId request,
                                         int token_capacity) {
  if (token_capacity <= 0)
    process_fatal_invariant("CPU KV page manager invariant");
  return to_serving_reservation_status(
      reserve_initial(request, token_capacity));
}

ServingTokenReservationStatus
CpuKvPageManager::ensure_token_capacity(RequestId request,
                                        int required_tokens) {
  if (required_tokens <= 0)
    process_fatal_invariant("CPU KV page manager invariant");
  return to_serving_reservation_status(
      ensure_capacity(request, required_tokens));
}

ServingTokenReservationStatus
CpuKvPageManager::try_ensure_ahead_token_capacity(RequestId request,
                                                  int required_tokens) {
  std::lock_guard lock(mutex_);
  const auto found = host_requests_.find(request);
  if (found == host_requests_.end() || required_tokens <= 0)
    process_fatal_invariant("CPU KV successor has no request reservation");
  if (required_tokens > maximum_request_token_capacity())
    return ServingTokenReservationStatus::PermanentCapacityExceeded;
  const auto minimum = ceil_div_tokens_to_pages(
      required_tokens, config_.reservation.tokens_per_page);
  if (static_cast<std::size_t>(minimum) > found->second->backing.capacity_units)
    return ServingTokenReservationStatus::TransientCapacityExceeded;
  // The outer monitor keeps the checked backing current. This call can grow
  // the logical reservation within the same physical allocation.
  return ensure_token_capacity(request, required_tokens);
}

void CpuKvPageManager::release_tokens(RequestId request) { release(request); }

bool CpuKvPageManager::has_token_reservation(RequestId request) const {
  std::lock_guard lock(mutex_);
  return host_requests_.contains(request);
}

int CpuKvPageManager::reserved_token_capacity(RequestId request) const {
  return request_token_capacity(request);
}

int CpuKvPageManager::request_allocation_units(RequestId request) const {
  return request_page_count(request);
}

int CpuKvPageManager::used_allocation_units() const { return used_pages(); }

} // namespace vulformer
