#pragma once

#include "kv/cpu_kv_range_storage.hpp"
#include "kv/kv_page_storage.hpp"
#include "kv/kv_reservation.hpp"
#include "scheduler/serving_token_reservation.hpp"
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

struct CpuKvPageManagerConfig {
  KvPageReservationConfig reservation;
  CpuKvRangeStorageConfig storage;

  void validate() const;
};

class CpuKvPageManager final : public ServingTokenReservationAuthority {
public:
  explicit CpuKvPageManager(CpuKvPageManagerConfig config);

  KvPageReservationStatus reserve_initial(RequestId request, int token_capacity,
      std::shared_ptr<const std::atomic<int>> committed_observation = {});
  // The caller must settle the writer before allowing a replacement. Old
  // readers retain their generation and the exact live prefix moves to the new one.
  KvPageReservationStatus ensure_capacity(RequestId request,
                                          int required_logical_tokens,
                                          std::optional<int> committed_tokens = {});
  // The coordinator owns an unpublished destination and pins the source as
  // an immutable committed prefix. Exact backing leases outlive this copy.
  std::size_t copy_committed_prefix(RequestId destination, RequestId source,
                                    int tokens) const;
  void release(RequestId request);

  struct PoolObservation {
    std::chrono::steady_clock::time_point captured_at;
    int reservation_pages = 0;
    int allocated_reservation_pages = 0;
    int storage_slots = 0;
    int allocated_storage_slots = 0;
    int tokens_per_page = 0;
    std::size_t bytes_per_slot = 0;
    std::size_t allocated_bytes = 0;
    std::size_t active_allocated_bytes = 0;
    std::uint64_t committed_tokens = 0;
  };
  std::optional<PoolObservation> try_observe_pool(std::span<const RequestId> active = {}) const;

  int total_pages() const;
  int free_pages() const;
  int used_pages() const;

  int total_slots() const;
  int free_slots() const;
  int used_slots() const;
  // Returns the storage pool's exact allocation extent for one live slot.
  size_t allocation_bytes_per_slot() const;
  size_t allocated_bytes() const;

  int tokens_per_page() const;
  int entry_capacity() const;
  const KvTensorLayout &key_layout() const noexcept;
  const KvTensorLayout &value_layout() const noexcept;
  int maximum_request_page_count() const;

  int request_page_count(RequestId request) const;
  int request_token_capacity(RequestId request) const;

  std::optional<CpuKvTokenRange> layer_token_range(
      RequestId request, int layer, int begin, int count) const;
  int total_token_capacity() const override;
  int maximum_request_token_capacity() const override;
  ServingTokenReservationStatus
  reserve_initial_tokens(RequestId request, int token_capacity) override;
  ServingTokenReservationStatus
  ensure_token_capacity(RequestId request, int required_tokens) override;
  ServingTokenReservationStatus
  try_ensure_ahead_token_capacity(RequestId request, int required_tokens) override;
  void release_tokens(RequestId request) override;
  bool has_token_reservation(RequestId request) const override;
  int reserved_token_capacity(RequestId request) const override;
  int request_allocation_units(RequestId request) const override;
  int used_allocation_units() const override;

private:
  struct HostRequest {
    CpuKvRangeStoragePool::Backing backing;
    int reserved_tokens = 0;
    std::uint64_t revision = 0;
  };
  using CommittedObservations = std::map<RequestId, std::shared_ptr<const std::atomic<int>>>;
  KvPageReservationStatus reserve_layered(
      RequestId request, int required, std::optional<int> committed,
      bool initial, std::unique_lock<std::recursive_mutex> &lock,
      CommittedObservations initial_observation = {});
  int used_slots_locked() const noexcept;
  int free_slots_locked() const noexcept;

  // Each owner publication updates request capacity and its backing together.
  // Locked accessors can compose these checks under a single monitor.
  mutable std::recursive_mutex mutex_;
  CpuKvPageManagerConfig config_;
  int reserved_host_tokens_ = 0;
  CpuKvRangeStoragePool storage_pool_;
  std::map<RequestId, std::shared_ptr<HostRequest>> host_requests_;
  CommittedObservations committed_observations_;
};

} // namespace vulformer
