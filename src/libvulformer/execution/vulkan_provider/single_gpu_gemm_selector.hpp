#pragma once

#include "execution/physical_operation/physical_gemm_operation.hpp"

#include <atomic>
#include <cstddef>
#include <optional>
#include <vector>

namespace vulformer {

struct SingleGpuGemmSelectorConfig {
  Place exact_device = Place::local_gpu(0);
  PhysicalGemmCandidateLimits limits;
  std::size_t maximum_tracked_buckets = 0;
  std::size_t maximum_bypasses = 0;
  std::size_t maximum_in_flight_rounds = 1;
  // The parent backend publishes slot growth after its dependencies are ready.
  // Its lifetime covers every selector claim and completion.
  const std::atomic<std::size_t> *published_request_slots = nullptr;
  std::size_t rounds_per_request_slot = 0;
};

struct SingleGpuGemmSelectorSnapshot {
  bool round_in_flight = false;
  std::size_t in_flight_rounds = 0;
  std::size_t maximum_in_flight_rounds = 0;
  std::uint64_t completed_rounds = 0;
  std::uint64_t snapshot_attempts = 0;
  std::uint64_t revision_races = 0;
};

class SingleGpuGemmSelector {
public:
  SingleGpuGemmSelector(PhysicalGemmReadyBuckets &buckets,
                        SingleGpuGemmSelectorConfig config);

  std::optional<PhysicalGemmClaim> claim_next();
  PhysicalGemmClaim accept_prepared(PhysicalGemmClaim claim);
  void accept_completion() noexcept;
  void discard_for_shutdown() noexcept;
  SingleGpuGemmSelectorSnapshot snapshot() const noexcept;

private:
  void reserve_published_round_capacity();
  struct WaitState {
    std::optional<PhysicalGemmCompatibilityKey> key;
    std::size_t bypasses = 0;
  };

  struct InFlightRound {
    std::size_t wait_slot = 0;
    std::uint64_t sequence = 0;
    std::size_t in_flight_members = 0;
    std::size_t in_flight_packed_rows = 0;
  };

  std::size_t wait_slot(const PhysicalGemmCompatibilityKey &key);
  std::size_t bypass_count(const PhysicalGemmCompatibilityKey &key) const;
  void
  remember_selection(const std::vector<PhysicalGemmReadyCandidate> &candidates,
                     std::size_t selected, std::size_t members,
                     std::size_t packed_rows);

  PhysicalGemmReadyBuckets &buckets_;
  SingleGpuGemmSelectorConfig config_;
  std::vector<WaitState> waits_;
  std::vector<InFlightRound> in_flight_;
  std::uint64_t next_in_flight_sequence_ = 1;
  std::size_t in_flight_rounds_ = 0;
  SingleGpuGemmSelectorSnapshot snapshot_;
};

} // namespace vulformer
