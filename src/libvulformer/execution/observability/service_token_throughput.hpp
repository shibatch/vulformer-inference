#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>

namespace vulformer {

// Approximate completed-token throughput in fixed engine-time windows. Reads
// never difference HTTP arrivals or wait for a coordinator/GPU. The short O(1)
// metadata lock protects two counters and thirty completed one-second buckets.
// Empty windows advance lazily, avoiding an extra sampling thread or timer.
class ServiceTokenThroughput {
public:
  using Clock = std::chrono::steady_clock;
  static constexpr auto interval = std::chrono::seconds(1);
  static constexpr std::size_t history_windows = 30;
  struct Sample {
    std::uint64_t sequence = 0;
    Clock::time_point ended_at;
    std::uint64_t prefill_tokens = 0, decode_tokens = 0;
  };
  // Oldest to newest, ending at the latest complete engine window. The value
  // owns its bounded copy and borrows no counter state after the read lock.
  struct History {
    std::array<Sample, history_windows> values{};
    std::size_t size = 0;
    std::span<const Sample> samples() const { return {values.data(), size}; }
    std::optional<Sample> latest() const {
      return size ? std::optional(values[size - 1]) : std::nullopt;
    }
  };

  explicit ServiceTokenThroughput(Clock::time_point started = Clock::now())
      : started_(started) {}

  void record(std::uint64_t prefill, std::uint64_t decode,
              Clock::time_point now = Clock::now()) {
    // O(W) at rollover, O(1) otherwise, W <= history_windows. No nested lock,
    // allocation, engine/provider work or completion wait occurs here.
    std::lock_guard lock(mutex_);
    advance_locked(now);
    prefill_ += prefill;
    decode_ += decode;
  }

  History recent(Clock::time_point now = Clock::now()) const {
    // Copy at most W completed records under the same metadata lock. Work is
    // independent of elapsed idle time and HTTP poll spacing; no allocation.
    std::lock_guard lock(mutex_);
    advance_locked(now);
    History result;
    result.size = static_cast<std::size_t>(
        std::min<std::uint64_t>(index_, history_windows));
    for (std::size_t i = 0; i < result.size; ++i) {
      const auto sequence = index_ - result.size + 1 + i;
      result.values[i] = completed_[sequence % history_windows];
    }
    return result;
  }

private:
  // Preserve the pending bucket and fill quiet seconds without walking a long
  // idle interval. Pending counts older than the retained horizon expire.
  void advance_locked(Clock::time_point now) const {
    if (now <= started_)
      return;
    const auto index = static_cast<std::uint64_t>((now - started_) / interval);
    if (index <= index_)
      return;
    const auto count = std::min<std::uint64_t>(index - index_, history_windows);
    for (auto sequence = index - count + 1; sequence <= index; ++sequence)
      completed_[sequence % history_windows] =
          Sample{sequence, started_ + interval * sequence,
                 sequence == index_ + 1 ? prefill_ : 0,
                 sequence == index_ + 1 ? decode_ : 0};
    index_ = index;
    prefill_ = decode_ = 0;
  }
  const Clock::time_point started_;
  mutable std::mutex mutex_;
  mutable std::uint64_t index_ = 0, prefill_ = 0, decode_ = 0;
  mutable std::array<Sample, history_windows> completed_{};
};

} // namespace vulformer
