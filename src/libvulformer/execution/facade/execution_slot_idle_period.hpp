#pragma once

#include <chrono>
#include <cstddef>
#include <optional>

namespace vulformer {

// Event-driven idle-capacity policy. The facade supplies authoritative counts
// and monotonic time; this owner neither schedules a wakeup nor owns buffers.
class ExecutionSlotIdlePeriod final {
public:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::seconds default_interval{60};

  explicit ExecutionSlotIdlePeriod(std::chrono::seconds interval)
      : interval_(interval) {}

  void observe(Clock::time_point now, std::size_t allocated,
               std::size_t executing) noexcept {
    if (executing >= allocated)
      idle_since_.reset();
    else if (!idle_since_)
      idle_since_ = now;
  }

  bool due(Clock::time_point now) const noexcept {
    return idle_since_ && now - *idle_since_ >= interval_;
  }

  // One successful retirement starts the next full interval. A busy attempt
  // leaves the elapsed period intact for the next ordinary engine event.
  void retired(Clock::time_point now) noexcept { idle_since_ = now; }

private:
  std::chrono::seconds interval_;
  std::optional<Clock::time_point> idle_since_;
};

} // namespace vulformer
