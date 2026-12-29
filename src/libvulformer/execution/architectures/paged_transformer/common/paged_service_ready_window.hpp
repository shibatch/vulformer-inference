#pragma once

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "scheduler/serving_scheduler_core.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

// Coordinator-owned formation plan, retained until every selected cohort has
// been handed off or the coordinator requests cancellation/replanning. Physical
// claims copy their own authority; these borrowed views never belong to workers
// and expire at reserve/finish. Row distribution and eligibility stay outside.
class PagedServiceReadyWindow final {
public:
  // Fallible host preparation at the service's existing inventory boundary.
  void reserve(std::size_t capacity) {
    members_.reserve(capacity);
    request_ids_.reserve(capacity);
    consumed_.reserve(capacity);
  }

  // While these starts own the entrance, a second planner may not publish.
  std::size_t available_plan_stages(std::size_t requested) const noexcept {
    return empty() ? requested : 0;
  }

  std::span<const ServingUnitStart> members() const noexcept {
    return members_;
  }
  std::span<const RequestId> request_ids() const noexcept {
    return request_ids_;
  }
  bool empty() const noexcept { return members_.empty(); }
  bool consumed(std::size_t index) const noexcept {
    return consumed_[index] != 0;
  }

  // Enumerate caller-selected authorized layer-zero starts in native order
  // (head before successor). Keep the first start per request and freeze only
  // a window requiring multiple physical groups, including the completed CPU
  // return reservation. An active window ignores later arrivals. O(K*N) for K
  // candidates/N selected members, no allocation after reserve or provider
  // wait.
  template <class Enumerate>
  bool begin(const ServingDeviceRoundLimits &limits,
             ServingExternalRowReservation cpu_returns, Enumerate &&enumerate) {
    if (!empty())
      return false;
    const auto capacity = std::min(
        {members_.capacity(), request_ids_.capacity(), consumed_.capacity()});
    auto rows = cpu_returns.rows;
    enumerate([&](const ServingUnitStart &unit) {
      if (std::any_of(members_.begin(), members_.end(),
                      [&](const auto &member) {
                        return member.request == unit.request;
                      }))
        return;
      if (members_.size() == capacity)
        fault("ready-window member capacity", unit.request);
      const auto total =
          checked::try_add(rows, static_cast<std::size_t>(unit.token_count));
      if (!total)
        fault("ready-window row count overflow", unit.request);
      members_.push_back(unit);
      rows = total.value();
    });
    if (members_.empty())
      return false;
    const auto count = checked::try_add(members_.size(), cpu_returns.members);
    if (!count)
      fault("ready-window member count overflow");
    if (count.value() <= static_cast<std::size_t>(limits.max_jobs) &&
        rows <= static_cast<std::size_t>(limits.max_packed_rows)) {
      members_.clear();
      return false;
    }
    for (const auto &member : members_) {
      request_ids_.push_back(member.request);
      consumed_.push_back(0);
    }
    return true;
  }

  bool contains(const ServingOperation &operation) const noexcept {
    return find(operation.request, operation.request_epoch, operation.job,
                operation.logical_token_begin)
        .has_value();
  }
  bool contains(const ServingUnitStart &unit) const noexcept {
    return find(unit.request, unit.request_epoch, unit.job,
                unit.logical_token_begin)
        .has_value();
  }

  // A repeated observation is harmless; no member/range is removed mid-plan.
  bool consume(const ServingUnitStart &unit) noexcept {
    const auto index = find(unit.request, unit.request_epoch, unit.job,
                            unit.logical_token_begin);
    if (!index)
      return false;
    consumed_[*index] = 1;
    return true;
  }

  // Caller policy has established the safe unsubmitted cancellation boundary.
  void request_replan() noexcept {
    if (!empty())
      replan_requested_ = true;
  }

  // Return whether coordinator-visible formation capacity was released. This
  // does not retire the independent traversal/physical claims already handed
  // off.
  bool finish_if_consumed() noexcept {
    if (empty() ||
        (!replan_requested_ &&
         !std::all_of(consumed_.begin(), consumed_.end(),
                      [](std::uint8_t consumed) { return consumed != 0; })))
      return false;
    members_.clear();
    request_ids_.clear();
    consumed_.clear();
    replan_requested_ = false;
    return true;
  }

private:
  // Exact generation/job correlation; a reused request ID is not this start.
  std::optional<std::size_t> find(RequestId request, std::uint64_t epoch,
                                  ServingJobId job, int begin) const noexcept {
    for (std::size_t index = 0; index < members_.size(); ++index) {
      const auto &member = members_[index];
      if (member.request == request && member.request_epoch == epoch &&
          member.job == job && member.logical_token_begin == begin)
        return index;
    }
    return std::nullopt;
  }

  [[noreturn]] void fault(const char *reason,
                          RequestId request = {}) const noexcept {
    const ProcessFatalContextValue context[]{
        {"request", request.value},
        {"members", members_.size()},
        {"capacity", std::min({members_.capacity(), request_ids_.capacity(),
                               consumed_.capacity()})}};
    process_fatal_invariant_with_context(reason, context);
  }
  std::vector<ServingUnitStart> members_;
  std::vector<RequestId> request_ids_;
  std::vector<std::uint8_t> consumed_;
  bool replan_requested_ = false;
};

} // namespace vulformer
