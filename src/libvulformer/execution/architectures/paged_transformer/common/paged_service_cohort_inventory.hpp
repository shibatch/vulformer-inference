#pragma once

#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "paged_transformer_request_handle.hpp"
#include "scheduler/serving_scheduler_core.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace vulformer {

// Coordinator-owned immutable traversal membership, independent of a provider.
// The service alone decides entrance eligibility and final reader retirement.
// Stable records survive quiescent inventory growth; no worker mutates them.
// Physical groups and logical traversals share one monotonic serial namespace.
class PagedServiceCohortInventory final {
public:
  PagedServiceCohortInventory() = default;
  PagedServiceCohortInventory(const PagedServiceCohortInventory &) = delete;
  PagedServiceCohortInventory &operator=(const PagedServiceCohortInventory &) = delete;

  struct Member {
    PagedTransformerMultiRequestHandle handle;
    ServingJobId job;
    ServingJobKind kind = ServingJobKind::PrefillChunk;
    int token_begin = 0;
    int rows = 0;
  };
  class Cohort {
  public:
    std::uint64_t identity() const noexcept { return identity_; }
    std::span<const Member> members() const noexcept { return members_; }

    // This preview excludes capacity-refused members for one pass. Unready
    // jobs cannot choose a layer for ready peers. O(M*U) for M members and U
    // unavailable IDs, plus M caller readiness probes. Membership is stable.
    template <class ReadyUnit>
    std::optional<std::size_t>
    ready_frontier(std::span<const RequestId> unavailable,
                   ReadyUnit &&ready_unit) const noexcept {
      std::optional<std::size_t> result;
      if (!identity_)
        return result;
      for (const auto &member : members_) {
        const RequestId request{member.handle.request_id.raw_id()};
        if (std::find(unavailable.begin(), unavailable.end(), request) !=
            unavailable.end())
          continue;
        if (const auto unit = ready_unit(member))
          result = result ? std::min(*result, *unit) : *unit;
      }
      return result;
    }

  private:
    friend class PagedServiceCohortInventory;
    std::size_t index_ = 0;
    std::uint64_t identity_ = 0;
    bool ordinary_decode_ = false;
    std::vector<Member> members_;
  };

  // Fallible host preparation at the service's existing quiescent boundary.
  // Append slots without moving a live cohort or modifying its membership.
  void reserve(std::size_t cohorts, std::size_t members) {
    while (cohorts_.size() < cohorts) {
      Cohort next;
      next.index_ = cohorts_.size();
      next.members_.reserve(members);
      cohorts_.push_back(std::move(next));
    }
  }

  std::uint64_t next_serial() const noexcept { return next_identity_; }
  // Consume the coordinator's next physical/traversal serial exactly once.
  std::uint64_t issue_serial() noexcept {
    const auto next = checked::try_add(next_identity_, std::uint64_t{1});
    if (!next)
      fault("cohort serial overflow");
    const auto issued = next_identity_;
    next_identity_ = next.value();
    return issued;
  }

  const std::deque<Cohort> &cohorts() const noexcept { return cohorts_; }

  // A drain can withdraw future authorizations while exact, already entered
  // cohorts remain in flight. Report their frozen grants before considering
  // an isolated last entrance.
  std::string_view snapshot_plan(
      const ServingGpuCohortPlan &lookahead,
      const std::vector<ServingPlannedCohortMember> &last_entrance,
      ServingGpuCohortPlan &observation) const {
    if (lookahead.generation) {
      observation.groups = lookahead.groups;
      return "lookahead";
    }
    observation.groups.clear();
    append_entered_groups(observation);
    if (!observation.groups.empty())
      return "entered";
    if (!last_entrance.empty()) {
      observation.groups.push_back(last_entrance);
      return "entrance";
    }
    return {};
  }

private:
  // Snapshot the geometry granted at layer zero, even if a member's current
  // chunk has already settled. Storage slots can be reused out of issue order.
  void append_entered_groups(ServingGpuCohortPlan &plan) const {
    std::vector<const Cohort *> entered;
    for (const auto &cohort : cohorts_)
      if (cohort.identity())
        entered.push_back(&cohort);
    std::ranges::sort(entered, {}, &Cohort::identity);
    for (const auto *cohort : entered) {
      auto &group = plan.groups.emplace_back();
      group.reserve(cohort->members().size());
      for (const auto &member : cohort->members())
        group.push_back({RequestId{member.handle.request_id.raw_id()},
                         member.handle.request_epoch,
                         member.kind,
                         member.token_begin, member.rows});
    }
  }

public:
  bool active() const noexcept {
    return std::any_of(cohorts_.begin(), cohorts_.end(),
                       [](const auto &cohort) { return cohort.identity_; });
  }

  // The ordinary one-row entrance serialization rule excludes speculative
  // verification. Preserve its policy independently of the displayed role.
  // O(C) coordinator metadata, independent of member count or GPU progress.
  bool ordinary_decode_active() const noexcept {
    return std::ranges::any_of(cohorts_, [](const auto &cohort) {
      return cohort.ordinary_decode_;
    });
  }

  // O(C*M) exact coordinator metadata for C slots and M members. A later job
  // or request epoch never borrows an older traversal's membership.
  std::uint64_t identity_for(
      PagedTransformerMultiRequestHandle handle,
      std::optional<ServingJobId> job = std::nullopt) const noexcept {
    for (const auto &cohort : cohorts_)
      if (cohort.identity_)
        for (const auto &member : cohort.members_)
          if (member.handle.request_id == handle.request_id &&
              member.handle.request_epoch == handle.request_epoch &&
              (!job || member.job == *job))
            return cohort.identity_;
    return 0;
  }

  struct ExactPoll {
    std::uint64_t identity = 0;
    std::optional<std::size_t> unit;
  };

  // Resolve an exact successor while another traversal is live. Only an
  // unplanned CPU-KV continuation may borrow the serial polling frontier.
  // A published entrance must wait or enter as a group at unit zero.
  ExactPoll exact_poll(const ServingSchedulerCore &scheduler,
                       PagedTransformerMultiRequestHandle handle,
                       const ServingOperation &operation, bool parallel,
                       bool wavefront, bool disjoint_prefill) const noexcept {
    const auto unit = operation.unit_identity.unit_index;
    if (const auto owner = identity_for(handle, operation.job))
      return {owner, unit};
    const bool embedding = operation.unit_kind == ModelExecutionUnitKind::Embedding;
    const bool planned = embedding && !scheduler.planned_gpu_entrance(operation).empty();
    if (parallel && embedding && (disjoint_prefill || planned))
      return {0, 0};
    if (wavefront)
      return {0, unit};
    if (!parallel && !planned)
      for (const auto &cohort : cohorts_)
        if (cohort.identity_)
          return {cohort.identity_, unit};
    return {};
  }

  struct Entrance {
    const Cohort &cohort;
    bool created;
  };

  // Validate an already selected physical subset, or freeze a new entrance.
  // All checks precede mutation. O(C*M*N) metadata for N selected members;
  // precharged storage makes this allocation-free, with no provider wait.
  Entrance enter(std::span<const Member> members,
                 bool new_entrance_allowed) noexcept {
    if (members.empty())
      fault("empty traversal entrance");
    std::uint64_t identity = 0;
    for (const auto &member : members) {
      const auto existing = identity_for(member.handle, member.job);
      if (existing) {
        if (identity && existing != identity)
          fault("traversal crossed immutable membership", member, identity);
        identity = existing;
      }
    }
    if (identity) {
      for (const auto &member : members)
        if (identity_for(member.handle, member.job) != identity)
          fault("traversal gained a member mid-pass", member, identity);
      return {find(identity), false};
    }
    if (!new_entrance_allowed)
      fault("traversal entrance lacks coordinator authority", members.front());
    auto empty = std::find_if(cohorts_.begin(), cohorts_.end(),
                             [](const auto &cohort) {
                               return !cohort.identity_ && cohort.members_.empty();
                             });
    if (empty == cohorts_.end() || members.size() > empty->members_.capacity())
      fault("traversal inventory capacity", members.front());
    const auto serial = issue_serial();
    empty->members_.insert(empty->members_.end(), members.begin(), members.end());
    empty->ordinary_decode_ = std::ranges::any_of(members, [](const auto &member) {
      return member.kind == ServingJobKind::DecodeStep;
    });
    empty->identity_ = serial;
    return {*empty, true};
  }

  // Called only after the coordinator proves every exact job/reader retired.
  // Unpublish identity before cancellation/rearm, retaining its immutable
  // members until settlement returns. The callback must not reenter this slot.
  // Exact stable slot plus serial makes retirement O(1), without rescanning C
  // slots for each retired cohort in the coordinator's existing C-slot pass.
  template <class Settle>
  void retire(const Cohort &selected, std::uint64_t identity,
              Settle &&settle) noexcept {
    if (selected.index_ >= cohorts_.size() ||
        &cohorts_[selected.index_] != &selected || !identity ||
        selected.identity_ != identity)
      fault("stale or foreign traversal retirement", {}, identity,
            selected.identity_);
    auto &cohort = cohorts_[selected.index_];
    cohort.identity_ = 0;
    cohort.ordinary_decode_ = false;
    settle(cohort.members());
    cohort.members_.clear();
  }

private:
  Cohort &find(std::uint64_t identity) noexcept {
    for (auto &cohort : cohorts_)
      if (identity && cohort.identity_ == identity)
        return cohort;
    fault("missing traversal identity", {}, identity);
  }
  // Preserve exact generation/job context at the first ownership violation.
  [[noreturn]] void fault(const char *reason,
                          Member member = {{}, {}, ServingJobKind::PrefillChunk, 0, 0},
                          std::uint64_t cohort = 0,
                          std::uint64_t actual_cohort = 0) const noexcept {
    const ProcessFatalContextValue context[]{
        {"request", member.handle.request_id.raw_id()},
        {"epoch", member.handle.request_epoch}, {"job", member.job.value},
        {"cohort", cohort}, {"actual_cohort", actual_cohort},
        {"next_serial", next_identity_},
        {"inventory_slots", cohorts_.size()}};
    process_fatal_invariant_with_context(reason, context);
  }
  std::deque<Cohort> cohorts_;
  std::uint64_t next_identity_ = 1;
};

} // namespace vulformer
