#pragma once

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace vulformer {

// Observes the caller's existing physical geometry and selected composition.
// These fields do not introduce another allocation or scheduling authority.
struct RetainedInputReservationOptions {
  std::size_t maximum_member_rows;
  std::size_t maximum_banks;
  std::size_t workspace_capacity;
  bool independent_storage = false;
  bool retire_idle_programs = true;
  bool separate_shared_inputs = false;
};

// Composed inputs either all need a new frame or all carry the same frame.
// The coordinator may use this same observation to partition a physical
// preview, without changing the frozen logical cohort or allocating a frame.
template <class Entry>
bool retained_input_storage_matches(const Entry &a, const Entry &b) noexcept {
  return bool(a) == bool(b) && (!a || a->storage == b->storage);
}

// Describes the already owned physical input range, without granting storage.
struct RetainedInputRowRange {
  const void *storage;
  std::size_t first;
  std::size_t rows;
};

// Native post composition needs one shared frame with contiguous selected rows.
// Project preserves the caller's per-member readiness/lifecycle checks in
// order; an absent observation refuses the group. O(M), no allocation or
// waiting.
template <class Range, class Project>
bool retained_input_rows_form_shared_prefix(const Range &members,
                                            Project project) {
  std::optional<const void *> storage;
  std::size_t next = 0;
  for (const auto &member : members) {
    const auto row = project(member);
    if (!row || row->first != next || (storage && row->storage != *storage))
      return false;
    storage = row->storage;
    const auto end = checked::try_add(next, row->rows);
    if (!end)
      throw std::length_error("cyclic post rows overflow");
    next = end.value();
  }
  return storage.has_value();
}

// A completed CPU post can carry its workspace but only has a Context bridge.
// Keep the native release-before-retry order: once its covering reader retires,
// an idle Context bank must not block ready CPU returns while Q/K/V is busy.
// This is O(1) row/owner observation plus the caller's existing acquisition;
// no allocation policy, worker, notification or completion wait lives here.
template <class RowInterval, class Acquire>
bool prepare_retained_input_bridge(RowInterval &rows, Acquire &acquire) {
  if (!rows)
    throw std::logic_error("cyclic input bridge interval is absent");
  auto &backing = rows.backing();
  if (!backing.output_only_bridge)
    return true;
  if (!rows.reader_available())
    return false;
  backing.bridge = {};
  auto bridge = acquire(rows.total_rows());
  if (!bridge)
    return false;
  backing.bridge = std::move(*bridge);
  backing.output_only_bridge = false;
  return true;
}

// The native and virtual adapters supply exact slot bindings and already
// funded frame acquisition. Preserve source members until their covering copy;
// failed preparation restores the original bindings before returning pressure.
// Calls use the existing coordinator/backend serialization. Metadata scans are
// O(M^2 + B*M) for M selected members and B candidate banks, plus binding
// callback, lower frame, row/view and reclamation work. No worker, completion wait, mutex or
// independent placement policy lives here.
// A Binding has storage/member/rows, settled_for_reuse and input_owner; its
// storage supplies the canonical retained row/member/reader mechanism.
// Caller contract (both native and virtual adapters):
// - Serialize this entire call with changes to the selected slots and pools.
//   Indices are unique, in range, and stable; interval_at returns the same
//   optional-entry lvalue on every call. Callbacks must not grow or erase the
//   entry inventory or reenter reservation while these references are live.
// - Reserve probes an already funded bank for the exact supplied row counts;
//   it returns an owned grant or absence, without waiting or changing the
//   selected members. Retry may retire idle recordings and invoke the probe
//   again, but must return after inspecting current state, not await progress.
// - Unavailable records a refusal and returns false. The coordinator retains
//   the work and determines when to retry. OnReuse only observes reuse; it
//   cannot invalidate a binding. Neither callback publishes device work.
// - Bindings are installed only after fallible member/view construction.
//   Binding moves and optional installation must not throw. If separate input
//   preparation refuses or throws, detached source bindings are restored;
//   idle recordings already retired by Retry are not resurrected.
// - Success grants bindings, not completion: the caller pins a covering reader
//   before submission, keeps input_owner through the source copy, and returns
//   reader/member leases only after their last device access. The caller owns
//   cancellation, completion publication and resource-progress notification.
template <class EntryAt, class Reserve, class Retry, class Unavailable,
          class OnReuse>
bool try_reserve_retained_input_group(
    std::span<const std::size_t> indices, std::span<const std::size_t> rows,
    const RetainedInputReservationOptions &options, EntryAt &interval_at,
    Reserve &reserve, Retry &retry, Unavailable &unavailable,
    OnReuse &on_reuse) {
  using Entry = std::remove_reference_t<decltype(interval_at(std::size_t{}))>;
  using Binding = typename Entry::value_type;
  using Storage =
      typename decltype(std::declval<Binding>().storage)::element_type;
  const auto maximum_banks = options.maximum_banks;
  const auto independent_storage = options.independent_storage;
  const auto retire_idle_programs = options.retire_idle_programs;
  const auto separate_shared_inputs = options.separate_shared_inputs;
  if (indices.empty() || rows.size() != indices.size() ||
      std::any_of(rows.begin(), rows.end(), [&](auto count) {
        return !count || count > options.maximum_member_rows;
      }))
    throw std::length_error("cyclic interval row capacity");
  // Several request members can share one bank. Admission is constrained
  // by their row ranges, independently of the number of physical banks.
  if (!maximum_banks || maximum_banks > options.workspace_capacity)
    throw std::invalid_argument("cyclic bank limit exceeds planned slots");
  if (separate_shared_inputs) {
    std::vector<typename Storage::Member *> members;
    const Binding *first = nullptr;
    bool distinct = false;
    for (const auto index : indices) {
      auto &interval = interval_at(index);
      if (!interval)
        continue;
      if (!interval->storage->reader_available())
        return unavailable("source interval reader active");
      if (!first)
        first = &*interval;
      distinct |= interval->storage != first->storage;
      members.push_back(&interval->member);
    }
    if (first && (distinct || members.size() != indices.size() ||
                  !first->storage->can_compact_members(members))) {
      // Use the same bounded allocator for the destination. The detached
      // members keep every source byte stable without pinning unrelated
      // members into the new CPU departure's workspace lifetime.
      std::vector<std::shared_ptr<Binding>> inputs;
      inputs.reserve(indices.size());
      for (const auto index : indices)
        inputs.push_back(interval_at(index) ? std::make_shared<Binding>()
                                            : nullptr);
      for (std::size_t i = 0; i < indices.size(); ++i) {
        auto &interval = interval_at(indices[i]);
        if (inputs[i])
          *inputs[i] = std::move(*interval);
        interval.reset();
      }
      const auto restore_inputs = [&] {
        for (std::size_t i = 0; i < indices.size(); ++i) {
          interval_at(indices[i]).reset();
          if (inputs[i])
            interval_at(indices[i]).emplace(std::move(*inputs[i]));
        }
      };
      bool reserved = false;
      try {
        auto nested = options;
        nested.separate_shared_inputs = false;
        reserved = try_reserve_retained_input_group(indices, rows, nested,
                                                    interval_at, reserve, retry,
                                                    unavailable, on_reuse);
      } catch (...) {
        restore_inputs();
        throw;
      }
      if (!reserved) {
        restore_inputs();
        return false;
      }
      for (std::size_t i = 0; i < indices.size(); ++i)
        interval_at(indices[i])->input_owner = std::move(inputs[i]);
      return true;
    }
  }
  // A composed cohort can retain its prior shared storage through later
  // layers. A partial carry or unrelated bank cannot form one row plan.
  if (!independent_storage && indices.size() > 1 &&
      std::any_of(indices.begin(), indices.end(), [&](auto index) {
        return static_cast<bool>(interval_at(index));
      })) {
    const auto &first = interval_at(indices.front());
    if (std::any_of(indices.begin(), indices.end(), [&](auto index) {
          return !retained_input_storage_matches(first, interval_at(index));
        }))
      return unavailable("composed members have missing or different storage",
                         false);
  }
  std::vector<std::size_t> missing_indices, missing_rows;
  missing_indices.reserve(indices.size());
  missing_rows.reserve(indices.size());
  for (std::size_t member = 0; member < indices.size(); ++member) {
    const auto index = indices[member];
    if (interval_at(index)) {
      if (interval_at(index)->rows != rows[member]) {
        const std::array facts{
            ProcessFatalContextValue{"slot", index},
            ProcessFatalContextValue{"retained_rows", interval_at(index)->rows},
            ProcessFatalContextValue{"required_rows", rows[member]},
            ProcessFatalContextValue{"settled", interval_at(index)->settled_for_reuse}};
        process_fatal_invariant_with_context("retained input group reservation", facts);
      }
    } else {
      missing_indices.push_back(index);
      missing_rows.push_back(rows[member]);
    }
  }
  if (missing_indices.empty()) {
    for (auto index : indices)
      if (interval_at(index)->settled_for_reuse) {
        on_reuse();
        interval_at(index)->settled_for_reuse = false;
      }
    return true;
  }
  const auto try_claim_intervals = [&]() {
    if (independent_storage) {
      // Selected compact profiles still use member-local banks when their
      // profile-specific pre and post cannot share one row plan.
      std::vector<Binding> claimed;
      claimed.reserve(missing_indices.size());
      for (const auto row : missing_rows) {
        bool acquired = false;
        for (std::size_t bank = 0; bank < maximum_banks; ++bank) {
          auto reserved = reserve(bank, std::span(&row, 1));
          if (!reserved)
            continue;
          auto storage = std::make_shared<Storage>(std::move(*reserved));
          auto member = storage->try_claim(row);
          if (!member)
            process_fatal_invariant("retained input group reservation");
          claimed.push_back({storage, std::move(*member), row});
          acquired = true;
          break;
        }
        if (!acquired)
          return false;
      }
      for (std::size_t index = 0; index < missing_indices.size(); ++index)
        interval_at(missing_indices[index]).emplace(std::move(claimed[index]));
      for (auto index : indices)
        if (interval_at(index)->settled_for_reuse) {
          on_reuse();
          interval_at(index)->settled_for_reuse = false;
        }
      return true;
    }
    // The pool charges compact token rows, not one maximum-row slot per
    // member. Probe every possible beginning; the pool checks its exact end.
    // Under the existing metadata lock, S starts each test up to Q future
    // claims: O(S*(Q+1)*(S+R)) host work for S pool slots/R resources.
    // Successful view/member construction adds O(R+M) for M token rows;
    // no completion wait occurs in this search. A pressure retry below adds
    // the separately estimated quiescent-program scan, a retry after each
    // retirement, and the existing final probe for concurrently released
    // capacity.
    for (std::size_t bank = 0; bank < maximum_banks; ++bank) {
      auto reserved = reserve(bank, missing_rows);
      if (!reserved)
        continue;
      auto storage = std::make_shared<Storage>(std::move(*reserved));
      std::vector<Binding> claimed;
      claimed.reserve(missing_indices.size());
      for (std::size_t index = 0; index < missing_indices.size(); ++index) {
        auto member = storage->try_claim(missing_rows[index]);
        if (!member)
          process_fatal_invariant("retained input group reservation");
        claimed.push_back({storage, std::move(*member), missing_rows[index]});
      }
      // Publish only after every potentially throwing member construction.
      for (std::size_t index = 0; index < missing_indices.size(); ++index)
        interval_at(missing_indices[index]).emplace(std::move(claimed[index]));
      for (auto index : indices)
        if (interval_at(index)->settled_for_reuse) {
          on_reuse();
          interval_at(index)->settled_for_reuse = false;
        }
      return true;
    }
    return false;
  };
  if (retire_idle_programs ? retry(try_claim_intervals) : try_claim_intervals())
    return true;
  return unavailable(independent_storage
                         ? "independent workspace or bridge banks occupied"
                         : "composed workspace or bridge banks occupied");
}

} // namespace vulformer
