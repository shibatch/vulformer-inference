#pragma once

#include "core/process_fatal.hpp"
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace vulformer {

// The completion consumer owns this immutable index plan. Only one child is
// submitted at a time. Retiring it exposes the next child, which the caller
// can submit or return unsubmitted. Construction moves the caller's plan.
// Current/submit/retire/return are O(1), scatter is O(M) for M results.
class RetainedCompletionPartitions {
public:
  RetainedCompletionPartitions() = default;
  explicit RetainedCompletionPartitions(
      std::vector<std::vector<std::size_t>> indices)
      : indices_(std::move(indices)) {}

  static RetainedCompletionPartitions singletons(std::size_t members) {
    std::vector<std::vector<std::size_t>> indices;
    indices.reserve(members);
    for (std::size_t index = 0; index < members; ++index)
      indices.push_back({index});
    return RetainedCompletionPartitions(std::move(indices));
  }

  bool active() const noexcept { return next_ < indices_.size(); }
  bool submitted() const noexcept { return submitted_; }
  std::size_t index() const noexcept { return next_; }
  std::span<const std::size_t> current() const {
    if (!active())
      process_fatal_invariant("retained completion partition is absent");
    return indices_[next_];
  }
  void mark_submitted() {
    if (!active() || submitted_)
      process_fatal_invariant("retained completion partition submitted twice");
    submitted_ = true;
  }
  void retire_current() {
    if (!active() || !submitted_)
      process_fatal_invariant(
          "retained completion partition retired before submit");
    submitted_ = false;
    ++next_;
  }
  void return_unsubmitted_current() {
    if (!active() || submitted_)
      process_fatal_invariant(
          "retained completion partition is already submitted");
    ++next_;
  }
  template <class Result>
  void scatter_current(std::span<const Result> results,
                       std::span<Result> output) const {
    const auto indices = current();
    if (!submitted_ || results.size() != indices.size())
      process_fatal_invariant("retained completion partition result shape");
    for (std::size_t index = 0; index < indices.size(); ++index) {
      if (indices[index] >= output.size())
        process_fatal_invariant("retained completion partition result index");
      output[indices[index]] = results[index];
    }
  }

private:
  std::vector<std::vector<std::size_t>> indices_;
  std::size_t next_ = 0;
  bool submitted_ = false;
};

} // namespace vulformer
