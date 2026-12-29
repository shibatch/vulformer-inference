#pragma once

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vulformer {

// Provider-independent ownership of physical workspace slots and promised CPU
// returns. The coordinator/backend serializes all calls and lease retirement.
// Backing views and GPU allocation stay with the caller. This inventory owns
// host metadata and exact capacity, without a lock, wait or request selection.
class TransformerWorkspaceSlotInventory {
  struct LoanOverlap {
    TransformerWorkspaceSlotInventory *owner;
    std::size_t count;
    bool active = false;
    void retire() noexcept {
      if (active) {
        owner->retire_pre_overlap(count);
        active = false;
      }
    }
  };

public:
  class LayerClaim;
  class Lease {
  public:
    Lease() noexcept = default;
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    Lease(Lease &&other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), first_(other.first_),
          count_(other.count_), loan_(std::move(other.loan_)) {}
    Lease &operator=(Lease &&other) noexcept {
      if (this != &other) {
        reset();
        owner_ = std::exchange(other.owner_, nullptr);
        first_ = other.first_;
        count_ = other.count_;
        loan_ = std::move(other.loan_);
      }
      return *this;
    }
    ~Lease() { reset(); }
    explicit operator bool() const noexcept { return owner_ != nullptr; }
    std::size_t first_row_slot() const noexcept { return first_; }
    std::size_t slot_count() const noexcept { return count_; }
    void reset() noexcept {
      if (auto *owner = std::exchange(owner_, nullptr))
        owner->release(first_, count_);
      if (loan_)
        loan_->retire();
      loan_.reset();
    }

  private:
    friend class TransformerWorkspaceSlotInventory;
    friend class LayerClaim;
    Lease(TransformerWorkspaceSlotInventory &owner, std::size_t first,
          std::size_t count) noexcept
        : owner_(&owner), first_(first), count_(count) {}
    TransformerWorkspaceSlotInventory *owner_ = nullptr;
    std::size_t first_ = 0, count_ = 0;
    std::shared_ptr<LoanOverlap> loan_;
  };

  class LayerClaim {
  public:
    LayerClaim() noexcept = default;
    LayerClaim(const LayerClaim &) = delete;
    LayerClaim &operator=(const LayerClaim &) = delete;
    LayerClaim(LayerClaim &&other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), count_(other.count_),
          cohort_serial_(other.cohort_serial_), layer_(other.layer_),
          rows_(other.rows_),
          pre_overlap_(std::exchange(other.pre_overlap_, 0)),
          member_rows_(std::move(other.member_rows_)),
          loan_(std::move(other.loan_)) {}
    LayerClaim &operator=(LayerClaim &&other) noexcept {
      if (this != &other) {
        reset();
        owner_ = std::exchange(other.owner_, nullptr);
        count_ = other.count_;
        cohort_serial_ = other.cohort_serial_;
        layer_ = other.layer_;
        rows_ = other.rows_;
        pre_overlap_ = std::exchange(other.pre_overlap_, 0);
        member_rows_ = std::move(other.member_rows_);
        loan_ = std::move(other.loan_);
      }
      return *this;
    }
    ~LayerClaim() { reset(); }
    explicit operator bool() const noexcept { return owner_ != nullptr; }
    std::uint64_t cohort_serial() const noexcept { return cohort_serial_; }
    std::size_t layer() const noexcept { return layer_; }
    std::size_t slots() const noexcept { return count_; }
    std::size_t rows() const noexcept { return rows_; }

    void reset() noexcept {
      if (auto *owner = std::exchange(owner_, nullptr)) {
        const auto overlap =
            pre_overlap_ + (loan_ && loan_->active ? loan_->count : 0);
        owner->release_claim(count_, overlap);
      }
      if (loan_)
        loan_->active = false;
      loan_.reset();
    }
    void retire_pre_overlap() noexcept {
      if (owner_ && pre_overlap_) {
        owner_->retire_pre_overlap(pre_overlap_);
        pre_overlap_ = 0;
      }
    }
    LayerClaim split_one(std::size_t rows) {
      if (!owner_ || !count_ || pre_overlap_ ||
          (loan_ && loan_->active && count_ != 1) ||
          member_rows_.size() != count_ || member_rows_.front() != rows)
        throw std::logic_error("decode workspace layer claim is absent");
      if (count_ == 1) {
        rows_ = rows;
        return std::move(*this);
      }
      --count_;
      member_rows_.erase(member_rows_.begin());
      return LayerClaim(*owner_, 1, cohort_serial_, layer_, rows);
    }

    template <class Prepare>
    std::optional<Lease> try_acquire(std::size_t rows_per_request,
                                     LayerClaim *credit, Prepare &&prepare) {
      if (credit == this || (credit && credit->owner_ != owner_))
        throw std::invalid_argument(
            "CPU-return credit belongs to another claim or pool");
      if (!owner_ || !count_ || pre_overlap_ || !rows_ ||
          rows_per_request != rows_)
        throw std::logic_error("decode workspace layer claim is absent");
      auto *owner = owner_;
      const auto overlap = loan_ && loan_->active ? loan_->count : 0;
      owner->release_claim(count_, overlap);
      try {
        auto lease = owner->try_acquire_contiguous(
            count_, rows_per_request, credit, std::forward<Prepare>(prepare));
        if (!lease) {
          owner->claimed_slots_ += count_;
          owner->overlapped_slots_ += overlap;
          return std::nullopt;
        }
        owner_ = nullptr;
        if (loan_)
          loan_->active = false;
        loan_.reset();
        return lease;
      } catch (...) {
        owner->claimed_slots_ += count_;
        owner->overlapped_slots_ += overlap;
        throw;
      }
    }
    std::optional<Lease> try_acquire(std::size_t rows_per_request,
                                     LayerClaim *credit = nullptr) {
      return try_acquire(rows_per_request, credit, [](std::size_t) {});
    }

    bool can_lend(std::size_t first, std::size_t count,
                  std::size_t rows_per_request) const {
      if (!owner_ || !count_ || pre_overlap_)
        throw std::logic_error("decode workspace loan claim is absent");
      if (loan_ && loan_->active)
        return false;
      if (count < count_)
        throw std::invalid_argument("workspace loan cannot cover its claim");
      return owner_->can_acquire_with_credit(first, count, rows_per_request,
                                             count_);
    }
    template <class Prepare>
    std::optional<Lease> try_lend(std::size_t first, std::size_t count,
                                  std::size_t rows_per_request,
                                  Prepare &&prepare) {
      if (!can_lend(first, count, rows_per_request))
        return std::nullopt;
      auto retirement =
          std::make_shared<LoanOverlap>(LoanOverlap{owner_, count_});
      auto *owner = owner_;
      owner->release_claim(count_, 0);
      try {
        auto lease = owner->try_acquire(first, count, rows_per_request,
                                        std::forward<Prepare>(prepare));
        if (!lease)
          process_fatal_invariant("workspace loan changed under owner lock");
        owner->claimed_slots_ += count_;
        owner->overlapped_slots_ += count_;
        retirement->active = true;
        loan_ = retirement;
        lease->loan_ = std::move(retirement);
        return lease;
      } catch (...) {
        owner->claimed_slots_ += count_;
        throw;
      }
    }
    std::optional<Lease> try_lend(std::size_t first, std::size_t count,
                                  std::size_t rows_per_request) {
      return try_lend(first, count, rows_per_request, [](std::size_t) {});
    }

  private:
    friend class TransformerWorkspaceSlotInventory;
    LayerClaim(TransformerWorkspaceSlotInventory &owner, std::size_t count,
               std::uint64_t cohort_serial, std::size_t layer,
               std::size_t rows = 0, std::size_t pre_overlap = 0) noexcept
        : owner_(&owner), count_(count), cohort_serial_(cohort_serial),
          layer_(layer), rows_(rows), pre_overlap_(pre_overlap) {}
    TransformerWorkspaceSlotInventory *owner_ = nullptr;
    std::size_t count_ = 0;
    std::uint64_t cohort_serial_ = 0;
    std::size_t layer_ = 0, rows_ = 0, pre_overlap_ = 0;
    std::vector<std::size_t> member_rows_;
    std::shared_ptr<LoanOverlap> loan_;
  };

  TransformerWorkspaceSlotInventory(std::size_t capacity,
                                    std::size_t maximum_rows)
      : maximum_rows_(maximum_rows), leased_(capacity, 0),
        segment_ends_{capacity} {
    if (!capacity || !maximum_rows)
      throw std::invalid_argument("workspace slot inventory must be positive");
  }
  TransformerWorkspaceSlotInventory(const TransformerWorkspaceSlotInventory &) =
      delete;
  TransformerWorkspaceSlotInventory &
  operator=(const TransformerWorkspaceSlotInventory &) = delete;
  ~TransformerWorkspaceSlotInventory() {
    if (!unused())
      process_fatal_invariant(
          "decode workspace pool destroyed with live claims");
  }
  std::size_t program_capacity() const noexcept { return leased_.size(); }
  std::size_t maximum_rows() const noexcept { return maximum_rows_; }

  // O(1) immutable geometry under the caller's existing metadata serialization.
  // Token-major resources use whole slots covering the useful compact rows;
  // a selected member-major resource additionally needs one entry per member.
  // This computes demand only and neither selects nor reserves a physical row.
  std::size_t compact_slot_count(std::size_t token_rows, std::size_t members,
                                bool has_member_resources = false) const {
    if (!members || members > token_rows)
      throw std::invalid_argument("invalid decode workspace row count");
    if (!token_rows || token_rows > members * maximum_rows_)
      throw std::invalid_argument("invalid decode workspace token row count");
    const auto slots = 1 + (token_rows - 1) / maximum_rows_;
    return has_member_resources ? std::max(slots, members) : slots;
  }
  std::size_t leased_slots() const noexcept {
    return static_cast<std::size_t>(
        std::count(leased_.begin(), leased_.end(), std::uint8_t{1}));
  }
  struct UsageSnapshot {
    std::size_t leased_slots, total_slots, claimed_slots,
        overlapping_claim_slots;
    bool operator==(const UsageSnapshot &) const = default;
  };
  UsageSnapshot usage_snapshot() const noexcept {
    return {leased_slots(), program_capacity(), claimed_slots_,
            overlapped_slots_};
  }
  std::size_t peak_leased_slots() const noexcept { return peak_leased_; }
  void reset_peak_leased_slots() noexcept { peak_leased_ = leased_slots(); }
  bool unused() const noexcept {
    return !claimed_slots_ && !overlapped_slots_ &&
           std::none_of(leased_.begin(), leased_.end(),
                        [](auto value) { return value != 0; });
  }

  std::size_t
  prepare_segment_append(const TransformerWorkspaceSlotInventory &segment) {
    if (segment.segment_ends_.size() != 1 || !segment.unused())
      throw std::invalid_argument("decode workspace segment is not unused");
    if (maximum_rows_ != segment.maximum_rows_)
      throw std::invalid_argument("decode workspace segment layout differs");
    const auto end =
        checked::try_add(program_capacity(), segment.program_capacity());
    if (!end || !checked::try_multiply(end.value(), maximum_rows_))
      throw std::overflow_error("decode workspace segment capacity overflows");
    leased_.reserve(end.value());
    segment_ends_.reserve(segment_ends_.size() + 1);
    return end.value();
  }
  void append_segment(const TransformerWorkspaceSlotInventory &segment) {
    const auto end = prepare_segment_append(segment);
    leased_.resize(end, 0);
    segment_ends_.push_back(end);
  }
  std::size_t largest_segment() const noexcept {
    std::size_t largest = 0;
    std::size_t begin = 0;
    for (auto end : segment_ends_) {
      largest = std::max(largest, end - begin);
      begin = end;
    }
    return largest;
  }
  bool can_remove_last_segment() const noexcept {
    if (segment_ends_.size() == 1)
      return false;
    const auto first = segment_ends_[segment_ends_.size() - 2];
    if (std::any_of(leased_.begin() + first, leased_.end(),
                    [](auto value) { return value != 0; }) ||
        claimed_slots_ > first)
      return false;
    const auto net_claims = claimed_slots_ - overlapped_slots_;
    return net_claims <= first && leased_slots() <= first - net_claims;
  }
  void remove_last_segment() {
    if (!can_remove_last_segment())
      throw std::logic_error("decode workspace tail still owns capacity");
    const auto first = segment_ends_[segment_ends_.size() - 2];
    leased_.resize(first);
    segment_ends_.pop_back();
  }

  bool can_acquire(std::size_t first, std::size_t count,
                   std::size_t rows_per_request = 1) const {
    return can_acquire_with_credit(first, count, rows_per_request, 0);
  }
  template <class Prepare>
  std::optional<Lease> try_acquire(std::size_t first, std::size_t count,
                                   std::size_t rows_per_request,
                                   Prepare &&prepare) {
    if (!can_acquire(first, count, rows_per_request))
      return std::nullopt;
    // Fallible backing/view preparation precedes physical publication and peak
    // accounting. This serialized callback must not mutate this inventory.
    prepare(first);
    std::fill(leased_.begin() + first, leased_.begin() + first + count,
              std::uint8_t{1});
    peak_leased_ = std::max(peak_leased_, leased_slots());
    return Lease(*this, first, count);
  }
  std::optional<Lease> try_acquire(std::size_t first, std::size_t count,
                                   std::size_t rows_per_request = 1) {
    return try_acquire(first, count, rows_per_request, [](std::size_t) {});
  }
  template <class Prepare>
  std::optional<Lease>
  try_acquire_contiguous(std::size_t count, std::size_t rows_per_request,
                         LayerClaim *credit, Prepare &&prepare) {
    if (credit && credit->owner_ != this)
      throw std::invalid_argument("workspace loan belongs to another pool");
    if (!count || count > leased_.size())
      throw std::invalid_argument("invalid decode workspace row count");
    if (!rows_per_request || rows_per_request > maximum_rows_)
      throw std::invalid_argument("invalid decode workspace token row count");
    for (std::size_t first = 0; first <= leased_.size() - count; ++first) {
      if (std::any_of(leased_.begin() + first, leased_.begin() + first + count,
                      [](auto value) { return value != 0; }))
        continue;
      auto lease =
          credit ? credit->try_lend(first, count, rows_per_request, prepare)
                 : try_acquire(first, count, rows_per_request, prepare);
      if (lease)
        return lease;
    }
    return std::nullopt;
  }
  std::optional<Lease> try_acquire_contiguous(std::size_t count,
                                              std::size_t rows_per_request = 1,
                                              LayerClaim *credit = nullptr) {
    return try_acquire_contiguous(count, rows_per_request, credit,
                                  [](std::size_t) {});
  }

  bool can_claim_cpu_return(std::span<const std::size_t> member_rows,
                            std::size_t pre_overlap) const {
    const auto members = member_rows.size();
    if (!members || members > leased_.size() || pre_overlap > members ||
        pre_overlap > leased_slots() ||
        std::any_of(member_rows.begin(), member_rows.end(),
                    [&](auto rows) { return !rows || rows > maximum_rows_; }))
      throw std::invalid_argument(
          "invalid CPU-return workspace claim: members=" +
          std::to_string(members) +
          " capacity=" + std::to_string(leased_.size()) +
          " pre_overlap=" + std::to_string(pre_overlap) +
          " leased=" + std::to_string(leased_slots()) + " maximum_rows=" +
          std::to_string(maximum_rows_) + " requested_rows=" +
          (member_rows.empty() ? std::string("none")
                               : std::to_string(*std::max_element(
                                     member_rows.begin(), member_rows.end()))));
    if (claimed_slots_ > leased_.size() - members)
      return false;
    const auto net_claims = claimed_slots_ - overlapped_slots_;
    return net_claims <= leased_.size() - (members - pre_overlap) &&
           leased_slots() <=
               leased_.size() - (members - pre_overlap) - net_claims;
  }
  std::optional<LayerClaim>
  try_claim_cpu_return(std::span<const std::size_t> member_rows,
                       std::uint64_t cohort_serial, std::size_t layer,
                       std::size_t pre_overlap) {
    if (!cohort_serial)
      throw std::invalid_argument("invalid CPU-return workspace cohort");
    if (!can_claim_cpu_return(member_rows, pre_overlap))
      return std::nullopt;
    const auto members = member_rows.size();
    claimed_slots_ += members;
    overlapped_slots_ += pre_overlap;
    auto claim =
        LayerClaim(*this, members, cohort_serial, layer, 0, pre_overlap);
    claim.member_rows_.assign(member_rows.begin(), member_rows.end());
    return claim;
  }

private:
  bool can_acquire_with_credit(std::size_t first, std::size_t count,
                               std::size_t rows_per_request,
                               std::size_t claim_credit) const {
    if (!rows_per_request || rows_per_request > maximum_rows_)
      throw std::invalid_argument("invalid decode workspace token row count");
    if (!count || first > leased_.size() || count > leased_.size() - first)
      throw std::invalid_argument("invalid decode workspace row range");
    const auto end = *std::find_if(segment_ends_.begin(), segment_ends_.end(),
                                   [&](auto bound) { return bound > first; });
    if (count > end - first)
      return false;
    if (claimed_slots_ < overlapped_slots_ ||
        claim_credit > claimed_slots_ - overlapped_slots_)
      process_fatal_invariant("decode workspace claim credit accounting");
    const auto net_claims = claimed_slots_ - overlapped_slots_ - claim_credit;
    if (net_claims > leased_.size() - count ||
        leased_slots() > leased_.size() - count - net_claims)
      return false;
    return std::none_of(leased_.begin() + first,
                        leased_.begin() + first + count,
                        [](auto value) { return value != 0; });
  }
  void release(std::size_t first, std::size_t count) noexcept {
    if (!count || first > leased_.size() || count > leased_.size() - first)
      process_fatal_invariant("decode workspace lease range");
    auto begin = leased_.begin() + first;
    if (std::any_of(begin, begin + count,
                    [](auto value) { return value != 1; }))
      process_fatal_invariant("decode workspace lease ownership");
    std::fill(begin, begin + count, std::uint8_t{0});
  }
  void release_claim(std::size_t count, std::size_t pre_overlap) noexcept {
    if (!count || count > claimed_slots_ || pre_overlap > overlapped_slots_ ||
        pre_overlap > count)
      process_fatal_invariant("decode workspace claim ownership");
    claimed_slots_ -= count;
    overlapped_slots_ -= pre_overlap;
  }
  void retire_pre_overlap(std::size_t overlap) noexcept {
    if (overlap > overlapped_slots_)
      process_fatal_invariant("decode workspace pre overlap ownership");
    overlapped_slots_ -= overlap;
  }
  const std::size_t maximum_rows_;
  std::vector<std::uint8_t> leased_;
  std::vector<std::size_t> segment_ends_;
  std::size_t claimed_slots_ = 0, overlapped_slots_ = 0, peak_leased_ = 0;
};

} // namespace vulformer
