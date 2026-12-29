#pragma once

#include "core/source_location.hpp"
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

// Owns rows within an already granted physical interval. Backing and views are
// supplied by its adapter; this mechanism neither grants capacity nor waits.
// Calls use the enclosing coordinator/backend serialization. With R reserved
// rows, C member slots and M selected members, claim/pin scans O(R+C) metadata
// plus adapter view work. Compaction checks O(M^2+C*M) identities, prepares M
// views and clears O(R+C) metadata before relabelling. Construction allocates
// O(R+C) metadata; a reader retains every live member. Member retirement clears
// its own rows; final backing retirement additionally runs the adapter's release.
template <class Backing, class View> class RetainedRowInterval {
  struct MemberState;
  struct ReaderState;
  struct State {
    Backing backing;
    std::vector<std::uint8_t> rows;
    std::vector<std::weak_ptr<MemberState>> members;
    std::weak_ptr<ReaderState> reader;
    std::size_t maximum_member_rows;
  };
  struct MemberState {
    std::shared_ptr<State> interval;
    std::size_t first, count;
    View view;
    MemberState(std::shared_ptr<State> interval, std::size_t first,
                std::size_t count, View view)
        : interval(std::move(interval)), first(first), count(count),
          view(std::move(view)) {}
    ~MemberState() {
      std::fill(interval->rows.begin() + first,
                interval->rows.begin() + first + count, std::uint8_t{0});
    }
  };
  struct ReaderState {
    std::shared_ptr<State> interval;
    std::vector<std::shared_ptr<MemberState>> members;
  };

public:
  class Member {
  public:
    Member() = default;
    Member(Member &&) noexcept = default;
    Member &operator=(Member &&) noexcept = default;
    Member(const Member &) = delete;
    Member &operator=(const Member &) = delete;
    explicit operator bool() const noexcept { return bool(state_); }
    std::size_t row_begin() const noexcept { return state_->first; }
    std::size_t rows() const noexcept { return state_->count; }
    const View &view() const noexcept { return state_->view; }
    Backing &backing() const noexcept { return state_->interval->backing; }

  private:
    friend class RetainedRowInterval;
    explicit Member(std::shared_ptr<MemberState> state)
        : state_(std::move(state)) {}
    std::shared_ptr<MemberState> state_;
  };

  class Reader {
  public:
    Reader() = default;
    Reader(Reader &&) noexcept = default;
    Reader &operator=(Reader &&) noexcept = default;
    Reader(const Reader &) = delete;
    Reader &operator=(const Reader &) = delete;
    explicit operator bool() const noexcept { return bool(state_); }
    std::size_t member_count() const noexcept {
      return state_ ? state_->members.size() : 0;
    }
    std::size_t total_rows() const noexcept {
      return state_->interval->rows.size();
    }
    Backing &backing() const noexcept { return state_->interval->backing; }

  private:
    friend class RetainedRowInterval;
    explicit Reader(std::shared_ptr<ReaderState> state)
        : state_(std::move(state)) {}
    std::shared_ptr<ReaderState> state_;
  };

  RetainedRowInterval() = default;
  RetainedRowInterval(Backing backing, std::size_t members,
                      std::size_t maximum_member_rows, std::size_t rows) {
    if (!members || !maximum_member_rows || !rows)
      throw std::invalid_argument("invalid retained row interval geometry");
    state_ = std::make_shared<State>(
        State{std::move(backing),
              std::vector<std::uint8_t>(rows, 0),
              std::vector<std::weak_ptr<MemberState>>(members),
              {},
              maximum_member_rows});
  }
  RetainedRowInterval(RetainedRowInterval &&) noexcept = default;
  RetainedRowInterval &operator=(RetainedRowInterval &&) noexcept = default;
  RetainedRowInterval(const RetainedRowInterval &) = delete;
  RetainedRowInterval &operator=(const RetainedRowInterval &) = delete;
  explicit operator bool() const noexcept { return bool(state_); }
  Backing &backing() const noexcept { return state_->backing; }
  std::size_t total_rows() const noexcept { return state_->rows.size(); }
  std::size_t member_capacity() const noexcept {
    return state_ ? state_->members.size() : 0;
  }
  bool reader_available() const noexcept {
    return state_ && state_->reader.expired();
  }

  // A fallible view callback can refuse without publishing row occupancy.
  template <class MakeView>
  std::optional<Member> try_claim(std::size_t rows, MakeView make_view,
                                  bool view_available = true) {
    if (!state_ || !rows || rows > state_->maximum_member_rows)
      throw std::invalid_argument("invalid retained interval member rows");
    if (!state_->reader.expired() || !view_available)
      return std::nullopt;
    const auto member =
        std::find_if(state_->members.begin(), state_->members.end(),
                     [](const auto &entry) { return entry.expired(); });
    if (member == state_->members.end())
      return std::nullopt;
    const auto begin = std::search_n(state_->rows.begin(), state_->rows.end(),
                                     rows, std::uint8_t{0});
    if (begin == state_->rows.end())
      return std::nullopt;
    const auto first = static_cast<std::size_t>(begin - state_->rows.begin());
    const auto slot =
        static_cast<std::size_t>(member - state_->members.begin());
    auto view = make_view(first, rows, slot);
    if (!view)
      return std::nullopt;
    auto claimed =
        std::make_shared<MemberState>(state_, first, rows, std::move(*view));
    std::fill(begin, begin + rows, std::uint8_t{1});
    *member = claimed;
    return Member(std::move(claimed));
  }

  Reader pin(SourceLocation location = SourceLocation::current()) {
    if (!state_ || !state_->reader.expired())
      throw std::logic_error(
          "retained interval already borrowed or absent at " +
          std::string(location.file_name()) + ":" +
          std::to_string(location.line()));
    auto reader = std::make_shared<ReaderState>();
    reader->interval = state_;
    reader->members.reserve(state_->members.size());
    for (const auto &entry : state_->members)
      if (auto member = entry.lock())
        reader->members.push_back(std::move(member));
    if (reader->members.empty())
      throw std::logic_error("retained interval has no members");
    state_->reader = reader;
    return Reader(std::move(reader));
  }

  template <class T, class Project>
  bool can_compact_members(std::span<T *> members, Project project) const {
    if (!state_ || members.empty())
      throw std::invalid_argument("retained compaction has no members");
    if (!state_->reader.expired())
      return false;
    for (std::size_t index = 0; index < members.size(); ++index) {
      const auto *member = project(members[index]);
      if (!member || !member->state_ || member->state_->interval != state_ ||
          std::find(members.begin(), members.begin() + index, members[index]) !=
              members.begin() + index)
        throw std::invalid_argument("retained compaction member identity");
    }
    for (const auto &entry : state_->members)
      if (auto live = entry.lock();
          live && std::none_of(members.begin(), members.end(), [&](auto *item) {
            return project(item)->state_ == live;
          }))
        return false;
    return true;
  }

  template <class T, class Project, class MakeView>
  bool compact_members(std::span<T *> members, Project project,
                       MakeView make_view) {
    if (!can_compact_members(members, project))
      return false;
    // A singleton's stable input can occupy either hidden bank. Relabelling
    // it could overlap its own same-bank copy; keep its existing offset.
    if (members.size() == 1)
      return true;
    std::vector<View> views;
    views.reserve(members.size());
    std::size_t first = 0;
    for (std::size_t index = 0; index < members.size(); ++index) {
      const auto rows = project(members[index])->rows();
      if (rows > state_->rows.size() - first)
        throw std::length_error("retained compaction exceeds granted rows");
      views.push_back(make_view(first, rows, index));
      first += rows;
    }
    std::fill(state_->rows.begin(), state_->rows.end(), std::uint8_t{0});
    for (auto &entry : state_->members)
      entry.reset();
    first = 0;
    for (std::size_t index = 0; index < members.size(); ++index) {
      auto &member = *project(members[index])->state_;
      member.first = first;
      member.view = std::move(views[index]);
      std::fill(state_->rows.begin() + first,
                state_->rows.begin() + first + member.count, std::uint8_t{1});
      state_->members[index] = project(members[index])->state_;
      first += member.count;
    }
    return true;
  }

private:
  std::shared_ptr<State> state_;
};

} // namespace vulformer
