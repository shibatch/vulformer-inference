#pragma once

#include "../chat_tool_history.hpp"
#include "core/process_fatal.hpp"
#include <vulformer/vulformer_service.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vulformer::web_chat {
using Json = nlohmann::json;
using ChatMessage = vulformer::application::ChatMessage;
inline constexpr std::size_t kResponseHistoryCapacity = 32;
inline constexpr std::size_t kResponseHistoryBytes = 64 * 1024 * 1024;

class RetainedResponse final {
public:
  RetainedResponse(std::string response_id, std::vector<ChatMessage> history,
                   std::shared_ptr<vulformer_continuation> native, Json response,
                   std::size_t size, std::optional<std::chrono::seconds> lease = {})
      : id(std::move(response_id)), messages(std::move(history)),
        continuation(std::move(native)), completed(std::move(response)), bytes(size),
        explicit_lease(lease) {}
  const std::string id;
  const std::vector<ChatMessage> messages;
  const std::shared_ptr<vulformer_continuation> continuation;
  const Json completed;
  const std::size_t bytes;
  const std::optional<std::chrono::seconds> explicit_lease;
};

// A response ID names immutable logical history. Native continuation handles
// are held only by these bounded records and by in-flight children that have
// already borrowed a record. Eviction never changes a successful parent.
class ResponseHistory {
public:
  using Clock = std::chrono::steady_clock;
  explicit ResponseHistory(std::chrono::seconds retention) : retention_(retention) {}
  std::chrono::seconds retention_limit() const noexcept { return retention_; }
  enum class Lookup { Found, Missing, Expired };
  std::pair<Lookup, std::shared_ptr<const RetainedResponse>>
  find(std::string_view id, Clock::time_point now = Clock::now()) const {
    return lookup(id, now, false);
  }

  Lookup renew(std::string_view id, Clock::time_point now = Clock::now()) const {
    return lookup(id, now, true).first;
  }

  bool insert(std::shared_ptr<RetainedResponse> response,
              Clock::time_point now = Clock::now()) {
    if (!response || !response->continuation ||
        response->bytes > kResponseHistoryBytes)
      return false;
    std::vector<std::shared_ptr<RetainedResponse>> retired;
    {
      // At most32 evictions, O(records log records) metadata; native
      // continuations are destroyed only after releasing this lock.
      std::lock_guard lock(mutex_);
      while (!order_.empty() &&
             (entries_.size() >= kResponseHistoryCapacity ||
              used_bytes_ > kResponseHistoryBytes - response->bytes)) {
        const auto oldest = std::move(order_.front());
        order_.pop_front();
        auto found = entries_.find(oldest);
        if (found == entries_.end())
          vulformer::process_fatal_invariant("Web Chat response history invariant");
        used_bytes_ -= found->second.response->bytes;
        retired.push_back(std::move(found->second.response));
        entries_.erase(found);
        remember_expired(oldest);
      }
      used_bytes_ += response->bytes;
      order_.push_back(response->id);
      const auto id = response->id;
      entries_.emplace(id, Entry{std::move(response), now});
    }
    return true;
  }

  bool erase(std::string_view id) {
    std::shared_ptr<RetainedResponse> retired;
    {
      // O(records) index/order removal, at most32; no native destruction.
      std::lock_guard lock(mutex_);
      const auto found = entries_.find(std::string(id));
      if (found == entries_.end())
        return false;
      used_bytes_ -= found->second.response->bytes;
      retired = std::move(found->second.response);
      entries_.erase(found);
      order_.erase(std::find(order_.begin(), order_.end(), id));
      remember_expired(std::string(id));
    }
    return true;
  }

  // The existing server monitor invokes this even without HTTP traffic or logs.
  // Collect only completed records; a child already borrowing a shared record
  // keeps its continuation alive. Native destruction occurs after unlocking.
  bool collect_expired(Clock::time_point now = Clock::now()) {
    std::vector<std::shared_ptr<RetainedResponse>> retired;
    {
      // O(records squared) worst case for deque removals, at most32 records;
      // map lookups are O(log records). No native work under this lock.
      std::lock_guard lock(mutex_);
      for (auto it = order_.begin(); it != order_.end();) {
        const auto found = entries_.find(*it);
        if (!expired_at(found->second, now)) {
          ++it;
          continue;
        }
        used_bytes_ -= found->second.response->bytes;
        retired.push_back(std::move(found->second.response));
        entries_.erase(found);
        remember_expired(*it);
        it = order_.erase(it);
      }
    }
    return !retired.empty();
  }

  void clear() noexcept {
    decltype(entries_) retired;
    {
      // O(records + tombstones) label cleanup, bounded32/64; native owners
      // move to the detached map and are released outside the lock.
      std::lock_guard lock(mutex_);
      retired.swap(entries_);
      order_.clear();
      expired_.clear();
      used_bytes_ = 0;
    }
    // Native continuation handles must be released while their server is
    // alive, outside the history lock and before native Close drains owners.
  }

private:
  void remember_expired(const std::string &id) {
    expired_.push_back(id);
    if (expired_.size() > 2 * kResponseHistoryCapacity)
      expired_.pop_front();
  }
  struct Entry {
    std::shared_ptr<RetainedResponse> response;
    mutable Clock::time_point renewed_at;
  };

  bool expired_at(const Entry &entry, Clock::time_point now) const {
    return now - entry.renewed_at >= entry.response->explicit_lease.value_or(retention_);
  }

  std::pair<Lookup, std::shared_ptr<const RetainedResponse>>
  lookup(std::string_view id, Clock::time_point now, bool explicit_renewal) const {
    // O(log records) hit and O(tombstones) miss (at most 64 IDs).
    std::lock_guard lock(mutex_);
    const auto found = entries_.find(std::string(id));
    if (found != entries_.end()) {
      const auto &entry = found->second;
      if (expired_at(entry, now))
        return {Lookup::Expired, {}};
      if (explicit_renewal || !entry.response->explicit_lease)
        entry.renewed_at = std::max(entry.renewed_at, now);
      return {Lookup::Found, entry.response};
    }
    const bool expired = std::find(expired_.begin(), expired_.end(), id) != expired_.end();
    return {expired ? Lookup::Expired : Lookup::Missing, {}};
  }

  const std::chrono::seconds retention_;
  mutable std::mutex mutex_;
  std::map<std::string, Entry> entries_;
  std::deque<std::string> order_;
  std::deque<std::string> expired_;
  std::size_t used_bytes_ = 0;
};

} // namespace vulformer::web_chat
