#pragma once

#include <algorithm>
#include <exception>
#include <future>
#include <mutex>
#include <utility>
#include <vector>

namespace vulformer {

// Coordinates only concurrent construction of the same immutable key. The
// caller retains cache capacity and publication; unrelated keys never wait on
// the construction body, and a failed construction remains retryable.
template <class Key, class Result> class KeyedFirstUse {
public:
  template <class Construct> Result run(const Key &key, Construct &&construct) {
    std::promise<Result> completion;
    auto future = completion.get_future().share();
    bool creator = false;
    {
      std::lock_guard lock(mutex_);
      const auto pending =
          std::find_if(pending_.begin(), pending_.end(),
                       [&](const Pending &entry) { return entry.key == key; });
      if (pending != pending_.end()) {
        future = pending->future;
      } else {
        pending_.push_back({key, future});
        creator = true;
      }
    }
    if (!creator)
      return future.get();
    try {
      auto result = std::forward<Construct>(construct)();
      {
        std::lock_guard lock(mutex_);
        std::erase_if(pending_,
                      [&](const Pending &entry) { return entry.key == key; });
      }
      completion.set_value(result);
      return result;
    } catch (...) {
      {
        std::lock_guard lock(mutex_);
        std::erase_if(pending_,
                      [&](const Pending &entry) { return entry.key == key; });
      }
      completion.set_exception(std::current_exception());
      throw;
    }
  }

private:
  struct Pending {
    Key key;
    std::shared_future<Result> future;
  };
  std::mutex mutex_;
  std::vector<Pending> pending_;
};

} // namespace vulformer
