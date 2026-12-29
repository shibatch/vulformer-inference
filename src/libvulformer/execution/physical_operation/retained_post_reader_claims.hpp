#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

namespace vulformer {

// Groups already selected post inputs by their existing storage. The caller
// retains lifecycle validation, first-core admission and publication authority.
// Discover existing readers before adding targets; only pin_and_publish creates
// new readers, after the caller's complete grant. O(M^2) grouping for M targets
// and U distinct inputs, plus the supplied pin operation for each new reader
// (O(C) live/member-slot metadata for native intervals). No mutex or placement;
// caller-provided storage/reader construction retains its own allocation cost.
template <class Storage, class Reader, class Target = std::size_t>
class RetainedPostReaderClaims {
  struct Owner {
    std::shared_ptr<Storage> storage;
    std::shared_ptr<Reader> reader;
  };
  std::vector<Owner> owners_;
  std::vector<std::pair<Target, std::size_t>> targets_;

public:
  explicit RetainedPostReaderClaims(std::size_t capacity) {
    owners_.reserve(capacity);
    targets_.reserve(capacity);
  }

  template <class Fault>
  void include_existing(const std::shared_ptr<Storage> &storage,
                        const std::shared_ptr<Reader> &reader, Fault fault) {
    const auto owner =
        std::find_if(owners_.begin(), owners_.end(), [&](const auto &value) {
          return value.storage == storage;
        });
    if (owner == owners_.end())
      owners_.push_back({storage, reader});
    else if (owner->reader != reader)
      fault();
  }

  template <class Fault>
  bool include_target(Target target, const std::shared_ptr<Storage> &storage,
                      const std::shared_ptr<Reader> &reader, Fault fault) {
    auto owner =
        std::find_if(owners_.begin(), owners_.end(), [&](const auto &value) {
          return value.storage == storage;
        });
    if (owner == owners_.end()) {
      if (!reader && !storage->reader_available())
        return false;
      owners_.push_back({storage, reader});
      owner = std::prev(owners_.end());
    } else if (reader && owner->reader && owner->reader != reader) {
      fault();
    } else if (reader) {
      owner->reader = reader;
    }
    targets_.emplace_back(std::move(target),
                          static_cast<std::size_t>(owner - owners_.begin()));
    return true;
  }

  template <class Publish> void pin_and_publish(Publish publish) {
    for (auto &owner : owners_)
      if (!owner.reader)
        owner.reader = std::make_shared<Reader>(owner.storage->pin());
    for (const auto &[target, owner] : targets_)
      publish(target, owners_[owner].reader);
  }
};

} // namespace vulformer
