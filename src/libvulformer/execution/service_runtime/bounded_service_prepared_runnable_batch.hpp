#pragma once

#include "core/process_fatal.hpp"
#include "core/source_location.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace vulformer {

// One already funded immutable callback set. The publisher supplies the
// canonical claim owner and event delivery (native workers or virtual time).
// Selection belongs to the coordinator; this transaction only acquires all
// credits or returns its unpublished credits, then consumes exact grants.
template <class Runnable, class Publisher>
class BoundedServicePreparedRunnableBatch final {
public:
  using PublicationReservation = typename Publisher::PublicationReservation;
  BoundedServicePreparedRunnableBatch(
      const BoundedServicePreparedRunnableBatch &) = delete;
  BoundedServicePreparedRunnableBatch &operator=(
      const BoundedServicePreparedRunnableBatch &) = delete;
  ~BoundedServicePreparedRunnableBatch() {
    for (auto &credit : credits_)
      if (credit)
        credit->release_unpublished();
  }
  static std::shared_ptr<BoundedServicePreparedRunnableBatch>
  try_prepare(Publisher &owner, std::vector<Runnable> tasks) {
    auto prepared = std::shared_ptr<BoundedServicePreparedRunnableBatch>(
        new BoundedServicePreparedRunnableBatch(owner, std::move(tasks)));
    for (std::size_t index = 0; index < prepared->tasks_.size(); ++index) {
      auto credit = owner.try_reserve_publication();
      if (!credit)
        return {};
      prepared->credits_.push_back(std::move(credit));
    }
    return prepared;
  }
  std::size_t size() const noexcept { return tasks_.size(); }
  void publish() noexcept {
    auto *owner = std::exchange(owner_, nullptr);
    if (!owner)
      process_fatal_invariant("bounded service Runnable executor");
    for (std::size_t index = 0; index < tasks_.size(); ++index) {
      owner->publish_reserved(std::move(*credits_[index]),
                              std::move(tasks_[index]));
      credits_[index].reset();
    }
    credits_.clear();
    tasks_.clear();
  }

private:
  BoundedServicePreparedRunnableBatch(Publisher &owner,
                                     std::vector<Runnable> tasks)
      : owner_(&owner), tasks_(std::move(tasks)) {
    credits_.reserve(tasks_.size());
  }
  Publisher *owner_;
  std::vector<Runnable> tasks_;
  std::vector<std::optional<PublicationReservation>> credits_;
};

} // namespace vulformer
