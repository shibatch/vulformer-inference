#include "core/process_fatal.hpp"
#include "core/source_location.hpp"
#include "execution/service_runtime/bounded_service_mailbox.hpp"

#include <limits>

namespace vulformer {
namespace {
std::optional<std::size_t> pop_ready_index(
    std::span<std::size_t> storage, std::size_t &head, std::size_t &count,
    std::size_t offset) noexcept {
  if (!count && !offset)
    return std::nullopt;
  if (offset >= count)
    process_fatal_invariant("bounded service selected index range");
  const auto value = storage[(head + offset) % storage.size()];
  // O(offset) metadata moves; the owner already serializes this ring.
  // Preserve all unselected entries without moving their payloads.
  for (auto index = offset; index; --index)
    storage[(head + index) % storage.size()] =
        storage[(head + index - 1) % storage.size()];
  head = (head + 1) % storage.size();
  --count;
  return value;
}
} // namespace

namespace {

[[noreturn]] void
mailbox_invariant_fault(const vulformer::SourceLocation location =
                            vulformer::SourceLocation::current()) noexcept {
  process_fatal_invariant("bounded service mailbox", location);
}

std::size_t checked_add_or_throw(std::size_t left, std::size_t right) {
  const auto value = checked::try_add(left, right);
  if (!value)
    throw std::overflow_error("bounded service mailbox capacity overflows");
  return value.value();
}

} // namespace

BoundedServiceMailboxRequirements derive_bounded_service_mailbox_requirements(
    std::size_t active_requests, std::size_t pending_submissions,
    std::size_t provider_readiness_sources, std::size_t admitted_requests) {
  if (!active_requests || !pending_submissions)
    throw std::invalid_argument("bounded service mailbox capacity is zero");
  if (!admitted_requests)
    admitted_requests = active_requests;
  const auto ready = checked_add_or_throw(1, provider_readiness_sources);
  const auto control = checked_add_or_throw(
      checked_add_or_throw(pending_submissions, admitted_requests), 3);
  return {active_requests,   pending_submissions, provider_readiness_sources,
          admitted_requests, admitted_requests,   ready,
          control,           active_requests,     active_requests,
          active_requests,   active_requests,     active_requests};
}

BoundedServiceIndexRing::BoundedServiceIndexRing(std::size_t capacity)
    : storage_(capacity) {
  if (!capacity)
    throw std::invalid_argument("bounded service index capacity is zero");
}

void BoundedServiceIndexRing::reserve(std::size_t capacity) {
  if (capacity <= storage_.size())
    return;
  std::vector<std::size_t> grown(capacity);
  auto current = head_;
  for (std::size_t index = 0; index < count_; ++index) {
    grown[index] = storage_[current];
    current = (current + 1) % storage_.size();
  }
  storage_.swap(grown);
  head_ = 0;
  tail_ = count_;
}

std::size_t BoundedServiceIndexRing::capacity() const noexcept {
  return storage_.size();
}

std::size_t BoundedServiceIndexRing::size() const noexcept { return count_; }

bool BoundedServiceIndexRing::empty() const noexcept { return count_ == 0; }

bool BoundedServiceIndexRing::try_push(std::size_t index) noexcept {
  if (count_ == storage_.size())
    return false;
  storage_[tail_] = index;
  tail_ = (tail_ + 1) % storage_.size();
  ++count_;
  return true;
}

void BoundedServiceIndexRing::push_authorized(std::size_t index) noexcept {
  if (!try_push(index))
    mailbox_invariant_fault();
}

std::optional<std::size_t> BoundedServiceIndexRing::try_pop() noexcept {
  return try_pop_at(0);
}

std::optional<std::size_t> BoundedServiceIndexRing::try_pop_at(
    std::size_t offset) noexcept {
  return pop_ready_index(storage_, head_, count_, offset);
}

BoundedServicePredicateSet::BoundedServicePredicateSet(
    BoundedServiceMailboxSynchronization &sync, std::size_t entry_count)
    : synchronization_(sync), entries_(entry_count), ready_(entry_count) {
  if (!entry_count)
    throw std::invalid_argument("bounded service predicate capacity is zero");
}

std::size_t BoundedServicePredicateSet::capacity() const noexcept {
  return entries_.size();
}

std::size_t BoundedServicePredicateSet::pending() const noexcept {
  std::lock_guard lock(synchronization_.mutex);
  return count_;
}

std::size_t BoundedServicePredicateSet::pending_locked() const noexcept {
  return count_;
}

void BoundedServicePredicateSet::publish(std::size_t index,
                                         std::uint64_t generation) noexcept {
  std::lock_guard lock(synchronization_.mutex);
  publish_locked(index, generation);
}

// Serialize local multi-producer generation assignment with its publication.
std::uint64_t
BoundedServicePredicateSet::publish_next(std::size_t index) noexcept {
  std::lock_guard lock(synchronization_.mutex);
  return publish_next_locked(index);
}

// Allocate and publish one local generation while the caller holds the shared
// inbound mailbox mutex.
std::uint64_t
BoundedServicePredicateSet::publish_next_locked(std::size_t index) noexcept {
  if (index >= entries_.size() ||
      entries_[index].generation == std::numeric_limits<std::uint64_t>::max())
    mailbox_invariant_fault();
  const auto generation = entries_[index].generation + 1;
  publish_locked(index, generation);
  return generation;
}

void BoundedServicePredicateSet::synchronize_publication(
    std::size_t index, Publication publication, void *publication_context,
    ReadGeneration read_generation, void *generation_context) noexcept {
  std::lock_guard lock(synchronization_.mutex);
  if (!publication || !read_generation)
    mailbox_invariant_fault();
  const auto notify = publication(publication_context);
  // A backend can release a reader after the service's coordinator has
  // drained. Preserve the provider's publication, but its former mailbox no
  // longer owns a readiness predicate to wake.
  if (closed_)
    return;
  publish_locked(index, read_generation(generation_context), notify);
}

std::uint64_t BoundedServicePredicateSet::notification_count(
    std::size_t index) const noexcept {
  std::lock_guard lock(synchronization_.mutex);
  if (index >= entries_.size())
    mailbox_invariant_fault();
  return entries_[index].notifications;
}

void BoundedServicePredicateSet::publish_locked(std::size_t index,
                                                std::uint64_t generation,
                                                bool notify) noexcept {
  if (closed_ || index >= entries_.size() || !generation)
    mailbox_invariant_fault();
  auto &entry = entries_[index];
  if (generation < entry.generation)
    mailbox_invariant_fault();
  entry.generation = generation;
  if (!entry.armed && notify) {
    if (count_ == ready_.size())
      mailbox_invariant_fault();
    entry.armed = true;
    ready_[tail_] = index;
    tail_ = (tail_ + 1) % ready_.size();
    ++count_;
    if (entry.notifications == std::numeric_limits<std::uint64_t>::max())
      mailbox_invariant_fault();
    ++entry.notifications;
    synchronization_.notify_locked();
  }
}

std::optional<std::pair<std::size_t, std::uint64_t>>
BoundedServicePredicateSet::try_claim() noexcept {
  std::lock_guard lock(synchronization_.mutex);
  return try_claim_locked();
}

// Transfer one ready generation while the inbound mailbox mutex is held.
std::optional<std::pair<std::size_t, std::uint64_t>>
BoundedServicePredicateSet::try_claim_locked(std::size_t offset) noexcept {
  const auto selected = pop_ready_index(ready_, head_, count_, offset);
  if (!selected)
    return std::nullopt;
  const auto index = *selected;
  auto &entry = entries_[index];
  if (!entry.armed || !entry.generation)
    mailbox_invariant_fault();
  entry.armed = false;
  return std::pair{index, entry.generation};
}

void BoundedServicePredicateSet::rearm_if_advanced(
    std::size_t index, std::uint64_t observed_generation) noexcept {
  std::lock_guard lock(synchronization_.mutex);
  if (closed_ || index >= entries_.size() || !observed_generation)
    mailbox_invariant_fault();
  auto &entry = entries_[index];
  if (entry.generation < observed_generation)
    mailbox_invariant_fault();
  if (entry.generation == observed_generation || entry.armed)
    return;
  if (count_ == ready_.size())
    mailbox_invariant_fault();
  entry.armed = true;
  ready_[tail_] = index;
  tail_ = (tail_ + 1) % ready_.size();
  ++count_;
  if (entry.notifications == std::numeric_limits<std::uint64_t>::max())
    mailbox_invariant_fault();
  ++entry.notifications;
  synchronization_.notify_locked();
}

bool BoundedServicePredicateSet::wait_claim(
    std::pair<std::size_t, std::uint64_t> &result, bool &closed) noexcept {
  std::unique_lock lock(synchronization_.mutex);
  synchronization_.condition.wait(lock, [&] { return closed_ || count_; });
  closed = closed_;
  if (!count_)
    return false;
  const auto index = ready_[head_];
  head_ = (head_ + 1) % ready_.size();
  --count_;
  auto &entry = entries_[index];
  if (!entry.armed || !entry.generation)
    mailbox_invariant_fault();
  entry.armed = false;
  result = {index, entry.generation};
  return true;
}

void BoundedServicePredicateSet::close() noexcept {
  std::lock_guard lock(synchronization_.mutex);
  closed_ = true;
  synchronization_.notify_locked();
}

bool BoundedServicePredicateSet::closed() const noexcept {
  std::lock_guard lock(synchronization_.mutex);
  return closed_;
}

} // namespace vulformer
