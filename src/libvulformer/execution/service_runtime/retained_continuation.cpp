#include "retained_continuation.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace vulformer {

std::size_t
reusable_continuation_prefix(const ContinuationIdentity &current_identity,
                             std::span<const std::int64_t> current_tokens,
                             const ContinuationIdentity &retained_identity,
                             std::span<const std::int64_t> retained_tokens,
                             std::size_t processed_tokens,
                             std::size_t available_prefix_tokens) noexcept {
  if (available_prefix_tokens < processed_tokens)
    return 0;
  const auto matched = matching_continuation_prefix(
      current_identity, current_tokens, retained_identity, retained_tokens,
      processed_tokens, available_prefix_tokens);
  return matched == processed_tokens ? matched : 0;
}

std::size_t
matching_continuation_prefix(const ContinuationIdentity &current_identity,
                             std::span<const std::int64_t> current_tokens,
                             const ContinuationIdentity &retained_identity,
                             std::span<const std::int64_t> retained_tokens,
                             std::size_t processed_tokens,
                             std::size_t available_prefix_tokens) noexcept {
  if (!current_identity.model.is_valid() ||
      current_identity != retained_identity || !processed_tokens ||
      processed_tokens > retained_tokens.size())
    return 0;
  const auto compared = std::min(
      {processed_tokens, available_prefix_tokens, current_tokens.size()});
  std::size_t matched = 0;
  while (matched < compared &&
         retained_tokens[matched] == current_tokens[matched])
    ++matched;
  // A completely consumed prompt has no final logit to sample. Keep its
  // ordinary replay rather than claiming a cache-only completion.
  return matched < current_tokens.size() ? matched : 0;
}

namespace {
struct PrefixKey {
  const ContinuationIdentity &identity;
  std::span<const std::int64_t> tokens;
  std::uint64_t id = 0;
};

bool prefix_key_less(const PrefixKey &a, const PrefixKey &b) {
  const auto identity_key = [](const ContinuationIdentity &value) {
    return std::tie(value.model, value.rendering, value.positions);
  };
  const auto left = identity_key(a.identity);
  const auto right = identity_key(b.identity);
  if (left != right)
    return left < right;
  const auto order = std::lexicographical_compare_three_way(
      a.tokens.begin(), a.tokens.end(), b.tokens.begin(), b.tokens.end());
  return order == 0 ? a.id < b.id : order < 0;
}
} // namespace

// Entry identity never changes. Published history is immutable even when the
// cache moves to a child; retired borrowed entries remain charged until drain.
struct RetainedContinuationStore::Entry {
  enum class Claim { None, Child, Maintenance };
  std::uint64_t id = 0;
  ContinuationIdentity identity;
  std::vector<std::int64_t> tokens;
  std::size_t identity_bytes = 0;
  std::size_t shareable_prefix = 0;
  std::size_t prefix_readers = 0;
  std::chrono::steady_clock::time_point prefix_last_used{};
  bool prefix_enabled = false, prefix_indexed = false;
  bool published = false, retired = false;
  Claim claim = Claim::None;
  std::shared_ptr<MaintenanceSignal> maintenance_signal;
  std::unique_ptr<RetainedKvMaterialization> materialization;
  PrefixKey prefix_key() const noexcept {
    return {identity, std::span(tokens).first(shareable_prefix), id};
  }
};

struct RetainedContinuationStore::MaintenanceSignal {
  std::atomic<MaintenanceOutcome> outcome{MaintenanceOutcome::Pending};
  void complete(MaintenanceOutcome value) noexcept {
    auto pending = MaintenanceOutcome::Pending;
    if (outcome.compare_exchange_strong(pending, value,
                                        std::memory_order_release,
                                        std::memory_order_relaxed))
      outcome.notify_all();
  }
};

// The mutex protects membership, accounting and child claims. Destruction of
// physical caches always occurs outside it: providers may enter maintenance.
struct RetainedContinuationStore::Core {
  explicit Core(RetainedContinuationLimits value) : limits(value) {}
  std::mutex mutex;
  std::condition_variable maintenance_drained;
  RetainedContinuationLimits limits;
  std::map<std::uint64_t, std::shared_ptr<Entry>> entries;
  // Sorted views borrow each entry's committed tokens without duplicating
  // their storage. Reserved before publication; each entry contributes once.
  std::vector<Entry *> prefix_index;
  std::size_t token_slots = 0, identity_bytes = 0;
  std::size_t maintenance_inflight = 0;
  std::size_t maintenance_tasks_inflight = 0;
  std::uint64_t next_id = 1;
  bool closed = false;

  auto prefix_position(const PrefixKey &key) {
    return std::lower_bound(prefix_index.begin(), prefix_index.end(), key,
                            [](const Entry *entry, const PrefixKey &value) {
      return prefix_key_less(entry->prefix_key(), value);
    });
  }

  void index_prefix(Entry &entry) {
    if (!entry.shareable_prefix || !entry.materialization || entry.retired)
      return;
    if (entry.prefix_indexed || prefix_index.size() == prefix_index.capacity())
      process_fatal_invariant("shared continuation prefix index ownership");
    prefix_index.insert(prefix_position(entry.prefix_key()), &entry);
    entry.prefix_indexed = true;
  }

  void unindex_prefix(Entry &entry) {
    if (!entry.prefix_indexed)
      return;
    const auto position = prefix_position(entry.prefix_key());
    if (position == prefix_index.end() || *position != &entry)
      process_fatal_invariant("shared continuation prefix index member");
    prefix_index.erase(position);
    entry.prefix_indexed = false;
  }

  // A caller keeps the removed entry alive until after unlocking.
  void erase(const std::shared_ptr<Entry> &entry) noexcept {
    auto it = entries.find(entry->id);
    if (it == entries.end())
      return;
    unindex_prefix(*entry);
    token_slots -= entry->tokens.capacity();
    identity_bytes -= entry->identity_bytes;
    entries.erase(it);
  }
};

RetainedContinuationStore::RetainedContinuationStore(
    RetainedContinuationLimits limits)
    : core_(std::make_shared<Core>(limits)) {}
RetainedContinuationStore::~RetainedContinuationStore() { close(); }

// Allocate bounded host history before publishing its reservation. The same
// mutex serializes capacity acquisition with competing reservations and Close.
RetainedContinuationStore::ReservationResult
RetainedContinuationStore::reserve(ContinuationIdentity identity,
                                   std::size_t capacity,
                                   bool index_for_prefix_reuse) {
  if (!identity.model.is_valid())
    throw std::invalid_argument("retained history requires a model instance");
  auto bytes =
      checked::try_add(identity.rendering.size(), identity.positions.size());
  if (!bytes)
    return {Status::CapacityExceeded, {}};
  auto entry = std::make_shared<Entry>();
  entry->identity = std::move(identity);
  entry->identity_bytes = bytes.value();
  entry->prefix_enabled = index_for_prefix_reuse;
  // Reserve and allocate host history under the same authority, so concurrent
  // callers cannot speculatively allocate beyond the declared aggregate budget.
  std::lock_guard lock(core_->mutex);
  if (core_->closed)
    return {Status::Closed, {}};
  if (!core_->next_id || !core_->limits.entries ||
      capacity > core_->limits.token_slots ||
      entry->identity_bytes > core_->limits.identity_bytes)
    return {Status::CapacityExceeded, {}};
  if (core_->entries.size() >= core_->limits.entries ||
      capacity > core_->limits.token_slots - core_->token_slots ||
      entry->identity_bytes >
          core_->limits.identity_bytes - core_->identity_bytes)
    return {Status::TemporarilyFull, {}};
  entry->tokens.reserve(capacity);
  if (entry->tokens.capacity() > core_->limits.token_slots)
    return {Status::CapacityExceeded, {}};
  if (entry->tokens.capacity() > core_->limits.token_slots - core_->token_slots)
    return {Status::TemporarilyFull, {}};
  if (entry->prefix_enabled && !core_->prefix_index.capacity())
    core_->prefix_index.reserve(core_->limits.entries);
  entry->id = core_->next_id;
  core_->entries.emplace(entry->id, entry);
  ++core_->next_id;
  core_->token_slots += entry->tokens.capacity();
  core_->identity_bytes += entry->identity_bytes;
  return {Status::Ready, Reservation(core_, std::move(entry))};
}

RetainedContinuationStore::Reservation::Reservation(
    std::shared_ptr<Core> core, std::shared_ptr<Entry> entry)
    : core_(std::move(core)), entry_(std::move(entry)) {}
RetainedContinuationStore::Reservation::Reservation(Reservation &&) noexcept =
    default;
RetainedContinuationStore::Reservation &
RetainedContinuationStore::Reservation::operator=(
    Reservation &&other) noexcept {
  if (this != &other) {
    reset();
    core_ = std::move(other.core_);
    entry_ = std::move(other.entry_);
  }
  return *this;
}
RetainedContinuationStore::Reservation::~Reservation() { reset(); }

// Abandon unpublished capacity without running a provider destructor locked.
void RetainedContinuationStore::Reservation::reset() noexcept {
  if (!entry_)
    return;
  {
    std::lock_guard lock(core_->mutex);
    core_->erase(entry_);
  }
  entry_.reset();
  core_.reset();
}

// Only a fully successful settled turn may call this boundary. Invalid extents
// are caller defects; a racing Close simply declines retention of that result.
RetainedContinuationStore::Handle
RetainedContinuationStore::Reservation::publish(
    std::span<const std::int64_t> tokens,
    std::unique_ptr<RetainedKvMaterialization> materialization) {
  return publish(tokens, {}, std::move(materialization));
}

// Assemble canonical history in already reserved storage without a terminal
// allocation or a second temporary history buffer.
RetainedContinuationStore::Handle
RetainedContinuationStore::Reservation::publish(
    std::span<const std::int64_t> prefix, std::span<const std::int64_t> suffix,
    std::unique_ptr<RetainedKvMaterialization> materialization) {
  const auto size = checked::try_add(prefix.size(), suffix.size());
  if (!entry_ || !size || size.value() > entry_->tokens.capacity() ||
      (materialization && materialization->processed_tokens() > size.value()))
    throw std::invalid_argument("invalid successful continuation extent");
  const auto shareable = entry_->prefix_enabled && materialization
      ? materialization->shareable_prefix_tokens() : 0;
  if (shareable > size.value())
    throw std::invalid_argument("invalid shared continuation extent");
  Handle handle;
  {
    std::lock_guard lock(core_->mutex);
    if (!core_->closed && !entry_->retired) {
      entry_->tokens.assign(prefix.begin(), prefix.end());
      entry_->tokens.insert(entry_->tokens.end(), suffix.begin(), suffix.end());
      entry_->materialization = std::move(materialization);
      entry_->shareable_prefix = shareable;
      entry_->published = true;
      entry_->prefix_last_used = std::chrono::steady_clock::now();
      core_->index_prefix(*entry_);
      handle.owner_ = core_;
      handle.id_ = entry_->id;
    } else {
      core_->erase(entry_);
    }
  }
  entry_.reset();
  core_.reset();
  return handle;
}

// Nonblocking parent claim: cache absence permits recomputation, but overlap
// never creates a second mutable cache user or a registry wait cycle.
RetainedContinuationStore::CheckoutResult
RetainedContinuationStore::checkout(const Handle &parent) {
  std::lock_guard lock(core_->mutex);
  if (core_->closed)
    return {Status::Closed, {}};
  if (parent.owner_.lock() != core_)
    return {Status::Missing, {}};
  auto it = core_->entries.find(parent.id_);
  if (it == core_->entries.end() || !it->second->published ||
      it->second->retired)
    return {Status::Missing, {}};
  if (it->second->claim == Entry::Claim::Child)
    return {Status::Busy, {}};
  if (it->second->claim == Entry::Claim::Maintenance)
    return {Status::MaintenanceBusy,
            {},
            MaintenanceWait(it->second->maintenance_signal)};
  core_->unindex_prefix(*it->second);
  it->second->prefix_last_used = std::chrono::steady_clock::now();
  it->second->claim = Entry::Claim::Child;
  return {Status::Ready, Checkout(core_, it->second)};
}

RetainedContinuationStore::PrefixReader
RetainedContinuationStore::read_longest_prefix(
    const ContinuationIdentity &identity, std::span<const std::int64_t> prompt) {
  if (prompt.size() < 2)
    return {};
  std::lock_guard lock(core_->mutex);
  if (core_->closed)
    return {};
  // Among lexicographic neighbors of the query, at least one contains
  // the longest exact prefix. Non-discoverable entries are absent from
  // the index. Leave one token to regenerate logits.
  const auto search = prompt.first(prompt.size() - 1);
  const auto after = core_->prefix_position({identity, search});
  const auto compare = [&](const Entry &entry) {
    return matching_continuation_prefix(identity, prompt, entry.identity,
                                        entry.tokens, entry.shareable_prefix,
                                        search.size());
  };
  auto *best = after != core_->prefix_index.end() ? *after : nullptr;
  auto matched = best ? compare(*best) : 0;
  if (after != core_->prefix_index.begin()) {
    auto *before = *std::prev(after);
    const auto previous = compare(*before);
    if (previous > matched) {
      best = before;
      matched = previous;
    }
  }
  if (!matched)
    return {};
  ++best->prefix_readers;
  best->prefix_last_used = std::chrono::steady_clock::now();
  return PrefixReader(core_, core_->entries.at(best->id), matched);
}

std::unique_ptr<RetainedKvMaterialization>
RetainedContinuationStore::take_oldest_idle_backing(bool include_unindexed) {
  std::lock_guard lock(core_->mutex);
  if (core_->closed)
    return {};
  Entry *oldest = nullptr;
  for (const auto &[_, entry] : core_->entries)
    if ((entry->prefix_enabled || include_unindexed) && entry->published && !entry->retired &&
        entry->claim == Entry::Claim::None && !entry->prefix_readers &&
        entry->materialization &&
        (!oldest || entry->prefix_last_used < oldest->prefix_last_used))
      oldest = entry.get();
  if (!oldest)
    return {};
  core_->unindex_prefix(*oldest);
  oldest->shareable_prefix = 0;
  return std::move(oldest->materialization);
}

RetainedContinuationStore::PrefixReader::PrefixReader(
    std::shared_ptr<Core> core, std::shared_ptr<Entry> entry, std::size_t tokens)
    : core_(std::move(core)), entry_(std::move(entry)), tokens_(tokens) {}
RetainedContinuationStore::PrefixReader::PrefixReader(PrefixReader &&) noexcept =
    default;
RetainedContinuationStore::PrefixReader &
RetainedContinuationStore::PrefixReader::operator=(PrefixReader &&other) noexcept {
  if (this != &other) {
    reset();
    core_ = std::move(other.core_);
    entry_ = std::move(other.entry_);
    tokens_ = std::exchange(other.tokens_, 0);
  }
  return *this;
}
RetainedContinuationStore::PrefixReader::~PrefixReader() { reset(); }
const RetainedKvMaterialization &
RetainedContinuationStore::PrefixReader::materialization() const noexcept {
  if (!entry_ || !entry_->materialization)
    process_fatal_invariant("shared continuation backing is missing");
  return *entry_->materialization;
}
void RetainedContinuationStore::PrefixReader::reset() noexcept {
  if (!entry_)
    return;
  {
    std::lock_guard lock(core_->mutex);
    if (!entry_->prefix_readers)
      process_fatal_invariant("shared continuation reader count underflow");
    if (!--entry_->prefix_readers && entry_->retired &&
        entry_->claim == Entry::Claim::None)
      core_->erase(entry_);
  }
  entry_.reset();
  core_.reset();
  tokens_ = 0;
}

RetainedContinuationStore::IdleMaterialization RetainedContinuationStore::observe_idle_materialization(
    const Handle &parent,
    bool (*matches)(const RetainedKvMaterialization &) noexcept) const {
  std::lock_guard lock(core_->mutex);
  if (parent.owner_.lock() != core_)
    return IdleMaterialization::NoMatch;
  const auto found = core_->entries.find(parent.id_);
  if (found == core_->entries.end() || !found->second->published ||
      found->second->retired)
    return IdleMaterialization::NoMatch;
  const auto &entry = *found->second;
  if (entry.claim != Entry::Claim::None)
    return IdleMaterialization::Claimed;
  return entry.materialization && matches(*entry.materialization)
             ? IdleMaterialization::Match : IdleMaterialization::NoMatch;
}

RetainedContinuationStore::MaintenanceWait
RetainedContinuationStore::maintenance_wait(const Handle &parent) const {
  std::lock_guard lock(core_->mutex);
  if (parent.owner_.lock() != core_)
    return {};
  const auto it = core_->entries.find(parent.id_);
  if (it == core_->entries.end() || it->second->retired ||
      it->second->claim != Entry::Claim::Maintenance)
    return {};
  return MaintenanceWait(it->second->maintenance_signal);
}

RetainedContinuationStore::MaintenanceResult
RetainedContinuationStore::try_maintenance(const Handle &parent) {
  if (parent.owner_.lock() != core_)
    return {Status::Missing, {}};
  return try_maintenance_handle(parent);
}

std::vector<RetainedContinuationStore::Handle>
RetainedContinuationStore::idle_materialization_handles() const {
  // Membership only: O(H) for H retained entries, no provider calls or waits
  // under the store monitor. Handles remain weak after this snapshot.
  std::lock_guard lock(core_->mutex);
  std::vector<Handle> result;
  if (core_->closed)
    return result;
  result.reserve(core_->entries.size());
  for (const auto &[id, entry] : core_->entries) {
    if (!entry->published || entry->retired || !entry->materialization ||
        entry->claim != Entry::Claim::None || entry->prefix_readers)
      continue;
    Handle handle;
    handle.owner_ = core_;
    handle.id_ = id;
    result.push_back(std::move(handle));
  }
  return result;
}

RetainedContinuationStore::MaintenanceResult
RetainedContinuationStore::try_maintenance_handle(const Handle &parent) {
  auto core = parent.owner_.lock();
  if (!core)
    return {Status::Missing, {}};
  std::lock_guard lock(core->mutex);
  if (core->closed)
    return {Status::Closed, {}};
  auto it = core->entries.find(parent.id_);
  if (it == core->entries.end() || !it->second->published ||
      it->second->retired)
    return {Status::Missing, {}};
  if (it->second->claim == Entry::Claim::Child || it->second->prefix_readers)
    return {Status::Busy, {}};
  if (it->second->claim == Entry::Claim::Maintenance)
    return {Status::MaintenanceBusy,
            {},
            MaintenanceWait(it->second->maintenance_signal)};
  it->second->maintenance_signal = std::make_shared<MaintenanceSignal>();
  core->unindex_prefix(*it->second);
  it->second->claim = Entry::Claim::Maintenance;
  ++core->maintenance_inflight;
  auto entry = it->second;
  return {Status::Ready, MaintenanceClaim(std::move(core), std::move(entry))};
}

RetainedContinuationStore::MaintenanceTaskLease
RetainedContinuationStore::try_maintenance_task_handle(const Handle &parent) {
  auto core = parent.owner_.lock();
  if (!core)
    return {};
  std::lock_guard lock(core->mutex);
  const auto it = core->entries.find(parent.id_);
  if (core->closed || it == core->entries.end() || !it->second->published ||
      it->second->retired)
    return {};
  ++core->maintenance_tasks_inflight;
  return MaintenanceTaskLease(std::move(core));
}

RetainedContinuationStore::MaintenanceTaskLease::MaintenanceTaskLease(
    MaintenanceTaskLease &&) noexcept = default;
RetainedContinuationStore::MaintenanceTaskLease &
RetainedContinuationStore::MaintenanceTaskLease::operator=(
    MaintenanceTaskLease &&other) noexcept {
  if (this != &other) {
    reset();
    core_ = std::move(other.core_);
  }
  return *this;
}
RetainedContinuationStore::MaintenanceTaskLease::~MaintenanceTaskLease() {
  reset();
}
void RetainedContinuationStore::MaintenanceTaskLease::reset() noexcept {
  if (!core_)
    return;
  {
    std::lock_guard lock(core_->mutex);
    if (!core_->maintenance_tasks_inflight)
      ::vulformer::process_fatal_invariant("retained KV maintenance task settlement underflow");
    --core_->maintenance_tasks_inflight;
  }
  core_->maintenance_drained.notify_all();
  core_.reset();
}

RetainedContinuationStore::MaintenanceClaim::MaintenanceClaim(
    std::shared_ptr<Core> core, std::shared_ptr<Entry> entry)
    : core_(std::move(core)), entry_(std::move(entry)) {}
RetainedContinuationStore::MaintenanceClaim::MaintenanceClaim(
    MaintenanceClaim &&) noexcept = default;
RetainedContinuationStore::MaintenanceClaim &
RetainedContinuationStore::MaintenanceClaim::operator=(
    MaintenanceClaim &&other) noexcept {
  if (this != &other) {
    reset();
    core_ = std::move(other.core_);
    entry_ = std::move(other.entry_);
  }
  return *this;
}
RetainedContinuationStore::MaintenanceClaim::~MaintenanceClaim() { reset(); }
RetainedKvMaterialization *
RetainedContinuationStore::MaintenanceClaim::materialization() const noexcept {
  return entry_ ? entry_->materialization.get() : nullptr;
}
bool RetainedContinuationStore::MaintenanceClaim::withdrawn() const noexcept {
  return entry_ && entry_->maintenance_signal &&
         entry_->maintenance_signal->outcome.load(std::memory_order_acquire) ==
             MaintenanceOutcome::Withdrawn;
}
void RetainedContinuationStore::MaintenanceClaim::reset() noexcept {
  if (!entry_)
    return;
  std::shared_ptr<MaintenanceSignal> signal;
  {
    std::lock_guard lock(core_->mutex);
    signal = std::move(entry_->maintenance_signal);
    entry_->claim = Entry::Claim::None;
    if (entry_->retired && !entry_->prefix_readers)
      core_->erase(entry_);
    else
      core_->index_prefix(*entry_);
  }
  // A retired cache may reenter the store in its destructor. The claim keeps
  // the removed entry alive until outside the registry lock.
  entry_.reset();
  signal->complete(MaintenanceOutcome::Settled);
  {
    std::lock_guard lock(core_->mutex);
    if (!core_->maintenance_inflight)
      ::vulformer::process_fatal_invariant("retained KV maintenance borrow settlement underflow");
    --core_->maintenance_inflight;
  }
  core_->maintenance_drained.notify_all();
  core_.reset();
}

RetainedContinuationStore::MaintenanceOutcome
RetainedContinuationStore::MaintenanceWait::outcome() const noexcept {
  return signal_ ? signal_->outcome.load(std::memory_order_acquire)
                 : MaintenanceOutcome::Withdrawn;
}
RetainedContinuationStore::MaintenanceOutcome
RetainedContinuationStore::MaintenanceWait::wait() const noexcept {
  if (!signal_)
    return MaintenanceOutcome::Withdrawn;
  auto value = outcome();
  while (value == MaintenanceOutcome::Pending) {
    signal_->outcome.wait(value, std::memory_order_acquire);
    value = outcome();
  }
  return value;
}

RetainedContinuationStore::Checkout::Checkout(std::shared_ptr<Core> core,
                                              std::shared_ptr<Entry> entry)
    : core_(std::move(core)), entry_(std::move(entry)),
      materialization_(entry_->prefix_readers ? nullptr
                                            : std::move(entry_->materialization)) {}
RetainedContinuationStore::Checkout::Checkout(Checkout &&) noexcept = default;
RetainedContinuationStore::Checkout &
RetainedContinuationStore::Checkout::operator=(Checkout &&other) noexcept {
  if (this != &other) {
    reset();
    core_ = std::move(other.core_);
    entry_ = std::move(other.entry_);
    materialization_ = std::move(other.materialization_);
    return_cache_ = std::exchange(other.return_cache_, false);
  }
  return *this;
}
RetainedContinuationStore::Checkout::~Checkout() { reset(); }

// Cache disposal precedes making the parent available to another child.
void RetainedContinuationStore::Checkout::reset() noexcept {
  if (!entry_)
    return;
  const auto shareable =
      return_cache_ && entry_->prefix_enabled
          ? materialization_->shareable_prefix_tokens() : 0;
  if (!return_cache_)
    materialization_.reset();
  {
    std::lock_guard lock(core_->mutex);
    if (return_cache_ && !entry_->retired) {
      entry_->materialization = std::move(materialization_);
      entry_->shareable_prefix = shareable;
    }
    entry_->claim = Entry::Claim::None;
    if (entry_->retired && !entry_->prefix_readers)
      core_->erase(entry_);
    else
      core_->index_prefix(*entry_);
  }
  materialization_.reset();
  return_cache_ = false;
  entry_.reset();
  core_.reset();
}
const ContinuationIdentity &
RetainedContinuationStore::Checkout::identity() const {
  if (!entry_)
    throw std::logic_error("empty continuation checkout");
  return entry_->identity;
}
std::span<const std::int64_t>
RetainedContinuationStore::Checkout::tokens() const {
  if (!entry_)
    throw std::logic_error("empty continuation checkout");
  return entry_->tokens;
}
std::unique_ptr<RetainedKvMaterialization>
RetainedContinuationStore::Checkout::take_materialization() noexcept {
  return std::move(materialization_);
}
void RetainedContinuationStore::Checkout::return_materialization(
    std::unique_ptr<RetainedKvMaterialization> materialization) noexcept {
  if (!entry_ || materialization_ || !materialization)
    process_fatal_invariant("retained continuation cache return ownership");
  materialization_ = std::move(materialization);
  return_cache_ = true;
}

// Logical release takes effect immediately; an active child keeps the history
// and its budget until its own exact claim settles.
bool RetainedContinuationStore::release(const Handle &parent) {
  std::shared_ptr<Entry> retired;
  {
    std::lock_guard lock(core_->mutex);
    if (parent.owner_.lock() != core_)
      return false;
    auto it = core_->entries.find(parent.id_);
    if (it == core_->entries.end() || !it->second->published ||
        it->second->retired)
      return false;
    retired = it->second;
    retired->retired = true;
    core_->unindex_prefix(*retired);
    if (retired->maintenance_signal)
      retired->maintenance_signal->complete(MaintenanceOutcome::Withdrawn);
    if (retired->claim == Entry::Claim::None && !retired->prefix_readers)
      core_->erase(retired);
  }
  return true;
}

// Withdraw all references without waiting for callers holding child claims.
// Their service drains those claims; the shared core retains exact accounting.
void RetainedContinuationStore::close() noexcept {
  for (;;) {
    std::shared_ptr<Entry> retired;
    {
      std::lock_guard lock(core_->mutex);
      core_->closed = true;
      for (auto &[id, entry] : core_->entries) {
        entry->retired = true;
        core_->unindex_prefix(*entry);
        if (entry->maintenance_signal)
          entry->maintenance_signal->complete(MaintenanceOutcome::Withdrawn);
        if (entry->published && entry->claim == Entry::Claim::None &&
            !entry->prefix_readers) {
          retired = entry;
          break;
        }
      }
      if (retired)
        core_->erase(retired);
    }
    if (!retired)
      break;
  }
}

// Read logical retention occupancy; physical byte accounting stays with KV.
RetainedContinuationStore::Snapshot
RetainedContinuationStore::snapshot() const {
  std::lock_guard lock(core_->mutex);
  Snapshot result;
  result.entries = core_->entries.size();
  result.token_slots = core_->token_slots;
  result.identity_bytes = core_->identity_bytes;
  result.closed = core_->closed;
  for (const auto &[id, entry] : core_->entries) {
    result.published += entry->published && !entry->retired;
    result.active_children += entry->claim == Entry::Claim::Child;
  }
  result.active_maintenance = core_->maintenance_inflight;
  return result;
}

void RetainedContinuationStore::wait_maintenance_drained() const {
  std::unique_lock lock(core_->mutex);
  core_->maintenance_drained.wait(
      lock, [&] {
        return core_->maintenance_inflight == 0 &&
               core_->maintenance_tasks_inflight == 0;
      });
}
} // namespace vulformer
