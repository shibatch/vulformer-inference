#include "core/source_location.hpp"
#ifdef VULFORMER_ENABLE_VULKAN

#include "vulkan_initialized_buffer_pool.hpp"
#include "core/process_fatal.hpp"
#include <algorithm>
#include <atomic>
#include <limits>
#include <tuple>
#include <utility>

namespace vulformer {
namespace {
std::atomic<std::uint64_t> next_pool_identity{1};
thread_local VulkanInitializedBufferPool::HostClaims *construction_host_claims = nullptr;

std::optional<vk::DeviceSize> align_up(vk::DeviceSize value,
                                       vk::DeviceSize alignment) noexcept {
  const auto mask = alignment - 1;
  if (value > std::numeric_limits<vk::DeviceSize>::max() - mask)
    return std::nullopt;
  return (value + mask) & ~mask;
}
} // namespace

VulkanInitializedBufferPool::HostClaimScope::HostClaimScope(
    HostClaims &claims) noexcept
    : previous_(std::exchange(construction_host_claims, &claims)) {
  for (auto &ranges : claims.ranges)
    for (auto &lease : ranges)
      if (lease) // Earlier construction phases may have consumed this entry.
        lease.enable_release_notification();
}

VulkanInitializedBufferPool::HostClaimScope::~HostClaimScope() noexcept {
  construction_host_claims = previous_;
}

VulkanInitializedBufferPool::VulkanInitializedBufferPool(
    std::shared_ptr<VulkanRuntime> runtime)
    : runtime_(std::move(runtime)),
      identity_(next_pool_identity.fetch_add(1, std::memory_order_relaxed)) {
  if (!runtime_)
    throw std::invalid_argument("initialized buffer pool requires a runtime");
  if (!identity_)
    throw std::overflow_error("initialized buffer pool identity exhausted");
}

std::shared_ptr<VulkanInitializedBufferPool>
VulkanInitializedBufferPool::create(std::shared_ptr<VulkanRuntime> runtime,
                                    std::span<const BackingSpec> specs,
                                    vulformer::SourceLocation origin) {
  if (specs.empty())
    throw std::invalid_argument("initialized buffer pool needs a backing");
  auto pool = std::shared_ptr<VulkanInitializedBufferPool>(
      new VulkanInitializedBufferPool(std::move(runtime)));
  for (const auto &spec : specs) {
    Backing backing;
    if (spec.lease_slot_bytes &&
        (!spec.size || spec.size % spec.lease_slot_bytes))
      throw std::invalid_argument("fixed lease slots must cover the initialized backing");
    backing.lease_slot_bytes = spec.lease_slot_bytes;
    // Role-indexed plans may omit borrowed operands. Keep their slots but
    // neither an allocation nor a leasable range for those absent roles.
    auto parent = pool->runtime_->serving_pool(spec.usage, spec.properties);
    if (spec.size && parent) {
      auto lease = parent->try_acquire_compatible(
          spec.size, std::max<vk::DeviceSize>(256, pool->runtime_->capability_snapshot()
                                                    .min_storage_buffer_offset_alignment),
          spec.usage, spec.properties, spec.mapping);
      if (!lease)
        throw std::length_error("serving arena cannot cover backing bytes=" +
                                std::to_string(spec.size));
      constexpr auto transfer = vk::BufferUsageFlagBits::eTransferSrc |
                                vk::BufferUsageFlagBits::eTransferDst;
      backing.buffer = (spec.usage & ~transfer) ? lease->buffer()
                                               : lease->buffer().transfer_only_view();
      backing.free.emplace(lease->offset(), Range{spec.size});
      backing.retained_owner = std::make_shared<Lease>(std::move(*lease));
    } else if (spec.size) {
      backing.buffer = pool->runtime_->create_buffer(
          spec.size, spec.usage, spec.properties, false, spec.mapping, origin);
      backing.free.emplace(0, Range{spec.size});
    }
    pool->backings_.push_back(std::move(backing));
  }
  return pool;
}

std::shared_ptr<VulkanInitializedBufferPool>
VulkanInitializedBufferPool::create_from_ranges(
    std::shared_ptr<VulkanRuntime> runtime,
    std::span<const RetainedBackingSpec> specs) {
  if (specs.empty())
    throw std::invalid_argument("initialized buffer pool needs a backing");
  auto pool = std::shared_ptr<VulkanInitializedBufferPool>(
      new VulkanInitializedBufferPool(std::move(runtime)));
  std::vector<std::tuple<std::uint64_t, vk::DeviceSize, vk::DeviceSize>> sorted;
  sorted.reserve(specs.size());
  for (const auto &spec : specs) {
    if (!spec.owner || !spec.size || spec.offset > spec.buffer.size() ||
        spec.size > spec.buffer.size() - spec.offset ||
        spec.buffer.runtime() != pool->runtime_)
      throw std::invalid_argument("invalid retained initialized backing range");
    sorted.emplace_back(spec.buffer.storage_identity(), spec.offset,
                        spec.offset + spec.size);
    Backing backing;
    backing.buffer = spec.buffer;
    backing.retained_owner = spec.owner;
    backing.free.emplace(spec.offset, Range{spec.size});
    pool->backings_.push_back(std::move(backing));
  }
  std::sort(sorted.begin(), sorted.end());
  for (std::size_t index = 1; index < sorted.size(); ++index)
    if (std::get<0>(sorted[index - 1]) == std::get<0>(sorted[index]) &&
        std::get<2>(sorted[index - 1]) > std::get<1>(sorted[index]))
      throw std::invalid_argument("overlapping retained initialized backings");
  return pool;
}

vk::DeviceSize VulkanInitializedBufferPool::host_alignment() const noexcept {
  return std::max<vk::DeviceSize>(
      256, runtime_->capability_snapshot().min_storage_buffer_offset_alignment);
}

VulkanDeviceBuffer VulkanInitializedBufferPool::try_prepare_host_growth(
    std::span<const std::size_t> sizes) const {
  // Slot publication may bind in a different order. Include tail padding
  // for each range so any of them can precede another aligned range.
  const auto alignment = host_alignment();
  vk::DeviceSize bytes = 0;
  for (const auto size : sizes) {
    const auto span = align_up(size, alignment);
    if (!size || !span || *span > std::numeric_limits<vk::DeviceSize>::max() - bytes)
      throw std::overflow_error("invalid mapped growth size");
    bytes += *span;
  }
  const auto limit = runtime_->capability_snapshot().max_buffer_size;
  if (!bytes || (limit && bytes > limit))
    return {};
  try {
    return runtime_->try_create_host_arena_segment(bytes);
  } catch (const VulkanAllocationCapacityExceeded &) {
    return {};
  } catch (const vk::MemoryMapFailedError &) {
    return {};
  } catch (const vk::TooManyObjectsError &) {
    return {};
  } catch (const vk::OutOfHostMemoryError &) {
    return {};
  } catch (const vk::OutOfDeviceMemoryError &) {
    return {};
  } catch (const std::bad_alloc &) {
    return {};
  }
}

std::vector<VulkanInitializedBufferPool::Lease>
VulkanInitializedBufferPool::append_host_segment(
    VulkanDeviceBuffer buffer, std::span<const std::size_t> sizes) {
  const auto alignment = host_alignment();
  if (!buffer.is_valid() || buffer.runtime() != runtime_ || !buffer.persistently_mapped() ||
      (buffer.memory_properties() & vk::MemoryPropertyFlagBits::eDeviceLocal) ||
      buffer.allocation_heap_index() == runtime_->selected_device_local_heap_index())
    throw std::invalid_argument("host segment must use system memory");
  Backing backing;
  backing.free.emplace(0, Range{buffer.size()});
  backing.buffer = std::move(buffer);
  // Destroy partial grants after unlocking on allocation failure. O(B)
  // duplicate check and O(N log N) metadata inserts for N new leases.
  // Physical allocation and mapping precede this lock.
  std::vector<Lease> grants;
  grants.reserve(sizes.size());
  std::lock_guard lock(mutex_);
  for (const auto &prior : backings_)
    if (prior.buffer.storage_identity() == backing.buffer.storage_identity())
      throw std::invalid_argument("duplicate host arena segment");
  backings_.push_back(std::move(backing));
  for (const auto size : sizes) {
    auto grant = try_acquire_locked(backings_.size() - 1, size, alignment, RangeKind::Used, false);
    if (!grant)
      process_fatal_invariant("new host segment does not cover its planned ranges");
    grants.push_back(std::move(*grant));
  }
  return grants;
}

std::size_t VulkanInitializedBufferPool::import_startup_backing(
    const RetainedBackingSpec &spec) {
  if (!spec.owner || !spec.size || spec.offset > spec.buffer.size() ||
      spec.size > spec.buffer.size() - spec.offset || spec.buffer.runtime() != runtime_)
    throw std::invalid_argument("invalid retained initialized backing range");
  Backing backing;
  backing.buffer = spec.buffer;
  backing.retained_owner = spec.owner;
  backing.free.emplace(spec.offset, Range{spec.size});
  // Startup only. Protect the backing list through duplicate detection
  // and publication. O(B) for B roots, including possible deque growth
  // and host allocation. No nested pool lock or wait for device work.
  std::lock_guard lock(mutex_);
  if (std::ranges::any_of(backings_, [&](const auto &existing) {
        return existing.buffer.storage_identity() == spec.buffer.storage_identity();
      }))
    throw std::invalid_argument("startup backing is already represented in the arena");
  backings_.push_back(std::move(backing));
  return backings_.size() - 1;
}

std::optional<VulkanInitializedBufferPool::Lease>
VulkanInitializedBufferPool::try_acquire(std::size_t backing_index,
                                         vk::DeviceSize size,
                                         vk::DeviceSize alignment,
                                         RangeKind kind, bool notify_release) {
  // Read the root count under the same lock as the claim. A host
  // segment can be appended while a caller borrows an existing index.
  // Scan O(R) free ranges in this root, then O(log R) map edits on a hit
  // and host node allocation. No device wait or nested pool acquisition.
  std::lock_guard lock(mutex_);
  if (backing_index >= backings_.size() || !size || !alignment ||
      (alignment & (alignment - 1)))
    throw std::invalid_argument("invalid initialized backing range request");
  return try_acquire_locked(backing_index, size, alignment, kind, notify_release);
}

std::optional<VulkanInitializedBufferPool::Lease>
VulkanInitializedBufferPool::try_acquire_compatible(
    vk::DeviceSize size, vk::DeviceSize alignment, vk::BufferUsageFlags usage,
    vk::MemoryPropertyFlags properties, VulkanBufferMappingMode mapping,
    RangeKind kind, bool notify_release, RangeAvailability *on_miss) {
  if (on_miss)
    *on_miss = {};
  if (!size || !alignment || (alignment & (alignment - 1)))
    throw std::invalid_argument("invalid shared initialized backing range request");
  if (construction_host_claims &&
      (properties & vk::MemoryPropertyFlagBits::eHostVisible)) {
    const std::size_t role = (usage & vk::BufferUsageFlagBits::eStorageBuffer) ? 1 : 0;
    if (construction_host_claims->pools[role].get() == this) {
      // These are private leases. Find the smallest covering grant without
      // touching the shared free inventory or consuming another role's range.
      auto &ranges = construction_host_claims->ranges[role];
      Lease *selected = nullptr;
      for (auto &lease : ranges) {
        if (!lease || lease.size() < size || lease.offset() % alignment)
          continue;
        const auto &buffer = lease.buffer();
        if ((buffer.usage() & usage) != usage ||
            (buffer.memory_properties() & properties) != properties ||
            (mapping == VulkanBufferMappingMode::Persistent &&
             !buffer.persistently_mapped()))
          continue;
        if (!selected || lease.size() < selected->size())
          selected = &lease;
      }
      if (!selected)
        throw std::logic_error("funded host arena omitted a storage range: bytes=" +
                               std::to_string(size) + " role=" + std::to_string(role));
      auto lease = std::move(*selected);
      if (lease.size() > size && !try_shrink(lease, size))
        throw std::logic_error("private host grant cannot return its unused tail");
      return lease;
    }
  }
  // One capture of the range inventory. Scan B backings and only the free
  // ranges on up to B physically compatible backings. The claim changes
  // only the chosen free interval and performs no device operation.
  // For R intervals per backing the scan costs O(B * (1 + R)). A hit
  // performs O(log R) map updates and allocates host nodes under this
  // lock. No other pool lock is acquired.
  std::lock_guard lock(mutex_);
  for (std::size_t i = 0; i < backings_.size(); ++i) {
    const auto &buffer = backings_[i].buffer;
    if (!buffer.is_valid() || (buffer.usage() & usage) != usage ||
        (buffer.memory_properties() & properties) != properties ||
        (mapping == VulkanBufferMappingMode::Persistent && !buffer.persistently_mapped()))
      continue;
    if (auto lease = try_acquire_locked(i, size, alignment, kind, notify_release, on_miss))
      return lease;
  }
  return std::nullopt;
}

std::optional<VulkanInitializedBufferPool::Lease>
VulkanInitializedBufferPool::try_acquire_locked(
    std::size_t backing_index, vk::DeviceSize size, vk::DeviceSize alignment,
    RangeKind kind, bool notify_release, RangeAvailability *on_miss) {
  auto &backing = backings_[backing_index];
  const auto charged = backing.lease_slot_bytes ? backing.lease_slot_bytes : size;
  if (size > charged || (backing.lease_slot_bytes && charged % alignment))
    return std::nullopt;
  for (auto it = backing.free.begin(); it != backing.free.end(); ++it) {
    const auto aligned = align_up(it->first, alignment);
    if (on_miss)
      on_miss->free_bytes += it->second.size;
    if (!aligned || *aligned < it->first || *aligned - it->first > it->second.size)
      continue;
    const auto available = it->second.size - (*aligned - it->first);
    if (charged > available) {
      if (on_miss)
        on_miss->largest_aligned_bytes = std::max(on_miss->largest_aligned_bytes, available);
      continue;
    }
    if (next_generation_ == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error(
          "initialized backing lease generation exhausted");
    const Token token{identity_, next_generation_, backing_index, *aligned};
    // Complete all host allocations before changing the free/active maps.
    std::map<vk::DeviceSize, Range> remainder;
    if (*aligned != it->first)
      remainder.emplace(it->first, Range{*aligned - it->first});
    const auto original_end = it->first + it->second.size;
    const auto acquired_end = *aligned + charged;
    if (acquired_end != original_end)
      remainder.emplace(acquired_end, Range{original_end - acquired_end});
    auto record = std::make_shared<Record>(shared_from_this(), token, size, notify_release);
    auto node = backing.free.extract(it);
    node.key() = *aligned;
    node.mapped() = Range{charged, token.generation, kind};
    backing.active.insert(std::move(node));
    backing.free.merge(remainder);
    backing.live_bytes += charged;
    backing.peak_live_bytes = std::max(backing.peak_live_bytes, backing.live_bytes);
    live_bytes_ += charged;
    peak_live_bytes_ = std::max(peak_live_bytes_, live_bytes_);
    ++next_generation_;
    return Lease(std::move(record));
  }
  return std::nullopt;
}

bool VulkanInitializedBufferPool::try_shrink(Lease &lease, vk::DeviceSize size) {
  if (!lease.record_ || lease.record_->owner.get() != this || !size ||
      size > lease.record_->size)
    throw std::invalid_argument("invalid initialized backing shrink");
  if (size == lease.record_->size)
    return true;
  if (lease.record_.use_count() != 1)
    return false;
  auto &record = *lease.record_;
  {
    // O(log R) for R live/free intervals. Preserve the original active
    // lease until the returned interval has its free-map entry.
    std::lock_guard lock(mutex_);
    auto &backing = backings_[record.token.backing];
    if (backing.lease_slot_bytes)
      return false;
    auto &active = backing.active.at(record.token.offset);
    const auto end = record.token.offset + active.size;
    const auto new_end = record.token.offset + size;
    if (auto next = backing.free.find(end); next != backing.free.end()) {
      auto tail = backing.free.extract(next);
      tail.key() = new_end;
      tail.mapped().size += end - new_end;
      backing.free.insert(std::move(tail));
    } else {
      backing.free.emplace(new_end, Range{end - new_end});
    }
    backing.live_bytes -= end - new_end;
    live_bytes_ -= end - new_end;
    active.size = size;
    record.size = size;
  }
  signal_release(record.notify_release);
  return true;
}

void VulkanInitializedBufferPool::release(Token token, bool notify) noexcept {
  {
    // O(log R) for R live/free ranges: locate one record and merge at most
    // two adjacent free ranges. No allocation, GPU wait or callback here.
    std::lock_guard lock(mutex_);
    if (token.pool != identity_ || token.backing >= backings_.size())
      process_fatal_invariant("initialized buffer pool release has a foreign backing");
    auto &backing = backings_[token.backing];
    auto it = backing.active.find(token.offset);
    if (it == backing.active.end() || it->second.generation != token.generation)
      process_fatal_invariant("initialized buffer pool release has a stale range generation");
    auto node = backing.active.extract(it);
    backing.live_bytes -= node.mapped().size;
    live_bytes_ -= node.mapped().size;
    const auto end = node.key() + node.mapped().size;
    auto right = backing.free.lower_bound(node.key());
    if (right != backing.free.begin()) {
      auto left = std::prev(right);
      if (left->first + left->second.size == node.key()) {
        node.key() = left->first;
        node.mapped().size += left->second.size;
        backing.free.erase(left);
      }
    }
    if (right != backing.free.end() && right->first == end) {
      node.mapped().size += right->second.size;
      backing.free.erase(right);
    }
    node.mapped().generation = 0;
    node.mapped().kind = RangeKind::Used;
    backing.free.insert(std::move(node));
  }
  signal_release(notify);
}

void VulkanInitializedBufferPool::signal_release(bool notify) noexcept {
  runtime_->notify_allocation_progress();
  // O(1): a signal only, after dropping the range-map lock. Unbinding uses
  // this same mutex so no callback can access a destroyed service mailbox.
  std::lock_guard lock(notification_mutex_);
  if (notify && release_notification_)
    release_notification_(notification_context_);
}

void VulkanInitializedBufferPool::bind_release_notification(
    void *context, void (*notify)(void *) noexcept) {
  // O(1): install a single callback; it performs only a mailbox signal.
  std::lock_guard lock(notification_mutex_);
  if (release_notification_ || !notify)
    throw std::logic_error("initialized pool release notification already bound or empty");
  notification_context_ = context;
  release_notification_ = notify;
}

void VulkanInitializedBufferPool::clear_release_notification() noexcept {
  // O(1) work after an in-flight constant-time signal returns. This lock
  // synchronizes mailbox lifetime, not GPU completion or pool traversal.
  std::lock_guard lock(notification_mutex_);
  release_notification_ = nullptr;
  notification_context_ = nullptr;
}

VulkanInitializedBufferPool::Record::~Record() { owner->release(token, notify_release); }

void VulkanInitializedBufferPool::Lease::enable_release_notification() noexcept {
  if (!record_)
    process_fatal_invariant("initialized buffer pool notification requires a live lease");
  record_->notify_release = true;
}

const VulkanDeviceBuffer &VulkanInitializedBufferPool::Lease::buffer() const {
  if (!record_)
    throw std::logic_error("empty initialized backing lease");
  return record_->owner->backing(record_->token.backing);
}

vk::DeviceSize VulkanInitializedBufferPool::Lease::offset() const {
  if (!record_)
    throw std::logic_error("empty initialized backing lease");
  return record_->token.offset;
}

vk::DeviceSize VulkanInitializedBufferPool::Lease::size() const {
  if (!record_)
    throw std::logic_error("empty initialized backing lease");
  return record_->size;
}

std::byte *VulkanInitializedBufferPool::Lease::mapped_data() const {
  auto *base = buffer().persistent_mapped_data();
  return base ? base + offset() : nullptr;
}

VulkanInitializedBufferPool::Token
VulkanInitializedBufferPool::Lease::token() const {
  if (!record_)
    throw std::logic_error("empty initialized backing lease");
  return record_->token;
}

bool VulkanInitializedBufferPool::is_live(Token token) const noexcept {
  std::lock_guard lock(mutex_);
  if (token.pool != identity_ || token.backing >= backings_.size())
    return false;
  const auto &active = backings_[token.backing].active;
  auto it = active.find(token.offset);
  return it != active.end() && it->second.generation == token.generation;
}

VulkanInitializedBufferPool::Snapshot
VulkanInitializedBufferPool::snapshot(std::optional<std::size_t> selected) const {
  // O(B + R) cached metadata for B semantic slots and R free/live ranges.
  // The lock covers no allocation, callback, I/O or GPU wait.
  std::lock_guard lock(mutex_);
  Snapshot result;
  if (selected && *selected >= backings_.size())
    throw std::out_of_range("initialized pool snapshot backing is absent");
  result.peak_live_bytes = selected ? backings_[*selected].peak_live_bytes : peak_live_bytes_;
  const auto first = selected.value_or(0);
  const auto end = selected ? first + 1 : backings_.size();
  for (auto index = first; index < end; ++index) {
    const auto &backing = backings_[index];
    if (!backing.retained_owner && backing.buffer.allocation_size()) {
      ++result.physical_allocations;
      result.physical_bytes += backing.buffer.allocation_size();
    }
    for (const auto &[offset, range] : backing.free)
      result.free_bytes += range.size;
    for (const auto &[offset, range] : backing.active) {
      (range.kind == RangeKind::Reserved ? result.reserved_bytes
                                         : result.used_bytes) += range.size;
      ++result.live_ranges;
    }
  }
  return result;
}

std::uint64_t VulkanInitializedBufferPool::allocation_bytes_on_heap(
    std::uint32_t heap_index) const {
  // O(B) over B physical roots. Read only local accounting fields under
  // the inventory lock, without allocation, nested locks or device calls.
  std::lock_guard lock(mutex_);
  std::uint64_t bytes = 0;
  for (const auto &backing : backings_)
    if (!backing.retained_owner &&
        backing.buffer.allocation_heap_index() == heap_index) {
      const auto charge = backing.buffer.allocation_size();
      if (charge > std::numeric_limits<std::uint64_t>::max() - bytes)
        throw std::overflow_error("initialized backing heap charge overflows");
      bytes += charge;
    }
  return bytes;
}

std::vector<std::shared_ptr<const void>>
VulkanInitializedBufferPool::retained_backing_owners() const {
  std::vector<std::shared_ptr<const void>> result;
  std::lock_guard lock(mutex_);
  result.reserve(backings_.size());
  for (const auto &backing : backings_) {
    if (!backing.retained_owner)
      throw std::logic_error("initialized backing has no retained root owner");
    result.push_back(backing.retained_owner);
  }
  return result;
}

const VulkanDeviceBuffer &
VulkanInitializedBufferPool::backing(std::size_t index) const {
  // O(1) checked lookup under the inventory lock. The append-only deque
  // preserves the buffer reference for the lifetime of the pool.
  std::lock_guard lock(mutex_);
  if (index >= backings_.size())
    throw std::out_of_range("initialized backing index");
  return backings_[index].buffer;
}

} // namespace vulformer
#endif
