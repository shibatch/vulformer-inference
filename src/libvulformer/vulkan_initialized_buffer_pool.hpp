#pragma once
#include "core/source_location.hpp"

#ifdef VULFORMER_ENABLE_VULKAN

#include "vulkan_runtime.hpp"
#include <array>
#include <deque>
#include <map>
#include <vector>

namespace vulformer {

// Device-local roots are fixed at startup. System RAM segments may be
// appended during slot or width growth. Lease copies pin their range through the
// final reader, and appending a root preserves existing buffer references.
class VulkanInitializedBufferPool final
    : public std::enable_shared_from_this<VulkanInitializedBufferPool> {
public:
  struct BackingSpec {
    // A zero extent leaves this semantic slot absent. Later indices retain
    // their identity without allocating an unused physical buffer.
    vk::DeviceSize size = 0;
    vk::BufferUsageFlags usage;
    vk::MemoryPropertyFlags properties;
    VulkanBufferMappingMode mapping = VulkanBufferMappingMode::Unmapped;
    // Optional fixed-size slots preserve the planned concurrent range count
    // when operations borrow payloads of different sizes.
    vk::DeviceSize lease_slot_bytes = 0;
  };

  struct RetainedBackingSpec {
    VulkanDeviceBuffer buffer;
    vk::DeviceSize offset, size;
    std::shared_ptr<const void> owner;
  };

  enum class RangeKind { Used, Reserved };

  struct Token {
    std::uint64_t pool = 0;
    std::uint64_t generation = 0;
    std::size_t backing = 0;
    vk::DeviceSize offset = 0;
  };

  // Captured during a failed search, limited to compatible backings.
  struct RangeAvailability {
    vk::DeviceSize free_bytes = 0;
    vk::DeviceSize largest_aligned_bytes = 0;
  };

  struct Snapshot {
    std::uint64_t physical_bytes = 0;
    std::uint64_t used_bytes = 0;
    std::uint64_t reserved_bytes = 0;
    std::uint64_t free_bytes = 0;
    std::size_t physical_allocations = 0;
    std::size_t live_ranges = 0;
    std::uint64_t peak_live_bytes = 0;
  };

private:
  struct Record;

public:
  class Lease {
  public:
    Lease() = default;
    explicit operator bool() const noexcept {
      return static_cast<bool>(record_);
    }
    const VulkanDeviceBuffer &buffer() const;
    vk::DeviceSize offset() const;
    vk::DeviceSize size() const;
    std::byte *mapped_data() const;
    Token token() const;
    // Tentative multi-owner acquisition becomes observable only on commit.
    void enable_release_notification() noexcept;

  private:
    explicit Lease(std::shared_ptr<Record> record)
        : record_(std::move(record)) {}
    std::shared_ptr<Record> record_;
    friend class VulkanInitializedBufferPool;
  };

  struct HostClaims {
    std::array<std::shared_ptr<VulkanInitializedBufferPool>, 2> pools;
    std::array<std::vector<Lease>, 2> ranges;
  };

  // The constructing worker consumes the coordinator's exact ranges through
  // existing storage factories. Use only around synchronous construction.
  class HostClaimScope {
  public:
    explicit HostClaimScope(HostClaims &claims) noexcept;
    HostClaimScope(const HostClaimScope &) = delete;
    HostClaimScope &operator=(const HostClaimScope &) = delete;
    ~HostClaimScope() noexcept;

  private:
    HostClaims *previous_;
  };

  static std::shared_ptr<VulkanInitializedBufferPool>
  create(std::shared_ptr<VulkanRuntime> runtime,
         std::span<const BackingSpec> specs,
         vulformer::SourceLocation origin = vulformer::SourceLocation::current());

  // The source owns placement and guarantees that every range remains at
  // the same address through the pool's lifetime. This pool charges ranges
  // against that existing allocation and owns only their subleases.
  static std::shared_ptr<VulkanInitializedBufferPool>
  create_from_ranges(std::shared_ptr<VulkanRuntime> runtime,
                     std::span<const RetainedBackingSpec> specs);

  // Service initialization can adopt a previously initialized compatible
  // root before publishing the arena to serving workers.
  std::size_t import_startup_backing(const RetainedBackingSpec &spec);

  std::optional<Lease> try_acquire(std::size_t backing, vk::DeviceSize size,
                                   vk::DeviceSize alignment,
                                   RangeKind kind = RangeKind::Used,
                                   bool notify_release = true);
  // Lease bytes from an initialized backing with compatible memory and usage.
  // Physical allocation stays in create(). A coordinator may attach any
  // serving role to the returned range.
  std::optional<Lease> try_acquire_compatible(
      vk::DeviceSize size, vk::DeviceSize alignment,
      vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties,
      VulkanBufferMappingMode mapping = VulkanBufferMappingMode::Unmapped,
      RangeKind kind = RangeKind::Used, bool notify_release = true,
      RangeAvailability *on_miss = nullptr);
  // Return the tail of a variable-size lease in place after its final
  // reader. A shared lease keeps the original range until its borrowers retire.
  bool try_shrink(Lease &lease, vk::DeviceSize size);
  // One owning service receives range-retirement wakes. Clearing synchronizes
  // with an in-flight callback; callbacks only signal and must not reenter the
  // pool. Leases may outlive the service after it clears this notification.
  void bind_release_notification(void *context, void (*notify)(void *) noexcept);
  void clear_release_notification() noexcept;
  bool is_live(Token token) const noexcept;
  // A role-specific observation must not include capacity in other roles.
  Snapshot snapshot(std::optional<std::size_t> backing = {}) const;
  std::uint64_t allocation_bytes_on_heap(std::uint32_t heap_index) const;
  std::size_t backing_count() const noexcept {
    std::lock_guard lock(mutex_);
    return backings_.size();
  }
  // Both slot and width growth prepare an unpublished segment. A caller
  // can drop it if its inventory generation changes before publication.
  VulkanDeviceBuffer try_prepare_host_growth(std::span<const std::size_t> sizes) const;
  std::vector<Lease> append_host_segment(VulkanDeviceBuffer buffer,
                                         std::span<const std::size_t> reserve = {});
  const VulkanDeviceBuffer &backing(std::size_t index) const;
  // Exact root ownership survives subleasing and is independent of live ranges.
  std::vector<std::shared_ptr<const void>> retained_backing_owners() const;

private:
  struct Range {
    vk::DeviceSize size = 0;
    std::uint64_t generation = 0;
    RangeKind kind = RangeKind::Used;
  };
  struct Backing {
    VulkanDeviceBuffer buffer;
    std::shared_ptr<const void> retained_owner;
    vk::DeviceSize lease_slot_bytes = 0;
    vk::DeviceSize live_bytes = 0;
    vk::DeviceSize peak_live_bytes = 0;
    std::map<vk::DeviceSize, Range> free;
    std::map<vk::DeviceSize, Range> active;
  };
  struct Record {
    std::shared_ptr<VulkanInitializedBufferPool> owner;
    Token token;
    vk::DeviceSize size;
    bool notify_release;
    Record(std::shared_ptr<VulkanInitializedBufferPool> pool, Token lease_token,
           vk::DeviceSize lease_size, bool notify)
        : owner(std::move(pool)), token(lease_token), size(lease_size), notify_release(notify) {}
    ~Record();
  };

  explicit VulkanInitializedBufferPool(std::shared_ptr<VulkanRuntime> runtime);
  vk::DeviceSize host_alignment() const noexcept;
  std::optional<Lease> try_acquire_locked(
      std::size_t backing, vk::DeviceSize size, vk::DeviceSize alignment,
      RangeKind kind, bool notify_release, RangeAvailability *on_miss = nullptr);
  void release(Token token, bool notify) noexcept;
  void signal_release(bool notify) noexcept;

  std::shared_ptr<VulkanRuntime> runtime_;
  // Appending a host segment must preserve references held by live leases.
  std::deque<Backing> backings_;
  std::uint64_t identity_ = 0;
  std::uint64_t next_generation_ = 1;
  std::uint64_t live_bytes_ = 0;
  std::uint64_t peak_live_bytes_ = 0;
  mutable std::mutex mutex_;
  std::mutex notification_mutex_;
  void *notification_context_ = nullptr;
  void (*release_notification_)(void *) noexcept = nullptr;
};

} // namespace vulformer

#endif
