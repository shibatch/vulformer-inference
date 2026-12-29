#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "core/source_location.hpp"
#include "execution/physical_operation/compiled_program_completion.hpp"
#include "execution/physical_operation/vulkan_compute_profile.hpp"
#include "execution/physical_operation/vulkan_invocation_layout.hpp"
#include "execution/vulkan_provider/vulkan_kernel_identity.hpp"
#include "execution/vulkan_provider/vulkan_timing.hpp"
#include "place.hpp"
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#include <vulkan/vulkan.hpp>

namespace vulformer {

// Recoverable ledger pressure is distinct from a driver allocation failure.
// The exact rejected allocation can wait without parsing an exception string.
class VulkanAllocationCapacityExceeded final : public std::length_error {
public:
  VulkanAllocationCapacityExceeded(std::uint32_t heap, std::uint64_t bytes,
                                  SourceLocation origin = SourceLocation::current())
      : std::length_error("Vulkan device-local allocation exceeds its physical "
                          "heap capacity: heap=" + std::to_string(heap) +
                          " requested_bytes=" + std::to_string(bytes) +
                          " at " + origin.file_name() + ":" + std::to_string(origin.line())),
        heap(heap), bytes(bytes) {}
  std::uint32_t heap;
  std::uint64_t bytes;
};

class VulkanMemoryTypeUnavailable final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class VulkanRuntime;
class VulkanDeviceBuffer;
class VulkanInitializedBufferPool;
class VulkanFutureDeviceAllocationReservation;
struct VulkanFutureDeviceAllocationState;
struct VulkanPhysicalDeviceBudgetState;
struct VulkanRequestHeapCapacityCaptureState;
struct VulkanAllocationTraceState;
class VulkanCommandPoolLane;
class VulkanCommandPoolLaneAccess;
class VulkanCommandPoolLaneScope;
class VulkanDescriptorSetSequenceScope;
class PreparedVulkanDispatch;
class PreparedVulkanCopyTiming;
class PreparedVulkanTransfer;
class PreparedSingleGpuFloat32Dispatch;
class PreparedSingleGpuTransformerGemm;
class PreparedQuantizedVulkanGemm;
class TransformerVulkanBackend;
struct VulkanDispatchCorrelation;
struct VulkanDispatchWorkgroups;
struct VulkanDeviceWorkload;
enum class VulkanDispatchPrepareStatus;

enum class VulkanPhysicalDeviceClass {
  Other,
  Integrated,
  Discrete,
  Virtual,
  Cpu,
};

// Checked selected-heap predicate shared by live and future allocation
// admission; equality is admissible and overflow is never admissible.
bool vulkan_device_local_future_fits(
    std::uint64_t live_bytes, std::uint64_t reserved_future_bytes,
    std::uint64_t incoming_future_bytes,
    std::uint64_t selected_heap_capacity_bytes) noexcept;
// Convert the driver's process estimate into a ceiling for tracked allocations.
std::uint64_t vulkan_tracked_heap_budget(std::uint64_t tracked_live,
                                         std::uint64_t driver_budget,
                                         std::uint64_t driver_usage) noexcept;
// Select CHAT's bounded default margin before applying a negative heap cap.
std::uint64_t vulkan_default_submission_headroom_mib(
    std::uint64_t physical_heap_bytes, std::uint64_t reported_budget_bytes,
    std::uint64_t currently_unclaimed_bytes) noexcept;
// Resolves a selected memory type to its own physical heap capacity.
std::uint64_t vulkan_memory_type_heap_capacity(
    const vk::PhysicalDeviceMemoryProperties &memory,
    std::uint32_t memory_type);

// Selects whether one buffer remains mapped for its complete owner lifetime.
enum class VulkanBufferMappingMode { Unmapped, Persistent };

// Freezes the selected heap and exact driver charge for one size/usage probe.
struct VulkanBufferAllocationRequirement {
  std::uint64_t bytes = 0;
  std::uint32_t heap_index = VK_MAX_MEMORY_HEAPS;
  std::uint64_t heap_capacity_bytes = 0;
  bool device_local = false;
  bool host_visible = false;
};

// Freezes the physical-heap buffer allocations retained by one backend
// construction owner. Its capacity is also bounded by any later configured
// heap ceiling, so request admission can distinguish an impossible request
// from peer pressure that can be released.
class VulkanRequestHeapCapacityBaseline final {
public:
  // Imported aliases of a captured buffer are already part of this baseline.
  bool includes(const VulkanDeviceBuffer &buffer) const noexcept;
  // The live device-local subset uses the same charges as the heap ledger.
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> live_device_local_bytes() const;
  bool intrinsically_fits(std::uint32_t heap_index,
                          std::uint64_t retained_request_bytes,
                          std::uint64_t incoming_request_bytes) const noexcept;

private:
  std::shared_ptr<const VulkanRequestHeapCapacityCaptureState> capture_state_;
  std::weak_ptr<VulkanPhysicalDeviceBudgetState> physical_budget_;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> retained_by_heap_{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> capacity_by_heap_{};
  friend class VulkanRuntime;
  friend class VulkanRequestHeapCapacityCapture;
  friend class TransformerVulkanBackendTestAccess;
};

// Captures physical-heap buffer allocations created for one construction
// owner. Allocations made by other runtimes or threads remain peer pressure.
class VulkanRequestHeapCapacityCapture final {
public:
  VulkanRequestHeapCapacityCapture() noexcept = default;
  VulkanRequestHeapCapacityCapture(
      VulkanRequestHeapCapacityCapture &&) noexcept;
  VulkanRequestHeapCapacityCapture &
  operator=(VulkanRequestHeapCapacityCapture &&) noexcept;
  VulkanRequestHeapCapacityCapture(const VulkanRequestHeapCapacityCapture &) =
      delete;
  VulkanRequestHeapCapacityCapture &
  operator=(const VulkanRequestHeapCapacityCapture &) = delete;
  ~VulkanRequestHeapCapacityCapture() noexcept;

  VulkanRequestHeapCapacityBaseline finish();

private:
  VulkanRequestHeapCapacityCapture(
      std::shared_ptr<VulkanRuntime> runtime,
      std::shared_ptr<VulkanRequestHeapCapacityCaptureState> state) noexcept;
  void abandon() noexcept;

  std::shared_ptr<VulkanRuntime> runtime_;
  std::shared_ptr<VulkanRequestHeapCapacityCaptureState> state_;
  friend class VulkanRuntime;
};

// Retains a prospective device-local allocation charge across service
// admission and all in-flight use; final destruction releases it exactly once.
class VulkanFutureDeviceAllocationReservation final {
public:
  VulkanFutureDeviceAllocationReservation() noexcept = default;
  VulkanFutureDeviceAllocationReservation(
      VulkanFutureDeviceAllocationReservation &&other) noexcept;
  VulkanFutureDeviceAllocationReservation &
  operator=(VulkanFutureDeviceAllocationReservation &&other) noexcept;
  VulkanFutureDeviceAllocationReservation(
      const VulkanFutureDeviceAllocationReservation &) = delete;
  VulkanFutureDeviceAllocationReservation &
  operator=(const VulkanFutureDeviceAllocationReservation &) = delete;
  ~VulkanFutureDeviceAllocationReservation() noexcept;
  explicit operator bool() const noexcept { return runtime_ != nullptr; }
  std::uint64_t bytes() const noexcept { return bytes_; }
  std::uint32_t heap_index() const noexcept;
  // Reduces an unused future claim without releasing and reacquiring capacity.
  // A claim already exchanged into a live allocation is an invariant error.
  void shrink_to(std::uint64_t bytes) noexcept;
  // Adjust a planning claim while retaining credit already used by readers.
  // A failed growth leaves both the live and future ledger unchanged.
  bool try_resize_to(std::uint64_t bytes);
  bool belongs_to(const VulkanRuntime *runtime) const noexcept {
    return runtime_.get() == runtime;
  }

private:
  VulkanFutureDeviceAllocationReservation(
      std::shared_ptr<VulkanRuntime> runtime, std::uint64_t bytes) noexcept;
  void release() noexcept;
  std::shared_ptr<VulkanRuntime> runtime_;
  std::shared_ptr<VulkanFutureDeviceAllocationState> state_;
  std::uint64_t bytes_ = 0;
  friend class VulkanRuntime;
};

// Freezes whether a retained command-buffer lease may be submitted directly
// or referenced only from an executing primary command buffer.
enum class VulkanCommandBufferKind { Primary, Secondary };

// Orders buffer-compatible memory types by required and forbidden properties.
// Earlier preferences are exhausted before later ones, and each type appears
// at most once even when it satisfies more than one preference.
struct VulkanMemoryTypePreference {
  vk::MemoryPropertyFlags required;
  vk::MemoryPropertyFlags forbidden;
};

std::vector<std::uint32_t> order_vulkan_memory_type_candidates(
    std::uint32_t type_filter,
    std::span<const vk::MemoryPropertyFlags> memory_type_properties,
    std::span<const VulkanMemoryTypePreference> preferences);

// Correlates the Vulkan DEVICE timestamp domain with CLOCK_MONOTONIC for
// diagnostics. max_deviation_nanoseconds applies to this exact driver sample;
// submission_sequence records when the periodically refreshed sample became
// the queue's current diagnostic calibration.
struct VulkanDiagnosticClockCalibration {
  std::uint64_t device_tick = 0;
  std::uint64_t host_monotonic_nanoseconds = 0;
  std::uint64_t max_deviation_nanoseconds = 0;
  std::uint64_t submission_sequence = 0;

  explicit operator bool() const noexcept {
    return host_monotonic_nanoseconds != 0;
  }
};

// Identifies one physical submission on a runtime's single ordered queue.
class VulkanQueueSubmissionIdentity final {
public:
  VulkanQueueSubmissionIdentity() noexcept = default;
  explicit operator bool() const noexcept { return sequence_ != 0; }

  // Exposes diagnostic correlation only; queue-prefix completion authority
  // remains private to VulkanRuntime and VulkanQueueCompletionAuthority.
  std::uint64_t diagnostic_sequence() const noexcept { return sequence_; }
  std::uint64_t diagnostic_submit_begin_host_nanoseconds() const noexcept {
    return submit_begin_host_nanoseconds_;
  }
  std::uint64_t diagnostic_submit_end_host_nanoseconds() const noexcept {
    return submit_end_host_nanoseconds_;
  }
  const VulkanDiagnosticClockCalibration &
  diagnostic_clock_calibration() const noexcept {
    return clock_calibration_;
  }

private:
  VulkanQueueSubmissionIdentity(std::uint64_t runtime_identity,
                                std::uint64_t sequence,
                                vk::Fence fence) noexcept
      : runtime_identity_(runtime_identity), sequence_(sequence),
        fence_(fence) {}

  std::uint64_t runtime_identity_ = 0;
  std::uint64_t sequence_ = 0;
  vk::Fence fence_;
  std::uint64_t submit_begin_host_nanoseconds_ = 0;
  std::uint64_t submit_end_host_nanoseconds_ = 0;
  VulkanDiagnosticClockCalibration clock_calibration_;

  friend class VulkanRuntime;
  friend class VulkanQueueCompletionAuthority;
  friend struct VulkanQueueCompletionTestPeer;
};

// Proves that one exact queue submission and every earlier submission settled.
class VulkanQueueCompletionAuthority final {
public:
  VulkanQueueCompletionAuthority() noexcept = default;
  explicit operator bool() const noexcept { return sequence_ != 0; }
  bool covers(const VulkanQueueSubmissionIdentity &submission) const noexcept {
    return *this && submission &&
           runtime_identity_ == submission.runtime_identity_ &&
           sequence_ >= submission.sequence_;
  }

private:
  VulkanQueueCompletionAuthority(std::uint64_t runtime_identity,
                                 std::uint64_t sequence) noexcept
      : runtime_identity_(runtime_identity), sequence_(sequence) {}

  std::uint64_t runtime_identity_ = 0;
  std::uint64_t sequence_ = 0;

  friend class VulkanRuntime;
  friend struct VulkanQueueCompletionTestPeer;
};

struct VulkanPhysicalDeviceSnapshot {
  std::size_t physical_device_index = 0;
  std::string name;
  VulkanPhysicalDeviceClass device_class = VulkanPhysicalDeviceClass::Other;
  // Available only where the platform reports a dedicated integrated-GPU
  // carveout separately from Vulkan's shared DEVICE_LOCAL heap.
  std::optional<std::uint64_t> dedicated_memory_bytes;
  // Advertised largest local heap, not an allocation budget or free memory.
  std::uint64_t largest_device_local_heap_bytes = 0;
  std::uint32_t driver_version = 0;
  std::optional<std::array<std::uint8_t, VK_UUID_SIZE>> device_uuid = std::nullopt;

  std::uint64_t default_model_memory_limit_bytes(
      std::uint64_t heap_capacity_bytes) const noexcept {
    if (device_class == VulkanPhysicalDeviceClass::Integrated &&
        dedicated_memory_bytes && *dedicated_memory_bytes != 0 &&
        *dedicated_memory_bytes < heap_capacity_bytes)
      return *dedicated_memory_bytes;
    return heap_capacity_bytes;
  }
};

// Enumerate immutable physical-device facts without creating logical devices.
std::vector<VulkanPhysicalDeviceSnapshot> discover_vulkan_physical_devices();

// Put integrated devices last in public discovery without changing loader IDs.
void order_vulkan_devices_for_selection(
    std::vector<VulkanPhysicalDeviceSnapshot> &devices);

// Resolve a physical or class-explicit selector to a loader index.
std::optional<std::size_t> resolve_vulkan_device_selector(
    std::span<const VulkanPhysicalDeviceSnapshot> devices,
    std::string_view selector) noexcept;

class VulkanFenceLease final {
public:
  VulkanFenceLease() noexcept = default;
  VulkanFenceLease(const VulkanFenceLease &) = delete;
  VulkanFenceLease &operator=(const VulkanFenceLease &) = delete;
  VulkanFenceLease(VulkanFenceLease &&other) noexcept;
  VulkanFenceLease &operator=(VulkanFenceLease &&other) noexcept;
  ~VulkanFenceLease();

  explicit operator bool() const noexcept;
  vk::Fence operator*() const noexcept;

private:
  struct Slot;
  VulkanFenceLease(std::shared_ptr<VulkanRuntime> runtime, Slot *slot) noexcept;
  void release() noexcept;

  std::shared_ptr<VulkanRuntime> runtime_;
  Slot *slot_ = nullptr;

  friend class VulkanRuntime;
};

class VulkanRetainedKernelQueries;

class VulkanCommandBufferLease final {
public:
  VulkanCommandBufferLease() noexcept = default;
  VulkanCommandBufferLease(const VulkanCommandBufferLease &) = delete;
  VulkanCommandBufferLease &
  operator=(const VulkanCommandBufferLease &) = delete;
  VulkanCommandBufferLease(VulkanCommandBufferLease &&other) noexcept;
  VulkanCommandBufferLease &
  operator=(VulkanCommandBufferLease &&other) noexcept;
  ~VulkanCommandBufferLease();

  explicit operator bool() const noexcept;
  // Borrows the exact parent lane while resetting or recording this buffer.
  VulkanCommandPoolLaneAccess acquire_host_access() const;
  // Returns an executable handle without transferring its retained lane.
  vk::CommandBuffer submission_handle() const noexcept;
  VulkanCommandBufferKind kind() const noexcept;
  // The recorded body owns these query pairs independently of invocation
  // workspace. Bind after releasing host access; settlement reads only this
  // executed range after the covering fence, without waiting again.
  // An empty range clears the query metadata of a newly query-free recording.
  void retain_kernel_queries(std::shared_ptr<VulkanRetainedKernelQueries> queries,
                             std::size_t first, std::size_t count);
  // Closes host access until every exact covering GPU use settles. Published
  // query-free simultaneous compute secondaries may have multiple such uses.
  void mark_submitted() noexcept;
  // Reopens host access after the last covering completion is observed.
  void mark_settled() noexcept;

private:
  struct Slot;
  VulkanCommandBufferLease(std::shared_ptr<VulkanRuntime> runtime,
                           std::shared_ptr<VulkanCommandPoolLane> lane,
                           Slot *slot) noexcept;
  void release() noexcept;

  // The existing retained recorders begin these secondary buffers with
  // simultaneous-use semantics before publishing them to lookup. Query writes
  // remain exclusive; current invocation buffers are not owned by this lease.
  void publish_simultaneous_compute_recording() noexcept;
  bool simultaneous_compute_recording_available() const noexcept;

  std::shared_ptr<VulkanRuntime> runtime_;
  std::shared_ptr<VulkanCommandPoolLane> lane_;
  Slot *slot_ = nullptr;

  std::shared_ptr<VulkanRetainedKernelQueries> kernel_queries_;
  std::size_t first_kernel_query_ = 0;
  std::size_t kernel_query_count_ = 0;

  friend class VulkanRuntime;
  friend class VulkanCommandPoolLane;
  friend class VulkanCommandPoolLaneAccess;
  friend struct VulkanCommandPoolLaneTestPeer;
  friend class SingleGpuRetainedCommandCache;
};

// A cache and a current invocation may retain the same immutable recording.
// The lease still owns its exact lane, query range and covering completion;
// this reference never retains invocation workspace.
using VulkanRetainedComputeCommand = std::shared_ptr<VulkanCommandBufferLease>;

// Optional unified lookup retention, measured in entries rather than opaque
// driver bytes. Current program pins remain independent of this limit.
inline constexpr std::size_t kVulkanRetainedCommandCacheDefaultEntries = 4096;


// Holds the exact command-pool lane exclusion for one bounded host-access
// phase; an optional retained slot limits command-buffer access to its parent.
class VulkanCommandPoolLaneAccess final {
public:
  ~VulkanCommandPoolLaneAccess();
  VulkanCommandPoolLaneAccess(VulkanCommandPoolLaneAccess &&) noexcept =
      default;
  VulkanCommandPoolLaneAccess &
  operator=(VulkanCommandPoolLaneAccess &&) noexcept = delete;
  VulkanCommandPoolLaneAccess(const VulkanCommandPoolLaneAccess &) = delete;
  VulkanCommandPoolLaneAccess &
  operator=(const VulkanCommandPoolLaneAccess &) = delete;

  vk::CommandPool command_pool() const noexcept;
  vk::CommandBuffer command_buffer() const noexcept;
  void reset_command_buffer() const;

private:
  VulkanCommandPoolLaneAccess(std::shared_ptr<VulkanCommandPoolLane> lane,
                              VulkanCommandBufferLease::Slot *slot);

  std::shared_ptr<VulkanCommandPoolLane> lane_;
  VulkanCommandBufferLease::Slot *slot_ = nullptr;
  std::unique_lock<std::mutex> lock_;
  // Diagnostic-only primary reset/encoding residence, excluding lane wait.
  // A moved-from access no longer owns the lock and cannot publish a sample.
  mutable std::uint64_t recording_started_host_nanoseconds_ = 0;
  mutable std::uint64_t recording_capture_epoch_ = 0;

  friend class VulkanRuntime;
  friend class VulkanCommandBufferLease;
};

// Pins every command-buffer acquisition on the current thread to one exact
// pre-reserved lane for the lifetime of one cohort preparation phase.
class VulkanCommandPoolLaneScope final {
public:
  VulkanCommandPoolLaneScope(const VulkanCommandPoolLaneScope &) = delete;
  VulkanCommandPoolLaneScope &
  operator=(const VulkanCommandPoolLaneScope &) = delete;
  VulkanCommandPoolLaneScope(VulkanCommandPoolLaneScope &&) = delete;
  VulkanCommandPoolLaneScope &operator=(VulkanCommandPoolLaneScope &&) = delete;
  ~VulkanCommandPoolLaneScope();

  // Ends the thread-local pin at command-recording completion; retained
  // command-buffer leases continue to own their exact parent pool afterward.
  void release() noexcept;

private:
  VulkanCommandPoolLaneScope(std::shared_ptr<VulkanRuntime> runtime,
                             std::shared_ptr<VulkanCommandPoolLane> lane);

  std::shared_ptr<VulkanRuntime> runtime_;
  std::shared_ptr<VulkanCommandPoolLane> lane_;

  friend class VulkanRuntime;
};

// Reserves an ordered descriptor-set topology for one retained physical graph
// generation. Each pinned preparation reacquires the same slot at each ordinal;
// destruction returns every settled slot to the runtime's generic pool.
class VulkanDescriptorSetSequence final {
public:
  VulkanDescriptorSetSequence() noexcept = default;
  VulkanDescriptorSetSequence(const VulkanDescriptorSetSequence &) = delete;
  VulkanDescriptorSetSequence &
  operator=(const VulkanDescriptorSetSequence &) = delete;
  VulkanDescriptorSetSequence(VulkanDescriptorSetSequence &&other) noexcept;
  VulkanDescriptorSetSequence &
  operator=(VulkanDescriptorSetSequence &&other) noexcept;
  ~VulkanDescriptorSetSequence();

  explicit operator bool() const noexcept;
  VulkanDescriptorSetSequenceScope pin() const;
  // Leaves acquisition generic during a graph's cold topology-discovery turn.
  VulkanDescriptorSetSequenceScope pin_if(bool enabled) const;
  // A replaceable sequence advances this generation whenever a settled
  // ordinal's physical layout or graph length changes. Recorded commands
  // must compare it after preparation and before replay.
  std::uint64_t generation() const noexcept;

private:
  VulkanDescriptorSetSequence(std::shared_ptr<VulkanRuntime> runtime,
                              std::uint64_t identity) noexcept;
  void release() noexcept;

  std::shared_ptr<VulkanRuntime> runtime_;
  std::uint64_t identity_ = 0;

  friend class VulkanRuntime;
};

// Binds one sequence to the current preparation thread. Descriptor acquisition
// consumes monotonically ordered graph-node ordinals until this scope ends.
class VulkanDescriptorSetSequenceScope final {
public:
  VulkanDescriptorSetSequenceScope(const VulkanDescriptorSetSequenceScope &) =
      delete;
  VulkanDescriptorSetSequenceScope &
  operator=(const VulkanDescriptorSetSequenceScope &) = delete;
  VulkanDescriptorSetSequenceScope(VulkanDescriptorSetSequenceScope &&) =
      delete;
  VulkanDescriptorSetSequenceScope &
  operator=(VulkanDescriptorSetSequenceScope &&) = delete;
  ~VulkanDescriptorSetSequenceScope();

  void release() noexcept;

private:
  VulkanDescriptorSetSequenceScope(std::shared_ptr<VulkanRuntime> runtime,
                                   std::uint64_t identity);

  std::shared_ptr<VulkanRuntime> runtime_;
  std::uint64_t identity_ = 0;
  int uncaught_exceptions_ = 0;

  friend class VulkanDescriptorSetSequence;
};

// Retains one descriptor set until its recorded command has settled. A fixed
// lease may instead be shared by multiple commands for the lifetime of its
// initialized physical buffers; its bindings are written only during setup.
class VulkanDescriptorSetLease final {
public:
  VulkanDescriptorSetLease() noexcept = default;
  VulkanDescriptorSetLease(const VulkanDescriptorSetLease &) = delete;
  VulkanDescriptorSetLease &
  operator=(const VulkanDescriptorSetLease &) = delete;
  VulkanDescriptorSetLease(VulkanDescriptorSetLease &&other) noexcept;
  VulkanDescriptorSetLease &
  operator=(VulkanDescriptorSetLease &&other) noexcept;
  ~VulkanDescriptorSetLease();

  explicit operator bool() const noexcept;
  vk::DescriptorSet operator*() const noexcept;

  // Account an exclusively held, settled lease in the current graph sequence.
  // A different sequence/ordinal returns false without advancing. Unpinned
  // preparation needs no accounting; the caller still proves GPU quiescence.
  bool consume_pinned_sequence_ordinal() const;

  // Retains bindings in the already-reserved slot; callers retain the buffers
  // and exclusively own this lease until the recorded command settles.
  void
  prepare_storage_buffers(std::span<const vk::DescriptorBufferInfo> infos,
                          std::span<const std::uint64_t> storage_identities);
  // Retargets an unsubmitted binding without writing a discarded logical set.
  void replace_storage_buffer(std::size_t index, vk::DescriptorBufferInfo info,
                              std::uint64_t storage_identity);
  // Writes changed bindings before their first shader use. An exclusively
  // reacquired settled slot retains an exactly matching device binding.
  void write_prepared_storage_buffers();
  // Setup-only transition: pin the exact physical buffers and prohibit any
  // subsequent descriptor replacement or write. The caller may share a const
  // owner of this lease between cached commands after this transition.
  void seal_prepared_storage_buffers(
      std::span<const VulkanDeviceBuffer> buffers);
  bool is_sealed() const noexcept { return sealed_; }
  // Reports whether recording can reuse the set without an update that would
  // invalidate an executable command buffer which already binds it.
  bool prepared_storage_buffers_match_device_bindings() const noexcept;
  // Every actual descriptor write invalidates previously recorded commands,
  // even when a later write restores an identical tuple (A -> B -> A).
  std::uint64_t written_binding_generation() const noexcept;
  // Snapshot a command's physical descriptor tuple before releasing this
  // lease. The caller must copy the span while it owns the set.
  std::span<const vk::DescriptorBufferInfo>
  prepared_storage_buffers() const noexcept;

private:
  struct Slot;
  VulkanDescriptorSetLease(std::shared_ptr<VulkanRuntime> runtime,
                           Slot *slot) noexcept;
  void release() noexcept;

  std::shared_ptr<VulkanRuntime> runtime_;
  Slot *slot_ = nullptr;
  std::vector<VulkanDeviceBuffer> sealed_buffers_;
  bool sealed_ = false;

  friend class VulkanRuntime;
};

enum class VulkanComputePipelineVariant : std::uint32_t {
  Canonical = 0,
  Float32GemmBias = 1,
  Bf16GemmBias = 2,
  GroupedExpertInt16Row8 = 3,
  // Distinct bytecode must not alias the workgroup-tree pipeline cache entry.
  GroupedExpertInt16Row8Shuffle = 4,
  GroupedExpertInt16Row8Invocation = 5,
  GroupedExpertInt16Row8ShuffleInvocation = 6,
  // Canonical greedy arithmetic with declared per-row sampling masks.
  SamplingMaskedArgmax = 7,
  FiniteArgmax = 8,
  // DTYPE4 reserves a compact [computation][input][output] identity range.
  // Values are produced only after a capability-qualified storage selection.
  ActivationBegin = 0x100,
  ActivationEnd = 0x11f,
  // The same arithmetic with buffer-backed invocation operands and a distinct
  // descriptor layout must not alias its push-offset-only pipeline.
  InvocationActivationBegin = 0x200,
  InvocationActivationEnd = 0x21f,
  // Same selected numerical contract, with invocation roots reading one
  // sealed physical table rather than operation-local mutable descriptors.
  FixedInvocationActivationBegin = 0x300,
  FixedInvocationActivationEnd = 0x31f,
  // The sealed table with direct push pointers has no invocation argument
  // bank and therefore a distinct shader body and pipeline identity.
  FixedDirectActivationBegin = 0x400,
  FixedDirectActivationEnd = 0x41f,
  // Ordinary paged-attention summary/reduce shaders have their own shape key.
  PagedAttentionDispatch = 0x500,
  HistoryCheckpoint = 0x600,
  InvocationHistoryCheckpoint = 0x700,
};

// Immutable specialization data is part of physical pipeline identity, unlike
// the mutable operand words consumed by an invocation.
class VulkanComputeSpecializationConstant final {
public:
  constexpr VulkanComputeSpecializationConstant(std::uint32_t id,
                                                std::uint32_t value) noexcept
      : id_(id), value_(value) {}
  constexpr std::uint32_t id() const noexcept { return id_; }
  constexpr std::uint32_t value() const noexcept { return value_; }
  bool operator==(const VulkanComputeSpecializationConstant &) const = default;
  bool
  operator<(const VulkanComputeSpecializationConstant &other) const noexcept {
    return id_ < other.id_ || (id_ == other.id_ && value_ < other.value_);
  }

private:
  std::uint32_t id_;
  std::uint32_t value_;
};

class VulkanComputePipelineResources final {
public:
  vk::DescriptorSetLayout descriptor_set_layout() const noexcept {
    return *descriptor_layout_;
  }
  vk::DescriptorSetLayout
  fixed_storage_descriptor_set_layout() const noexcept {
    return fixed_storage_descriptor_layout_
               ? *fixed_storage_descriptor_layout_
               : vk::DescriptorSetLayout{};
  }
  vk::PipelineLayout pipeline_layout() const noexcept {
    return *pipeline_layout_;
  }
  vk::Pipeline pipeline() const noexcept { return *pipeline_; }

private:
  vk::UniqueShaderModule shader_;
  vk::UniqueDescriptorSetLayout descriptor_layout_;
  vk::UniqueDescriptorSetLayout fixed_storage_descriptor_layout_;
  vk::UniquePipelineLayout pipeline_layout_;
  vk::UniquePipeline pipeline_;

  friend class VulkanRuntime;
};

enum class VulkanTimingMode { Disabled, EnabledIfSupported };

class VulkanStartupCache;

struct VulkanRuntimeOptions {
  std::shared_ptr<const VulkanStartupCache> startup_cache;
  std::string startup_cache_directory;
  VulkanTimingMode timing_mode = VulkanTimingMode::Disabled;
  std::size_t timestamp_query_pairs = 0;
  std::size_t timing_aggregate_capacity = kVulkanKernelInventorySize;
  // Bounds independent host command recording without changing the single
  // ordered device queue. Each acquired command retains one exact pool lane.
  std::size_t command_pool_lane_count = 1;
  // The leading lanes are selected only through an exact cohort scope; generic
  // allocations use the remaining lanes and cannot enter a live preparation.
  std::size_t cohort_command_pool_lane_count = 0;
  // Deterministic GPU-side test interlocks may host-signal a timeline wait.
  // Ordinary runtimes do not enable this otherwise unused device feature.
  bool test_only_timeline_semaphore = false;
  // Only the standalone relocation transport probe requests indirect copies.
  bool test_only_indirect_copy = false;
};

// Identifies the one immutable zero scalar whose storage lifetime is owned by
// an exact Vulkan runtime rather than by any operation authority.
struct VulkanRuntimeNeutralZeroBinding {
  vk::Buffer buffer;
  std::uint64_t storage_identity = 0;
  std::size_t size_bytes = 0;
  vk::DeviceAddress device_address = 0;
};

// Owns a driver-requirement charge from immediately before allocation until
// Vulkan memory is destroyed. Buffer copies share the allocation owner.
struct VulkanDeviceLocalAllocationCharge {
  VulkanRuntime *runtime = nullptr;
  std::uint64_t bytes = 0;
  std::uint32_t heap_index = 0;
  std::shared_ptr<VulkanFutureDeviceAllocationState> future_state;
  std::weak_ptr<VulkanRequestHeapCapacityCaptureState> capture_state;
  ~VulkanDeviceLocalAllocationCharge() noexcept;
};

// Retires one optional diagnostic observation after the Vulkan memory itself.
// The runtime stays alive through its containing buffer owner.
struct VulkanAllocationObservation {
  VulkanRuntime *runtime = nullptr;
  std::size_t row = 0;
  std::uint32_t heap = 0;
  std::uint64_t bytes = 0;
  VulkanAllocationObservation() = default;
  VulkanAllocationObservation(const VulkanAllocationObservation &) = delete;
  VulkanAllocationObservation &
  operator=(const VulkanAllocationObservation &) = delete;
  ~VulkanAllocationObservation() noexcept;
};

// A bounded, opt-in aggregate keyed by call site, memory type/heap and size
// class. Its counters describe first-party VkDeviceMemory, not driver BOs.
struct VulkanAllocationTraceRow {
  std::string file;
  std::string function;
  std::uint_least32_t line = 0;
  std::uint32_t memory_type = 0;
  std::uint32_t heap = 0;
  std::uint32_t size_class_log2 = 0;
  std::uint64_t allocations = 0;
  std::uint64_t releases = 0;
  std::uint64_t allocated_bytes = 0;
  std::uint64_t live_bytes = 0;
  std::uint64_t peak_live_bytes = 0;
};

struct VulkanAllocationTraceSnapshot {
  bool enabled = false;
  bool complete = true;
  std::uint64_t allocations = 0;
  std::uint64_t releases = 0;
  std::uint64_t allocated_bytes = 0;
  std::uint64_t live_allocations = 0;
  std::uint64_t peak_live_allocations = 0;
  std::uint64_t live_bytes = 0;
  std::uint64_t peak_live_bytes = 0;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> live_by_heap{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> peak_by_heap{};
  std::vector<VulkanAllocationTraceRow> rows;
};

struct VulkanHeapBudgetSnapshot {
  bool driver_budget_available = false;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> driver_budget{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> driver_usage{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> effective_capacity{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> first_party_live{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> first_party_reserved{};
};

/**
 * @brief RAII wrapper for a Vulkan device buffer and its memory.
 * Represents GPU-resident storage.
 */
class VulkanDeviceBuffer {
public:
  VulkanDeviceBuffer() = default;
  VulkanDeviceBuffer(
      std::shared_ptr<VulkanRuntime> runtime, vk::DeviceSize size,
      vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties,
      bool force_staging = false,
      VulkanBufferMappingMode mapping_mode = VulkanBufferMappingMode::Unmapped,
      VulkanFutureDeviceAllocationReservation *future = nullptr,
      vulformer::SourceLocation origin = vulformer::SourceLocation::current());

  // Explicitly allow copying to act as a handle
  VulkanDeviceBuffer(const VulkanDeviceBuffer &) = default;
  VulkanDeviceBuffer &operator=(const VulkanDeviceBuffer &) = default;
  VulkanDeviceBuffer(VulkanDeviceBuffer &&) = default;
  VulkanDeviceBuffer &operator=(VulkanDeviceBuffer &&) = default;

  // Immutable byte address of this allocation; copies of the buffer handle
  // retain the same storage owner and therefore the same address.
  vk::DeviceAddress device_address() const;
  vk::Buffer buffer() const;
  vk::DeviceMemory memory() const;
  vk::DeviceSize size() const;
  const Place &place() const;
  const std::shared_ptr<VulkanRuntime> &runtime() const;
  vk::BufferUsageFlags usage() const;
  // Restrict this lease's handle without changing the shared physical owner.
  VulkanDeviceBuffer transfer_only_view() const;
  vk::MemoryPropertyFlags memory_properties() const;
  std::uint64_t storage_identity() const;
  // The physical storage slot is assigned once at buffer construction. Keep
  // it paired with the shader-visible element offset at every call site.
  VulkanBufferInvocationAddress
  invocation_address(std::uint32_t element_offset) const;
  VulkanBufferInvocationAddress invocation_address_for_slice(
      std::size_t byte_offset, std::size_t byte_count,
      std::size_t element_bytes) const;
  std::mutex &mapping_mutex() const;
  // Exposes the immutable mapping state selected when this buffer was built.
  bool persistently_mapped() const noexcept;
  std::byte *persistent_mapped_data() const noexcept;
  vk::DeviceSize allocation_size() const noexcept;
  // Reports the heap selected for this acquired buffer, independent of the
  // prospective memory-type order used by capacity planning.
  std::uint32_t allocation_heap_index() const noexcept;

  /**
   * @brief Synchronous upload to the buffer.
   * Uses a staging buffer if the memory is not host-visible or if policy
   * requires it.
   */
  void upload(const void *data, std::size_t size, std::size_t offset = 0) const;

  /**
   * @brief Synchronous download from the buffer.
   * Uses a staging buffer if the memory is not host-visible or if policy
   * requires it.
   */
  void download(void *data, std::size_t size, std::size_t offset = 0) const;
  // Blocking readback may borrow an exclusive coherent, transfer-aligned range.
  // Its owner must outlive this call; no additional buffer/memory is allocated.
  // Host-visible sources retain their ordinary direct mapping path.
  void download(void *data, std::size_t size, std::size_t offset,
                const VulkanDeviceBuffer &staging,
                std::size_t staging_offset = 0) const;

  bool is_valid() const { return (bool)impl_; }

private:
  void download_to_host(void *data, std::size_t size, std::size_t offset,
                        const VulkanDeviceBuffer *staging,
                        std::size_t staging_offset) const;
  VulkanDeviceBuffer(std::shared_ptr<VulkanRuntime> runtime,
                     vk::DeviceSize size, vk::BufferUsageFlags usage,
                     std::uint32_t memory_type,
                     VulkanBufferMappingMode mapping_mode,
                     vulformer::SourceLocation origin);
  void track_device_local_allocation(
      std::uint32_t memory_type,
      VulkanFutureDeviceAllocationReservation *future = nullptr,
      SourceLocation origin = SourceLocation::current());
  std::byte *map_host_memory(vk::DeviceSize offset, vk::DeviceSize bytes,
                             vulformer::SourceLocation origin) const;

  struct Impl {
    struct StorageDescriptorWindow {
      std::uint32_t index = 0;
      vk::DeviceSize offset = 0;
      vk::DeviceSize range = 0;
    };
    std::shared_ptr<VulkanRuntime> runtime;
    vk::DeviceSize size = 0;
    vk::DeviceSize allocation_size = 0;
    vk::MemoryPropertyFlags properties;
    vk::BufferUsageFlags usage;
    vk::DeviceAddress device_address = 0;
    std::uint64_t storage_identity = 0;
    std::vector<StorageDescriptorWindow> storage_descriptor_windows;
    mutable std::mutex mapping_mutex;

    // Vulkan lifetime requirement: buffer must be destroyed before its bound
    // memory, and the live allocation charge must outlast both. Members are
    // destroyed in reverse declaration order.
    VulkanDeviceLocalAllocationCharge device_local_charge;
    VulkanAllocationObservation allocation_observation;
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer buffer;
    // Vulkan implicitly unmaps an allocation when its UniqueDeviceMemory is
    // freed, so this pointer remains valid for the allocation's full lifetime.
    std::byte *persistent_mapping = nullptr;
    bool force_staging = false;

    Impl(std::shared_ptr<VulkanRuntime> rt, vk::DeviceSize s)
        : runtime(std::move(rt)), size(s) {}
    ~Impl() noexcept;
  };

  std::shared_ptr<Impl> impl_;
  bool transfer_only_view_ = false;
  friend class VulkanRuntime;
  friend class VulkanRequestHeapCapacityBaseline;
  friend class VulkanBufferHostAccess;
};

// Serializes host access to the actual allocation shared by buffer aliases.
// Borrows persistent mappings; otherwise maps only the requested byte range.
// GPU completion and noncoherent flush/invalidation remain the caller's duty.
class VulkanBufferHostAccess final {
public:
  VulkanBufferHostAccess(
      const VulkanDeviceBuffer &buffer, vk::DeviceSize offset,
      vk::DeviceSize bytes,
      vulformer::SourceLocation origin = vulformer::SourceLocation::current());
  VulkanBufferHostAccess(const VulkanBufferHostAccess &) = delete;
  VulkanBufferHostAccess &operator=(const VulkanBufferHostAccess &) = delete;
  ~VulkanBufferHostAccess() noexcept;
  std::byte *data() const noexcept { return data_; }
  bool owns_mapping() const noexcept { return owns_mapping_; }
  std::unique_lock<std::mutex> &lock() noexcept { return lock_; }
  // Ends temporary mapping before submission/observation hooks, retaining the
  // allocation mutex until this scope ends. Never unmaps borrowed storage.
  void finish() noexcept;

private:
  VulkanDeviceBuffer buffer_;
  std::unique_lock<std::mutex> lock_;
  std::byte *data_ = nullptr;
  bool owns_mapping_ = false;
};

struct VulkanInstrumentationCounters {
  // Actual submitted movement payload, separate from recurring activations.
  std::atomic<uint64_t> kv_demotion_bytes{0};
  std::atomic<uint64_t> kv_promotion_bytes{0};
  std::atomic<uint64_t> kv_evacuation_bytes{0};
  // Temporary host-visible backing for a layer larger than its admitted span.
  std::atomic<uint64_t> kv_movement_temporary_staging_allocations{0};
  std::atomic<uint64_t> weight_to_kv_transitions{0};
  std::atomic<uint64_t> direct_map_upload_count{0};
  std::atomic<uint64_t> direct_map_download_count{0};
  std::atomic<uint64_t> staging_upload_count{0};
  std::atomic<uint64_t> staging_download_count{0};
  // Successful explicit VkBuffer/VkDeviceMemory pairs. Unlike live bytes,
  // this also detects a buffer allocated and released during one inference.
  std::atomic<uint64_t> vulkan_buffer_allocation_count{0};
  // Includes runtime-owned buffers whose memory is allocated outside the
  // VulkanDeviceBuffer constructor, such as the retained scalar constant.
  std::atomic<uint64_t> vulkan_memory_allocation_count{0};
  std::atomic<uint64_t> prepared_command_buffer_count{0};
  // Actual dispatch encodings, including replay, not command-buffer leases.
  std::atomic<uint64_t> encoded_compute_dispatch_count{0};
  std::atomic<uint64_t> prepared_fence_count{0};
  std::atomic<uint64_t> vulkan_fence_creation_count{0};
  std::atomic<uint64_t> vulkan_fence_reuse_count{0};
  std::atomic<uint64_t> vulkan_fence_submission_reset_count{0};
  std::atomic<uint64_t> vulkan_command_buffer_creation_count{0};
  std::atomic<uint64_t> vulkan_command_buffer_reuse_count{0};
  std::atomic<uint64_t> vulkan_descriptor_set_creation_count{0};
  std::atomic<uint64_t> vulkan_descriptor_set_reuse_count{0};
  // Reacquisitions by the same retained graph-generation/ordinal pair.
  std::atomic<uint64_t> vulkan_descriptor_sequence_reuse_count{0};
  // Actual update calls through the prepared descriptor-lease path only.
  std::atomic<uint64_t> prepared_descriptor_update_count{0};
  std::atomic<uint64_t> compute_pipeline_creation_count{0};
  std::atomic<uint64_t> compute_pipeline_cache_hit_count{0};
  std::atomic<uint64_t> batched_queue_submission_count{0};
  std::atomic<uint64_t> batched_command_buffer_count{0};
  std::atomic<uint64_t> maximum_batched_command_buffer_count{0};
  // Counts logical layers whose pre-attention, candidate write, attention,
  // and post-attention commands share one queue submission. The counter is
  // observational and never controls admission.
  std::atomic<uint64_t> transformer_layer_composed_submission_count{0};
  // Counts queue submissions that contain more than one complete ordered
  // Transformer layer. Together with the logical-layer counter this exposes
  // the physical evaluation-wide composition boundary without tracing text.
  std::atomic<uint64_t> transformer_evaluation_composed_submission_count{0};
  std::atomic<uint64_t> transformer_evaluation_replayed_primary_count{0};
  std::atomic<uint64_t> transformer_retained_decode_whole_primary_build_count{
      0};
  std::atomic<uint64_t> transformer_retained_decode_whole_primary_reuse_count{
      0};
  // Scratch tuning executions; a published service must not add these during
  // generation. Count without enabling kernel timestamps or text diagnostics.
  std::atomic<uint64_t> gemm_tuning_probe_count{0};
  // Cold secondary lookup counts, not claims of completed GPU execution.
  std::atomic<uint64_t> retained_gemm_cache_hits{0};
  std::atomic<uint64_t> retained_gemm_cache_misses{0};
  std::atomic<uint64_t> retained_gemm_cache_evictions{0};
  std::atomic<uint64_t> retained_other_cache_hits{0};
  std::atomic<uint64_t> retained_other_cache_misses{0};
  std::atomic<uint64_t> retained_other_cache_evictions{0};
  std::atomic<uint64_t> retained_attention_cache_hits{0};
  std::atomic<uint64_t> retained_attention_cache_misses{0};
  std::atomic<uint64_t> retained_attention_cache_evictions{0};
  std::atomic<uint64_t> transformer_compiled_decode_attention_build_count{0};
  std::atomic<uint64_t> transformer_compiled_decode_attention_reuse_count{0};
  // The compiled attention command also owns the parameterized current-token
  // KV write; keep its build/reuse evidence explicit while the ordinary
  // transfer-backed candidate path remains available.
  std::atomic<uint64_t> transformer_compiled_decode_kv_write_build_count{0};
  std::atomic<uint64_t> transformer_compiled_decode_kv_write_reuse_count{0};
  std::atomic<uint64_t> transformer_completions_covered_by_transfer{0};
  std::atomic<uint64_t> transfer_completions_covered_by_transformer{0};

  void reset() {
    kv_demotion_bytes = 0;
    kv_promotion_bytes = 0;
    kv_evacuation_bytes = 0;
    kv_movement_temporary_staging_allocations = 0;
    weight_to_kv_transitions = 0;
    direct_map_upload_count = 0;
    direct_map_download_count = 0;
    staging_upload_count = 0;
    staging_download_count = 0;
    vulkan_buffer_allocation_count = 0;
    vulkan_memory_allocation_count = 0;
    prepared_command_buffer_count = 0;
    encoded_compute_dispatch_count = 0;
    prepared_fence_count = 0;
    vulkan_fence_creation_count = 0;
    vulkan_fence_reuse_count = 0;
    vulkan_fence_submission_reset_count = 0;
    vulkan_command_buffer_creation_count = 0;
    vulkan_command_buffer_reuse_count = 0;
    vulkan_descriptor_set_creation_count = 0;
    vulkan_descriptor_set_reuse_count = 0;
    vulkan_descriptor_sequence_reuse_count = 0;
    prepared_descriptor_update_count = 0;
    compute_pipeline_creation_count = 0;
    compute_pipeline_cache_hit_count = 0;
    batched_queue_submission_count = 0;
    batched_command_buffer_count = 0;
    maximum_batched_command_buffer_count = 0;
    transformer_layer_composed_submission_count = 0;
    transformer_evaluation_composed_submission_count = 0;
    transformer_evaluation_replayed_primary_count = 0;
    transformer_retained_decode_whole_primary_build_count = 0;
    transformer_retained_decode_whole_primary_reuse_count = 0;
    gemm_tuning_probe_count = 0;
    retained_gemm_cache_hits = 0;
    retained_gemm_cache_misses = 0;
    retained_gemm_cache_evictions = 0;
    retained_other_cache_hits = 0;
    retained_other_cache_misses = 0;
    retained_other_cache_evictions = 0;
    retained_attention_cache_hits = 0;
    retained_attention_cache_misses = 0;
    retained_attention_cache_evictions = 0;
    transformer_compiled_decode_attention_build_count = 0;
    transformer_compiled_decode_attention_reuse_count = 0;
    transformer_compiled_decode_kv_write_build_count = 0;
    transformer_compiled_decode_kv_write_reuse_count = 0;
    transformer_completions_covered_by_transfer = 0;
    transfer_completions_covered_by_transformer = 0;
  }
};

/**
 * @brief Shared Vulkan runtime/context.
 * Owns Instance, PhysicalDevice, Device, Queue, and CommandPool.
 */
class VulkanRuntime : public std::enable_shared_from_this<VulkanRuntime>,
                      private CompiledProgramCompletionIssuer {
public:
  explicit VulkanRuntime(int device_id, VulkanRuntimeOptions options = {});
  ~VulkanRuntime();

  // Delete copy/move
  VulkanRuntime(const VulkanRuntime &) = delete;
  VulkanRuntime &operator=(const VulkanRuntime &) = delete;

  vk::Instance instance() const { return **instance_; }
  vk::PhysicalDevice physical_device() const { return physical_device_; }
  vk::Device device() const { return *device_; }
  vk::Queue compute_queue() const { return compute_queue_; }
  // Caller holds queue_mutex(). A diagnostic capture appends one timestamp
  // command to this very submit, including copy-only and untimed commands.
  void submit_compute_queue(
      const vk::SubmitInfo &info, vk::Fence fence,
      vulformer::SourceLocation source = vulformer::SourceLocation::current());
  // Caller holds queue_mutex(); settle diagnostic tails after a queue-wide
  // wait.
  void wait_for_compute_queue_idle();
  uint32_t compute_queue_family_index() const {
    return compute_queue_family_index_;
  }
  const Place &place() const { return place_; }
  const std::string &startup_cache_directory() const noexcept {
    return startup_cache_directory_;
  }

  const VulkanComputeCapabilitySnapshot &capability_snapshot() const {
    return capability_snapshot_;
  }
  bool uses_intel_mesa_driver() const noexcept { return uses_intel_mesa_driver_; }
  // Install one immutable descriptor array from explicitly owned physical
  // buffers during setup. Inference passes only (index, offset) pointers;
  // it does not rebuild this table or update its descriptor set. Layout must
  // declare one storage-buffer array at binding zero with max(index)+1 items.
  VulkanDescriptorSetLease initialize_fixed_storage_descriptors(
      vk::DescriptorSetLayout layout,
      std::span<const VulkanDeviceBuffer> buffers);
  // Creates the common one-binding layout from the finalized physical slots
  // and seals its set. The count is the specialization/layout count used by
  // every pipeline which binds the returned set.
  std::tuple<vk::UniqueDescriptorSetLayout, VulkanDescriptorSetLease,
             std::uint32_t>
  initialize_fixed_storage_descriptors(
      std::span<const VulkanDeviceBuffer> buffers);
  std::uint64_t runtime_identity() const noexcept { return runtime_identity_; }
  // Keep compiled-attention diagnostics with the runtime they describe. A
  // fixed inventory bounds both long-running service memory and log volume,
  // including driver exception text that can vary between attempts.
  bool
  report_compiled_decode_unavailable_once(std::string_view reason) noexcept {
    try {
      std::lock_guard lock(compiled_decode_diagnostic_mutex_);
      for (std::size_t index = 0; index < compiled_decode_diagnostic_count_;
           ++index)
        if (compiled_decode_diagnostic_reasons_[index] == reason)
          return false;
      if (compiled_decode_diagnostic_count_ ==
          compiled_decode_diagnostic_reasons_.size())
        return false;
      compiled_decode_diagnostic_reasons_[compiled_decode_diagnostic_count_] =
          reason;
      ++compiled_decode_diagnostic_count_;
      return true;
    } catch (...) {
      return false;
    }
  }
  // Records an actual selection refusal followed by its named replacement.
  // Repeated selections are counted; cache reuse without refusal is not an
  // occurrence. The configured sink receives bounded updates and drain totals.
  void report_feature_fallback(std::string_view feature,
                               std::string_view reason,
                               std::string_view replacement) noexcept;
  // Empty unless explicit KV tracing was enabled before runtime construction.
  VulkanAllocationTraceSnapshot allocation_trace_snapshot() const;
  // Counts device-local buffer requirements already claimed for allocation
  // plus live allocations, including retained weights, workspaces and pages.
  std::uint64_t device_local_peak_buffer_allocation_bytes() const noexcept {
    return device_local_peak_buffer_allocation_bytes_.load(
        std::memory_order_acquire);
  }
  std::uint64_t device_local_live_buffer_allocation_bytes() const noexcept {
    return device_local_live_buffer_allocation_bytes_.load(
        std::memory_order_acquire);
  }
  std::uint64_t selected_device_local_heap_live_bytes() const;
  // Tighten the selected heap before service creation; existing claims fit.
  // Positive MiB is an absolute ceiling; negative MiB subtracts from the
  // smaller of physical heap size and current driver-reported process budget.
  // Zero leaves the current ceiling unchanged.
  void set_selected_device_local_heap_ceiling_mib(std::int64_t mib);
  // CHAT default: at most 512 MiB and one sixteenth of the current reported
  // heap budget, further bounded by half the capacity unclaimed after earlier
  // startup backings.
  // CHAT requests this before service creation; the initialized KV owner
  // applies it after other startup backings exist and before KV sizing.
  // Pending defaults belong to the shared physical heap, including when
  // diagnostic timing selects another Vulkan context for the service.
  void defer_default_selected_heap_submission_headroom() noexcept;
  void apply_deferred_default_selected_heap_submission_headroom();
  std::uint64_t additional_selected_heap_submission_headroom_bytes(
      std::uint64_t unclaimed_bytes) const;
  std::uint64_t selected_heap_submission_headroom_mib() const;
  // Isolated test runtime only: apply an actual ledger ceiling without a peer
  // allocation/claim. Existing live/future ownership must fit the new ceiling.
  void test_only_set_heap_capacity(std::uint32_t heap, std::uint64_t bytes);
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
  available_device_heap_bytes() const;
  // Observational budget/ledger view for VMEM diagnostics. It never grants
  // capacity or changes admission decisions.
  VulkanHeapBudgetSnapshot heap_budget_snapshot() const;
  // Last observed driver budget with the current ledger. Never query the
  // driver or wait for the shared heap lock during an observation.
  std::optional<VulkanHeapBudgetSnapshot> try_cached_heap_budget_snapshot() const;
  // Live and reserved allocations on the physical heap, published together
  // by the accounting owner. This read never takes the driver-budget lock.
  std::uint64_t selected_heap_charge_bytes() const noexcept;
  // A waiter captures the generation before checking its capacity/lease
  // predicate. Releases and cancellation progress cannot be lost before wait.
  std::uint64_t allocation_progress_generation() const;
  void notify_allocation_progress() noexcept;
  void wait_for_allocation_progress(std::uint64_t observed) const;
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS>
  test_only_wait_for_allocation_wait() const;
  void wait_for_device_heap_capacity(
      const std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> &required,
      const std::function<bool()> &cancelled) const;
  // Starts a typed construction scope that records only allocations retained
  // by that owner; unrelated physical-device occupancy is never frozen.
  VulkanRequestHeapCapacityCapture begin_request_heap_capacity_capture();
  // Produces a capacity-only baseline for low-level owners with no immutable
  // device allocation of their own.
  VulkanRequestHeapCapacityBaseline
  empty_request_heap_capacity_baseline() const;
  std::uint32_t selected_device_local_heap_index() const noexcept {
    return selected_device_local_heap_index_;
  }
  std::uint64_t device_local_future_reserved_bytes() const noexcept {
    return device_local_future_reserved_bytes_.load(std::memory_order_acquire);
  }
  // Reserve future device-local bytes against the selected physical heap
  // shared by this process's logical runtimes. An empty result means current
  // pressure leaves insufficient headroom; no partial claim is published.
  std::optional<VulkanFutureDeviceAllocationReservation>
  try_reserve_device_local_future_bytes(std::uint64_t bytes);
  // The typed form reserves against the exact heap selected by a matching
  // size/usage projection rather than the constructor's default probe.
  std::optional<VulkanFutureDeviceAllocationReservation>
  try_reserve_device_local_future_bytes(std::uint64_t bytes,
                                        std::uint32_t heap_index);
  // Returns the exact physical-device UUID after one runtime-local query.
  const std::array<std::uint8_t, VK_UUID_SIZE> &device_uuid() const;
  // Returns the immutable loader-reported name captured by the shared
  // physical-device owner; callers need not issue an unbound Vulkan-Hpp query.
  std::string_view physical_device_name() const noexcept;
  std::uint64_t device_uuid_query_count() const noexcept {
    return device_uuid_query_count_.load(std::memory_order_relaxed);
  }
  std::uint64_t physical_device_identity() const noexcept;
  std::uint64_t logical_device_identity() const noexcept;
  VulkanTimingMode timing_mode() const noexcept { return timing_mode_; }
  std::vector<VulkanTimingAggregateSnapshot> timing_snapshot() const;
  void record_retained_dispatch_timing(std::size_t aggregate_slot,
                                       std::uint64_t elapsed_ticks) noexcept;
  void record_diagnostic_unowned_kernel_timing(VulkanKernelId kernel,
                                               std::uint64_t elapsed_ticks);
  std::size_t timestamp_query_pair_capacity() const noexcept;
  // A model-loader runtime may exist before the serving graph is planned.
  // Grow its diagnostic query inventory only while every older query is
  // settled, before publishing the backend that will retain compiled work.
  void ensure_timestamp_query_pair_capacity(std::size_t required);
  std::uint64_t next_command_generation() noexcept;

  uint32_t find_memory_type(uint32_t type_filter,
                            vk::MemoryPropertyFlags properties) const;
  vk::MemoryPropertyFlags memory_type_properties(uint32_t index) const;

  // Query the device's actual allocation charge for a prospective buffer;
  // the nominal byte size need not include Vulkan alignment and granularity.
  std::uint64_t
  buffer_allocation_requirement_bytes(vk::DeviceSize size,
                                      vk::BufferUsageFlags usage) const;
  VulkanBufferAllocationRequirement buffer_allocation_requirement(
      vk::DeviceSize size, vk::BufferUsageFlags usage,
      vk::MemoryPropertyFlags properties =
          vk::MemoryPropertyFlagBits::eDeviceLocal) const;

  // Published after initialization and detached after the last worker.
  // Weak links avoid a runtime -> buffer -> runtime ownership cycle.
  using ServingPools = std::array<std::shared_ptr<VulkanInitializedBufferPool>, 3>;
  void bind_serving_pools(const ServingPools &pools) {
    for (std::size_t i = 0; i < pools.size(); ++i)
      serving_pools_[i] = pools[i];
  }
  std::shared_ptr<VulkanInitializedBufferPool> serving_pool(
      vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties) const {
    const auto index = !(properties & vk::MemoryPropertyFlagBits::eHostVisible)
        ? 2 : (usage & vk::BufferUsageFlagBits::eStorageBuffer) ? 1 : 0;
    return serving_pools_[index].lock();
  }

  VulkanDeviceBuffer create_buffer(
      vk::DeviceSize size, vk::BufferUsageFlags usage,
      vk::MemoryPropertyFlags properties, bool force_staging = false,
      VulkanBufferMappingMode mapping_mode = VulkanBufferMappingMode::Unmapped,
      vulformer::SourceLocation origin = vulformer::SourceLocation::current());
  // Converts an exact retained future claim to a live allocation while the
  // driver creates the buffer; destruction returns the credit if still held.
  VulkanDeviceBuffer create_reserved_buffer(
      vk::DeviceSize size, vk::BufferUsageFlags usage,
      vk::MemoryPropertyFlags properties,
      VulkanFutureDeviceAllocationReservation &future,
      bool force_staging = false,
      vulformer::SourceLocation origin = vulformer::SourceLocation::current());
  VulkanDeviceBuffer create_reserved_device_local_buffer(
      vk::DeviceSize size, vk::BufferUsageFlags usage,
      VulkanFutureDeviceAllocationReservation &future,
      vulformer::SourceLocation origin = vulformer::SourceLocation::current());
  // Tries every compatible type in preference order, including later types
  // when allocation or persistent mapping fails for an earlier candidate.
  VulkanDeviceBuffer create_buffer_with_memory_type_preferences(
      vk::DeviceSize size, vk::BufferUsageFlags usage,
      std::span<const VulkanMemoryTypePreference> preferences,
      VulkanBufferMappingMode mapping_mode = VulkanBufferMappingMode::Unmapped,
      vulformer::SourceLocation origin = vulformer::SourceLocation::current());

  // Returns empty if no coherent type on a non-device-local heap exists.
  VulkanDeviceBuffer try_create_host_arena_segment(
      vk::DeviceSize bytes, SourceLocation origin = SourceLocation::current());

  // Select the enabled device's compute-addressing contract for every module,
  // including standalone callers outside the retained pipeline cache.
  vk::UniqueShaderModule create_compute_shader_module(
      std::span<const std::uint32_t> shader_words) const;

  std::shared_ptr<const VulkanComputePipelineResources>
  acquire_compute_pipeline(const VulkanKernelIdentity &kernel,
                           VulkanComputePipelineVariant variant,
                           std::span<const std::uint32_t> shader_words,
                           std::uint32_t storage_buffer_descriptors,
                           std::uint32_t push_constant_bytes,
                           std::uint32_t compiled_kernel_parameter = 0,
                           std::span<const VulkanComputeSpecializationConstant>
                               specialization_constants = {},
                           std::uint32_t fixed_storage_descriptors = 0);
  // Array-valued bindings and the optional common fixed serving set share
  // the same immutable cache owner. Both set shapes participate in the key.
  std::shared_ptr<const VulkanComputePipelineResources>
  acquire_compute_pipeline(
      const VulkanKernelIdentity &kernel, VulkanComputePipelineVariant variant,
      std::span<const std::uint32_t> shader_words,
      std::span<const std::uint32_t> storage_buffer_descriptor_counts,
      std::uint32_t push_constant_bytes,
      std::uint32_t compiled_kernel_parameter = 0,
      std::span<const VulkanComputeSpecializationConstant>
          specialization_constants = {},
      std::uint32_t fixed_storage_descriptors = 0);
  std::size_t cached_compute_pipeline_count() const noexcept;
  VulkanFenceLease acquire_fence(
      vulformer::SourceLocation location = vulformer::SourceLocation::current());
  // The lease slot is allocated during fallible preparation. A physical
  // VkFence is installed only if this prepared operation becomes the covering
  // submit, so unused operations do not retain driver host descriptors.
  VulkanFenceLease acquire_deferred_fence(
      vulformer::SourceLocation location = vulformer::SourceLocation::current());
  void materialize_fence_for_submission(const VulkanFenceLease &fence);
  // Reset one retained fence immediately before the physical submission that
  // will signal it; callers already serialize that submission on this runtime.
  void reset_fence_for_submission(const VulkanFenceLease &fence);
  VulkanCommandBufferLease acquire_command_buffer(
      VulkanCommandBufferKind kind = VulkanCommandBufferKind::Primary);
  // Grows the shared runtime before service execution so exact cohort lanes
  // and at least one generic recording lane remain disjoint.
  void ensure_cohort_command_pool_lane_capacity(std::size_t lane_count);
  // Pins one pre-reserved cohort lane on this thread until the returned scope
  // is destroyed; callers provide exclusive lane-index ownership.
  VulkanCommandPoolLaneScope
  pin_cohort_command_pool_lane(std::size_t lane_index);
  // Creates one bounded retained-graph descriptor topology. The returned
  // owner must outlive every command that refers to its reserved slots.
  VulkanDescriptorSetSequence
  create_descriptor_set_sequence(bool replaceable_topology = false);
  // Borrows one production lane for pool-level compatibility operations that
  // allocate their own short-lived command buffers.
  VulkanCommandPoolLaneAccess acquire_command_pool_access() const;
  // Acquires one secondary buffer from the same bounded lane owner used by
  // ordinary primary command buffers.
  VulkanCommandBufferLease acquire_secondary_command_buffer();
  // Acquires one secondary from an exact pre-reserved cohort lane. The caller
  // owns the bounded lane-index assignment for concurrent recording work.
  VulkanCommandBufferLease
  acquire_cohort_secondary_command_buffer(std::size_t lane_index);
  std::size_t command_pool_lane_count() const;
  // Acquires a writable set whose private pool remains retained by its lease.
  VulkanDescriptorSetLease
  acquire_descriptor_set(vk::DescriptorSetLayout layout,
                         std::uint32_t storage_buffer_descriptors,
                         vulformer::SourceLocation location =
                             vulformer::SourceLocation::current());
  VulkanDescriptorSetLease acquire_descriptor_set(
      vk::DescriptorSetLayout layout,
      std::span<const std::uint32_t> storage_buffer_descriptor_counts,
      vulformer::SourceLocation location = vulformer::SourceLocation::current());
  // Lazily creates and returns this runtime's immutable zero scalar.
  VulkanRuntimeNeutralZeroBinding acquire_neutral_zero_binding();

  // Serializes external host access to the runtime's single Vulkan queue;
  // command-pool lane synchronization is intentionally independent.
  std::mutex &queue_mutex() const { return queue_mutex_; }

  VulkanInstrumentationCounters &instrumentation() { return instrumentation_; }

  // Pause test-selected exact completions only after their queue-submission
  // identities exist, allowing controlled verification of independent supply.
  void test_only_hold_next_queue_completions(std::size_t count);
  void test_only_release_one_queue_completion();
  void test_only_release_queue_completions() noexcept;
  void test_only_wait_queue_completions_blocked(std::size_t count);
  std::uint64_t test_only_queue_submission_count() const;

private:
  std::array<std::weak_ptr<VulkanInitializedBufferPool>, 3> serving_pools_;
  friend class VulkanDeviceBuffer;
  friend struct VulkanDeviceLocalAllocationCharge;
  friend class VulkanFenceLease;
  friend class VulkanCommandBufferLease;
  friend class VulkanDescriptorSetLease;
  friend class VulkanDescriptorSetSequence;
  friend class VulkanDescriptorSetSequenceScope;
  friend class VulkanRequestHeapCapacityCapture;
  friend class TransformerVulkanBackend;
  std::weak_ptr<const VulkanStartupCache> startup_cache_;
  std::string startup_cache_directory_;
  void validate_buffer_create_size(vk::DeviceSize bytes) const;
  void refresh_memory_budget_locked() const;
  VulkanHeapBudgetSnapshot heap_budget_snapshot_locked() const noexcept;
  vk::UniqueDeviceMemory allocate_buffer_memory(vk::DeviceSize bytes,
                                                std::uint32_t memory_type,
                                                vk::BufferUsageFlags usage);
  vk::DeviceAddress query_buffer_device_address(vk::Buffer buffer) const;
  PFN_vkGetBufferDeviceAddress buffer_device_address_query_ = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties2 memory_budget_query_ = nullptr;
  struct TimingState;
  struct ComputePipelineCacheState;
  struct FencePoolState;
  struct DescriptorSetPoolState;
  struct NeutralZeroState;
  friend class PreparedVulkanDispatch;
  friend class PreparedVulkanCopyTiming;
  friend class PreparedVulkanTransfer;
  friend class PreparedSingleGpuFloat32Dispatch;
  friend class PreparedSingleGpuFloat32CopyBatch;
  friend class SingleGpuPagedAttentionAuthority;
  friend class SingleGpuTransformerUnitAuthority;
  friend class PreparedSingleGpuTransformerGemm;
  friend class SingleGpuTransformerRetainedDecodeCommands;
  friend class PreparedQuantizedVulkanGemm;
  friend VulkanDispatchPrepareStatus
  prepare_vulkan_dispatch(const std::shared_ptr<VulkanRuntime> &,
                          const VulkanKernelIdentity &,
                          VulkanDispatchWorkgroups, VulkanDispatchCorrelation,
                          PreparedVulkanDispatch &, VulkanDeviceWorkload,
                          VulkanDeviceOperationDetail);
  friend VulkanDispatchPrepareStatus prepare_vulkan_copy_timing(
      const std::shared_ptr<VulkanRuntime> &, VulkanDeviceOperationIdentity,
      std::uint64_t, PreparedVulkanCopyTiming &, VulkanDeviceOperationDetail);
  bool try_reserve_timestamp_query(
      std::size_t &slot, std::uint64_t &generation,
      const VulkanTimestampQueryIdentity &identity) noexcept;
  void release_timestamp_query(
      std::size_t slot, std::uint64_t generation,
      const VulkanTimestampQueryIdentity &identity) noexcept;
  void
  defer_timestamp_query(std::size_t slot, std::uint64_t generation,
                        const VulkanTimestampQueryIdentity &identity) noexcept;
  bool claim_deferred_timestamp_query(
      std::size_t &slot, std::uint64_t &generation,
      const VulkanTimestampQueryIdentity &identity) noexcept;
  void release_deferred_timestamp_query() noexcept;
  std::uint64_t take_device_operation_sequence() noexcept;
  std::size_t prepare_timing_aggregate(const VulkanKernelIdentity &kernel);
  void record_dispatch_submission(std::size_t aggregate_slot,
                                  bool timing_expected) noexcept;
  void record_dispatch_timing(std::size_t aggregate_slot,
                              std::uint64_t elapsed_ticks) noexcept;
  void validate_dispatch_aggregate(
      std::size_t aggregate_slot,
      const VulkanKernelIdentity &kernel) const noexcept;
  vk::QueryPool timestamp_query_pool() const noexcept;
  // Freezes the next queue position while the caller owns queue_mutex_.
  VulkanQueueSubmissionIdentity
  prepare_queue_submission_locked(vk::Fence fence);
  // Project an exact invocation while retaining only this runtime as issuer.
  CompiledProgramSubmissionIdentity compiled_program_submission_identity(
      const VulkanQueueSubmissionIdentity &submission);
  CompiledProgramCompletionAuthority compiled_program_completion(
      const VulkanQueueSubmissionIdentity &submission,
      const VulkanQueueCompletionAuthority &completion);
  // Captures the host endpoint immediately after the corresponding queue
  // submit returns while the caller still owns queue_mutex_.
  void finish_queue_submission_locked(
      VulkanQueueSubmissionIdentity &submission) const noexcept;
  // Refreshes the diagnostic clock pair at a bounded queue cadence. Failure
  // disables correlation for that sample without affecting queue submission.
  void refresh_diagnostic_clock_calibration_locked(
      std::uint64_t submission_sequence) noexcept;
  void collect_submission_tails_locked(std::uint64_t covering_sequence) const;
  // Waits the exact retained fence and mints authority for its queue prefix.
  VulkanQueueCompletionAuthority
  wait_for_queue_submission(const VulkanQueueSubmissionIdentity &submission,
                            ExecutionDiagnosticFenceRole role,
                            std::uint64_t covered_operations,
                            std::uint64_t cohort_members) const;
  void release_fence(VulkanFenceLease::Slot *slot) noexcept;
  void release_descriptor_set(VulkanDescriptorSetLease::Slot *slot) noexcept;
  void release_descriptor_set_sequence(std::uint64_t identity) noexcept;
  void finish_descriptor_set_sequence(std::uint64_t identity,
                                      std::size_t ordinal_count) noexcept;
  std::uint64_t
  descriptor_set_sequence_generation(std::uint64_t identity) const noexcept;
  std::shared_ptr<VulkanFutureDeviceAllocationState>
  track_device_local_buffer_allocation(
      std::uint64_t bytes, std::uint32_t memory_type,
      VulkanFutureDeviceAllocationReservation *future = nullptr,
      SourceLocation origin = SourceLocation::current());
  void release_device_local_buffer_allocation(
      std::uint64_t bytes, std::uint32_t heap_index,
      const std::shared_ptr<VulkanFutureDeviceAllocationState>
          &future_state) noexcept;
  void observe_allocation(VulkanAllocationObservation &observation,
                          std::uint64_t bytes, std::uint32_t memory_type,
                          vulformer::SourceLocation origin) noexcept;
  void release_allocation_observation(std::size_t row, std::uint32_t heap,
                                      std::uint64_t bytes) noexcept;
  void release_device_local_future_reservation(
      const std::shared_ptr<VulkanFutureDeviceAllocationState> &state) noexcept;
  std::vector<VulkanDeviceBuffer::Impl::StorageDescriptorWindow>
  register_storage_buffer(
      const std::shared_ptr<VulkanDeviceBuffer::Impl> &buffer);
  void release_storage_buffer(std::uint32_t index,
                              std::uint64_t identity) noexcept;
  // Selects one immutable production lane without retaining any lane mutex.
  std::shared_ptr<VulkanCommandPoolLane> select_command_pool_lane() const;
  VulkanInstrumentationCounters instrumentation_;
  Place place_;
  std::uint64_t runtime_identity_ = 0;
  std::mutex compiled_decode_diagnostic_mutex_;
  std::array<std::string, 32> compiled_decode_diagnostic_reasons_{};
  std::size_t compiled_decode_diagnostic_count_ = 0;
  struct FeatureFallbackCounter {
    std::string feature;
    std::string reason;
    std::string replacement;
    std::uint64_t selections = 0;
  };
  std::mutex feature_fallback_mutex_;
  std::vector<FeatureFallbackCounter> feature_fallbacks_;

  VulkanTimingMode timing_mode_ = VulkanTimingMode::Disabled;
  VulkanComputeCapabilitySnapshot capability_snapshot_;
  bool uses_intel_mesa_driver_ = false;
  std::atomic<std::uint64_t> device_local_live_buffer_allocation_bytes_{0};
  std::atomic<std::uint64_t> device_local_peak_buffer_allocation_bytes_{0};
  std::atomic<std::uint64_t> device_local_future_reserved_bytes_{0};
  // All runtimes for one physical device share the heap admission ledger;
  // these atomics and local per-heap values remain runtime-owned observations.
  std::shared_ptr<VulkanPhysicalDeviceBudgetState> physical_budget_;
  std::unique_ptr<VulkanAllocationTraceState> allocation_trace_state_;
  // Memory type selects the physical heap; a live charge is never allowed to
  // consume future credit on another heap.
  std::array<std::uint32_t, VK_MAX_MEMORY_TYPES> memory_type_heap_indices_{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> memory_heap_capacities_{};
  std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> device_local_live_by_heap_{};
  std::uint32_t selected_device_local_heap_index_ = VK_MAX_MEMORY_HEAPS;
  friend class VulkanFutureDeviceAllocationReservation;
  // A first Q5_0 selection resolves this immutable identity once per runtime;
  // non-Q5_0 Vulkan use never needs to query it.
  mutable std::once_flag device_uuid_once_;
  mutable std::array<std::uint8_t, VK_UUID_SIZE> device_uuid_{};
  mutable std::atomic<std::uint64_t> device_uuid_query_count_{0};
  mutable std::mutex queue_mutex_;
  std::uint64_t next_queue_submission_sequence_ = 1;
  std::uint64_t prepared_queue_submission_sequence_ = 0;
  vk::Fence prepared_queue_fence_;
  VulkanDiagnosticClockCalibration prepared_queue_calibration_;
  std::uint64_t last_queue_submit_sequence_ = 0;
  std::uint64_t last_queue_submit_begin_host_nanoseconds_ = 0;
  vulformer::SourceLocation last_queue_submit_source_;
  std::uint32_t last_queue_submit_command_buffer_count_ = 0;
  struct SubmissionTailState;
  mutable std::unique_ptr<SubmissionTailState> submission_tail_state_;
  VulkanDiagnosticClockCalibration diagnostic_clock_calibration_;
  PFN_vkGetCalibratedTimestampsKHR diagnostic_get_calibrated_timestamps_ =
      nullptr;
  mutable std::mutex test_completion_mutex_;
  mutable std::condition_variable test_completion_condition_;
  mutable std::atomic<std::size_t> test_completions_to_hold_{0};
  mutable std::size_t test_completions_blocked_ = 0;
  mutable std::uint64_t test_first_blocked_completion_sequence_ = 0;
  mutable std::uint64_t test_completion_sequence_to_release_ = 0;
  mutable bool test_completion_released_ = true;
  // Discovery and logical devices share the process instance namespace. This
  // pins ICD modules across runtime gaps without retaining any VkDevice/pool.
  std::shared_ptr<const vk::UniqueInstance> instance_;
  vk::PhysicalDevice physical_device_;
  vk::UniqueDevice device_;
  vk::Queue compute_queue_;
  uint32_t compute_queue_family_index_ = 0;
  mutable std::mutex command_pool_lanes_mutex_;
  std::vector<std::shared_ptr<VulkanCommandPoolLane>> command_pool_lanes_;
  std::size_t cohort_command_pool_lane_count_ = 0;
  mutable std::atomic<std::size_t> next_command_pool_lane_{0};
  std::unique_ptr<TimingState> timing_state_;
  std::unique_ptr<ComputePipelineCacheState> compute_pipeline_cache_state_;
  std::unique_ptr<FencePoolState> fence_pool_state_;
  std::unique_ptr<DescriptorSetPoolState> descriptor_set_pool_state_;
  std::unique_ptr<NeutralZeroState> neutral_zero_state_;
  mutable std::mutex storage_descriptor_mutex_;
  std::vector<std::uint64_t> storage_descriptor_slots_;
  std::vector<std::uint32_t> free_storage_descriptor_slots_;

  friend struct VulkanDispatchTestPeer;
  friend struct VulkanCommandPoolLaneTestPeer;
  friend struct VulkanAllocationObservation;
};

// Provides direct ownership evidence without exposing another production
// recording lane or a user-selectable lane identity.
struct VulkanCommandPoolLaneTestPeer {
  // Test-only implementations keep all Vulkan-Hpp calls in the library mode.
  static void record_covering_transfers_for_test(
      VulkanCommandBufferLease &lease,
      const std::shared_ptr<VulkanRuntime> &runtime,
      std::span<PreparedVulkanTransfer *> uploads,
      std::span<PreparedVulkanTransfer *> downloads);
  static VulkanQueueSubmissionIdentity
  submit_recorded_for_test(const std::shared_ptr<VulkanRuntime> &runtime,
                           VulkanCommandBufferLease &command,
                           VulkanFenceLease &fence,
                           vk::Semaphore wait_semaphore = {},
                           std::uint64_t wait_value = 0);
  static VulkanQueueCompletionAuthority
  wait_recorded_for_test(const std::shared_ptr<VulkanRuntime> &runtime,
                         const VulkanQueueSubmissionIdentity &submission);
  static std::shared_ptr<VulkanCommandPoolLane>
  create_lane(const std::shared_ptr<VulkanRuntime> &runtime);
  static VulkanCommandBufferLease
  acquire(const std::shared_ptr<VulkanRuntime> &runtime,
          const std::shared_ptr<VulkanCommandPoolLane> &lane,
          VulkanCommandBufferKind kind = VulkanCommandBufferKind::Primary);
  static const void *lane_identity(const VulkanCommandBufferLease &lease);
  // Test-only physical-to-neutral projection; production methods stay private.
  static CompiledProgramSubmissionIdentity compiled_submission_for_test(
      const std::shared_ptr<VulkanRuntime> &runtime,
      const VulkanQueueSubmissionIdentity &submission);
  static CompiledProgramCompletionAuthority compiled_completion_for_test(
      const std::shared_ptr<VulkanRuntime> &runtime,
      const VulkanQueueSubmissionIdentity &submission,
      const VulkanQueueCompletionAuthority &completion);
  // Records one executable empty secondary through production-mode Vulkan-Hpp
  // dispatch while retaining the lease for its owning primary submission.
  static void record_empty_secondary_for_test(VulkanCommandBufferLease &lease);
  // Records, submits, and settles one empty command through its retained lane.
  static void
  execute_empty_for_test(VulkanCommandBufferLease &lease,
                         const std::shared_ptr<VulkanRuntime> &runtime);
};

inline vk::BufferUsageFlags VulkanDeviceBuffer::usage() const {
  if (!impl_)
    return {};
  constexpr auto copy = vk::BufferUsageFlagBits::eTransferSrc |
                        vk::BufferUsageFlagBits::eTransferDst;
  return transfer_only_view_ ? (impl_->usage & copy) : impl_->usage;
}

inline vk::DeviceSize VulkanDeviceBuffer::size() const {
  return impl_ ? impl_->size : 0;
}

inline const Place &VulkanDeviceBuffer::place() const {
  if (!impl_)
    throw std::runtime_error("VulkanDeviceBuffer::place: invalid buffer");
  return impl_->runtime->place();
}

/**
 * @brief Internal accessor to get a shared Vulkan runtime for a given place.
 * Currently supports only Place::local_gpu(0).
 */
std::shared_ptr<VulkanRuntime> get_vulkan_runtime_for_place(const Place &place);
// Copies the existing kernel aggregates while keeping runtime teardown excluded.
std::vector<VulkanTimingAggregateSnapshot> live_vulkan_kernel_timing_snapshot();

} // namespace vulformer

#endif // VULFORMER_ENABLE_VULKAN
